#!/usr/bin/env python3
"""全A股日线下载（AKShare，无频率限制）"""
import time, json
import pandas as pd
from pathlib import Path
import akshare as ak

ROOT = Path(__file__).resolve().parent.parent.parent
PARQUET = ROOT / "data" / "tushare_a_stocks.parquet"
STOCK_CACHE = ROOT / "data" / "stock_list.json"

# ── 1. Stock list ────────────────────────────────────────────
if STOCK_CACHE.exists():
    raw = json.loads(STOCK_CACHE.read_text())
    # strip Tushare suffixes for AKShare compatibility
    codes = sorted(set(
        c.replace(".SZ", "").replace(".SH", "").replace(".BJ", "") if isinstance(c, str) else str(c)
        for c in raw
    ))
    print(f"[1] {len(codes)} stocks (cache + stripped suffixes)")
else:
    print("[1] Fetching stock list...")
    df_list = ak.stock_zh_a_spot_em()
    codes = sorted(df_list["代码"].tolist())
    STOCK_CACHE.write_text(json.dumps(codes))
    print(f"    {len(codes)} stocks cached")

# ── 2. Already downloaded? ───────────────────────────────────
done = set()
if PARQUET.exists():
    old = pd.read_parquet(PARQUET)
    if not old.empty:
        if "code" in old.index.names:
            done = set(old.index.get_level_values("code").unique())
        elif "code" in old.columns:
            done = set(old["code"].unique())
    print(f"[2] {len(done)} already downloaded")

# AKShare uses numeric codes (no suffix), but Tushare codes have .SZ/.SH
done_numeric = set()
for c in done:
    if isinstance(c, str):
        done_numeric.add(c.replace(".SZ", "").replace(".SH", "").replace(".BJ", ""))
    else:
        done_numeric.add(str(c))

todo = [c for c in codes if c not in done_numeric]
print(f"    {len(todo)} remaining")

# ── 3. Download ──────────────────────────────────────────────
if not todo:
    print("Nothing to do.")
    exit()

ok = fail = skip = 0
batch = [pd.read_parquet(PARQUET)] if PARQUET.exists() else []
CHUNK = 200

for i, code in enumerate(todo):
    try:
        df = ak.stock_zh_a_hist(
            symbol=code, period="daily",
            start_date="20230101", end_date="20260516",
            adjust="qfq"
        )
        if df is not None and not df.empty:
            df = df.rename(columns={
                "日期": "date", "开盘": "open", "最高": "high",
                "最低": "low", "收盘": "close", "成交量": "volume",
            })
            df["code"] = code
            df["date"] = pd.to_datetime(df["date"])
            batch.append(df[["date", "code", "open", "high", "low", "close", "volume"]])
            ok += 1
        else:
            skip += 1
    except Exception as e:
        fail += 1
        if fail <= 3:
            print(f"  ! {code} {e}", flush=True)

    if (i + 1) % 50 == 0:
        print(f"  [{i+1}/{len(todo)}] ok={ok} fail={fail} skip={skip}", flush=True)

    if len(batch) >= CHUNK + 1:
        pd.concat(batch).set_index(["date", "code"]).to_parquet(PARQUET)
        batch = [pd.read_parquet(PARQUET)]

if len(batch) > 1:
    pd.concat(batch).set_index(["date", "code"]).to_parquet(PARQUET)

STOCK_CACHE.write_text(json.dumps(codes))

print(f"\nDone. ok={ok} fail={fail} skip={skip} total={ok+len(done)}/{len(codes)}")
