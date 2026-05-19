#!/usr/bin/env python3
"""Tushare 下载全A股日线（缓存股票列表 + 自动限速）"""
import time, json, pandas as pd
from pathlib import Path
import tushare as ts

ROOT = Path(__file__).resolve().parent.parent.parent
PARQUET = ROOT / "data" / "tushare_a_stocks.parquet"
STOCK_CACHE = ROOT / "data" / "stock_list.json"

ts.set_token("f39393e7c4133324f319de76c204fd6d0d65ca4c2c7a38c78dd9acea")
pro = ts.pro_api()

# ── 1. Stock list (cache to JSON, only call once) ────────────
if STOCK_CACHE.exists():
    codes = json.loads(STOCK_CACHE.read_text())
    print(f"[1] {len(codes)} stocks (cached)")
else:
    print("[1] Fetching stock list (wait 1 hour before re-running)...")
    codes = pro.stock_basic(exchange="", list_status="L", fields="ts_code")["ts_code"].tolist()
    STOCK_CACHE.write_text(json.dumps(codes))
    print(f"    {len(codes)} stocks cached")

# ── 2. Resume ────────────────────────────────────────────────
done = set()
if PARQUET.exists():
    df = pd.read_parquet(PARQUET)
    if not df.empty:
        if "code" in df.index.names:
            done = set(df.index.get_level_values("code").unique())
        elif "code" in df.columns:
            done = set(df["code"].unique())
    print(f"[2] {len(done)} already downloaded")

todo = [c for c in codes if c not in done]
print(f"    {len(todo)} remaining")

# ── 3. Download (rate limited: ~3 per second) ────────────────
ok = fail = 0
batch = [pd.read_parquet(PARQUET)] if PARQUET.exists() else []
CHUNK = 200

for i, code in enumerate(todo):
    try:
        df = pro.daily(ts_code=code, start_date="20230101",
                       fields="ts_code,trade_date,open,high,low,close,vol")
        if df is not None and not df.empty:
            df = df.rename(columns={"ts_code": "code", "trade_date": "date", "vol": "volume"})
            df["date"] = pd.to_datetime(df["date"])
            batch.append(df[["date", "code", "open", "high", "low", "close", "volume"]])
            ok += 1
    except Exception as e:
        msg = str(e)
        if "频率" in msg or "超限" in msg:
            print(f"\n  Rate limit @ {i+1}/{len(todo)}. Re-run to continue.")
            break
        fail += 1

    time.sleep(0.35)  # ~3 calls/sec, under Tushare free limit

    if len(batch) >= CHUNK + 1:
        pd.concat(batch).set_index(["date", "code"]).to_parquet(PARQUET)
        batch = [pd.read_parquet(PARQUET)]
        print(f"  [{i+1}] ok={ok} fail={fail} {ok+len(done)}/{len(codes)}", flush=True)

if len(batch) > 1:
    pd.concat(batch).set_index(["date", "code"]).to_parquet(PARQUET)
print(f"\nDone. ok={ok} total={ok+len(done)}/{len(codes)}")
