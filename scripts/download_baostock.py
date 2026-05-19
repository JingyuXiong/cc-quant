#!/usr/bin/env python3
"""全A股日线下载（baostock，独立数据源，非东方财富）"""
import time, json
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import baostock as bs

ROOT = Path(__file__).resolve().parent.parent.parent
PARQUET = ROOT / "data" / "tushare_a_stocks.parquet"
STOCK_CACHE = ROOT / "data" / "stock_list_baostock.json"

# ── 1. Login ──────────────────────────────────────────────────
lg = bs.login()
print(f"[0] baostock login: {lg.error_msg}")

# ── 2. Stock list ─────────────────────────────────────────────
if STOCK_CACHE.exists():
    codes = json.loads(STOCK_CACHE.read_text())
    print(f"[1] {len(codes)} stocks (cached)")
else:
    print("[1] Fetching stock list...")
    rs = bs.query_stock_basic()
    df_all = pd.DataFrame(rs.data, columns=rs.fields)
    df_a = df_all[(df_all["type"] == "1") & (df_all["code"].str.match(r"^(sh|sz)\.\d{6}$"))]
    codes = sorted(df_a["code"].tolist())
    STOCK_CACHE.write_text(json.dumps(codes))
    print(f"    {len(codes)} stocks cached")

# ── 3. Already downloaded? ────────────────────────────────────
done = set()
if PARQUET.exists():
    old = pd.read_parquet(PARQUET)
    if not old.empty:
        if "code" in old.index.names:
            done = set(old.index.get_level_values("code").unique())
        elif "code" in old.columns:
            done = set(old["code"].unique())
    print(f"[2] {len(done)} already downloaded")

def normalize(c):
    if isinstance(c, str):
        c = c.strip()
        if c.endswith(".SH"):
            c = "sh." + c[:-3]
        elif c.endswith(".SZ"):
            c = "sz." + c[:-3]
        elif c.endswith(".BJ"):
            c = "bj." + c[:-3]
    return c

done = set(normalize(c) for c in done)
todo = [c for c in codes if c not in done]
print(f"    {len(todo)} remaining")

# ── 4. Download ───────────────────────────────────────────────
if not todo:
    print("Nothing to do.")
    bs.logout()
    exit()

ok = fail = skip = 0
# Load existing data with reset_index so code/date are columns (uniform with new data)
if PARQUET.exists():
    existing = pd.read_parquet(PARQUET).reset_index()
    batch = [existing[["date", "code", "open", "high", "low", "close", "volume"]]]
else:
    batch = []
CHUNK = 200
FIELDS = "date,code,open,high,low,close,volume"
t0 = time.time()
QUERY_TIMEOUT = 15  # seconds per stock

def query_one(code):
    """Run a single baostock query in a thread so we can timeout."""
    return bs.query_history_k_data_plus(
        code, FIELDS,
        start_date="2023-01-01", end_date="2026-05-16",
        frequency="d", adjustflag="2"
    )

for i, code in enumerate(todo):
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(query_one, code)
            rs = fut.result(timeout=QUERY_TIMEOUT)
    except FutureTimeout:
        fail += 1
        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(todo)}] ok={ok} fail={fail} skip={skip} "
                  f"(timeout)", flush=True)
        continue
    except Exception as e:
        fail += 1
        if fail <= 3:
            print(f"  ! {code} {type(e).__name__}: {e}", flush=True)
        continue

    try:
        if rs.error_code == "0" and rs.data:
            df = pd.DataFrame(rs.data, columns=rs.fields)
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["date"] = pd.to_datetime(df["date"])
            batch.append(df[["date", "code", "open", "high", "low", "close", "volume"]])
            ok += 1
        elif rs.error_code != "0":
            fail += 1
        else:
            skip += 1
    except Exception as e:
        fail += 1
        if fail <= 3:
            print(f"  ! {code} parse: {e}", flush=True)

    if (i + 1) % 50 == 0 or (i + 1) == len(todo):
        elapsed = time.time() - t0
        rate = (i + 1) / elapsed if elapsed > 0 else 0
        eta = (len(todo) - i - 1) / rate / 60 if rate > 0 else 0
        print(f"  [{i+1}/{len(todo)}] ok={ok} fail={fail} skip={skip} "
              f"rate={rate:.1f}/s ETA={eta:.0f}min", flush=True)

    if len(batch) >= CHUNK + 1:
        pd.concat(batch).set_index(["date", "code"]).to_parquet(PARQUET)
        batch = [pd.read_parquet(PARQUET).reset_index()]

if len(batch) > 1:
    pd.concat(batch).set_index(["date", "code"]).to_parquet(PARQUET)

STOCK_CACHE.write_text(json.dumps(codes))
bs.logout()

elapsed = (time.time() - t0) / 60
print(f"\nDone. ok={ok} fail={fail} skip={skip} total={ok+len(done)}/{len(codes)} "
      f"({elapsed:.1f}min)")
