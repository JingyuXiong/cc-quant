#!/usr/bin/env python3
"""回填 PE/PB/PS/PCF 历史日频数据（一次查4年，~10分钟）"""
import time, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import baostock as bs

ROOT = Path(__file__).resolve().parent.parent.parent
FUND_DIR = ROOT / "data" / "fundamentals"
FUND_DIR.mkdir(parents=True, exist_ok=True)
TIMEOUT = 15

# Load codes from saved industry file (avoid baostock rate limit)
ind = pd.read_parquet(FUND_DIR / "industry.parquet")
codes = sorted(ind["code"].unique().tolist())
print(f"[1] {len(codes)} stocks (from industry cache)", flush=True)

print("[2] Daily PE/PB/PS/PCF (2022-01-01 ~ 2026-03-31)...", flush=True)
t0 = time.time()
all_rows, ok, fail = [], 0, 0
RELOGIN_EVERY = 100  # re-login periodically to keep session alive

for i, code in enumerate(codes):
    try:
        if i % RELOGIN_EVERY == 0:
            try: bs.logout()
            except: pass
            bs.login()
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(bs.query_history_k_data_plus, code,
                           "date,code,peTTM,pbMRQ,psTTM,pcfNcfTTM",
                           start_date="2022-01-01", end_date="2026-03-31",
                           frequency="d", adjustflag="2")
            rs = fut.result(timeout=TIMEOUT)
        if rs.error_code == "0" and rs.data:
            for r in rs.data:
                try:
                    all_rows.append({"code": code, "date": r[0],
                        "pe_ttm": float(r[2]), "pb_mrq": float(r[3]),
                        "ps_ttm": float(r[4]), "pcf_ttm": float(r[5])})
                except (ValueError, IndexError): pass
            ok += 1
    except (FutureTimeout, Exception):
        fail += 1

    if (i + 1) % 500 == 0:
        elapsed = max(time.time() - t0, 0.1)
        eta = (len(codes) - i - 1) / ((i + 1) / elapsed) / 60
        print(f"  [{i+1}/{len(codes)}] ok={ok} fail={fail} ETA={eta:.0f}min", flush=True)
    if (i + 1) % 1000 == 0 and all_rows:
        pd.DataFrame(all_rows).to_parquet(FUND_DIR / "valuation_history.parquet")

try: bs.logout()
except: pass
if all_rows:
    df = pd.DataFrame(all_rows)
    df.to_parquet(FUND_DIR / "valuation_history.parquet")
    t_elapsed = (time.time() - t0) / 60
    print(f"\nDone. {len(df):,} rows, {df['code'].nunique()} stocks, "
          f"{df['date'].min()} ~ {df['date'].max()} ({t_elapsed:.1f}min)")
