#!/usr/bin/env python3
"""下载 2010-2022 PE/PB/PS/PCF 历史（匹配 2010-2018 训练期 Qlib 数据）"""
import time, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import baostock as bs

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FUND_DIR = PROJECT_ROOT / "data" / "fundamentals"
FUND_DIR.mkdir(parents=True, exist_ok=True)
TIMEOUT = 15

QLIB = Path.home() / ".qlib" / "qlib_data" / "cn_data"
feat_dirs = sorted(d for d in (QLIB / "features").iterdir() if d.is_dir() and d.name[:2] in ("sh", "sz"))
stocks_dirs = [d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
codes = [f"{d.name[:2]}.{d.name[2:]}" for d in stocks_dirs]
print(f"[1] {len(codes)} stocks", flush=True)

print(f"[2] PE/PB/PS/PCF 2010-01-01 ~ 2022-12-31...", flush=True)
t0 = time.time()
all_rows, ok, fail = [], 0, 0

bs.login()
for i, code in enumerate(codes):
    try:
        if i > 0 and i % 100 == 0:
            try: bs.logout()
            except: pass
            bs.login()
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(bs.query_history_k_data_plus, code,
                           "date,code,peTTM,pbMRQ,psTTM,pcfNcfTTM",
                           start_date="2010-01-01", end_date="2022-12-31",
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
        rate = (i + 1) / elapsed
        eta = (len(codes) - i - 1) / rate / 60
        print(f"  [{i+1}/{len(codes)}] ok={ok} fail={fail} rows={len(all_rows):,} ETA={eta:.0f}min", flush=True)
    if (i + 1) % 1000 == 0 and all_rows:
        pd.DataFrame(all_rows).to_parquet(FUND_DIR / "valuation_full_history.parquet")

try: bs.logout()
except: pass

if all_rows:
    df = pd.DataFrame(all_rows)
    df.to_parquet(FUND_DIR / "valuation_full_history.parquet")
    elapsed = (time.time() - t0) / 60
    print(f"\nDone. {len(df):,} rows, {df['code'].nunique()} stocks, "
          f"{df['date'].min()}~{df['date'].max()} ({elapsed:.1f}min)")
