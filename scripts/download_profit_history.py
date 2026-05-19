#!/usr/bin/env python3
"""稳健下载 2010-2021 季度利润表（断点续传 + pre-flight + 自动重试）"""
import time, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import baostock as bs

ROOT = Path(__file__).resolve().parent.parent.parent
FUND_DIR = ROOT / "data" / "fundamentals"
FUND_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT = FUND_DIR / "profit_history_2010_2021.parquet"
TIMEOUT = 10

OLD_QLIB = Path.home() / ".qlib" / "qlib_data" / "cn_data"
feat_dirs = sorted(d for d in (OLD_QLIB / "features").iterdir() if d.is_dir() and d.name[:2] in ("sh", "sz"))
stocks_dirs = [d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
codes = [f"{d.name[:2]}.{d.name[2:]}" for d in stocks_dirs]
print(f"[0] {len(codes)} stocks (old Qlib)", flush=True)

ALL_QUARTERS = [(y, q) for y in range(2010, 2022) for q in range(1, 5)]

done = set()
if OUTPUT.exists():
    existing = pd.read_parquet(OUTPUT)
    for _, row in existing[["year", "quarter"]].drop_duplicates().iterrows():
        done.add((int(row["year"]), int(row["quarter"])))
    print(f"[1] {len(done)} quarters already done", flush=True)

TODO = [(y, q) for y, q in ALL_QUARTERS if (y, q) not in done]
if not TODO:
    print("All done!"); exit()

print(f"[2] {len(TODO)} quarters remaining, starting from {TODO[0]}", flush=True)
all_rows = []
if OUTPUT.exists(): all_rows = existing.to_dict("records")
t_global = time.time()

for qi, (y, q) in enumerate(TODO):
    print(f"\n  {y}Q{q} [{qi+1}/{len(TODO)}]...", flush=True)
    t0 = time.time()
    ok = fail = 0; q_rows = []

    for attempt in range(3):
        try:
            try: bs.logout()
            except: pass
            bs.login()
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(bs.query_profit_data, codes[0], year=y, quarter=q)
                test = fut.result(timeout=TIMEOUT)
            if test.error_code == "0" and test.data: break
        except (FutureTimeout, Exception): pass
        print(f"    Pre-flight {attempt+1}/3 failed, retrying...", flush=True)
        time.sleep(10)
    else:
        print(f"    ✗ Skipping {y}Q{q} (pre-flight failed 3x)", flush=True)
        continue

    for i, code in enumerate(codes):
        try:
            if i > 0 and i % 100 == 0:
                try: bs.logout()
                except: pass
                bs.login()
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(bs.query_profit_data, code, year=y, quarter=q)
                pro = fut.result(timeout=TIMEOUT)
            if pro.error_code != "0" or not pro.data: fail += 1; continue
            rd = dict(zip(pro.fields, pro.data[0]))
            def sf(v):
                try: return float(v) if v and v != "" else None
                except: return None
            q_rows.append({"code": code, "year": y, "quarter": q,
                "roe": sf(rd.get("roeAvg")), "net_margin": sf(rd.get("npMargin")),
                "gross_margin": sf(rd.get("gpMargin")), "eps_ttm": sf(rd.get("epsTTM")),
                "net_profit": sf(rd.get("netProfit")), "revenue": sf(rd.get("MBRevenue")),
                "total_shares": sf(rd.get("totalShare"))})
            ok += 1
        except (FutureTimeout, Exception): fail += 1
        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 0.1)
            eta = (len(codes) - i - 1) / max(rate, 0.01) / 60
            print(f"    [{i+1}/{len(codes)}] ok={ok} fail={fail} ETA={eta:.0f}min", flush=True)

    elapsed_q = (time.time() - t0) / 60
    if q_rows:
        all_rows.extend(q_rows)
        pd.DataFrame(all_rows).to_parquet(OUTPUT, index=False)
    print(f"    ✓ ok={ok} fail={fail} rows={len(all_rows)} ({elapsed_q:.1f}min)", flush=True)

try: bs.logout()
except: pass
total_elapsed = (time.time() - t_global) / 60
print(f"\nDone. {len(all_rows)} rows, {len(TODO)} quarters ({total_elapsed:.0f}min)")
