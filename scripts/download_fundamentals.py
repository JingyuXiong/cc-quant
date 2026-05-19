#!/usr/bin/env python3
"""回填基本面历史季度数据 2022Q1-2026Q1（增量保存，每季度独立）"""
import time, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import baostock as bs

ROOT = Path(__file__).resolve().parent.parent.parent
FUND_DIR = ROOT / "data" / "fundamentals"
FUND_DIR.mkdir(parents=True, exist_ok=True)
TIMEOUT = 10

# ── 1. Stock list from cache ──────────────────────────────────
print("[1] Loading stock list from cache...", flush=True)
ind = pd.read_parquet(FUND_DIR / "industry.parquet")
codes = sorted(ind["code"].unique().tolist())
print(f"    {len(codes)} stocks", flush=True)

# ── 2. Download profit data per quarter ───────────────────────
# Exclude 2026Q1 if already downloaded
existing_path = FUND_DIR / "financials_quarterly.parquet"
done_quarters = set()
if existing_path.exists():
    existing = pd.read_parquet(existing_path)
    for _, row in existing[["year", "quarter"]].drop_duplicates().iterrows():
        done_quarters.add((int(row["year"]), int(row["quarter"])))

QUARTERS = [(2022,1),(2022,2),(2022,3),(2022,4),
            (2023,1),(2023,2),(2023,3),(2023,4),
            (2024,1),(2024,2),(2024,3),(2024,4),
            (2025,1),(2025,2),(2025,3),(2025,4),
            (2026,1)]
QUARTERS = [(y,q) for y,q in QUARTERS if (y,q) not in done_quarters]

if not QUARTERS:
    print("[2] All quarters already downloaded!", flush=True)
    exit()

print(f"[2] Downloading {len(QUARTERS)} quarters...", flush=True)

# Load existing data if any
all_rows = []
if existing_path.exists():
    all_rows = existing.to_dict("records")

t_global = time.time()

RELOGIN_EVERY = 100
for qi, (y, q) in enumerate(QUARTERS):
    print(f"\n  {y}Q{q}...", flush=True)
    t0 = time.time()
    ok = fail = 0
    q_rows = []
    last_progress = 0

    # Pre-flight: test connection with known stock before starting quarter
    for attempt in range(3):
        try:
            try: bs.logout()
            except: pass
            bs.login()
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(bs.query_profit_data, codes[0], year=y, quarter=q)
                test = fut.result(timeout=TIMEOUT)
            if test.error_code == "0" and test.data:
                break
        except (FutureTimeout, Exception):
            pass
        print(f"    Pre-flight attempt {attempt+1} failed, retrying...", flush=True)
        time.sleep(10)
    else:
        print(f"    ✗ Skipping {y}Q{q} (connection failed 3x)", flush=True)
        if q_rows:
            all_rows.extend(q_rows)
            pd.DataFrame(all_rows).to_parquet(FUND_DIR / "financials_quarterly.parquet", index=False)
        continue

    for i, code in enumerate(codes):
        try:
            if i > 0 and i % RELOGIN_EVERY == 0:
                try: bs.logout()
                except: pass
                bs.login()
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(bs.query_profit_data, code, year=y, quarter=q)
                pro = fut.result(timeout=TIMEOUT)
            if pro.error_code != "0" or not pro.data:
                fail += 1
                continue
            rd = dict(zip(pro.fields, pro.data[0]))

            def sf(v):
                try: return float(v) if v and v != "" else None
                except: return None

            q_rows.append({
                "code": code, "year": y, "quarter": q,
                "roe": sf(rd.get("roeAvg")),
                "net_margin": sf(rd.get("npMargin")),
                "gross_margin": sf(rd.get("gpMargin")),
                "eps_ttm": sf(rd.get("epsTTM")),
                "net_profit": sf(rd.get("netProfit")),
                "revenue": sf(rd.get("MBRevenue")),
                "total_shares": sf(rd.get("totalShare")),
            })
            ok += 1
        except (FutureTimeout, Exception):
            fail += 1

        # Progress every 500 stocks
        if (i + 1) % 500 == 0 and i > last_progress:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta_q = (len(codes) - i - 1) / rate / 60 if rate > 0 else 0
            print(f"    [{i+1}/{len(codes)}] ok={ok} fail={fail} "
                  f"rate={rate:.1f}/s ETA={eta_q:.0f}min", flush=True)
            last_progress = i

    elapsed_q = (time.time() - t0) / 60

    # Save incrementally
    if q_rows:
        all_rows.extend(q_rows)
        pd.DataFrame(all_rows).to_parquet(FUND_DIR / "financials_quarterly.parquet", index=False)

    print(f"    ✓ ok={ok} fail={fail} ({elapsed_q:.1f}min)", flush=True)

try: bs.logout()
except: pass

total_elapsed = (time.time() - t_global) / 60
total_rows = len(all_rows) if all_rows else len(pd.read_parquet(FUND_DIR / "financials_quarterly.parquet"))
print(f"\nDone. {total_rows} rows across {len(QUARTERS)+len(done_quarters)} quarters "
      f"({total_elapsed:.1f}min)")
