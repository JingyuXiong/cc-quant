#!/usr/bin/env python3
"""下载 2020-09 ~ 2023-01 行情并追加到 Qlib binary"""
import time, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import baostock as bs

OLD_QLIB = Path.home() / ".qlib" / "qlib_data" / "cn_data"
CAL_FILE = OLD_QLIB / "calendars" / "day.txt"
FEAT = OLD_QLIB / "features"
FIELDS = "date,code,open,high,low,close,volume"
START, END = "2020-09-01", "2023-01-01"
QUERY_TIMEOUT = 15

lg = bs.login()
print(f"[0] baostock: {lg.error_msg}")

cal = pd.read_csv(CAL_FILE, header=None)[0].values.astype(str)
print(f"[1] Existing calendar: {cal[0]} ~ {cal[-1]} ({len(cal)} days)")

existing_dates = set(cal)
stock_dirs = sorted(d for d in FEAT.iterdir() if d.is_dir() and d.name[:2] in ("sh", "sz"))
stock_dirs = [d for d in stock_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
# Qlib dirs use sh600000 format → baostock needs sh.600000
codes = [f"{d.name[:2]}.{d.name[2:]}" for d in stock_dirs]
print(f"[2] {len(codes)} stock dirs")

t0 = time.time()
ok = fail = skip = 0
new_date_set = set()

for i, code in enumerate(codes):
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(bs.query_history_k_data_plus, code, FIELDS,
                           start_date=START, end_date=END,
                           frequency="d", adjustflag="2")
            rs = fut.result(timeout=QUERY_TIMEOUT)
    except FutureTimeout:
        fail += 1; continue
    except Exception as e:
        fail += 1
        if fail <= 3: print(f"  ! {code} {e}")
        continue

    if rs.error_code != "0" or not rs.data:
        skip += 1; continue

    df = pd.DataFrame(rs.data, columns=rs.fields)
    df["date"] = df["date"].astype(str)
    new = df[~df["date"].isin(existing_dates)]
    if new.empty: skip += 1; continue

    new = new.sort_values("date")
    for col in ["open", "high", "low", "close", "volume"]:
        new[col] = pd.to_numeric(new[col], errors="coerce").astype(np.float32)

    for field in ["open", "high", "low", "close", "volume"]:
        fpath = stock_dirs[i] / f"{field}.day.bin"
        old_arr = np.fromfile(fpath, dtype=np.float32)
        new_arr = new[field].values.astype(np.float32)
        np.concatenate([old_arr, new_arr]).tofile(fpath)

    new_date_set.update(new["date"].tolist())
    ok += 1

    if (i + 1) % 200 == 0:
        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (len(codes) - i - 1) / 60
        print(f"  [{i+1}/{len(codes)}] ok={ok} fail={fail} skip={skip} ETA={eta:.0f}min", flush=True)

if new_date_set:
    new_dates = sorted(new_date_set)
    all_dates = np.concatenate([cal, new_dates])
    all_dates = np.unique(all_dates); all_dates.sort()
    pd.Series(all_dates).to_csv(CAL_FILE, index=False, header=False)
    print(f"\n[3] Calendar: {len(cal)} -> {len(all_dates)} days")
    print(f"    New: {new_dates[0]} ~ {new_dates[-1]} ({len(new_dates)} days)")

bs.logout()
elapsed = (time.time() - t0) / 60
print(f"\nDone. ok={ok} fail={fail} skip={skip} ({elapsed:.1f}min)")
