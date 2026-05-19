#!/usr/bin/env python3
"""
增量更新 Qlib 数据：用 AkShare 下载 2023-2026 A股日线，追加到现有 binary。
Usage: .venv-quant/bin/python scripts/quant/update_qlib_data.py
"""
import time, sys, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA = PROJECT_ROOT / "data" / "qlib_data_cn_1d_latest"
FEAT = DATA / "features"
CAL_FILE = DATA / "calendars" / "day.txt"

START = "2023-01-01"
END = datetime.now().strftime("%Y-%m-%d")

# ── 1. Get existing state ─────────────────────────────────────────
cal = pd.read_csv(CAL_FILE, header=None)[0].values.astype(str)
last_date = pd.Timestamp(cal[-1])
print(f"[1] Existing data ends: {last_date.date()}, {len(cal)} trading days")

new_start = max(START, (last_date + timedelta(days=1)).strftime("%Y-%m-%d"))
existing = sorted(d.name for d in FEAT.iterdir()
                  if d.is_dir() and d.name[:2] in ("sh", "sz")
                  and not d.name.startswith(("sh000", "sz399")))

# ── 2. Get new trading days from AkShare ──────────────────────────
import akshare as ak
print(f"[2] Fetching trading calendar {new_start} ~ {END}...")
try:
    trade_cal = ak.tool_trade_date_hist_sina()
    new_dates = pd.to_datetime(trade_cal[trade_cal.columns[0]]).sort_values()
    new_dates = new_dates[(new_dates >= new_start) & (new_dates <= END)]
    new_dates_str = new_dates.dt.strftime("%Y-%m-%d").tolist()
except:
    all_dates = pd.date_range(new_start, END, freq="B")
    new_dates_str = [d.strftime("%Y-%m-%d") for d in all_dates]

n_new = len(new_dates_str)
print(f"   New trading days: {n_new}")

# ── 3. Download & append ──────────────────────────────────────────
print(f"[3] Updating {len(existing)} stocks ({new_start} ~ {END})...")

ok, fail, skipped = 0, 0, 0
for idx, code in enumerate(existing):
    symbol = code[2:]  # remove sh/sz

    try:
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily",
                                start_date=new_start.replace("-", ""),
                                end_date=END.replace("-", ""), adjust="qfq")
        if df is None or df.empty:
            skipped += 1; continue

        df.columns = [c.lower() for c in df.columns]
        df["日期"] = pd.to_datetime(df["日期"])
        df = df.set_index("日期").sort_index()
        new_data = df[df.index.isin(pd.to_datetime(new_dates_str))]
        if new_data.empty: skipped += 1; continue

        col_map = {"close": "收盘", "open": "开盘", "high": "最高", "low": "最低", "volume": "成交量"}
        for field, col in col_map.items():
            fpath = FEAT / code / f"{field}.day.bin"
            old = np.fromfile(fpath, dtype=np.float32)
            new = new_data[col].values.astype(np.float32) if col in new_data.columns else np.full(n_new, np.nan, dtype=np.float32)
            np.concatenate([old, new]).tofile(fpath)

        ok += 1
        if (idx + 1) % 250 == 0:
            print(f"  [{idx+1}/{len(existing)}] ok={ok} fail={fail} skip={skipped}", flush=True)
            time.sleep(1)

    except Exception as e:
        fail += 1
        if "remote" in str(e).lower() or "timeout" in str(e).lower():
            time.sleep(3)
            try:  # one retry
                df = ak.stock_zh_a_hist(symbol=symbol, period="daily",
                                        start_date=new_start.replace("-", ""),
                                        end_date=END.replace("-", ""), adjust="qfq")
                if df is not None and not df.empty:
                    df.columns = [c.lower() for c in df.columns]
                    df["日期"] = pd.to_datetime(df["日期"]); df = df.set_index("日期").sort_index()
                    nd = df[df.index.isin(pd.to_datetime(new_dates_str))]
                    if not nd.empty:
                        for field, col in col_map.items():
                            fpath = FEAT / code / f"{field}.day.bin"
                            old = np.fromfile(fpath, dtype=np.float32)
                            np.concatenate([old, nd[col].values.astype(np.float32)]).tofile(fpath)
                        ok += 1; fail -= 1
            except: pass

print(f"   Done. ok={ok} fail={fail} skip={skipped}")

# ── 4. Update calendar ────────────────────────────────────────────
all_dates = np.concatenate([cal, new_dates_str])
all_dates = np.unique(all_dates)
pd.Series(all_dates).to_csv(CAL_FILE, index=False, header=False)
print(f"[4] Calendar: {len(cal)} -> {len(all_dates)} days")
print(f"    Range: {all_dates[0]} -> {all_dates[-1]}")
