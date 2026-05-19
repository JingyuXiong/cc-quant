#!/usr/bin/env python3
"""Parquet → Qlib binary 全量转换（baostock 数据源）"""
import numpy as np
import pandas as pd
from pathlib import Path
import shutil, time

ROOT = Path(__file__).resolve().parent.parent.parent
PARQUET = ROOT / "data" / "tushare_a_stocks.parquet"
QLIB = ROOT / "data" / "qlib_data_cn_1d_latest"
FEAT = QLIB / "features"
CAL_DIR = QLIB / "calendars"
CAL_FILE = CAL_DIR / "day.txt"

FIELDS = ["open", "high", "low", "close", "volume"]

# ── 1. Read parquet ──────────────────────────────────────────────
print("[1] Reading parquet...")
df = pd.read_parquet(PARQUET).reset_index()
df["code"] = df["code"].str.replace(".", "", regex=False)  # sh.600000 → sh600000
print(f"    rows={len(df):,} stocks={df['code'].nunique():,}")

# ── 2. Calendar ──────────────────────────────────────────────────
calendar = sorted(df["date"].dt.strftime("%Y-%m-%d").unique())
CAL_DIR.mkdir(parents=True, exist_ok=True)
pd.Series(calendar).to_csv(CAL_FILE, index=False, header=False)
print(f"[2] Calendar: {calendar[0]} ~ {calendar[-1]} ({len(calendar)} days)")

date_idx = {d: i for i, d in enumerate(calendar)}
n_days = len(calendar)

# ── 3. Convert per stock ─────────────────────────────────────────
FEAT.mkdir(parents=True, exist_ok=True)
existing = set(d.name for d in FEAT.iterdir() if d.is_dir())
codes = sorted(df["code"].unique())

ok = 0
t0 = time.time()

for i, code in enumerate(codes):
    stock_df = df[df["code"] == code]
    feat_dir = FEAT / code
    feat_dir.mkdir(exist_ok=True)

    data = np.full((n_days, len(FIELDS)), np.nan, dtype=np.float32)

    for _, row in stock_df.iterrows():
        idx = date_idx.get(row["date"].strftime("%Y-%m-%d"))
        if idx is not None:
            for j, field in enumerate(FIELDS):
                v = row[field]
                if not pd.isna(v):
                    data[idx, j] = float(v)

    for j, field in enumerate(FIELDS):
        data[:, j].tofile(feat_dir / f"{field}.day.bin")

    ok += 1
    if (i + 1) % 500 == 0:
        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (len(codes) - i - 1) / 60
        print(f"  [{i+1}/{len(codes)}] rate={1/elapsed*(i+1):.0f}/s ETA={eta:.0f}min", flush=True)

# ── 4. Clean up old dirs ─────────────────────────────────────────
old_dirs = existing - set(codes)
for d in old_dirs:
    shutil.rmtree(FEAT / d, ignore_errors=True)

elapsed = (time.time() - t0) / 60
print(f"\nDone. {ok} stocks → {QLIB} ({elapsed:.1f}min)")
if old_dirs:
    print(f"Cleaned {len(old_dirs)} stale directories")
