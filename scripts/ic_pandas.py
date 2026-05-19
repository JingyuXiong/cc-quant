#!/usr/bin/env python3
"""纯 pandas/numpy IC 分析 — 直接读 Qlib 二进制，全量基础+Alpha因子"""
import time, json, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime
import argparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA = PROJECT_ROOT / "data" / "qlib_data_cn_1d_latest"
OLD_DATA = Path.home() / ".qlib" / "qlib_data" / "cn_data"

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=str, default="old")
args = parser.parse_args()

DATA = OLD_DATA if args.data == "old" else DEFAULT_DATA
W = [5, 10, 20, 30, 60]

# ── 0. Load binary ─────────────────────────────────────────────────
t0 = time.time()
cal = pd.read_csv(DATA / "calendars" / "day.txt", header=None)[0].values.astype(str)
dates = pd.to_datetime(pd.Series(cal), format="%Y-%m-%d")
start = "2010-01-01" if args.data == "old" else "2023-01-01"
sd = int((dates < pd.Timestamp(start)).sum())
ed = len(cal)
n_days = ed - sd
cal_total = len(cal)

feat_dirs = sorted(d for d in (DATA / "features").iterdir() if d.is_dir() and d.name[:2] in ("sh", "sz"))
stocks_dirs = [d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
stocks = [d.name for d in stocks_dirs]
print(f"[0] Load: {len(stocks)} stocks x {n_days} days, range={cal[sd]}~{cal[ed-1]}")

def load_field(fname):
    arr = np.full((n_days, len(stocks)), np.nan, dtype=np.float32)
    for i, d in enumerate(stocks_dirs):
        raw = np.fromfile(d / fname, dtype=np.float32)
        stock_start = cal_total - len(raw)
        data_sd = max(0, sd - stock_start)
        data_ed = min(len(raw), ed - stock_start)
        arr_sd = max(0, stock_start - sd)
        arr_ed = arr_sd + (data_ed - data_sd)
        if arr_ed > arr_sd:
            arr[arr_sd:arr_ed, i] = raw[data_sd:data_ed]
    return arr

close  = load_field("close.day.bin")
open_  = load_field("open.day.bin")
high   = load_field("high.day.bin")
low    = load_field("low.day.bin")
volume = load_field("volume.day.bin")

idx = dates[sd:ed]
def to_df(arr):
    return pd.DataFrame(arr, index=idx, columns=stocks).replace(0, np.nan).ffill().bfill()
close = to_df(close); open_ = to_df(open_); high = to_df(high)
low = to_df(low); volume = to_df(volume)
fwd_ret = close.shift(-20) / close - 1
print(f"[1] Data ready: {time.time()-t0:.0f}s")

# ── 2. Factors ────────────────────────────────────────────────────
t0 = time.time()
factors = {}
dy = close.diff(); dy_abs = dy.abs(); dvol = volume.diff()
ret = close.pct_change()

for d in W:
    rm, rx = low.rolling(d), high.rolling(d)
    rc, rv = close.rolling(d), volume.rolling(d)

    # Base value factors
    factors[f"REV_{d}D"]   = close.shift(d) / close - 1
    factors[f"RSV_{d}D"]   = (close - rm.min()) / (rx.max() - rm.min() + 1e-12)
    factors[f"RANK_{d}D"]  = rc.rank(pct=True)
    factors[f"MA_{d}D"]    = rc.mean() / close
    factors[f"STD_{d}D"]   = rc.std() / close
    factors[f"MAX_{d}D"]   = rx.max() / close
    factors[f"MIN_{d}D"]   = rm.min() / close
    factors[f"VMA_{d}D"]   = rv.mean() / (volume + 1e-12)
    factors[f"VSTD_{d}D"]  = rv.std() / (volume + 1e-12)
    factors[f"QTLU_{d}D"]  = rc.quantile(0.8) / close
    factors[f"QTLD_{d}D"]  = rc.quantile(0.2) / close

    # Net price direction
    vp = dy.clip(lower=0).rolling(d).sum()
    vn = dy.clip(upper=0).abs().rolling(d).sum()
    vt = dy_abs.rolling(d).sum() + 1e-12
    factors[f"SUMP_{d}D"]  = vp / vt
    factors[f"SUMN_{d}D"]  = vn / vt
    factors[f"SUMD_{d}D"]  = (vp - vn) / vt
    factors[f"VSUMP_{d}D"] = dvol.clip(lower=0).rolling(d).sum() / (dvol.abs().rolling(d).sum() + 1e-12)

    # ── Volume alpha ──
    factors[f"TO_{d}D"]    = volume / (rv.mean() + 1e-12)
    factors[f"VR_{d}D"]    = volume / (rv.mean().shift(1) + 1e-12)
    factors[f"VT_{d}D"]    = rv.mean() / (volume.rolling(d*2).mean() + 1e-12)
    factors[f"HV_{d}D"]    = rv.max() / (rv.mean() + 1e-12)
    factors[f"VS_{d}D"]    = 1 - rv.std() / (rv.mean() + 1e-12)

    # ── Volatility alpha ──
    factors[f"VOL_{d}D"]   = rc.std() / (rc.mean() + 1e-12)
    factors[f"DVOL_{d}D"]  = dy.clip(upper=0).abs().rolling(d).std() / (rc.mean() + 1e-12)
    factors[f"UVOL_{d}D"]  = dy.clip(lower=0).rolling(d).std() / (rc.mean() + 1e-12)
    factors[f"MDD_{d}D"]   = close / (rx.max() + 1e-12) - 1
    factors[f"RNG_{d}D"]   = (high - low).rolling(d).mean() / (rc.mean() + 1e-12)
    factors[f"DC_{d}D"]    = (close - rm.min()) / (rx.max() - rm.min() + 1e-12)
    factors[f"CUP_{d}D"]   = (dy > 0).rolling(d).sum() / d
    factors[f"CDN_{d}D"]   = (dy < 0).rolling(d).sum() / d
    factors[f"TREND_{d}D"] = (close - close.shift(d)) / (dy_abs.rolling(d).sum() + 1e-12)
    factors[f"EXC_{d}D"]   = close / (rc.mean() + 1e-12) - 1

    # ── Return statistics alpha ──
    factors[f"UDVR_{d}D"]  = (dy.clip(lower=0).rolling(d).std() + 1e-12) / (dy.clip(upper=0).abs().rolling(d).std() + 1e-12)
    factors[f"EFF_{d}D"]   = (close - close.shift(d)) / (dy_abs.rolling(d).sum() + 1e-12)
    factors[f"WIN_{d}D"]   = (dy > 0).rolling(d).sum() / d
    factors[f"SHRP_{d}D"]  = (close / (close.shift(d) + 1e-12) - 1) / (ret.rolling(d).std() * np.sqrt(252) + 1e-12)
    factors[f"CPR_{d}D"]   = ((close - low) / (high - low + 1e-12)).rolling(d).mean()

# ── VOV (vol-of-vol, needs windows >= 5) ──
for d in [20, 30, 60]:
    factors[f"VOV_{d}D"] = close.rolling(5).std().rolling(d).std() / (close.rolling(5).mean() + 1e-12)

# ── RSI ──
for d in [6, 12, 14, 24]:
    factors[f"RSI_{d}D"] = dy.clip(lower=0).rolling(d).sum() / (dy_abs.rolling(d).sum() + 1e-12)

# ── ROC ──
for d in [5, 10, 20, 30, 60, 120]:
    factors[f"ROC_{d}D"] = close / (close.shift(d) + 1e-12) - 1

# ── ROC acceleration ──
for d in [10, 20, 30]:
    roc = close / (close.shift(d) + 1e-12) - 1
    factors[f"ROCA_{d}D"] = roc - roc.shift(d)

# ── Candle patterns ──
hl_range = high - low + 1e-12
factors["BODY"]    = (close - open_).abs() / hl_range
factors["U_SHAD"]  = (high - pd.concat([close, open_], axis=1).max(axis=1)) / hl_range
factors["L_SHAD"]  = (pd.concat([close, open_], axis=1).min(axis=1) - low) / hl_range
factors["DOJI"]    = 1 - (close - open_).abs() / hl_range
factors["GAP"]     = (open_ - close.shift(1)) / (close.shift(1) + 1e-12)
factors["GAP_ABS"] = (open_ - close.shift(1)).abs() / (close.shift(1) + 1e-12)
factors["BULL"]    = (close - open_) / (open_ + 1e-12)
factors["BEAR"]    = (open_ - close) / (open_ + 1e-12)
factors["EXPAND"]  = (hl_range - hl_range.shift(1)) / (hl_range.shift(1) + 1e-12)

# ── MAD (MA dispersion) ──
for d in [20, 60]:
    factors[f"MAD_{d}D"] = (close.rolling(5).mean() - close.rolling(d).mean()) / (close.rolling(d).mean() + 1e-12)

# ── TMA ──
factors["TMA"] = (close.rolling(5).mean() - close.rolling(20).mean()) / (close.rolling(20).mean() + 1e-12)

# ── RS ──
for d in [10, 20, 60]:
    factors[f"RS_{d}D"] = close / (close.shift(d) + 1e-12)

# ── MA ratios ──
factors["MAR_5_20"]  = close.rolling(5).mean() / (close.rolling(20).mean() + 1e-12)
factors["MAR_10_30"] = close.rolling(10).mean() / (close.rolling(30).mean() + 1e-12)
factors["MAR_20_60"] = close.rolling(20).mean() / (close.rolling(60).mean() + 1e-12)

# ── Single k-line ──
factors["KMID"] = (close - open_) / open_
factors["KLEN"] = (high - low) / open_
factors["KSFT"] = (2*close - high - low) / open_

print(f"[2] Computed {len(factors)} factors: {time.time()-t0:.0f}s")

# ── 3. Vectorized Rank IC ────────────────────────────────────────
t0 = time.time()
results = {}
for name, factor in factors.items():
    f_r = factor.rank(axis=1)
    r_r = fwd_ret.rank(axis=1)
    vc = (f_r.notna() & r_r.notna()).sum(axis=1)
    ic = f_r.corrwith(r_r, axis=1)
    ic = ic[(vc >= 30) & ic.notna() & ~ic.isin([1.0, -1.0])]
    if len(ic) >= 10:
        m, s = float(ic.mean()), float(ic.std())
        results[name] = {"ic_mean": round(m, 4), "ic_std": round(s, 4),
                         "icir": round(m/s, 4) if s > 0 else None, "n_dates": len(ic)}
print(f"[3] IC done: {time.time()-t0:.0f}s, {len(results)} valid factors")

# ── 4. Output ────────────────────────────────────────────────────
eff = sorted([(k, v) for k, v in results.items() if abs(v["ic_mean"]) > 0.02],
             key=lambda x: abs(x[1]["ic_mean"]), reverse=True)
print(f"\nEffective (|IC|>0.02): {len(eff)}/{len(factors)}")
for name, r in eff[:25]:
    print(f"  {name:20s}  IC={r['ic_mean']:+7.4f}  ICIR={r['icir']:+7.2f}")
if len(eff) > 25:
    print(f"  ... and {len(eff)-25} more")

output = {"metadata": {"date": datetime.now().strftime("%Y-%m-%d"),
                       "n_factors": len(factors), "n_effective": len(eff),
                       "engine": "pandas_binary"}, "ic_results": results}
outdir = PROJECT_ROOT / "data" / "quant_signals"
outdir.mkdir(parents=True, exist_ok=True)
outfile = outdir / f"{datetime.now().strftime('%Y-%m-%d')}_factor_report.json"
with open(outfile, "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\nSaved: {outfile}")
