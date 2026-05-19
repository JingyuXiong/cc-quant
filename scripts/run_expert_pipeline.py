#!/usr/bin/env python3
"""
专家三步管道：步骤2(因子去重) + 步骤3(分样本验证)
前提：PE/PB history + financials quarterly 已下载
"""
import time, json, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OLD_QLIB = Path.home() / ".qlib" / "qlib_data" / "cn_data"
FUND_DIR = PROJECT_ROOT / "data" / "fundamentals"
OUT_DIR = PROJECT_ROOT / "data" / "quant_signals"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("EXPERT PIPELINE: Step 2 (Dedup) + Step 3 (OOS Validation)")
print("=" * 70)

# ── Load data ─────────────────────────────────────────────────
print("\n[0] Loading data...", flush=True)
t0 = time.time()

cal = pd.read_csv(OLD_QLIB / "calendars" / "day.txt", header=None)[0].values.astype(str)
dates = pd.to_datetime(pd.Series(cal), format="%Y-%m-%d")

train_sd = int((dates < pd.Timestamp("2010-01-01")).sum())
train_ed = int((dates <= pd.Timestamp("2018-12-31")).sum())
oos_sd = int((dates < pd.Timestamp("2021-01-01")).sum())
oos_ed = len(cal)

feat_dirs = sorted(d for d in (OLD_QLIB / "features").iterdir() if d.is_dir() and d.name[:2] in ("sh", "sz"))
stocks_dirs = [d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
stocks_old = [d.name for d in stocks_dirs]
W = [5, 10, 20, 30, 60]

def load_field_range(fname, sd, ed):
    ct, n_d, n = len(cal), ed - sd, len(stocks_dirs)
    arr = np.full((n_d, n), np.nan, dtype=np.float32)
    for i, d in enumerate(stocks_dirs):
        raw = np.fromfile(d / fname, dtype=np.float32)
        ss = ct - len(raw)
        ds = max(0, sd - ss); de = min(len(raw), ed - ss)
        a_s = max(0, ss - sd); a_e = a_s + (de - ds)
        if a_e > a_s: arr[a_s:a_e, i] = raw[ds:de]
    return arr

def to_df_range(arr, sd, ed, stocks):
    idx = dates[sd:ed]
    return pd.DataFrame(arr, index=idx, columns=stocks).replace(0, np.nan).ffill().bfill()

print(f"    {len(stocks_old)} stocks, "
      f"cal={dates[0].date()}~{dates[len(cal)-1].date()}, "
      f"train={dates[train_sd].date()}~{dates[train_ed-1].date()}, "
      f"OOS={dates[oos_sd].date()}~{dates[oos_ed-1].date()}", flush=True)

# ── STEP 2: Factor computation + dedup ────────────────────────
print("\n" + "=" * 70)
print("STEP 2: Factor Computation + Dedup")
print("=" * 70)

# Load train price data
train_close = to_df_range(load_field_range("close.day.bin", train_sd, train_ed), train_sd, train_ed, stocks_old)
train_high  = to_df_range(load_field_range("high.day.bin", train_sd, train_ed), train_sd, train_ed, stocks_old)
train_low   = to_df_range(load_field_range("low.day.bin", train_sd, train_ed), train_sd, train_ed, stocks_old)
train_vol   = to_df_range(load_field_range("volume.day.bin", train_sd, train_ed), train_sd, train_ed, stocks_old)
dy = train_close.diff(); dy_abs = dy.abs(); ret = train_close.pct_change()
dvol = train_vol.diff()

print("[1] Computing price factors...", flush=True)
factors = {}

for d in W:
    rm, rx = train_low.rolling(d), train_high.rolling(d)
    rc, rv = train_close.rolling(d), train_vol.rolling(d)
    factors[f"REV_{d}D"]   = train_close.shift(d) / train_close - 1
    factors[f"MA_{d}D"]    = rc.mean() / train_close
    factors[f"QTLD_{d}D"]  = rc.quantile(0.2) / train_close
    factors[f"QTLU_{d}D"]  = rc.quantile(0.8) / train_close
    factors[f"MAX_{d}D"]   = rx.max() / train_close
    factors[f"VMA_{d}D"]   = rv.mean() / (train_vol + 1e-12)
    factors[f"VSTD_{d}D"]  = rv.std() / (train_vol + 1e-12)
    vp = dy.clip(lower=0).rolling(d).sum()
    vn = dy.clip(upper=0).abs().rolling(d).sum()
    vt = dy_abs.rolling(d).sum() + 1e-12
    factors[f"SUMD_{d}D"]  = (vp - vn) / vt
    factors[f"SUMN_{d}D"]  = vn / vt
    factors[f"TO_{d}D"]    = train_vol / (rv.mean() + 1e-12)
    factors[f"MDD_{d}D"]   = train_close / (rx.max() + 1e-12) - 1
    factors[f"TREND_{d}D"] = (train_close - train_close.shift(d)) / (dy_abs.rolling(d).sum() + 1e-12)

for d in [20, 60]:
    factors[f"MAD_{d}D"]   = (train_close.rolling(5).mean() - train_close.rolling(d).mean()) / (train_close.rolling(d).mean() + 1e-12)
    factors[f"UDVR_{d}D"]  = (dy.clip(lower=0).rolling(d).std() + 1e-12) / (dy.clip(upper=0).abs().rolling(d).std() + 1e-12)
    factors[f"SHRP_{d}D"]  = (train_close / (train_close.shift(d) + 1e-12) - 1) / (ret.rolling(d).std() * 15.87 + 1e-12)
for d in [6, 12, 14, 24]:
    factors[f"RSI_{d}D"]   = dy.clip(lower=0).rolling(d).sum() / (dy_abs.rolling(d).sum() + 1e-12)
for d in [5, 10, 20, 30, 60, 120]:
    factors[f"ROC_{d}D"]   = train_close / (train_close.shift(d) + 1e-12) - 1
factors["ANCHOR"]  = train_close / (train_high.rolling(250).max() + 1e-12)
factors["RSV_20D"] = (train_close - train_low.rolling(20).min()) / (train_high.rolling(20).max() - train_low.rolling(20).min() + 1e-12)

# Add fundamental factors
val_hist = pd.read_parquet(FUND_DIR / "valuation_history.parquet")
val_hist["code_norm"] = val_hist["code"].str.replace(".", "", regex=False)
val_latest = val_hist.groupby("code_norm").last().reset_index().set_index("code_norm")

fin_path = FUND_DIR / "financials_quarterly.parquet"
fin_available = fin_path.exists()
if fin_available:
    fin = pd.read_parquet(fin_path)
    fin["code_norm"] = fin["code"].str.replace(".", "", regex=False)
    fin_latest = fin.groupby("code_norm").last().reset_index().set_index("code_norm")

for stock in stocks_old:
    if stock not in val_latest.index: continue
    for field, name in [("pe_ttm", "F_EP"), ("pb_mrq", "F_BP")]:
        try:
            v = 1.0 / (float(val_latest.loc[stock, field]) + 1e-12)
            if not np.isnan(v):
                if name not in factors: factors[name] = pd.Series(np.nan, index=train_close.index)
                factors[name].loc[:, stock] = v
        except: pass

    if fin_available and stock in fin_latest.index:
        for field, name in [("roe", "F_ROE"), ("gross_margin", "F_GM"), ("net_margin", "F_NM")]:
            try:
                v = float(fin_latest.loc[stock, field])
                if not np.isnan(v):
                    if name not in factors: factors[name] = pd.Series(np.nan, index=train_close.index)
                    factors[name].loc[:, stock] = v
            except: pass

print(f"    {len(factors)} total factors", flush=True)

# ── IC computation ────────────────────────────────────────────
print("[2] Computing train IC...", flush=True)
t_ic = time.time()
fwd_ret = train_close.shift(-20) / train_close - 1
ic_all = {}

for name, factor in factors.items():
    try:
        fr = factor.rank(axis=1); rr = fwd_ret.rank(axis=1)
        nv = (fr.notna() & rr.notna()).sum(axis=1)
        ic = fr.corrwith(rr, axis=1)
        ic = ic[(nv >= 30) & ic.notna() & ~ic.isin([1.0, -1.0])]
        if len(ic) >= 10:
            m, s = float(ic.mean()), float(ic.std())
            ic_all[name] = {"ic_mean": round(m,4), "ic_std": round(s,4),
                            "icir": round(m/s,4) if s>0 else None}
    except: pass

eff_all = {k: v for k, v in ic_all.items() if abs(v["ic_mean"]) > 0.02}
print(f"    {len(eff_all)}/{len(factors)} effective (|IC|>0.02) ({time.time()-t_ic:.0f}s)", flush=True)

# ── Factor dedup ──────────────────────────────────────────────
print("[3] Factor dedup...", flush=True)
eff_names = list(eff_all.keys())
eff_df = pd.DataFrame({k: factors[k].iloc[-1] for k in eff_names}).fillna(0)
eff_corr = eff_df.corr().values
dist_f = 1 - np.abs(eff_corr)
np.fill_diagonal(dist_f, 0)
dist_f = (dist_f + dist_f.T) / 2

try:
    Z_f = linkage(squareform(dist_f), method="ward")
    labels = fcluster(Z_f, 0.3, criterion="distance")
except:
    labels = np.arange(1, len(eff_names)+1)

clusters = defaultdict(list)
for i, name in enumerate(eff_names):
    clusters[int(labels[i])].append(name)

selected = [max(m, key=lambda x: abs(eff_all[x]["ic_mean"])) for m in clusters.values()]
selected.sort(key=lambda x: abs(eff_all[x]["ic_mean"]), reverse=True)

print(f"    {len(clusters)} clusters → {len(selected)} independent factors")
for name in selected[:15]:
    print(f"      {name:15s} IC={eff_all[name]['ic_mean']:+7.4f}")
if len(selected) > 15:
    print(f"      ... and {len(selected)-15} more")

# ── STEP 3: OOS Validation ────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 3: Out-of-Sample Validation (2023-2026)")
print("=" * 70)

print("[4] OOS price data...", flush=True)
oos_close = to_df_range(load_field_range("close.day.bin", oos_sd, oos_ed), oos_sd, oos_ed, stocks_old)
oos_high  = to_df_range(load_field_range("high.day.bin", oos_sd, oos_ed), oos_sd, oos_ed, stocks_old)
oos_low   = to_df_range(load_field_range("low.day.bin", oos_sd, oos_ed), oos_sd, oos_ed, stocks_old)
oos_vol   = to_df_range(load_field_range("volume.day.bin", oos_sd, oos_ed), oos_sd, oos_ed, stocks_old)
oos_fwd   = oos_close.shift(-20) / oos_close - 1
oos_dy    = oos_close.diff(); oos_ret = oos_close.pct_change()

print("[5] Computing OOS factors...", flush=True)
oos_f = {}
for d in W:
    rm, rx = oos_low.rolling(d), oos_high.rolling(d)
    rc, rv = oos_close.rolling(d), oos_vol.rolling(d)
    oos_f[f"REV_{d}D"] = oos_close.shift(d) / oos_close - 1
    oos_f[f"MA_{d}D"]  = rc.mean() / oos_close
    oos_f[f"QTLD_{d}D"]= rc.quantile(0.2) / oos_close
    oos_f[f"QTLU_{d}D"]= rc.quantile(0.8) / oos_close
    oos_f[f"MAX_{d}D"] = rx.max() / oos_close
    oos_f[f"VMA_{d}D"] = rv.mean() / (oos_vol + 1e-12)
    oos_f[f"VSTD_{d}D"]= rv.std() / (oos_vol + 1e-12)
    vp = oos_dy.clip(lower=0).rolling(d).sum()
    vn = oos_dy.clip(upper=0).abs().rolling(d).sum()
    vt = oos_dy.abs().rolling(d).sum() + 1e-12
    oos_f[f"SUMD_{d}D"]= (vp - vn) / vt
    oos_f[f"SUMN_{d}D"]= vn / vt
    oos_f[f"TO_{d}D"]  = oos_vol / (rv.mean() + 1e-12)
    oos_f[f"MDD_{d}D"] = oos_close / (rx.max() + 1e-12) - 1
    oos_f[f"TREND_{d}D"]=(oos_close - oos_close.shift(d)) / (oos_dy.abs().rolling(d).sum() + 1e-12)
for d in [20, 60]:
    oos_f[f"MAD_{d}D"] = (oos_close.rolling(5).mean() - oos_close.rolling(d).mean())/(oos_close.rolling(d).mean() + 1e-12)
    oos_f[f"UDVR_{d}D"]=(oos_dy.clip(lower=0).rolling(d).std()+1e-12)/(oos_dy.clip(upper=0).abs().rolling(d).std()+1e-12)
    oos_f[f"SHRP_{d}D"]=(oos_close/(oos_close.shift(d)+1e-12)-1)/(oos_ret.rolling(d).std()*15.87+1e-12)
for d in [6,12,14,24]:
    oos_f[f"RSI_{d}D"] = oos_dy.clip(lower=0).rolling(d).sum()/(oos_dy.abs().rolling(d).sum()+1e-12)
for d in [5,10,20,30,60,120]:
    oos_f[f"ROC_{d}D"] = oos_close/(oos_close.shift(d)+1e-12)-1
oos_f["ANCHOR"]  = oos_close/(oos_high.rolling(250).max()+1e-12)
oos_f["RSV_20D"] = (oos_close-oos_low.rolling(20).min())/(oos_high.rolling(20).max()-oos_low.rolling(20).min()+1e-12)

print("[6] OOS IC...", flush=True)
oos_results = {}
for name in selected:
    if name not in oos_f: continue
    try:
        fr = oos_f[name].rank(axis=1); rr = oos_fwd.rank(axis=1)
        nv = (fr.notna() & rr.notna()).sum(axis=1)
        ic = fr.corrwith(rr, axis=1)
        ic = ic[(nv >= 30) & ic.notna() & ~ic.isin([1.0,-1.0])]
        if len(ic) >= 5:
            m, s = float(ic.mean()), float(ic.std())
            t_ic = eff_all[name]["ic_mean"]
            decay = 1 - abs(m) / max(abs(t_ic), 0.001)
            dir_ok = (t_ic > 0) == (m > 0)
            oos_results[name] = {"ic_mean": round(m,4), "ic_std": round(s,4),
                "icir": round(m/s,4) if s>0 else None,
                "train_ic": t_ic, "decay_pct": round(decay*100,1), "direction_ok": dir_ok}
    except Exception as e:
        oos_results[name] = {"oos_status": f"error: {str(e)[:50]}"}

# ── Final report ──────────────────────────────────────────────
passed = {k:v for k,v in oos_results.items() if v.get("direction_ok") and v.get("decay_pct",100)<50}
failed_d = {k:v for k,v in oos_results.items() if v.get("decay_pct",100)>=50 and "decay_pct" in v}
failed_r = {k:v for k,v in oos_results.items() if not v.get("direction_ok",True) and "direction_ok" in v}

print(f"\n{'='*70}")
print("FINAL RESULTS")
print(f"{'='*70}")
print(f"Train effective (|IC|>0.02): {len(eff_all)}")
print(f"After dedup (independent): {len(selected)}")
print(f"OOS PASSED: {len(passed)}/{len(selected)}")
print(f"OOS FAILED (decay≥50%): {len(failed_d)}")
print(f"OOS FAILED (direction reversed): {len(failed_r)}")

if passed:
    print(f"\nSURVIVING FACTORS (train + OOS both valid):")
    for name in sorted(passed, key=lambda x: abs(passed[x]["ic_mean"]), reverse=True):
        r = passed[name]
        print(f"  {name:15s}  train={r['train_ic']:+7.4f}  OOS={r['ic_mean']:+7.4f}  decay={r['decay_pct']:5.1f}%  ✓")

if failed_r:
    print(f"\nDIRECTION REVERSED (kill these):")
    for name in sorted(failed_r):
        r = failed_r[name]
        print(f"  {name:15s}  train={r.get('train_ic',0):+.4f}  OOS={r.get('ic_mean',0):+.4f}")

if failed_d:
    print(f"\nHIGH DECAY (suspect, monitor only):")
    for name in sorted(failed_d, key=lambda x: failed_d[x]["decay_pct"], reverse=True)[:10]:
        r = failed_d[name]
        print(f"  {name:15s}  train={r['train_ic']:+.4f}  OOS={r['ic_mean']:+.4f}  decay={r['decay_pct']:.0f}%")

output = {
    "timestamp": datetime.now().isoformat(),
    "n_original": len(factors), "n_train_eff": len(eff_all),
    "n_after_dedup": len(selected), "n_oos_passed": len(passed),
    "all_ic": ic_all, "selected": selected, "oos": oos_results,
    "passed": sorted(passed.keys()),
}
outfile = OUT_DIR / f"expert_pipeline_{datetime.now().strftime('%Y%m%d')}.json"
with open(outfile, "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\nSaved: {outfile}")
