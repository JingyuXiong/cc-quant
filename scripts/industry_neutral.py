#!/usr/bin/env python3
"""行业中性化：剥离因子中的行业暴露，检验纯 Alpha"""
import time, json, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OLD_QLIB = Path.home() / ".qlib" / "qlib_data" / "cn_data"
FUND_DIR = PROJECT_ROOT / "data" / "fundamentals"
OUT_DIR = PROJECT_ROOT / "data" / "quant_signals"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("INDUSTRY NEUTRALIZATION TEST")
print("=" * 60)

# Load price data
cal = pd.read_csv(OLD_QLIB / "calendars" / "day.txt", header=None)[0].values.astype(str)
dates = pd.to_datetime(pd.Series(cal), format="%Y-%m-%d")
train_sd = int((dates < pd.Timestamp("2010-01-01")).sum())
train_ed = int((dates <= pd.Timestamp("2018-12-31")).sum())
oos_sd = int((dates < pd.Timestamp("2021-01-01")).sum())
oos_ed = len(cal)

feat_dirs = sorted(d for d in (OLD_QLIB / "features").iterdir() if d.is_dir() and d.name[:2] in ("sh", "sz"))
stocks_dirs = [d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
stocks = [d.name for d in stocks_dirs]

# Industry
ind = pd.read_parquet(FUND_DIR / "industry.parquet")
ind["cn"] = ind["code"].str.replace(".","",regex=False)
ind["sector"] = ind["industry"].str[0].fillna("?")
sector_map = dict(zip(ind["cn"], ind["sector"]))

def load_field_range(fname, sd, ed):
    ct, nd, n = len(cal), ed - sd, len(stocks_dirs)
    arr = np.full((nd, n), np.nan, dtype=np.float32)
    for i, d in enumerate(stocks_dirs):
        raw = np.fromfile(d / fname, dtype=np.float32)
        ss = ct - len(raw); ds = max(0, sd - ss); de = min(len(raw), ed - ss)
        a_s = max(0, ss - sd); a_e = a_s + (de - ds)
        if a_e > a_s: arr[a_s:a_e, i] = raw[ds:de]
    return arr

def to_df(arr, sd, ed):
    return pd.DataFrame(arr, index=dates[sd:ed], columns=stocks).replace(0, np.nan).ffill().bfill()

print("[1] Loading data...", flush=True)
t0 = time.time()
c = to_df(load_field_range("close.day.bin", train_sd, train_ed), train_sd, train_ed)
h = to_df(load_field_range("high.day.bin", train_sd, train_ed), train_sd, train_ed)
l = to_df(load_field_range("low.day.bin", train_sd, train_ed), train_sd, train_ed)
v = to_df(load_field_range("volume.day.bin", train_sd, train_ed), train_sd, train_ed)
ret = c.pct_change(); dy = c.diff(); dy_abs = dy.abs()
fwd_ret = c.shift(-20) / c - 1

oc = to_df(load_field_range("close.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
oh = to_df(load_field_range("high.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
ol = to_df(load_field_range("low.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
ov = to_df(load_field_range("volume.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
or_ = oc.pct_change(); ofwd = oc.shift(-20) / oc - 1
print(f"    {time.time()-t0:.0f}s", flush=True)

# Compute factors
W = [20, 30, 60]
print("[2] Computing factors...", flush=True)
factors = {}; oos_factors = {}

def compute_all(ci, hi, li, vi, ri, store):
    for d in W:
        rc, rv = ci.rolling(d), vi.rolling(d)
        store[f"REV_{d}D"]   = ci.shift(d) / ci - 1
        store[f"MA_{d}D"]    = rc.mean() / ci
        store[f"QTLD_{d}D"]  = rc.quantile(0.2) / ci
        store[f"QTLU_{d}D"]  = rc.quantile(0.8) / ci
        store[f"MAD_{d}D"]   = (ci.rolling(5).mean() - rc.mean()) / (rc.mean() + 1e-12)
        store[f"TO_{d}D"]    = vi / (rc.mean() + 1e-12)  # FIXED: rc is close rolling, not volume
    for d in [60, 120]:
        store[f"ROC_{d}D"]   = ci / (ci.shift(d) + 1e-12) - 1
    store["AMIHUD"] = (ri.abs() / (ci*vi + 1e-12)).rolling(20).mean()
    store["SKEW"]   = -ri.rolling(60).skew()

compute_all(c, h, l, v, ret, factors)
compute_all(oc, oh, ol, ov, or_, oos_factors)

FACTOR_NAMES = ["REV_60D","REV_20D","MA_30D","QTLD_60D","QTLU_60D",
                "MAD_60D","ROC_120D","TO_60D","AMIHUD","SKEW"]
print(f"    {len(FACTOR_NAMES)} factors", flush=True)

# Industry neutralization
def neutralize(factor_df):
    residual = pd.DataFrame(np.nan, index=factor_df.index, columns=factor_df.columns)
    for di in range(factor_df.shape[0]):
        row = factor_df.iloc[di].dropna()
        if len(row) < 100: continue
        sectors = pd.Series({s: sector_map.get(s,"?") for s in row.index})
        vc = sectors.value_counts()
        valid = vc[vc >= 5].index
        mask = sectors.isin(valid)
        if mask.sum() < 50: continue
        X = pd.get_dummies(sectors[mask], drop_first=True).values.astype(float)
        y = row[mask].values
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            res = y - X @ beta
            cols = [factor_df.columns.get_loc(s) for s in row.index[mask]]
            residual.iloc[di, cols] = res
        except: pass
    return residual

def calc_ic(factor_df, fwd_df):
    fr = factor_df.rank(axis=1); rr = fwd_df.rank(axis=1)
    nv = (fr.notna() & rr.notna()).sum(axis=1)
    ic = fr.corrwith(rr, axis=1)
    ic = ic[(nv>=30) & ic.notna() & ~ic.isin([1.0,-1.0])]
    if len(ic)>=10:
        m,s = float(ic.mean()), float(ic.std())
        return {"ic_mean": round(m,4), "ic_std": round(s,4),
                "icir": round(m/s,4) if s>0 else None, "n": len(ic)}
    return None

# Compare
print(f"\n[3] Neutralization + IC comparison...", flush=True)
results = []
FWD_TRAIN = fwd_ret
FWD_OOS = ofwd

for name in FACTOR_NAMES:
    print(f"  {name}...", end=" ", flush=True)
    t1 = time.time()

    orig_t = calc_ic(factors[name], FWD_TRAIN)
    neut_t = calc_ic(neutralize(factors[name]), FWD_TRAIN)
    orig_o = calc_ic(oos_factors[name], FWD_OOS)
    neut_o = calc_ic(neutralize(oos_factors[name]), FWD_OOS)

    row = {"factor": name}
    if orig_t: row.update({"orig_ic": orig_t["ic_mean"], "orig_icir": orig_t["icir"]})
    if neut_t: row.update({"neut_ic": neut_t["ic_mean"], "neut_icir": neut_t["icir"]})
    if orig_t and neut_t:
        row["retention_pct"] = round(abs(neut_t["ic_mean"]) / max(abs(orig_t["ic_mean"]),0.001) * 100, 1)
    if orig_o: row.update({"oos_orig_ic": orig_o["ic_mean"]})
    if neut_o: row.update({"oos_neut_ic": neut_o["ic_mean"]})
    if orig_o and neut_o:
        row["oos_retention_pct"] = round(abs(neut_o["ic_mean"]) / max(abs(orig_o["ic_mean"]),0.001) * 100, 1)
    results.append(row)
    print(f"({time.time()-t1:.0f}s)", flush=True)

# Report
print(f"\n{'='*80}")
print("INDUSTRY NEUTRALIZATION RESULTS")
print(f"{'='*80}")
print(f"{'Factor':12s} {'Orig IC':>8s} {'Neut IC':>8s} {'Retain%':>7s} {'OOS Orig':>8s} {'OOS Neut':>8s} {'OOS Ret%':>7s} {'Verdict':>10s}")
print(f"{'─'*12} {'─'*8} {'─'*8} {'─'*7} {'─'*8} {'─'*8} {'─'*7} {'─'*10}")

for r in results:
    vals = [
        f"{r.get('orig_ic',0):+.4f}" if 'orig_ic' in r else "N/A",
        f"{r.get('neut_ic',0):+.4f}" if 'neut_ic' in r else "N/A",
        f"{r.get('retention_pct',0):.0f}%" if 'retention_pct' in r else "-",
        f"{r.get('oos_orig_ic',0):+.4f}" if 'oos_orig_ic' in r else "N/A",
        f"{r.get('oos_neut_ic',0):+.4f}" if 'oos_neut_ic' in r else "N/A",
        f"{r.get('oos_retention_pct',0):.0f}%" if 'oos_retention_pct' in r else "-",
    ]
    ret = r.get('retention_pct',0); oos_ret = r.get('oos_retention_pct',0)
    v = "✓ TRUE α" if ret>=60 and oos_ret>=40 else ("⚠ PARTIAL" if ret>=30 else "✗ INDUSTRY")
    print(f"  {r['factor']:10s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>7s} {vals[3]:>8s} {vals[4]:>8s} {vals[5]:>7s} {v:>10s}")

n_true = sum(1 for r in results if r.get('retention_pct',0)>=60 and r.get('oos_retention_pct',0)>=40)
n_part = sum(1 for r in results if r.get('retention_pct',0)>=30 and r.get('retention_pct',0)<60)
n_ind = sum(1 for r in results if r.get('retention_pct',0)<30)
print(f"\nTrue Alpha: {n_true}  Partial: {n_part}  Industry Beta: {n_ind}")

output = {"timestamp": datetime.now().isoformat(), "results": results,
          "summary": {"true_alpha": n_true, "partial": n_part, "industry_beta": n_ind}}
with open(OUT_DIR / f"industry_neutral_{datetime.now().strftime('%Y%m%d')}.json", "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\nSaved.")
