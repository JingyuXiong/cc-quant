#!/usr/bin/env python3
"""快速验证：量价因子全时段 IC + 基本面因子截面分析"""
import time, json, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OLD_QLIB = Path.home() / ".qlib" / "qlib_data" / "cn_data"
FUND_DIR = PROJECT_ROOT / "data" / "fundamentals"
OUT_DIR = PROJECT_ROOT / "data" / "quant_signals"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ═══ Part A: Tech Factors (full time-series IC) ═══
print("=" * 60)
print("Part A: Tech Factors IC (2010-2022)")
print("=" * 60)

W = [5, 10, 20, 30, 60]
cal = pd.read_csv(OLD_QLIB / "calendars" / "day.txt", header=None)[0].values.astype(str)
dates = pd.to_datetime(pd.Series(cal), format="%Y-%m-%d")
sd = int((dates < pd.Timestamp("2010-01-01")).sum())
ed = len(cal)

feat_dirs = sorted(d for d in (OLD_QLIB / "features").iterdir() if d.is_dir() and d.name[:2] in ("sh", "sz"))
stocks_dirs = [d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
stocks = [d.name for d in stocks_dirs]
n_stocks, n_days = len(stocks), ed - sd
print(f"[0] {n_stocks} stocks x {n_days} days")

def load_field(fname):
    arr = np.full((n_days, n_stocks), np.nan, dtype=np.float32)
    for i, d in enumerate(stocks_dirs):
        raw = np.fromfile(d / fname, dtype=np.float32)
        ss = len(cal) - len(raw)
        ds = max(0, sd - ss); de = min(len(raw), ed - ss)
        a_s = max(0, ss - sd); a_e = a_s + (de - ds)
        if a_e > a_s: arr[a_s:a_e, i] = raw[ds:de]
    return arr

close = load_field("close.day.bin"); open_ = load_field("open.day.bin")
high = load_field("high.day.bin"); low = load_field("low.day.bin")
volume = load_field("volume.day.bin")

idx = dates[sd:ed]
def to_df(a):
    return pd.DataFrame(a, index=idx, columns=stocks).replace(0, np.nan).ffill().bfill()

close = to_df(close); open_ = to_df(open_); high = to_df(high)
low = to_df(low); volume = to_df(volume)
fwd_ret = close.shift(-20) / close - 1
ret = close.pct_change()
dy = close.diff(); dy_abs = dy.abs(); dvol = volume.diff()

# Compute factors
t0 = time.time()
factors = {}
for d in W:
    rm, rx = low.rolling(d), high.rolling(d)
    rc, rv = close.rolling(d), volume.rolling(d)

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

    vp = dy.clip(lower=0).rolling(d).sum()
    vn = dy.clip(upper=0).abs().rolling(d).sum()
    vt = dy_abs.rolling(d).sum() + 1e-12
    factors[f"SUMP_{d}D"]  = vp / vt
    factors[f"SUMN_{d}D"]  = vn / vt
    factors[f"SUMD_{d}D"]  = (vp - vn) / vt
    factors[f"VSUMP_{d}D"] = dvol.clip(lower=0).rolling(d).sum() / (dvol.abs().rolling(d).sum() + 1e-12)
    factors[f"TO_{d}D"]    = volume / (rv.mean() + 1e-12)
    factors[f"VOL_{d}D"]   = rc.std() / (rc.mean() + 1e-12)
    factors[f"MDD_{d}D"]   = close / (rx.max() + 1e-12) - 1
    factors[f"DC_{d}D"]    = (close - rm.min()) / (rx.max() - rm.min() + 1e-12)
    factors[f"TREND_{d}D"] = (close - close.shift(d)) / (dy_abs.rolling(d).sum() + 1e-12)
    factors[f"CUP_{d}D"]   = (dy > 0).rolling(d).sum() / d

factors["KMID"] = (close - open_) / open_
factors["KLEN"] = (high - low) / open_
factors["KSFT"] = (2*close - high - low) / open_
for d in [6, 12, 14, 24]:
    factors[f"RSI_{d}D"] = dy.clip(lower=0).rolling(d).sum() / (dy_abs.rolling(d).sum() + 1e-12)
for d in [5, 10, 20, 30, 60, 120]:
    factors[f"ROC_{d}D"] = close / (close.shift(d) + 1e-12) - 1
for d in [20, 60]:
    factors[f"MAD_{d}D"] = (close.rolling(5).mean() - close.rolling(d).mean()) / (close.rolling(d).mean() + 1e-12)
    factors[f"UDVR_{d}D"] = (dy.clip(lower=0).rolling(d).std() + 1e-12) / (dy.clip(upper=0).abs().rolling(d).std() + 1e-12)
    factors[f"SHRP_{d}D"] = (close / (close.shift(d) + 1e-12) - 1) / (ret.rolling(d).std() * 15.87 + 1e-12)

print(f"[1] {len(factors)} tech factors ({time.time()-t0:.0f}s)")

# IC
t0 = time.time()
tech_results = {}
for name, factor in factors.items():
    fr = factor.rank(axis=1); rr = fwd_ret.rank(axis=1)
    nv = (fr.notna() & rr.notna()).sum(axis=1)
    ic = fr.corrwith(rr, axis=1)
    ic = ic[(nv >= 30) & ic.notna() & ~ic.isin([1.0, -1.0])]
    if len(ic) >= 10:
        m, s = float(ic.mean()), float(ic.std())
        tech_results[name] = {"ic_mean": round(m,4), "ic_std": round(s,4),
                              "icir": round(m/s,4) if s>0 else None, "n_dates": len(ic)}

eff = [(k,v) for k,v in tech_results.items() if abs(v["ic_mean"]) > 0.02]
eff.sort(key=lambda x: abs(x[1]["ic_mean"]), reverse=True)
print(f"[2] IC: {len(eff)}/{len(factors)} effective ({time.time()-t0:.0f}s)")
for name, r in eff[:15]:
    print(f"  {name:15s} IC={r['ic_mean']:+7.4f} ICIR={r['icir']:+7.2f}")

# ═══ Part B: Fundamental Factors (cross-section) ═══
print("\n" + "=" * 60)
print("Part B: Fundamental Factors (2026Q1 snapshot)")
print("=" * 60)

val = pd.read_parquet(FUND_DIR / "valuation_daily.parquet")
fin = pd.read_parquet(FUND_DIR / "financials_quarterly.parquet")

latest = val["date"].max()
vl = val[val["date"] == latest].copy()
fund = vl.merge(fin, on="code", how="left")
print(f"[3] {len(fund)} stocks @ {latest}")

f_f = {}
f_f["V_EP"] = 1.0 / (fund["pe_ttm"] + 1e-12)
f_f["V_BP"] = 1.0 / (fund["pb_mrq"] + 1e-12)
f_f["V_SP"] = 1.0 / (fund["ps_ttm"] + 1e-12)
f_f["V_CFP"] = 1.0 / (fund["pcf_ttm"] + 1e-12)
f_f["Q_ROE"] = fund["roe"]
f_f["Q_GM"]  = fund["gross_margin"]
f_f["Q_NM"]  = fund["net_margin"]

for k in f_f:
    q01, q99 = f_f[k].quantile(0.01), f_f[k].quantile(0.99)
    f_f[k] = f_f[k].clip(q01, q99)

print(f"[4] {len(f_f)} factors computed")
print(f"\n{'Factor':12s} {'Mean':>9s} {'Median':>9s} {'Std':>9s} {'Skew':>7s}")
for k, v in sorted(f_f.items()):
    vc = v.dropna()
    print(f"  {k:10s} {vc.mean():9.4f} {vc.median():9.4f} {vc.std():9.4f} {vc.skew():+7.2f}")

# Correlation
fdf = pd.DataFrame(f_f)
corr = fdf.corr()
print(f"\nHigh correlations (|r| > 0.5):")
found = False
for i in range(len(corr.columns)):
    for j in range(i+1, len(corr.columns)):
        if abs(corr.iloc[i,j]) > 0.5:
            print(f"  {corr.columns[i]:12s} x {corr.columns[j]:12s} r={corr.iloc[i,j]:+.3f}")
            found = True
if not found:
    print("  (none)")

# ═══ Summary ═══
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Tech effective: {len(eff)}/{len(factors)}")
print(f"Fundamental: {len(f_f)} factors (snapshot only)")
print(f"Total candidates: {len(eff) + len(f_f)}")

# Top combined
top_tech_names = set(k for k,_ in eff)
print(f"\nTop 10 tech factors by |IC|:")
for name, r in eff[:10]:
    print(f"  {name:15s} IC={r['ic_mean']:+7.4f} ICIR={r['icir']:+7.2f}")

output = {
    "timestamp": datetime.now().isoformat(),
    "tech": {"total": len(factors), "effective": len(eff), "top10": [k for k,_ in eff[:10]], "results": tech_results},
    "fundamental": {"total": len(f_f), "note": "2026Q1 snapshot, needs history for proper IC"},
}
outfile = OUT_DIR / f"{datetime.now().strftime('%Y-%m-%d')}_validate_report.json"
with open(outfile, "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\nSaved: {outfile}")
