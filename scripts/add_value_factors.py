#!/usr/bin/env python3
"""验证价值因子 + 特质波动 — forward-fill PE/PB 到日频"""
import time, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OLD_QLIB = Path.home() / ".qlib" / "qlib_data" / "cn_data"
FUND_DIR = PROJECT_ROOT / "data" / "fundamentals"
OUT_DIR = PROJECT_ROOT / "data" / "quant_signals"; OUT_DIR.mkdir(parents=True, exist_ok=True)

cal = pd.read_csv(OLD_QLIB / "calendars" / "day.txt", header=None)[0].values.astype(str)
dates = pd.to_datetime(pd.Series(cal), format="%Y-%m-%d")
train_sd = int((dates < pd.Timestamp("2010-01-01")).sum())
train_ed = int((dates <= pd.Timestamp("2018-12-31")).sum())
oos_sd = int((dates < pd.Timestamp("2021-01-01")).sum()); oos_ed = len(cal)

feat_dirs = sorted(d for d in (OLD_QLIB / "features").iterdir() if d.is_dir() and d.name[:2] in ("sh","sz"))
stocks_dirs = [d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
stocks = [d.name for d in stocks_dirs]

def load_field_range(fname, sd, ed):
    ct, nd, n = len(cal), ed-sd, len(stocks_dirs)
    arr = np.full((nd, n), np.nan, dtype=np.float32)
    for i, d in enumerate(stocks_dirs):
        raw = np.fromfile(d / fname, dtype=np.float32)
        ss = ct - len(raw); ds = max(0, sd-ss); de = min(len(raw), ed-ss)
        a_s = max(0, ss-sd); a_e = a_s + (de-ds)
        if a_e > a_s: arr[a_s:a_e, i] = raw[ds:de]
    return arr

def to_df(arr, sd, ed):
    return pd.DataFrame(arr, index=dates[sd:ed], columns=stocks).replace(0, np.nan).ffill().bfill()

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

print("[1] Loading price + PE/PB...", flush=True)
t0 = time.time()
c = to_df(load_field_range("close.day.bin", train_sd, train_ed), train_sd, train_ed)
v = to_df(load_field_range("volume.day.bin", train_sd, train_ed), train_sd, train_ed)
ret = c.pct_change(); fwd = c.shift(-20)/c-1

oc = to_df(load_field_range("close.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
ov = to_df(load_field_range("volume.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
or_ = oc.pct_change(); ofwd = oc.shift(-20)/oc-1

val = pd.read_parquet(FUND_DIR / "valuation_full_history.parquet")
val["cn"] = val["code"].str.replace(".","",regex=False)
val["dt"] = pd.to_datetime(val["date"])
print(f"    {time.time()-t0:.0f}s", flush=True)

# Forward-fill PE/PB
print("[2] Forward-filling PE/PB...", flush=True)
pe_daily = pd.DataFrame(np.nan, index=c.index, columns=stocks)
pb_daily = pd.DataFrame(np.nan, index=c.index, columns=stocks)
pe_oos = pd.DataFrame(np.nan, index=oc.index, columns=stocks)
pb_oos = pd.DataFrame(np.nan, index=oc.index, columns=stocks)

for code in stocks:
    sv = val[val["cn"] == code].set_index("dt").sort_index()
    if sv.empty: continue
    ct = sv.index.intersection(c.index)
    if len(ct)>0:
        pe_daily.loc[ct, code] = sv.loc[ct, "pe_ttm"].reindex(ct)
        pb_daily.loc[ct, code] = sv.loc[ct, "pb_mrq"].reindex(ct)
    co = sv.index.intersection(oc.index)
    if len(co)>0:
        pe_oos.loc[co, code] = sv.loc[co, "pe_ttm"].reindex(co)
        pb_oos.loc[co, code] = sv.loc[co, "pb_mrq"].reindex(co)

pe_daily = pe_daily.ffill(); pb_daily = pb_daily.ffill()
pe_oos = pe_oos.ffill(); pb_oos = pb_oos.ffill()
print(f"    PE coverage: {pe_daily.notna().sum().sum():,} cells, {pe_daily.notna().any(axis=1).sum()} dates", flush=True)

ep = 1.0/(pe_daily+1e-12); bp = 1.0/(pb_daily+1e-12)
ep_o = 1.0/(pe_oos+1e-12); bp_o = 1.0/(pb_oos+1e-12)

# IdioVol
omkt = or_.mean(axis=1)
beta_o = or_.rolling(60).cov(omkt).div(omkt.rolling(60).var()+1e-12, axis=0)
idio_o = -(or_.sub(beta_o.mul(omkt, axis=0))).rolling(60).std()*np.sqrt(252)

mkt_t = ret.mean(axis=1)
beta_t = ret.rolling(60).cov(mkt_t).div(mkt_t.rolling(60).var()+1e-12, axis=0)
idio_t = -(ret.sub(beta_t.mul(mkt_t, axis=0))).rolling(60).std()*np.sqrt(252)

# IC
print("\n[3] Results:", flush=True)
print(f"{'Factor':10s} {'Train IC':>9s} {'ICIR':>7s} {'n':>6s} {'OOS IC':>9s} {'Decay':>7s} {'Verdict':>8s}")
print(f"{'─'*10} {'─'*9} {'─'*7} {'─'*6} {'─'*9} {'─'*7} {'─'*8}")

for name, train, oos in [("EP", ep, ep_o), ("BP", bp, bp_o), ("IDIOVOL", idio_t, idio_o)]:
    t = calc_ic(train, fwd)
    o = calc_ic(oos, ofwd)
    if t is None: continue
    if o:
        d = 1-abs(o["ic_mean"])/max(abs(t["ic_mean"]),0.001)
        ok = (t["ic_mean"]>0)==(o["ic_mean"]>0)
        v = "✓ ADD" if abs(t["ic_mean"])>0.02 and ok and d<0.5 else ("✗ REVERSED" if not ok else "WEAK")
        print(f"  {name:8s} {t['ic_mean']:+9.4f} {t['icir']:+7.2f} {t['n']:>6d} {o['ic_mean']:+9.4f} {d*100:+6.1f}% {v:>8s}")
    else:
        print(f"  {name:8s} {t['ic_mean']:+9.4f} {t['icir']:+7.2f} {t['n']:>6d} {'N/A':>9s} {'-':>7s} {'NO OOS':>8s}")

# Correlation
print(f"\n[4] Correlation with existing...", flush=True)
existing = {}
for d in [20,30,60]:
    rc = c.rolling(d)
    existing[f"REV_{d}D"] = (c.shift(d)/c-1).iloc[-1]
    existing[f"MA_{d}D"] = (rc.mean()/c).iloc[-1]
existing["MAD_60D"] = ((c.rolling(5).mean()-c.rolling(60).mean())/(c.rolling(60).mean()+1e-12)).iloc[-1]
existing["AMIHUD"] = ((ret.abs()/(c*v+1e-12)).rolling(20).mean()).iloc[-1]
existing["SKEW"] = (-ret.rolling(60).skew()).iloc[-1]
new = {"EP": ep.iloc[-1], "BP": bp.iloc[-1], "IDIOVOL": idio_t.iloc[-1]}
corr = pd.DataFrame({**existing, **{k:v.reset_index(drop=True) for k,v in new.items()}}).corr()
for nn in new:
    for en in ["REV_20D","REV_60D","MA_30D","MAD_60D","AMIHUD","SKEW"]:
        rv = corr.loc[nn, en]
        if abs(rv) > 0.3: print(f"  {nn} × {en}: r={rv:+.3f}")

print(f"\nDone.")
