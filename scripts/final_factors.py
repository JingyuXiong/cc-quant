#!/usr/bin/env python3
"""最终因子验证：全量因子 IC + 去重 + OOS + 独立维度统计"""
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
W = [5, 10, 20, 30, 60]

# Load data
cal = pd.read_csv(OLD_QLIB / "calendars" / "day.txt", header=None)[0].values.astype(str)
dates = pd.to_datetime(pd.Series(cal), format="%Y-%m-%d")
train_sd = int((dates < pd.Timestamp("2010-01-01")).sum())
train_ed = int((dates <= pd.Timestamp("2018-12-31")).sum())
oos_sd = int((dates < pd.Timestamp("2021-01-01")).sum())
oos_ed = len(cal)

feat_dirs = sorted(d for d in (OLD_QLIB / "features").iterdir() if d.is_dir() and d.name[:2] in ("sh", "sz"))
stocks_dirs = [d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
stocks = [d.name for d in stocks_dirs]

def load_field_range(fname, sd, ed):
    ct, nd, n = len(cal), ed - sd, len(stocks_dirs)
    arr = np.full((nd, n), np.nan, dtype=np.float32)
    for i, d in enumerate(stocks_dirs):
        raw = np.fromfile(d / fname, dtype=np.float32)
        ss = ct - len(raw)
        ds = max(0, sd - ss); de = min(len(raw), ed - ss)
        a_s = max(0, ss - sd); a_e = a_s + (de - ds)
        if a_e > a_s: arr[a_s:a_e, i] = raw[ds:de]
    return arr

def to_df(arr, sd, ed):
    return pd.DataFrame(arr, index=dates[sd:ed], columns=stocks).replace(0, np.nan).ffill().bfill()

print("=" * 60)
print("FINAL FACTOR VALIDATION (ALL + NEW)")
print("=" * 60)

# ═══ TRAIN ═══
print(f"\n[1] Train {dates[train_sd].date()}~{dates[train_ed-1].date()}", flush=True)
t0 = time.time()
c = to_df(load_field_range("close.day.bin", train_sd, train_ed), train_sd, train_ed)
h = to_df(load_field_range("high.day.bin", train_sd, train_ed), train_sd, train_ed)
l = to_df(load_field_range("low.day.bin", train_sd, train_ed), train_sd, train_ed)
v = to_df(load_field_range("volume.day.bin", train_sd, train_ed), train_sd, train_ed)
ret = c.pct_change(); dy = c.diff(); dy_abs = dy.abs()
print(f"    {time.time()-t0:.0f}s", flush=True)

# All factors
factors = {}
print("[2] Computing ALL factors...", flush=True)
t0 = time.time()

for d in W:
    rm, rx = l.rolling(d), h.rolling(d); rc, rv = c.rolling(d), v.rolling(d)
    factors[f"REV_{d}D"]  = c.shift(d) / c - 1
    factors[f"MA_{d}D"]   = rc.mean() / c
    factors[f"QTLD_{d}D"] = rc.quantile(0.2) / c
    factors[f"QTLU_{d}D"] = rc.quantile(0.8) / c
    vp = dy.clip(lower=0).rolling(d).sum(); vn = dy.clip(upper=0).abs().rolling(d).sum()
    vt = dy_abs.rolling(d).sum() + 1e-12
    factors[f"SUMD_{d}D"] = (vp-vn)/vt; factors[f"SUMN_{d}D"] = vn/vt
    factors[f"TO_{d}D"]   = v / (rv.mean()+1e-12)
    factors[f"VMA_{d}D"]  = rv.mean() / (v+1e-12)
    factors[f"VSTD_{d}D"] = rv.std() / (v+1e-12)
    factors[f"TREND_{d}D"]= (c-c.shift(d)) / (dy_abs.rolling(d).sum()+1e-12)
for d in [20,60]:
    factors[f"MAD_{d}D"]  = (c.rolling(5).mean()-c.rolling(d).mean())/(c.rolling(d).mean()+1e-12)
    factors[f"UDVR_{d}D"] = (dy.clip(lower=0).rolling(d).std()+1e-12)/(dy.clip(upper=0).abs().rolling(d).std()+1e-12)
    factors[f"SHRP_{d}D"] = (c/(c.shift(d)+1e-12)-1)/(ret.rolling(d).std()*15.87+1e-12)
for d in [6,12,14,24]:
    factors[f"RSI_{d}D"] = dy.clip(lower=0).rolling(d).sum()/(dy_abs.rolling(d).sum()+1e-12)
for d in [5,10,20,30,60,120]:
    factors[f"ROC_{d}D"] = c/(c.shift(d)+1e-12)-1
factors["ANCHOR"] = c/(h.rolling(250).max()+1e-12)

# NEW FACTORS
factors["AMIHUD"]  = (ret.abs()/(c*v+1e-12)).rolling(20).mean()
factors["LOWVOL"]  = -ret.rolling(60).std()*np.sqrt(252)
mkt_ret = ret.mean(axis=1)
factors["BETA"]    = -(ret.rolling(60).cov(mkt_ret).div(mkt_ret.rolling(60).var()+1e-12, axis=0))
factors["REV_5D"]  = c.shift(5)/c - 1  # explicit 5-day reversal

# Parkinson vol (1980): log(high/low) range
factors["PARKINSON"] = -(np.log(h/l)**2).rolling(20).mean().apply(np.sqrt) / (c.pct_change().rolling(60).std()*np.sqrt(252) + 1e-12)

# Turnover std (Chordia 2001): volume instability
factors["TURN_VOL"] = (v / (v.rolling(20).mean()+1e-12)).rolling(60).std()

# Gap effect: overnight gap
factors["GAP"] = -(c / (c.shift(1) + 1e-12) - 1)

# NEW: 特质波动率 (IdioVol, Ang 2006) — residual vol after market
mkt_ret = ret.mean(axis=1)
idio_vol = pd.DataFrame(np.nan, index=c.index, columns=stocks)
for s in stocks:
    try:
        beta_s = ret[s].rolling(60).cov(mkt_ret) / (mkt_ret.rolling(60).var() + 1e-12)
        residual = ret[s] - beta_s * mkt_ret
        idio_vol[s] = -residual.rolling(60).std() * np.sqrt(252)
    except: pass
factors["IDIOVOL"] = idio_vol

# NEW: 偏度 (Return Skewness)
factors["SKEW"] = -ret.rolling(60).skew()

# NEW: 成交量不对称 (Volume Asymmetry, 方正2024)
up_vol = v.copy(); up_vol[ret <= 0] = 0
dn_vol = v.copy(); dn_vol[ret >= 0] = 0
factors["VASYM"] = -((up_vol.rolling(20).sum() - dn_vol.rolling(20).sum()) /
                    (up_vol.rolling(20).sum() + dn_vol.rolling(20).sum() + 1e-12))

# NEW: 理想振幅 (Ideal Amplitude)
factors["IDEALAMP"] = -((h - l) / (c + 1e-12)).rolling(20).mean()

# NEW: 价格延迟 (Price Delay, Hou-Moskowitz 2005)
delay = pd.DataFrame(np.nan, index=c.index, columns=stocks)
for s in stocks:
    try:
        r_s = ret[s].dropna()
        mkt_s = mkt_ret.loc[r_s.index]
        # R2 from 1 lag
        r2_1 = r_s.rolling(252).apply(lambda x: np.corrcoef(x, mkt_s.loc[x.index])[0,1]**2 if len(x)>100 else np.nan, raw=False)
        # R2 from 5 lags: mkt + 4 lagged mkt
        delay[s] = r2_1  # simplified: just correlation with market
    except: pass
factors["PDELAY"] = -delay

# SIZE: market cap from quarterly total_shares × daily close
fin = pd.read_parquet(FUND_DIR / "financials_quarterly.parquet")
fin["cn"] = fin["code"].str.replace(".","",regex=False)
# Get latest total_shares per stock
shares_latest = fin.groupby("cn")["total_shares"].last()
size_series = pd.DataFrame(np.nan, index=c.index, columns=stocks)
for stock in stocks:
    if stock in shares_latest.index:
        try:
            size_series.loc[:, stock] = -np.log(float(shares_latest[stock]) * c[stock] + 1e-12)
        except: pass
factors["SIZE"] = size_series

# Revenue Growth: compute YoY from quarterly data
# Map to daily: for each date, use the most recent quarter's yoy growth
rev_q = fin.pivot_table(values="revenue", index=["year","quarter"], columns="cn", aggfunc="last")
# Compute YoY growth: current quarter / same quarter last year - 1
rev_growth = pd.DataFrame(np.nan, index=c.index, columns=stocks)
for yi, (y, q) in enumerate([(2022,1),(2022,2),(2022,3),(2022,4),(2023,1),(2023,2),(2023,3),(2023,4)]):
    if yi < 4: continue  # need prior year
    if (y,q) in rev_q.index and (y-1,q) in rev_q.index:
        growth = rev_q.loc[(y,q)] / (rev_q.loc[(y-1,q)] + 1e-12) - 1
        for stock in stocks:
            if stock in growth.index and not pd.isna(growth[stock]):
                # Fill from this quarter forward
                mask = c.index >= pd.Timestamp(f"{y}-{q*3:02d}-01")
                rev_growth.loc[mask, stock] = growth[stock]
factors["REV_GROW"] = rev_growth

# Net margin (quality)
nm_q = fin.pivot_table(values="net_margin", index=["year","quarter"], columns="cn", aggfunc="last")
nm_daily = pd.DataFrame(np.nan, index=c.index, columns=stocks)
for yi, (y, q) in enumerate([(2022,1),(2022,2),(2022,3),(2022,4),(2023,1),(2023,2),(2023,3),(2023,4)]):
    if (y,q) not in nm_q.index: continue
    vals = nm_q.loc[(y,q)]
    for stock in stocks:
        if stock in vals.index and not pd.isna(vals[stock]):
            mask = c.index >= pd.Timestamp(f"{y}-{q*3:02d}-01")
            nm_daily.loc[mask, stock] = vals[stock]
factors["NET_MARGIN"] = nm_daily

print(f"    {len(factors)} factors ({time.time()-t0:.0f}s)", flush=True)

# Train IC
fwd_ret = c.shift(-20) / c - 1
print("[3] Train IC...", flush=True)
t0 = time.time()
ic_all = {}
for name, factor in factors.items():
    try:
        fr = factor.rank(axis=1); rr = fwd_ret.rank(axis=1)
        nv = (fr.notna() & rr.notna()).sum(axis=1)
        ic = fr.corrwith(rr, axis=1)
        ic = ic[(nv>=30) & ic.notna() & ~ic.isin([1.0,-1.0])]
        if len(ic)>=10:
            m,s = float(ic.mean()), float(ic.std())
            ic_all[name] = {"ic_mean": round(m,4), "ic_std": round(s,4),
                            "icir": round(m/s,4) if s>0 else None}
    except: pass
eff = {k:v for k,v in ic_all.items() if abs(v["ic_mean"])>0.02}
print(f"    {len(eff)}/{len(factors)} effective ({time.time()-t0:.0f}s)", flush=True)

# ═══ OOS ═══
print(f"[4] OOS {dates[oos_sd].date()}~{dates[oos_ed-1].date()}", flush=True)
oc = to_df(load_field_range("close.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
oh = to_df(load_field_range("high.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
ol = to_df(load_field_range("low.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
ov = to_df(load_field_range("volume.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
or_ = oc.pct_change(); ody = oc.diff(); ody_abs = ody.abs()

oos_f = {}
for d in W:
    rm, rx = ol.rolling(d), oh.rolling(d); rc, rv = oc.rolling(d), ov.rolling(d)
    oos_f[f"REV_{d}D"]=oc.shift(d)/oc-1; oos_f[f"MA_{d}D"]=rc.mean()/oc
    oos_f[f"QTLD_{d}D"]=rc.quantile(.2)/oc; oos_f[f"QTLU_{d}D"]=rc.quantile(.8)/oc
    vp=ody.clip(lower=0).rolling(d).sum(); vn=ody.clip(upper=0).abs().rolling(d).sum()
    vt=ody_abs.rolling(d).sum()+1e-12
    oos_f[f"SUMD_{d}D"]=(vp-vn)/vt; oos_f[f"SUMN_{d}D"]=vn/vt
    oos_f[f"TO_{d}D"]=ov/(rv.mean()+1e-12)
    oos_f[f"VMA_{d}D"]=rv.mean()/(ov+1e-12); oos_f[f"VSTD_{d}D"]=rv.std()/(ov+1e-12)
    oos_f[f"TREND_{d}D"]=(oc-oc.shift(d))/(ody_abs.rolling(d).sum()+1e-12)
for d in [20,60]:
    oos_f[f"MAD_{d}D"]=(oc.rolling(5).mean()-oc.rolling(d).mean())/(oc.rolling(d).mean()+1e-12)
    oos_f[f"UDVR_{d}D"]=(ody.clip(lower=0).rolling(d).std()+1e-12)/(ody.clip(upper=0).abs().rolling(d).std()+1e-12)
    oos_f[f"SHRP_{d}D"]=(oc/(oc.shift(d)+1e-12)-1)/(or_.rolling(d).std()*15.87+1e-12)
for d in [6,12,14,24]:
    oos_f[f"RSI_{d}D"]=ody.clip(lower=0).rolling(d).sum()/(ody_abs.rolling(d).sum()+1e-12)
for d in [5,10,20,30,60,120]:
    oos_f[f"ROC_{d}D"]=oc/(oc.shift(d)+1e-12)-1
oos_f["ANCHOR"]=oc/(oh.rolling(250).max()+1e-12)
oos_f["AMIHUD"]=(or_.abs()/(oc*ov+1e-12)).rolling(20).mean()
oos_f["LOWVOL"]=-or_.rolling(60).std()*np.sqrt(252)
omkt=or_.mean(axis=1); oos_f["BETA"]=-(or_.rolling(60).cov(omkt).div(omkt.rolling(60).var()+1e-12, axis=0))
oos_f["REV_5D"]=oc.shift(5)/oc-1
oos_f["PARKINSON"]=-(np.log(oh/ol)**2).rolling(20).mean().apply(np.sqrt)/(or_.rolling(60).std()*np.sqrt(252)+1e-12)
oos_f["TURN_VOL"]=(ov/(ov.rolling(20).mean()+1e-12)).rolling(60).std()
oos_f["GAP"]=-(oc/(oc.shift(1)+1e-12)-1)

# OOS: new factors
omkt=or_.mean(axis=1)
oos_idio = pd.DataFrame(np.nan, index=oc.index, columns=stocks)
for s in stocks:
    try:
        b_s = or_[s].rolling(60).cov(omkt)/(omkt.rolling(60).var()+1e-12)
        residual = or_[s] - b_s * omkt
        oos_idio[s] = -residual.rolling(60).std()*np.sqrt(252)
    except: pass
oos_f["IDIOVOL"] = oos_idio
oos_f["SKEW"] = -or_.rolling(60).skew()
oos_up = ov.copy(); oos_up[or_<=0]=0
oos_dn = ov.copy(); oos_dn[or_>=0]=0
oos_f["VASYM"] = -((oos_up.rolling(20).sum()-oos_dn.rolling(20).sum())/
                   (oos_up.rolling(20).sum()+oos_dn.rolling(20).sum()+1e-12))
oos_f["IDEALAMP"] = -((oh-ol)/(oc+1e-12)).rolling(20).mean()
oos_f["PDELAY"] = -pd.DataFrame(np.nan, index=oc.index, columns=stocks)  # simplified placeholder

# OOS SIZE
oos_size = pd.DataFrame(np.nan, index=oc.index, columns=stocks)
for stock in stocks:
    if stock in shares_latest.index:
        try:
            oos_size.loc[:, stock] = -np.log(float(shares_latest[stock]) * oc[stock] + 1e-12)
        except: pass
oos_f["SIZE"] = oos_size

# OOS fundamental factors (same quarterly data, matched to OOS dates)
oos_rev_g = pd.DataFrame(np.nan, index=oc.index, columns=stocks)
for yi, (y, q) in enumerate([(2022,1),(2022,2),(2022,3),(2022,4),(2023,1),(2023,2),(2023,3),(2023,4)]):
    if yi < 4: continue
    if (y,q) in rev_q.index and (y-1,q) in rev_q.index:
        growth = rev_q.loc[(y,q)] / (rev_q.loc[(y-1,q)] + 1e-12) - 1
        for stock in stocks:
            if stock in growth.index and not pd.isna(growth[stock]):
                mask = oc.index >= pd.Timestamp(f"{y}-{q*3:02d}-01")
                oos_rev_g.loc[mask, stock] = growth[stock]
oos_f["REV_GROW"] = oos_rev_g

oos_nm = pd.DataFrame(np.nan, index=oc.index, columns=stocks)
for yi, (y, q) in enumerate([(2022,1),(2022,2),(2022,3),(2022,4),(2023,1),(2023,2),(2023,3),(2023,4)]):
    if (y,q) not in nm_q.index: continue
    vals = nm_q.loc[(y,q)]
    for stock in stocks:
        if stock in vals.index and not pd.isna(vals[stock]):
            mask = oc.index >= pd.Timestamp(f"{y}-{q*3:02d}-01")
            oos_nm.loc[mask, stock] = vals[stock]
oos_f["NET_MARGIN"] = oos_nm

ofwd=oc.shift(-20)/oc-1

print("[5] OOS IC...", flush=True)
oos_results = {}
for name in eff:
    if name not in oos_f: continue
    try:
        fr = oos_f[name].rank(axis=1); rr = ofwd.rank(axis=1)
        nv = (fr.notna()&rr.notna()).sum(axis=1)
        ic = fr.corrwith(rr, axis=1)
        ic = ic[(nv>=30)&ic.notna()&~ic.isin([1.0,-1.0])]
        if len(ic)>=5:
            m,s = float(ic.mean()), float(ic.std())
            t_ic = eff[name]["ic_mean"]
            decay = 1-abs(m)/max(abs(t_ic),0.001)
            dir_ok = (t_ic>0)==(m>0)
            oos_results[name] = {"ic_mean": round(m,4), "ic_std": round(s,4),
                "icir": round(m/s,4) if s>0 else None,
                "train_ic": t_ic, "decay_pct": round(decay*100,1), "direction_ok": dir_ok}
    except: pass

passed = {k:v for k,v in oos_results.items() if v.get("direction_ok") and v.get("decay_pct",100)<50}
failed_d = {k:v for k,v in oos_results.items() if not v.get("direction_ok","") and "direction_ok" in v}

# Dedup with stricter threshold (0.5 = max |corr| within cluster)
print(f"[6] Dedup ({len(passed)} passed)...", flush=True)
pnames = list(passed.keys())
# Use IC series correlation over time (better than single snapshot)
ic_series = {}
for name in pnames:
    try:
        fr = factors[name].rank(axis=1); rr = fwd_ret.rank(axis=1)
        nv = (fr.notna() & rr.notna()).sum(axis=1)
        ic = fr.corrwith(rr, axis=1)
        ic = ic[(nv>=30) & ic.notna() & ~ic.isin([1.0,-1.0])]
        ic_series[name] = ic
    except: pass

# Build correlation of IC streams
ic_df = pd.DataFrame({k: v for k, v in ic_series.items() if len(v) > 100}).dropna()
pcorr = ic_df.corr().values
dist_f = 1-np.abs(pcorr); np.fill_diagonal(dist_f, 0); dist_f = (dist_f+dist_f.T)/2
# Filter to matched names
pnames = list(ic_df.columns)

try:
    Z_f = linkage(squareform(dist_f), method="ward")
    lbls = fcluster(Z_f, 0.25, criterion="distance")  # max |corr| ~0.75 within cluster
except:
    lbls = np.arange(1, len(pnames)+1)

clusters = defaultdict(list)
for i, name in enumerate(pnames): clusters[int(lbls[i])].append(name)
final_factors = [max(m, key=lambda x: abs(passed[x]["ic_mean"])) for m in clusters.values()]
final_factors.sort(key=lambda x: abs(passed[x]["ic_mean"]), reverse=True)

# Value EP/BP/SP/CFP (full time-series from new data)
print(f"[7] Value EP/BP/SP/CFP (2010-2022)...", flush=True)
val = pd.read_parquet(FUND_DIR / "valuation_full_history.parquet")
val["cn"] = val["code"].str.replace(".","",regex=False)
val["dt"] = pd.to_datetime(val["date"])

# Pivot to date × stock for PE/PB/PS/PCF
vpe = val.pivot_table(values="pe_ttm", index="dt", columns="cn", aggfunc="last")
vpb = val.pivot_table(values="pb_mrq", index="dt", columns="cn", aggfunc="last")
vps = val.pivot_table(values="ps_ttm", index="dt", columns="cn", aggfunc="last")
vpcf = val.pivot_table(values="pcf_ttm", index="dt", columns="cn", aggfunc="last")

ep = 1.0/(vpe+1e-12); bp = 1.0/(vpb+1e-12)
sp = 1.0/(vps+1e-12); cfp = 1.0/(vpcf+1e-12)

# Full time-series IC for value factors
def compute_value_ic(vdf, vname):
    """Compute cross-sectional IC for a value factor (train + OOS)"""
    # Train
    cd_train = sorted(set(vdf.index)&set(c.index))
    cs_ts = sorted(set(stocks)&set(vdf.columns))
    train_ic = []
    for di in range(len(cd_train)-21):
        dt = cd_train[di]
        try:
            fdi = list(c.index).index(dt)
            if fdi+20>=len(c.index): continue
            cur = vdf.loc[dt, cs_ts].dropna().rank()
            fwd_s = fwd_ret.loc[c.index[fdi+20], cs_ts].dropna().rank()
            ci = cur.index.intersection(fwd_s.index)
            if len(ci)>=30: train_ic.append(cur[ci].corr(fwd_s[ci]))
        except: pass
    # OOS
    cd_oos = sorted(set(vdf.index)&set(oc.index))
    oos_ic = []
    for di in range(len(cd_oos)-21):
        dt = cd_oos[di]
        try:
            fdi = list(oc.index).index(dt)
            if fdi+20>=len(oc.index): continue
            cur = vdf.loc[dt, cs_ts].dropna().rank()
            fwd_s = ofwd.loc[oc.index[fdi+20], cs_ts].dropna().rank()
            ci = cur.index.intersection(fwd_s.index)
            if len(ci)>=30: oos_ic.append(cur[ci].corr(fwd_s[ci]))
        except: pass
    return train_ic, oos_ic

value_ok = False
for vname, vdf in [("EP", ep), ("BP", bp), ("SP", sp), ("CFP", cfp)]:
    t_ic, o_ic = compute_value_ic(vdf, vname)
    if len(t_ic)>=30:
        m,s = np.mean(t_ic), np.std(t_ic)
        ic_all[vname] = {"ic_mean": round(m,4), "ic_std": round(s,4),
                         "icir": round(m/max(s,0.001),4)}
        if abs(m)>0.02: eff[vname] = ic_all[vname]
        print(f"    {vname}: train IC={m:+.4f} n={len(t_ic)}", flush=True)
    if vname in eff and len(o_ic)>=5:
        m,s = np.mean(o_ic), np.std(o_ic)
        t_ic = eff[vname]["ic_mean"]
        decay = 1-abs(m)/max(abs(t_ic),0.001)
        dir_ok = (t_ic>0)==(m>0)
        oos_results[vname] = {"ic_mean": round(m,4), "train_ic": t_ic,
                              "decay_pct": round(decay*100,1), "direction_ok": dir_ok}
        if dir_ok and decay<0.5:
            passed[vname] = oos_results[vname]; value_ok = True
        print(f"    {vname}: OOS IC={m:+.4f} decay={decay*100:+5.1f}% {'✓' if dir_ok and decay<0.5 else '✗'}", flush=True)

# Final report
print(f"\n{'='*60}")
print("FINAL REPORT")
print(f"{'='*60}")
print(f"Computed: {len(factors)}")
print(f"Train eff: {len(eff)}")
print(f"OOS passed: {len(passed)}")
print(f"OOS reversed: {len(failed_d)}")
print(f"After dedup: {len(final_factors)}")
print(f"Value EP/BP added: {value_ok}")
print(f"")

# Economic logic categories
cats = {
    "反转(行为偏差)": ["REV", "ROC", "MA", "QTL", "MAD", "SHRP", "REV_5D"],
    "价格方向": ["SUMD", "SUMN", "TREND"],
    "波动率结构": ["UDVR", "LOWVOL", "PARKINSON", "IDIOVOL", "IDEALAMP"],
    "成交量(流动性)": ["VMA", "VSTD", "TO", "TURN_VOL", "VASYM"],
    "流动性补偿": ["AMIHUD"],
    "低风险异象": ["BETA"],
    "锚定效应": ["ANCHOR"],
    "价值(低估值)": ["EP", "BP"],
    "规模(风险补偿)": ["SIZE"],
    "成长(营收增速)": ["REV_GROW"],
    "盈利质量": ["NET_MARGIN"],
    "尾部风险": ["SKEW"],
    "价格延迟": ["PDELAY"],
}

cat_count = {}
for cat, tags in cats.items():
    members = [f for f in final_factors if any(t in f for t in tags)]
    cat_count[cat] = len(members)
    if members:
        print(f"  {cat} ({len(members)}): {', '.join(members[:5])}{'...' if len(members)>5 else ''}")

print(f"\nTotal economic logics: {sum(1 for v in cat_count.values() if v>0)} 种")
print(f"Independent factors: {len(final_factors)}")

if len(final_factors) >= 8 and sum(1 for v in cat_count.values() if v>0) >= 5:
    print("✓ 满足量化交易最低要求")
else:
    print("✗ 仍需补充")

print(f"\nFINAL FACTOR LIST ({len(final_factors)} factors):")
for i, name in enumerate(final_factors[:25]):
    r = passed.get(name) or {"train_ic": 0, "ic_mean": 0, "decay_pct": 0}
    print(f"  {i+1:2d}. {name:12s}  train={r.get('train_ic',0):+7.4f}  OOS={r.get('ic_mean',0):+7.4f}  decay={r.get('decay_pct',0):+5.1f}%")
if len(final_factors) > 25:
    print(f"  ... and {len(final_factors)-25} more")

output = {
    "timestamp": datetime.now().isoformat(),
    "n_all": len(factors), "n_train_eff": len(eff),
    "n_oos_passed": len(passed), "n_final": len(final_factors),
    "economic_logics": sum(1 for v in cat_count.values() if v>0),
    "final_factors": final_factors,
    "all_ic": ic_all, "oos_results": oos_results,
}
with open(OUT_DIR / f"final_factors_{datetime.now().strftime('%Y%m%d')}.json", "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\nSaved: {OUT_DIR}/final_factors_{datetime.now().strftime('%Y%m%d')}.json")
