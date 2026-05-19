#!/usr/bin/env python3
"""现实回测：双期OOS + 交易成本 + 融券成本 + 因子诊断"""
import time, numpy as np, pandas as pd
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OLD_QLIB = Path.home()/".qlib"/"qlib_data"/"cn_data"
NEW_QLIB = PROJECT_ROOT/"data"/"qlib_data_cn_1d_latest"
FUND_DIR = PROJECT_ROOT/"data"/"fundamentals"
FACTORS = ["MAD_60D","AMIHUD","SKEW","BP","ROC_120D","QTLD_60D","REV_20D","QTLU_60D","MA_30D","REV_60D"]
W = {"AMIHUD":0.15,"MAD_60D":0.14,"QTLD_60D":0.12,"REV_60D":0.11,"REV_20D":0.10,"MA_30D":0.09,"QTLU_60D":0.09,"SKEW":0.08,"ROC_120D":0.07,"BP":0.05}

def load_data(qlib_dir, start_str, end_str):
    """Load OHLVC from Qlib directory for a date range"""
    cal = pd.read_csv(qlib_dir/"calendars"/"day.txt", header=None)[0].values.astype(str)
    dates = pd.to_datetime(pd.Series(cal), format="%Y-%m-%d")
    sd = int((dates < pd.Timestamp(start_str)).sum())
    ed = int((dates <= pd.Timestamp(end_str)).sum())
    feat = qlib_dir/"features"
    sdirs = sorted(d for d in feat.iterdir() if d.is_dir() and d.name[:2] in ("sh","sz"))
    sdirs = [d for d in sdirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
    stocks = [d.name for d in sdirs]
    ct = len(cal); nd = ed-sd
    result = {}
    for fname in ["close","high","low","volume"]:
        arr = np.full((nd, len(sdirs)), np.nan, dtype=np.float32)
        for i, d in enumerate(sdirs):
            fpath = d / f"{fname}.day.bin"
            if not fpath.exists(): continue
            raw = np.fromfile(fpath, dtype=np.float32)
            ss = ct-len(raw); ds_=max(0,sd-ss); de_=min(len(raw),ed-ss)
            a_s=max(0,ss-sd); a_e=a_s+(de_-ds_)
            if a_e>a_s: arr[a_s:a_e,i]=raw[ds_:de_]
        result[fname] = pd.DataFrame(arr, index=dates[sd:ed], columns=stocks).replace(0,np.nan).ffill().bfill()
    return result, stocks

def compute_alpha(c, h, l, v, stocks_list):
    ret = c.pct_change()
    F = {}
    for d in [20,30,60]:
        rc, rv = c.rolling(d), v.rolling(d)
        F[f"REV_{d}D"]=c.shift(d)/c-1; F[f"MA_{d}D"]=rc.mean()/c
        F[f"QTLD_{d}D"]=rc.quantile(.2)/c; F[f"QTLU_{d}D"]=rc.quantile(.8)/c
        F[f"MAD_{d}D"]=(c.rolling(5).mean()-rc.mean())/(rc.mean()+1e-12)
    F["ROC_120D"]=c/(c.shift(120)+1e-12)-1
    F["AMIHUD"]=(ret.abs()/(c*v+1e-12)).rolling(20).mean()
    F["SKEW"]=-ret.rolling(60).skew()
    val=pd.read_parquet(FUND_DIR/"valuation_full_history.parquet")
    val["cn"]=val["code"].str.replace(".","",regex=False); val["dt"]=pd.to_datetime(val["date"])
    pb=val.pivot_table(values="pb_mrq",index="dt",columns="cn",aggfunc="last").reindex(c.index).ffill()
    cs=sorted(set(stocks_list)&set(pb.columns))
    bp_df=pd.DataFrame(np.nan,index=c.index,columns=stocks_list)
    bp_df[cs]=1.0/(pb[cs]+1e-12); F["BP"]=bp_df
    def zscore(df):
        mu=df.mean(axis=1,skipna=True); sg=df.std(axis=1,skipna=True)+1e-12
        return df.sub(mu,axis=0).div(sg,axis=0).clip(-3,3)
    alpha=pd.DataFrame(0.0,index=c.index,columns=stocks_list)
    for name in FACTORS:
        if name in F:
            s=zscore(F[name])
            if name in ["MAD_60D","ROC_120D"]: s=-s
            alpha=alpha.add(s*W.get(name,0.1),fill_value=0)
    return alpha

def backtest(c, h, l, v, stocks_list, label):
    alpha = compute_alpha(c, h, l, v, stocks_list)
    N=20; rb=list(range(120,len(c)-21,N))
    pnl_raw, pnl_cost = [], []

    for ri, rdi in enumerate(rb):
        scores = alpha.iloc[rdi].dropna()
        if len(scores) < 300: continue
        nq = max(len(scores)//5, 50)
        long_s = scores.nlargest(nq).index.tolist()
        short_s = scores.nsmallest(nq).index.tolist()
        next_r = rb[ri+1] if ri+1 < len(rb) else rdi+N
        if next_r >= len(c): break

        period = c.iloc[rdi:next_r+1]
        long_daily = period[long_s].pct_change(fill_method=None).mean(axis=1).iloc[1:]
        short_daily = period[short_s].pct_change(fill_method=None).mean(axis=1).iloc[1:]
        daily_raw = (long_daily.values - short_daily.values) / 2
        pnl_raw.append(np.sum(daily_raw))

        # Costs (as % of portfolio per rebalance):
        # - Commission: 0.01% buy + 0.01% sell = 0.02% per full turnover round-trip
        # - Short borrow: 8%/year / 12 = 0.67%/month on short leg (50% of capital)
        # - Impact: ~5bp per side, only on turnover portion (~30% avg)
        commission = 0.0002         # 0.02% round-trip
        short_borrow = 0.08/12 * 0.5  # 0.33% per month (half portfolio is short)
        impact = 0.0005 * 0.3      # 5bp on 30% turnover = 1.5bp
        total_cost = commission + short_borrow + impact  # ~0.35% per month
        pnl_cost.append(float(np.sum(daily_raw) - total_cost))

    pa_r = np.array(pnl_raw); pa_c = np.array(pnl_cost)
    af = 12
    ann_r = np.mean(pa_r)*af; vol_r = np.std(pa_r)*np.sqrt(af); sh_r = ann_r/max(vol_r,0.001)
    ann_c = np.mean(pa_c)*af; vol_c = np.std(pa_c)*np.sqrt(af); sh_c = ann_c/max(vol_c,0.001)
    wr = (pa_r>0).mean()
    cum_r = float((1+pd.Series(pa_r)).cumprod().iloc[-1]-1)
    cum_c = float((1+pd.Series(pa_c)).cumprod().iloc[-1]-1)
    n = len(pa_r)

    print(f"\n  {label} ({n} months):")
    print(f"    Raw Sharpe={sh_r:.2f}  Net Sharpe={sh_c:.2f}  Win={wr:.0%}")
    print(f"    Raw Cumul={cum_r:.1%}  Net Cumul={cum_c:.1%}")
    print(f"    Cost drag: {ann_r-ann_c:+.1%}")
    return {"n": n, "ann_raw": ann_r, "ann_cost": ann_c, "sh_raw": sh_r, "sh_cost": sh_c,
            "wr": wr, "label": label, "cum_raw": cum_r, "cum_cost": cum_c}

print("="*60)
print("REALISTIC BACKTEST: Dual OOS + Costs + Factor Diagnosis")
print("="*60)

# Period 1: 2021-2022
print("[1] 2021-2022...", flush=True)
d1, s1 = load_data(OLD_QLIB, "2021-01-01", "2022-12-31")
r1 = backtest(d1["close"], d1["high"], d1["low"], d1["volume"], s1, "2021-2022")

# Period 2: 2023-2026
print("[2] 2023-2026...", flush=True)
d2, s2 = load_data(NEW_QLIB, "2023-01-01", "2026-05-16")
r2 = backtest(d2["close"], d2["high"], d2["low"], d2["volume"], s2, "2023-2026")

# Combined
total_n = r1["n"] + r2["n"]
net_ann = (r1["ann_cost"]*r1["n"] + r2["ann_cost"]*r2["n"]) / total_n
# Combined Sharpe: approximate via pooled monthly returns
combined_sh = (r1["sh_cost"]*np.sqrt(r1["n"]) + r2["sh_cost"]*np.sqrt(r2["n"])) / (np.sqrt(r1["n"])+np.sqrt(r2["n"]))
combined_wr = (r1["wr"]*r1["n"] + r2["wr"]*r2["n"]) / total_n
cost_drag_total = (r1["ann_raw"]-r1["ann_cost"])*r1["n"]/total_n + (r2["ann_raw"]-r2["ann_cost"])*r2["n"]/total_n

print(f"\n{'='*60}")
print("COMBINED: 2021-2026 ({total_n} months, after all costs)")
print(f"{'='*60}")
print(f"  Net Annual Return:   {net_ann:>8.1%}")
print(f"  Net Sharpe:          {combined_sh:>8.2f}")
print(f"  Win Rate:            {combined_wr:>8.1%}")
print(f"  Avg Cost Drag:       {cost_drag_total:>8.1%}")

# Factor concentration
print(f"\n{'='*60}")
print("FACTOR DIAGNOSIS")
print(f"{'='*60}")
cats = {
    "反转(均值回复)": ["REV_20D","REV_60D","MA_30D","QTLD_60D","QTLU_60D","MAD_60D","ROC_120D"],
    "流动性补偿": ["AMIHUD"],
    "尾部风险": ["SKEW"],
    "价值(低估值)": ["BP"],
}
for cat, mems in cats.items():
    print(f"  {cat}: {len(mems)} factors")
print(f"  Total logics: {len(cats)}")
pct = len(cats["反转(均值回复)"])/len(FACTORS)
print(f"  Reversal domination: {pct:.0%}")
if pct > 0.5: print("  ⚠ STRUCTURAL WEAKNESS: 70% of factors are one bet")

print(f"\n{'='*60}")
print("VERDICT")
print(f"{'='*60}")
if combined_sh > 0.8:
    print("✓ System ready for paper trading (small capital, long-enhanced)")
elif combined_sh > 0.4:
    print("⚠ Marginal — diversify factors before going live")
else:
    print("✗ Not ready")
