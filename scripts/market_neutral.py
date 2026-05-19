#!/usr/bin/env python3
"""市场中性回测：Long-Short Dollar Neutral, 纯 Alpha"""
import time, numpy as np, pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OLD_QLIB = Path.home()/".qlib"/"qlib_data"/"cn_data"
FUND_DIR = PROJECT_ROOT/"data"/"fundamentals"

cal = pd.read_csv(OLD_QLIB/"calendars"/"day.txt", header=None)[0].values.astype(str)
dates = pd.to_datetime(pd.Series(cal), format="%Y-%m-%d")
oos_sd = int((dates<pd.Timestamp("2021-01-01")).sum()); oos_ed = len(cal)
feat_dirs = sorted(d for d in (OLD_QLIB/"features").iterdir() if d.is_dir() and d.name[:2] in ("sh","sz"))
stocks_dirs = [d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
stocks = [d.name for d in stocks_dirs]
FACTORS = ["MAD_60D","AMIHUD","SKEW","BP","ROC_120D","QTLD_60D","REV_20D","QTLU_60D","MA_30D","REV_60D"]
W = {"AMIHUD":0.15,"MAD_60D":0.14,"QTLD_60D":0.12,"REV_60D":0.11,"REV_20D":0.10,"MA_30D":0.09,"QTLU_60D":0.09,"SKEW":0.08,"ROC_120D":0.07,"BP":0.05}

def load(fname, sd, ed):
    ct, nd = len(cal), ed-sd
    arr = np.full((nd, len(stocks_dirs)), np.nan, dtype=np.float32)
    for i, d in enumerate(stocks_dirs):
        raw = np.fromfile(d/fname, dtype=np.float32)
        ss = ct-len(raw); ds = max(0,sd-ss); de = min(len(raw),ed-ss)
        a_s = max(0,ss-sd); a_e = a_s+(de-ds)
        if a_e>a_s: arr[a_s:a_e,i] = raw[ds:de]
    return pd.DataFrame(arr, index=dates[sd:ed], columns=stocks).replace(0,np.nan).ffill().bfill()

print("="*60); print("MARKET-NEUTRAL BACKTEST"); print("="*60)
print("[1] OOS data...", flush=True); t0=time.time()
c=load("close.day.bin",oos_sd,oos_ed); ret=c.pct_change()
v=load("volume.day.bin",oos_sd,oos_ed)
print(f"    {time.time()-t0:.0f}s", flush=True)

# Factors (same as alpha_model)
F={}
for d in [20,30,60]:
    rc,rv=c.rolling(d),v.rolling(d)
    F[f"REV_{d}D"]=c.shift(d)/c-1; F[f"MA_{d}D"]=rc.mean()/c
    F[f"QTLD_{d}D"]=rc.quantile(.2)/c; F[f"QTLU_{d}D"]=rc.quantile(.8)/c
    F[f"MAD_{d}D"]=(c.rolling(5).mean()-rc.mean())/(rc.mean()+1e-12)
F["ROC_120D"]=c/(c.shift(120)+1e-12)-1
F["AMIHUD"]=(ret.abs()/(c*v+1e-12)).rolling(20).mean()
F["SKEW"]=-ret.rolling(60).skew()
val=pd.read_parquet(FUND_DIR/"valuation_full_history.parquet")
val["cn"]=val["code"].str.replace(".","",regex=False); val["dt"]=pd.to_datetime(val["date"])
pb=val.pivot_table(values="pb_mrq",index="dt",columns="cn",aggfunc="last").reindex(c.index).ffill()
cs=sorted(set(stocks)&set(pb.columns)); F["BP"]=pd.DataFrame(np.nan,index=c.index,columns=stocks)
F["BP"][cs]=1.0/(pb[cs]+1e-12)

def zscore(df):
    mu=df.mean(axis=1,skipna=True); sg=df.std(axis=1,skipna=True)+1e-12
    return df.sub(mu,axis=0).div(sg,axis=0).clip(-3,3)

alpha=pd.DataFrame(0.0,index=c.index,columns=stocks)
for name in FACTORS:
    if name in F:
        s=zscore(F[name])
        if name in ["MAD_60D","ROC_120D"]: s=-s
        alpha=alpha.add(s*W.get(name,0.1),fill_value=0)

# Industry neutralization
ind=pd.read_parquet(FUND_DIR/"industry.parquet")
ind["cn"]=ind["code"].str.replace(".","",regex=False); ind["sec"]=ind["industry"].str[0].fillna("?")
sec_map=dict(zip(ind["cn"],ind["sec"]))
print("[2] Industry neutralization...", flush=True)
residual=pd.DataFrame(np.nan,index=alpha.index,columns=alpha.columns)
for di in range(alpha.shape[0]):
    row=alpha.iloc[di].dropna()
    if len(row)<100: continue
    secs=pd.Series({s:sec_map.get(s,"?") for s in row.index})
    vc=secs.value_counts(); valid=vc[vc>=5].index; mask=secs.isin(valid)
    if mask.sum()<50: continue
    X=pd.get_dummies(secs[mask],drop_first=True).values.astype(float); y=row[mask].values
    try:
        beta=np.linalg.lstsq(X,y,rcond=None)[0]; res=y-X@beta
        residual.iloc[di,[alpha.columns.get_loc(s) for s in row.index[mask]]]=res
    except: pass
alpha=residual

# Market-Neutral: Long top 20%, Short bottom 20%, dollar-neutral
print("[3] Backtest: dollar-neutral long-short...", flush=True)
N=20; rb=list(range(120,len(c)-21,N))
pnl=[]; daily_pnl_all=[]

for ri,rdi in enumerate(rb):
    scores=alpha.iloc[rdi].dropna()
    if len(scores)<300: continue
    nq=max(len(scores)//5, 50)
    long_s=scores.nlargest(nq).index.tolist()
    short_s=scores.nsmallest(nq).index.tolist()
    next_r=rb[ri+1] if ri+1<len(rb) else rdi+N
    if next_r>=len(c): break
    period=c.iloc[rdi:next_r+1]
    long_daily=period[long_s].pct_change().mean(axis=1).iloc[1:]
    short_daily=period[short_s].pct_change().mean(axis=1).iloc[1:]
    daily=(long_daily.values-short_daily.values)/2
    daily_pnl_all.extend(daily); pnl.append(np.sum(daily))

# Performance
pa=np.array(pnl); af=12; ann=np.mean(pa)*af; vol=np.std(pa)*np.sqrt(af)
sh=ann/max(vol,0.001); wr=(pa>0).mean(); cum=(1+pd.Series(pa)).cumprod()
mdd=(cum/cum.expanding().max()-1).min()

dp=np.array(daily_pnl_all); dy=252
d_ann=np.mean(dp)*dy; d_vol=np.std(dp)*np.sqrt(dy); d_sh=d_ann/max(d_vol,0.001)

# Rolling 3-month Sharpe
roll_sh=[]
for i in range(3,len(pa)):
    r3=np.mean(pa[i-3:i])*12/max(np.std(pa[i-3:i])*np.sqrt(12),0.001)
    roll_sh.append(r3)

print(f"\n{'='*60}")
print("MARKET-NEUTRAL (Dollar-Neutral Long/Short)")
print(f"{'='*60}")
print(f"  Months:           {len(pa):>6d}  ({len(dp):>5d} days)")
print(f"  Annual Return:    {ann:>8.1%}")
print(f"  Volatility:       {vol:>8.1%}")
print(f"  Sharpe Ratio:     {sh:>8.2f}")
print(f"  Max Drawdown:     {mdd:>8.1%}")
print(f"  Monthly Win Rate: {wr:>8.1%}")
print(f"  Cumulative:       {float(cum.iloc[-1]-1):>8.1%}")
print(f"")
print(f"  Daily Ann Return: {d_ann:>8.1%}")
print(f"  Daily Sharpe:     {d_sh:>8.2f}")

# Worst drawdown analysis
worst=np.argsort(pa)[:3]
print(f"\n  Worst 3 months:")
for idx in worst: print(f"    Month {idx+1}: {pa[idx]:+.1%}")
# Consecutive losses
consec=0; max_consec=0
for p in pa:
    if p<0: consec+=1; max_consec=max(max_consec,consec)
    else: consec=0
print(f"  Max consecutive losses: {max_consec}")

# Rolling Sharpe stability
if roll_sh:
    min_rs=np.min(roll_sh)
    print(f"  Min 3M rolling Sharpe: {min_rs:.2f}")

print(f"\n{'='*60}")
if sh>0.8: print("✓ Market-neutral alpha is robust")
elif sh>0.4: print("⚠ Decent, consider adding more factors")
else: print("✗ Alpha too weak")
print(f"{'='*60}")
