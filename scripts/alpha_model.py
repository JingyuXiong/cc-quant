#!/usr/bin/env python3
"""Alpha 模型：10因子 IC_IR 加权组合 + 月度分层回测"""
import time, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OLD_QLIB = Path.home() / ".qlib" / "qlib_data" / "cn_data"
FUND_DIR = PROJECT_ROOT / "data" / "fundamentals"
OUT_DIR = PROJECT_ROOT / "data" / "quant_signals"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FACTORS = ["MAD_60D","AMIHUD","SKEW","BP","ROC_120D","QTLD_60D",
           "REV_20D","QTLU_60D","MA_30D","REV_60D"]
# IC_IR based weights (normalized)
W = {"AMIHUD":0.15,"MAD_60D":0.14,"QTLD_60D":0.12,"REV_60D":0.11,
     "REV_20D":0.10,"MA_30D":0.09,"QTLU_60D":0.09,"SKEW":0.08,
     "ROC_120D":0.07,"BP":0.05}

cal = pd.read_csv(OLD_QLIB/"calendars"/"day.txt", header=None)[0].values.astype(str)
dates = pd.to_datetime(pd.Series(cal), format="%Y-%m-%d")
oos_sd = int((dates<pd.Timestamp("2021-01-01")).sum()); oos_ed = len(cal)
feat_dirs = sorted(d for d in (OLD_QLIB/"features").iterdir() if d.is_dir() and d.name[:2] in ("sh","sz"))
stocks_dirs = [d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
stocks = [d.name for d in stocks_dirs]

def load(fname, sd, ed):
    ct, nd = len(cal), ed-sd
    arr = np.full((nd, len(stocks_dirs)), np.nan, dtype=np.float32)
    for i, d in enumerate(stocks_dirs):
        raw = np.fromfile(d/fname, dtype=np.float32)
        ss = ct-len(raw); ds=max(0,sd-ss); de=min(len(raw),ed-ss)
        a_s=max(0,ss-sd); a_e=a_s+(de-ds)
        if a_e>a_s: arr[a_s:a_e,i] = raw[ds:de]
    return pd.DataFrame(arr, index=dates[sd:ed], columns=stocks).replace(0,np.nan).ffill().bfill()

print("="*60); print("ALPHA MODEL: Monthly Top-50 Backtest"); print("="*60)
print(f"[1] OOS {dates[oos_sd].date()}~{dates[oos_ed-1].date()}", flush=True)
t0=time.time()
c=load("close.day.bin",oos_sd,oos_ed); h=load("high.day.bin",oos_sd,oos_ed)
l=load("low.day.bin",oos_sd,oos_ed); v=load("volume.day.bin",oos_sd,oos_ed)
ret=c.pct_change(); print(f"    {time.time()-t0:.0f}s", flush=True)

# Factors
print("[2] Factors...", flush=True)
F={}
for d in [20,30,60]:
    rc,rv=c.rolling(d),v.rolling(d)
    F[f"REV_{d}D"]=c.shift(d)/c-1; F[f"MA_{d}D"]=rc.mean()/c
    F[f"QTLD_{d}D"]=rc.quantile(.2)/c; F[f"QTLU_{d}D"]=rc.quantile(.8)/c
    F[f"MAD_{d}D"]=(c.rolling(5).mean()-rc.mean())/(rc.mean()+1e-12)
F["ROC_120D"]=c/(c.shift(120)+1e-12)-1
F["AMIHUD"]=(ret.abs()/(c*v+1e-12)).rolling(20).mean()
F["SKEW"]=-ret.rolling(60).skew()
# BP
val=pd.read_parquet(FUND_DIR/"valuation_full_history.parquet")
val["cn"]=val["code"].str.replace(".","",regex=False); val["dt"]=pd.to_datetime(val["date"])
pb=val.pivot_table(values="pb_mrq",index="dt",columns="cn",aggfunc="last").reindex(c.index).ffill()
cs=sorted(set(stocks)&set(pb.columns))
F["BP"]=pd.DataFrame(np.nan,index=c.index,columns=stocks)
F["BP"][cs]=1.0/(pb[cs]+1e-12)

# Standardize + Combine
print("[3] Alpha scores...", flush=True)
def zscore(df):
    mu=df.mean(axis=1,skipna=True); sg=df.std(axis=1,skipna=True)+1e-12
    return df.sub(mu,axis=0).div(sg,axis=0).clip(-3,3)

alpha_raw=pd.DataFrame(0.0,index=c.index,columns=stocks)
for name in FACTORS:
    if name in F:
        s=zscore(F[name])
        if name in ["MAD_60D","ROC_120D"]: s=-s
        alpha_raw=alpha_raw.add(s*W.get(name,0.1),fill_value=0)

# Industry neutralization
print("[3b] Industry neutralization...", flush=True)
ind=pd.read_parquet(FUND_DIR/"industry.parquet")
ind["cn"]=ind["code"].str.replace(".","",regex=False); ind["sec"]=ind["industry"].str[0].fillna("?")
sec_map=dict(zip(ind["cn"],ind["sec"]))

def industry_neutralize(factor_df):
    residual=pd.DataFrame(np.nan,index=factor_df.index,columns=factor_df.columns)
    for di in range(factor_df.shape[0]):
        row=factor_df.iloc[di].dropna()
        if len(row)<100: continue
        secs=pd.Series({s:sec_map.get(s,"?") for s in row.index})
        vc=secs.value_counts(); valid=vc[vc>=5].index
        mask=secs.isin(valid)
        if mask.sum()<50: continue
        X=pd.get_dummies(secs[mask],drop_first=True).values.astype(float)
        y=row[mask].values
        try:
            beta=np.linalg.lstsq(X,y,rcond=None)[0]; res=y-X@beta
            residual.iloc[di,[factor_df.columns.get_loc(s) for s in row.index[mask]]]=res
        except: pass
    return residual

alpha=industry_neutralize(alpha_raw)

# Backtest: Long-Short Q1 vs Q5 (pure alpha isolation)
print("[4] Backtest: Long-Short Quintile...", flush=True)
N=20; rb=list(range(120,len(c)-21,N))
long_ret,short_ret,bm_ret=[],[],[]
for ri,rdi in enumerate(rb):
    scores=alpha.iloc[rdi].dropna()
    if len(scores)<300: continue
    nq=len(scores)//5
    long=scores.nlargest(nq).index.tolist()
    short=scores.nsmallest(nq).index.tolist()
    next_r=rb[ri+1] if ri+1<len(rb) else rdi+N
    if next_r>=len(c): break
    lr=(c[long].iloc[next_r]/c[long].iloc[rdi]-1).mean()
    sr=(c[short].iloc[next_r]/c[short].iloc[rdi]-1).mean()
    br=(c.iloc[next_r]/c.iloc[rdi]-1).mean()
    long_ret.append(lr); short_ret.append(sr); bm_ret.append(br)

pa=np.array(long_ret); sa=np.array(short_ret); ba=np.array(bm_ret)
ls=pa-sa; ex=pa-ba; n=len(pa); af=12

n=len(pa); af=12; ls=np.array(long_ret)-np.array(short_ret)
pa_=np.mean(pa)*af; sa_=np.mean(sa)*af; ls_=np.mean(ls)*af; ba_=np.mean(ba)*af
pv=np.std(pa)*np.sqrt(af); lsv=np.std(ls)*np.sqrt(af)
ls_sh=ls_/max(lsv,0.001); wr_ls=(ls>0).mean()
cum=(1+pd.Series(pa)).cumprod(); bench_cum=(1+pd.Series(ba)).cumprod(); ls_cum=(1+pd.Series(ls)).cumprod()

print(f"\n{'='*60}"); print("BACKTEST: Long-Short Quintile")
print(f"{'='*60}")
print(f"  {'':20s} {'Long':>10s} {'Short':>10s} {'L-S':>10s}")
print(f"  {'Ann Return':20s} {pa_:>9.1%} {sa_:>9.1%} {ls_:>9.1%}")
print(f"  {'Volatility':20s} {pv:>9.1%} {'':>10s} {lsv:>9.1%}")
print(f"  {'L-S Sharpe':20s} {'':>10s} {'':>10s} {ls_sh:>9.2f}")
print(f"  {'Cumul Return':20s} {float(cum.iloc[-1]-1):>9.1%} {'':>10s} {float(ls_cum.iloc[-1]-1):>9.1%}")
print(f"  {'Win Rate':20s} {(pa>ba).mean():>9.1%} {'':>10s} {wr_ls:>9.1%}")

# IC
ic_vals=[]
for rdi in rb:
    s=alpha.iloc[rdi].dropna().rank()
    fr=c.shift(-20).iloc[rdi]/c.iloc[rdi]-1; fr=fr.dropna().rank()
    ci=s.index.intersection(fr.index)
    if len(ci)>=30: ic_vals.append(s[ci].corr(fr[ci]))
if ic_vals:
    mi,sdi=np.mean(ic_vals),np.std(ic_vals)
    print(f"\n  Composite IC:  {mi:>8.4f}  ICIR: {mi/max(sdi,0.001):.2f}")

print(f"\n{'='*60}")
if ls_sh>0.5: print("✓ Long-Short alpha viable")
elif ls_sh>0.2: print("⚠ Alpha exists but weak")
else: print("✗ Alpha not sufficient")
print(f"{'='*60}")
