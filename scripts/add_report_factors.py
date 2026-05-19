#!/usr/bin/env python3
"""报告补充因子：因子交互 + 行业相对 + ROE"""
import time, numpy as np, pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OLD_QLIB = Path.home()/".qlib"/"qlib_data"/"cn_data"
FUND_DIR = PROJECT_ROOT/"data"/"fundamentals"

cal=pd.read_csv(OLD_QLIB/"calendars"/"day.txt",header=None)[0].values.astype(str)
dates=pd.to_datetime(pd.Series(cal),format="%Y-%m-%d")
train_sd=int((dates<pd.Timestamp("2010-01-01")).sum())
train_ed=int((dates<=pd.Timestamp("2018-12-31")).sum())
oos_sd=int((dates<pd.Timestamp("2021-01-01")).sum()); oos_ed=len(cal)

feat_dirs=sorted(d for d in (OLD_QLIB/"features").iterdir() if d.is_dir() and d.name[:2] in ("sh","sz"))
sdirs=[d for d in feat_dirs if not (d.name[2:].startswith("000") and d.name.startswith("sh")) and "399" not in d.name]
stocks=[d.name for d in sdirs]

def load_field(fname,sd,ed):
    ct,nd,n=len(cal),ed-sd,len(sdirs)
    arr=np.full((nd,n),np.nan,dtype=np.float32)
    for i,d in enumerate(sdirs):
        fp=d/f"{fname}.day.bin"
        if not fp.exists(): continue
        raw=np.fromfile(fp,dtype=np.float32)
        ss=ct-len(raw); ds=max(0,sd-ss); de=min(len(raw),ed-ss)
        a_s=max(0,ss-sd); a_e=a_s+(de-ds)
        if a_e>a_s: arr[a_s:a_e,i]=raw[ds:de]
    return arr

def to_df(arr,sd,ed):
    return pd.DataFrame(arr,index=dates[sd:ed],columns=stocks).replace(0,np.nan).ffill().bfill()

def calc_ic(factor_df,fwd_df):
    fr=factor_df.rank(axis=1); rr=fwd_df.rank(axis=1)
    nv=(fr.notna()&rr.notna()).sum(axis=1)
    ic=fr.corrwith(rr,axis=1)
    ic=ic[(nv>=30)&ic.notna()&~ic.isin([1.0,-1.0])]
    if len(ic)>=10:
        m,s=float(ic.mean()),float(ic.std())
        return {"ic_mean":round(m,4),"ic_std":round(s,4),
                "icir":round(m/s,4) if s>0 else None,"n":len(ic)}
    return None

def z(df):
    mu=df.mean(axis=1,skipna=True); sg=df.std(axis=1,skipna=True)+1e-12
    return df.sub(mu,axis=0).div(sg,axis=0)

print("="*60)
print("REPORT FACTORS: Interactions + Industry-Rel + ROE")
print("="*60)

# Load
print("[1] Loading...",flush=True); t0=time.time()
c=to_df(load_field("close",train_sd,train_ed),train_sd,train_ed)
v=to_df(load_field("volume",train_sd,train_ed),train_sd,train_ed)
ret=c.pct_change(); fwd=c.shift(-20)/c-1
print(f"    {time.time()-t0:.0f}s",flush=True)

# Core factors
print("[2] Core factors...",flush=True); t0=time.time()
F={}
for d in [20,60]:
    rc=c.rolling(d); rv=v.rolling(d)
    F[f"REV_{d}D"]=c.shift(d)/c-1; F[f"QTLD_{d}D"]=rc.quantile(.2)/c
    F[f"QTLU_{d}D"]=rc.quantile(.8)/c; F[f"MAD_{d}D"]=(c.rolling(5).mean()-rc.mean())/(rc.mean()+1e-12)
F["AMIHUD"]=(ret.abs()/(c*v+1e-12)).rolling(20).mean()
F["SKEW"]=-ret.rolling(60).skew()
# BP
val=pd.read_parquet(FUND_DIR/"valuation_full_history.parquet")
val["cn"]=val["code"].str.replace(".","",regex=False); val["dt"]=pd.to_datetime(val["date"])
pb=val.pivot_table(values="pb_mrq",index="dt",columns="cn",aggfunc="last").reindex(c.index).ffill()
cs=sorted(set(stocks)&set(pb.columns)); bp_df=pd.DataFrame(np.nan,index=c.index,columns=stocks)
bp_df[cs]=1.0/(pb[cs]+1e-12); F["BP"]=bp_df
# ROE
fin=pd.read_parquet(FUND_DIR/"financials_quarterly.parquet")
fin["cn"]=fin["code"].str.replace(".","",regex=False)
roe_df=pd.DataFrame(np.nan,index=c.index,columns=stocks)
qp=fin.pivot_table(values="roe",index=["year","quarter"],columns="cn",aggfunc="last")
for yi,(y,q) in enumerate([(2022,1),(2022,2),(2022,3),(2022,4),(2023,1),(2023,2),(2023,3),(2023,4)]):
    if (y,q) not in qp.index: continue
    vals=qp.loc[(y,q)]
    for s in stocks:
        if s in vals.index and not pd.isna(vals[s]):
            mask=c.index>=pd.Timestamp(f"{y}-{q*3:02d}-01")
            roe_df.loc[mask,s]=vals[s]
F["ROE"]=roe_df.ffill().bfill()
# Industry
ind=pd.read_parquet(FUND_DIR/"industry.parquet")
ind["cn"]=ind["code"].str.replace(".","",regex=False); ind["sec"]=ind["industry"].str[0].fillna("?")
sec_map=dict(zip(ind["cn"],ind["sec"]))
print(f"    {time.time()-t0:.0f}s",flush=True)

# ═══ Compute new factors ═══
print("[3] Computing...",flush=True)
new_factors={}

# Factor interactions
new_factors["BPxROE"]=z(F["BP"])*z(F["ROE"])
new_factors["AMIHUDxREV60"]=z(F["AMIHUD"])*z(F["REV_60D"])
new_factors["BPxQTLD"]=z(F["BP"])*z(F["QTLD_60D"])
new_factors["SKEWxMAD"]=z(F["SKEW"])*z(F["MAD_60D"])
new_factors["REV20xSKEW"]=z(F["REV_20D"])*z(F["SKEW"])

# Industry-relative
for name in ["REV_60D","AMIHUD","BP","SKEW","QTLD_60D"]:
    ir=pd.DataFrame(np.nan,index=c.index,columns=stocks)
    factor=F[name]
    for di in range(factor.shape[0]):
        row=factor.iloc[di].dropna()
        if len(row)<100: continue
        secs=pd.Series({s:sec_map.get(s,"?") for s in row.index})
        for sec in secs.unique():
            sec_stocks=secs[secs==sec].index
            if len(sec_stocks)<5: continue
            sec_median=row[sec_stocks].median()
            cols=[stocks.index(s) for s in sec_stocks if s in stocks]
            ir.iloc[di,cols]=row[sec_stocks].values-sec_median
    new_factors[f"{name}_IR"]=ir

# ═══ IC ═══
print(f"\n[4] Results...",flush=True)
print(f"{'Factor':20s} {'Train IC':>9s} {'ICIR':>7s}")
print(f"{'─'*20} {'─'*9} {'─'*7}")
results={}
for name in new_factors:
    t=calc_ic(new_factors[name],fwd)
    if t:
        results[name]=t
        print(f"  {name:18s} {t['ic_mean']:+9.4f} {t['icir']:+7.2f}")
    else:
        print(f"  {name:18s} {'no data':>16s}")

# Top performers if any
eff=[(k,v) for k,v in results.items() if abs(v["ic_mean"])>0.02]
if eff:
    eff.sort(key=lambda x: abs(x[1]["ic_mean"]),reverse=True)
    print(f"\n  Effective (|IC|>0.02): {len(eff)}")
    for name,r in eff:
        print(f"    {name:18s} IC={r['ic_mean']:+.4f} ICIR={r['icir']:+.2f}")
else:
    print(f"\n  No new factors pass |IC|>0.02 threshold")

print(f"\nDone.")
