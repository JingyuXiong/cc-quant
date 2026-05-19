#!/usr/bin/env python3
"""全量因子：量价+基本面+学术，IC+OOS+去重"""
import time, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OLD_QLIB = Path.home()/".qlib"/"qlib_data"/"cn_data"
FUND_DIR = PROJECT_ROOT/"data"/"fundamentals"
OUT_DIR = PROJECT_ROOT/"data"/"quant_signals"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

print("="*60)
print("ALL FACTORS FINAL")
print("="*60)

# ── TRAIN ──
print(f"[1] Train {dates[train_sd].date()}~{dates[train_ed-1].date()}",flush=True)
t0=time.time()
c=to_df(load_field("close",train_sd,train_ed),train_sd,train_ed)
h=to_df(load_field("high",train_sd,train_ed),train_sd,train_ed)
l=to_df(load_field("low",train_sd,train_ed),train_sd,train_ed)
v=to_df(load_field("volume",train_sd,train_ed),train_sd,train_ed)
ret=c.pct_change(); dy=c.diff(); dy_abs=dy.abs(); mkt=ret.mean(axis=1)
fwd=c.shift(-20)/c-1
print(f"    {time.time()-t0:.0f}s",flush=True)

# Load fundamental data
val=pd.read_parquet(FUND_DIR/"valuation_full_history.parquet")
val["cn"]=val["code"].str.replace(".","",regex=False); val["dt"]=pd.to_datetime(val["date"])
fin=pd.read_parquet(FUND_DIR/"financials_quarterly.parquet")
fin["cn"]=fin["code"].str.replace(".","",regex=False)
shares=fin.groupby("cn")["total_shares"].last()

# ── All factors ──
print("[2] Computing factors...",flush=True)
t0=time.time()
F={}
for d in [5,10,20,30,60,120,240]:
    rc=c.rolling(d); rx=h.rolling(d); rm=l.rolling(d); rv=v.rolling(d)
    if d<=60:
        F[f"REV_{d}D"]=c.shift(d)/c-1; F[f"MA_{d}D"]=rc.mean()/c
        F[f"QTLD_{d}D"]=rc.quantile(.2)/c; F[f"QTLU_{d}D"]=rc.quantile(.8)/c
        F[f"MAX_{d}D"]=rx.max()/c; F[f"MIN_{d}D"]=rm.min()/c
        vp=dy.clip(lower=0).rolling(d).sum(); vn=dy.clip(upper=0).abs().rolling(d).sum()
        vt=dy_abs.rolling(d).sum()+1e-12
        F[f"SUMD_{d}D"]=(vp-vn)/vt; F[f"SUMN_{d}D"]=vn/vt
        F[f"TO_{d}D"]=v/(rv.mean()+1e-12)
        F[f"VMA_{d}D"]=rv.mean()/(v+1e-12); F[f"VSTD_{d}D"]=rv.std()/(v+1e-12)
        F[f"TREND_{d}D"]=(c-c.shift(d))/(dy_abs.rolling(d).sum()+1e-12)
        F[f"VOL_{d}D"]=rc.std()/(rc.mean()+1e-12)
        F[f"CUP_{d}D"]=(dy>0).rolling(d).sum()/d
    if d>=10: F[f"MOM_{d}D"]=c/(c.shift(d)+1e-12)-1
for d in [20,60]:
    F[f"MAD_{d}D"]=(c.rolling(5).mean()-c.rolling(d).mean())/(c.rolling(d).mean()+1e-12)
    F[f"UDVR_{d}D"]=(dy.clip(lower=0).rolling(d).std()+1e-12)/(dy.clip(upper=0).abs().rolling(d).std()+1e-12)
    F[f"SHRP_{d}D"]=(c/(c.shift(d)+1e-12)-1)/(ret.rolling(d).std()*15.87+1e-12)
for d in [6,12,14,24]:
    F[f"RSI_{d}D"]=dy.clip(lower=0).rolling(d).sum()/(dy_abs.rolling(d).sum()+1e-12)

# Academic
F["AMIHUD"]=(ret.abs()/(c*v+1e-12)).rolling(20).mean()
F["IDIOVOL"]=-(ret.sub((ret.rolling(60).cov(mkt).div(mkt.rolling(60).var()+1e-12,axis=0)).mul(mkt,axis=0))).rolling(60).std()*np.sqrt(252)
F["SKEW"]=-ret.rolling(60).skew()
F["MAXDD"]=c/(h.rolling(60).max()+1e-12)-1
F["ANCHOR"]=c/(h.rolling(250).max()+1e-12)
F["REV_1M"]=-(c/(c.shift(20)+1e-12)-1)
F["GAP"]=-(c/(c.shift(1)+1e-12)-1)

# Value: PE/PB/PS/PCF
for field,name in [("pe_ttm","EP"),("pb_mrq","BP"),("ps_ttm","SP"),("pcf_ttm","CFP")]:
    pv=val.pivot_table(values=field,index="dt",columns="cn",aggfunc="last").reindex(c.index).ffill()
    cs=sorted(set(stocks)&set(pv.columns)); bf=pd.DataFrame(np.nan,index=c.index,columns=stocks)
    bf[cs]=1.0/(pv[cs]+1e-12); F[name]=bf

# Size
sz=pd.DataFrame(np.nan,index=c.index,columns=stocks)
for s in stocks:
    if s in shares.index:
        try: sz[s]=-np.log(float(shares[s])*c[s]+1e-12)
        except: pass
F["SIZE"]=sz

# Quality: forward-fill
for field in ["roe","gross_margin","net_margin"]:
    nm=field.upper().replace("GROSS_MARGIN","GM").replace("NET_MARGIN","NM")
    qp=fin.pivot_table(values=field,index=["year","quarter"],columns="cn",aggfunc="last")
    qd=pd.DataFrame(np.nan,index=c.index,columns=stocks)
    ALL_Q = [(y,q) for y in range(2010,2024) for q in range(1,5)]
    for yi,(y,q) in enumerate(ALL_Q):
        if (y,q) not in qp.index: continue
        vals=qp.loc[(y,q)]
        for s in stocks:
            if s in vals.index and not pd.isna(vals[s]):
                mask=c.index>=pd.Timestamp(f"{y}-{q*3:02d}-01")
                qd.loc[mask,s]=vals[s]
    F[nm]=qd

# Revenue growth
rev=fin.pivot_table(values="revenue",index=["year","quarter"],columns="cn",aggfunc="last")
rg=pd.DataFrame(np.nan,index=c.index,columns=stocks)
for yi,(y,q) in enumerate([(2022,1),(2022,2),(2022,3),(2022,4),(2023,1),(2023,2),(2023,3),(2023,4)]):
    if yi<4:
        if (y,q) in rev.index and (y-1,q) in rev.index:
            growth=rev.loc[(y,q)]/(rev.loc[(y-1,q)]+1e-12)-1
            for s in stocks:
                if s in growth.index and not pd.isna(growth[s]):
                    mask=c.index>=pd.Timestamp(f"{y}-{q*3:02d}-01")
                    rg.loc[mask,s]=growth[s]
F["REV_GROW"]=rg

print(f"    {len(F)} factors ({time.time()-t0:.0f}s)",flush=True)

# ── Train IC ──
print("[3] Train IC...",flush=True)
t0=time.time()
ic_all={}
for name,factor in F.items():
    try:
        fr=factor.rank(axis=1); rr=fwd.rank(axis=1)
        nv=(fr.notna()&rr.notna()).sum(axis=1)
        ic=fr.corrwith(rr,axis=1)
        ic=ic[(nv>=30)&ic.notna()&~ic.isin([1.0,-1.0])]
        if len(ic)>=10:
            m,s=float(ic.mean()),float(ic.std())
            ic_all[name]={"ic_mean":round(m,4),"ic_std":round(s,4),
                         "icir":round(m/s,4) if s>0 else None}
    except: pass
eff={k:v for k,v in ic_all.items() if abs(v["ic_mean"])>0.02}
print(f"    {len(eff)}/{len(F)} effective ({time.time()-t0:.0f}s)",flush=True)

# ── OOS ──
print(f"[4] OOS {dates[oos_sd].date()}~{dates[oos_ed-1].date()}",flush=True)
oc=to_df(load_field("close",oos_sd,oos_ed),oos_sd,oos_ed)
oh=to_df(load_field("high",oos_sd,oos_ed),oos_sd,oos_ed)
ol=to_df(load_field("low",oos_sd,oos_ed),oos_sd,oos_ed)
ov=to_df(load_field("volume",oos_sd,oos_ed),oos_sd,oos_ed)
or_=oc.pct_change(); ody=oc.diff(); ody_abs=ody.abs(); omkt=or_.mean(axis=1)
ofwd=oc.shift(-20)/oc-1

# Compute OOS factors (same formula, different data)
O={}
for d in [5,10,20,30,60,120,240]:
    rc=oc.rolling(d); rx=oh.rolling(d); rm=ol.rolling(d); rv=ov.rolling(d)
    if d<=60:
        O[f"REV_{d}D"]=oc.shift(d)/oc-1; O[f"MA_{d}D"]=rc.mean()/oc
        O[f"QTLD_{d}D"]=rc.quantile(.2)/oc; O[f"QTLU_{d}D"]=rc.quantile(.8)/oc
        O[f"MAX_{d}D"]=rx.max()/oc; O[f"MIN_{d}D"]=rm.min()/oc
        vp=ody.clip(lower=0).rolling(d).sum(); vn=ody.clip(upper=0).abs().rolling(d).sum()
        vt=ody_abs.rolling(d).sum()+1e-12
        O[f"SUMD_{d}D"]=(vp-vn)/vt; O[f"SUMN_{d}D"]=vn/vt
        O[f"TO_{d}D"]=ov/(rv.mean()+1e-12)
        O[f"VMA_{d}D"]=rv.mean()/(ov+1e-12); O[f"VSTD_{d}D"]=rv.std()/(ov+1e-12)
        O[f"TREND_{d}D"]=(oc-oc.shift(d))/(ody_abs.rolling(d).sum()+1e-12)
        O[f"VOL_{d}D"]=rc.std()/(rc.mean()+1e-12)
        O[f"CUP_{d}D"]=(ody>0).rolling(d).sum()/d
    if d>=10: O[f"MOM_{d}D"]=oc/(oc.shift(d)+1e-12)-1
for d in [20,60]:
    O[f"MAD_{d}D"]=(oc.rolling(5).mean()-oc.rolling(d).mean())/(oc.rolling(d).mean()+1e-12)
    O[f"UDVR_{d}D"]=(ody.clip(lower=0).rolling(d).std()+1e-12)/(ody.clip(upper=0).abs().rolling(d).std()+1e-12)
    O[f"SHRP_{d}D"]=(oc/(oc.shift(d)+1e-12)-1)/(or_.rolling(d).std()*15.87+1e-12)
for d in [6,12,14,24]:
    O[f"RSI_{d}D"]=ody.clip(lower=0).rolling(d).sum()/(ody_abs.rolling(d).sum()+1e-12)
O["AMIHUD"]=(or_.abs()/(oc*ov+1e-12)).rolling(20).mean()
O["IDIOVOL"]=-(or_.sub((or_.rolling(60).cov(omkt).div(omkt.rolling(60).var()+1e-12,axis=0)).mul(omkt,axis=0))).rolling(60).std()*np.sqrt(252)
O["SKEW"]=-or_.rolling(60).skew(); O["MAXDD"]=oc/(oh.rolling(60).max()+1e-12)-1
O["ANCHOR"]=oc/(oh.rolling(250).max()+1e-12); O["REV_1M"]=-(oc/(oc.shift(20)+1e-12)-1)
O["GAP"]=-(oc/(oc.shift(1)+1e-12)-1)
for field,name in [("pe_ttm","EP"),("pb_mrq","BP"),("ps_ttm","SP"),("pcf_ttm","CFP")]:
    pv=val.pivot_table(values=field,index="dt",columns="cn",aggfunc="last").reindex(oc.index).ffill()
    cs=sorted(set(stocks)&set(pv.columns)); bf=pd.DataFrame(np.nan,index=oc.index,columns=stocks)
    bf[cs]=1.0/(pv[cs]+1e-12); O[name]=bf
oos_sz=pd.DataFrame(np.nan,index=oc.index,columns=stocks)
for s in stocks:
    if s in shares.index:
        try: oos_sz[s]=-np.log(float(shares[s])*oc[s]+1e-12)
        except: pass
O["SIZE"]=oos_sz; O["REV_GROW"]=rg.reindex(oc.index).ffill()
for field in ["roe","gross_margin","net_margin"]:
    nm=field.upper().replace("GROSS_MARGIN","GM").replace("NET_MARGIN","NM")
    qp=fin.pivot_table(values=field,index=["year","quarter"],columns="cn",aggfunc="last")
    qd=pd.DataFrame(np.nan,index=oc.index,columns=stocks)
    ALL_Q = [(y,q) for y in range(2010,2024) for q in range(1,5)]
    for yi,(y,q) in enumerate(ALL_Q):
        if (y,q) not in qp.index: continue
        vals=qp.loc[(y,q)]
        for s in stocks:
            if s in vals.index and not pd.isna(vals[s]):
                mask=oc.index>=pd.Timestamp(f"{y}-{q*3:02d}-01")
                qd.loc[mask,s]=vals[s]
    O[nm]=qd

# OOS IC
print("[5] OOS IC...",flush=True)
oos_results={}
for name in eff:
    if name not in O: continue
    try:
        fr=O[name].rank(axis=1); rr=ofwd.rank(axis=1)
        nv=(fr.notna()&rr.notna()).sum(axis=1)
        ic=fr.corrwith(rr,axis=1)
        ic=ic[(nv>=30)&ic.notna()&~ic.isin([1.0,-1.0])]
        if len(ic)>=5:
            m,s=float(ic.mean()),float(ic.std())
            t_ic=eff[name]["ic_mean"]; decay=1-abs(m)/max(abs(t_ic),0.001)
            dir_ok=(t_ic>0)==(m>0)
            oos_results[name]={"ic_mean":round(m,4),"train_ic":t_ic,
                "decay_pct":round(decay*100,1),"direction_ok":dir_ok}
    except: pass
passed={k:v for k,v in oos_results.items() if v.get("direction_ok") and v.get("decay_pct",100)<50}
print(f"    {len(passed)}/{len(eff)} passed OOS",flush=True)

# ── Dedup ──
print("[6] Dedup...",flush=True)
pnames=list(passed.keys())
ic_series={}
for name in pnames:
    try:
        fr=F[name].rank(axis=1); rr=fwd.rank(axis=1)
        nv=(fr.notna()&rr.notna()).sum(axis=1)
        ic=fr.corrwith(rr,axis=1)
        ic=ic[(nv>=30)&ic.notna()&~ic.isin([1.0,-1.0])]
        if len(ic)>100: ic_series[name]=ic
    except: pass
ic_df=pd.DataFrame(ic_series).dropna()
pnames=list(ic_df.columns)
pcorr=ic_df.corr().values; dist_f=1-np.abs(pcorr)
np.fill_diagonal(dist_f,0); dist_f=(dist_f+dist_f.T)/2
try:
    Z=linkage(squareform(dist_f),method="ward"); lbls=fcluster(Z,0.25,criterion="distance")
except:
    lbls=np.arange(1,len(pnames)+1)
clusters=defaultdict(list)
for i,name in enumerate(pnames): clusters[int(lbls[i])].append(name)
final=[max(m,key=lambda x: abs(passed[x]["ic_mean"])) for m in clusters.values()]
final.sort(key=lambda x: abs(passed[x]["ic_mean"]),reverse=True)

# ── Report ──
cats={"反转":["REV","MOM","MA","QTL","MAD","SHRP","REV_1M","GAP"],
      "价格方向":["SUMD","SUMN","TREND"],"波动率":["UDVR","VOL","IDIOVOL","MAXDD"],
      "成交量":["VMA","VSTD","TO","CUP"],"流动性":["AMIHUD"],
      "尾部风险":["SKEW","MAX"],"锚定":["ANCHOR"],
      "价值":["EP","BP","SP","CFP"],"规模":["SIZE"],
      "质量":["ROE","GM","NM","REV_GROW"]}
cat_count={}
print(f"\n{'='*60}"); print("FINAL RESULTS"); print(f"{'='*60}")
print(f"All: {len(F)} | Train eff: {len(eff)} | OOS OK: {len(passed)} | Final: {len(final)}")
for cat,tags in cats.items():
    mbs=[f for f in final if any(t in f for t in tags)]
    cat_count[cat]=len(mbs)
    if mbs: print(f"  {cat} ({len(mbs)}): {', '.join(mbs[:4])}{'...' if len(mbs)>4 else ''}")
n_logics=sum(1 for v in cat_count.values() if v>0)
print(f"\n  Logics: {n_logics} | Reversal: {cat_count.get('反转',0)/max(len(final),1):.0%}")
if n_logics>=5 and cat_count.get('反转',0)/max(len(final),1)<0.5:
    print("✓ Diversified")
else:
    print("⚠ Still concentrated")

print(f"\nTOP 15:")
for i,name in enumerate(final[:15]):
    r=passed.get(name,{})
    print(f"  {i+1:2d}. {name:12s} tr={r.get('train_ic',0):+7.4f} OOS={r.get('ic_mean',0):+7.4f} dec={r.get('decay_pct',0):+5.0f}%")
