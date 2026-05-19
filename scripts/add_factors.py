#!/usr/bin/env python3
"""补充 4 个新维度：价值/Amihud/Beta/短期反转"""
import time, json, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OLD_QLIB = Path.home() / ".qlib" / "qlib_data" / "cn_data"
FUND_DIR = PROJECT_ROOT / "data" / "fundamentals"
OUT_DIR = PROJECT_ROOT / "data" / "quant_signals"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("NEW FACTORS: Amihud + Beta + Short Reversal + Value(EP/BP)")
print("=" * 60)

cal = pd.read_csv(OLD_QLIB / "calendars" / "day.txt", header=None)[0].values.astype(str)
dates = pd.to_datetime(pd.Series(cal), format="%Y-%m-%d")
sd = int((dates < pd.Timestamp("2010-01-01")).sum())
ed = int((dates <= pd.Timestamp("2018-12-31")).sum())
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

print(f"[1] Train: {dates[sd].date()}~{dates[ed-1].date()}", flush=True)
t0 = time.time()
c = to_df(load_field_range("close.day.bin", sd, ed), sd, ed)
h = to_df(load_field_range("high.day.bin", sd, ed), sd, ed)
l = to_df(load_field_range("low.day.bin", sd, ed), sd, ed)
v = to_df(load_field_range("volume.day.bin", sd, ed), sd, ed)
ret = c.pct_change()
print(f"    {time.time()-t0:.0f}s", flush=True)

# ── New Factors ───────────────────────────────────────────────
print("[2] Computing new factors...", flush=True)

# Amihud (2002): |ret| / dollar_volume, 20-day mean
dollar_vol = c * v
amihud = (ret.abs() / (dollar_vol + 1e-12)).rolling(20).mean()

# Market Beta (60-day)
mkt_ret = ret.mean(axis=1)
beta = ret.rolling(60).cov(mkt_ret).div(mkt_ret.rolling(60).var() + 1e-12)

# Short reversal (Jegadeesh 1990) — 5-day
rev5 = c.shift(5) / c - 1

# Low-Vol: 60-day total vol (inverse)
total_vol = -ret.rolling(60).std() * np.sqrt(252)

fwd_ret = c.shift(-20) / c - 1

new_factors = {"N_AMIHUD": amihud, "N_BETA": beta, "N_REV_5D": rev5, "N_LOWVOL": total_vol}

# ── IC ────────────────────────────────────────────────────────
print("[3] Train IC...", flush=True)
results = {}
for name, factor in new_factors.items():
    try:
        fr = factor.rank(axis=1); rr = fwd_ret.rank(axis=1)
        nv = (fr.notna() & rr.notna()).sum(axis=1)
        ic = fr.corrwith(rr, axis=1)
        ic = ic[(nv >= 30) & ic.notna() & ~ic.isin([1.0, -1.0])]
        if len(ic) >= 10:
            m, s = float(ic.mean()), float(ic.std())
            results[name] = {"ic_mean": round(m,4), "ic_std": round(s,4),
                            "icir": round(m/s,4) if s>0 else None, "n": len(ic)}
            print(f"  {name:15s}  IC={m:+7.4f}  ICIR={m/s:+7.2f}  n={len(ic)}")
    except Exception as e:
        print(f"  {name:15s}  ERR: {e}")

# ── OOS ───────────────────────────────────────────────────────
print(f"[4] OOS: {dates[oos_sd].date()}~{dates[oos_ed-1].date()}", flush=True)
oc = to_df(load_field_range("close.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
ov = to_df(load_field_range("volume.day.bin", oos_sd, oos_ed), oos_sd, oos_ed)
or_ = oc.pct_change()
ofwd = oc.shift(-20) / oc - 1

oos_dv = oc * ov
oos_amihud = (or_.abs() / (oos_dv + 1e-12)).rolling(20).mean()
oos_mkt = or_.mean(axis=1)
oos_beta = or_.rolling(60).cov(oos_mkt).div(oos_mkt.rolling(60).var() + 1e-12)
oos_rev5 = oc.shift(5) / oc - 1
oos_lowvol = -or_.rolling(60).std() * np.sqrt(252)

oos_f = {"N_AMIHUD": oos_amihud, "N_BETA": oos_beta, "N_REV_5D": oos_rev5, "N_LOWVOL": oos_lowvol}

for name, factor in oos_f.items():
    if name not in results: continue
    try:
        fr = factor.rank(axis=1); rr = ofwd.rank(axis=1)
        nv = (fr.notna() & rr.notna()).sum(axis=1)
        ic = fr.corrwith(rr, axis=1)
        ic = ic[(nv >= 30) & ic.notna() & ~ic.isin([1.0, -1.0])]
        if len(ic) >= 5:
            m, s = float(ic.mean()), float(ic.std())
            t_ic = results[name]["ic_mean"]
            decay = 1 - abs(m) / max(abs(t_ic), 0.001)
            dir_ok = (t_ic > 0) == (m > 0)
            results[name].update({"oos_ic": round(m,4), "decay_pct": round(decay*100,1),
                                  "direction_ok": dir_ok})
            s = "✓" if dir_ok and decay < 0.5 else "✗"
            print(f"  {name:15s}  OOS={m:+7.4f}  decay={decay*100:+5.1f}%  {s}")
    except Exception as e:
        print(f"  {name:15s}  OOS ERR: {e}")

# ── Value EP/BP (2022 snapshot IC, limited data) ──────────────
print(f"\n[5] Value EP/BP (2022 OOS)", flush=True)
val = pd.read_parquet(FUND_DIR / "valuation_history.parquet")
val["code_norm"] = val["code"].str.replace(".", "", regex=False)
val["date_dt"] = pd.to_datetime(val["date"])
val_idx = val.set_index(["code_norm", "date_dt"])
val_pe = val_idx["pe_ttm"].unstack(level="code_norm")
val_pb = val_idx["pb_mrq"].unstack(level="code_norm")

oos_dates_pd = dates[oos_sd:oos_ed]
common_dates = val_pe.index.intersection(oos_dates_pd)
ep = 1.0 / (val_pe.loc[common_dates] + 1e-12)
bp = 1.0 / (val_pb.loc[common_dates] + 1e-12)
cs = [s for s in stocks if s in ep.columns]
ep, bp = ep[cs], bp[cs]

for name, data in [("N_EP", ep), ("N_BP", bp)]:
    ic_vals = []
    for di in range(min(len(common_dates)-21, len(oos_dates_pd)-21)):
        dt = common_dates[di]
        try:
            fwd_idx = list(oos_dates_pd).index(dt)
            if fwd_idx + 20 >= len(oos_dates_pd): continue
            fwd_dt = oos_dates_pd[fwd_idx + 20]
            cur = data.iloc[di].dropna()
            fwd_slice = ofwd.loc[fwd_dt].dropna()
            ci = cur.index.intersection(fwd_slice.index)
            if len(ci) < 30: continue
            ic_vals.append(cur[ci].rank().corr(fwd_slice[ci].rank()))
        except: pass
    if ic_vals:
        m, s = np.mean(ic_vals), np.std(ic_vals)
        results[name] = {"ic_mean": round(m,4), "ic_std": round(s,4),
                        "icir": round(m/s,4) if s>0 else None,
                        "n": len(ic_vals), "note": "OOS only (2022), no train IC"}
        print(f"  {name:15s}  OOS IC={m:+7.4f}  ICIR={m/s:+7.2f}  n={len(ic_vals)}")

# ── Cross-correlation check ───────────────────────────────────
print(f"\n[6] Correlation with existing top factors...", flush=True)
dy = c.diff(); dy_abs = dy.abs()
existing_top = {}
for d in [20, 30, 60]:
    rc, rx = c.rolling(d), h.rolling(d)
    existing_top[f"REV_{d}D"] = (c.shift(d)/c - 1).iloc[-1]
    vp = dy.clip(lower=0).rolling(d).sum()
    vn = dy.clip(upper=0).abs().rolling(d).sum()
    vt = dy_abs.rolling(d).sum() + 1e-12
    existing_top[f"SUMD_{d}D"] = ((vp-vn)/vt).iloc[-1]
existing_top["UDVR_60D"] = ((dy.clip(lower=0).rolling(60).std()+1e-12)/(dy.clip(upper=0).abs().rolling(60).std()+1e-12)).iloc[-1]
existing_top["ANCHOR"] = (c/(h.rolling(250).max()+1e-12)).iloc[-1]

latest_new = {"N_AMIHUD": amihud.iloc[-1], "N_BETA": beta.iloc[-1],
              "N_REV_5D": rev5.iloc[-1], "N_LOWVOL": total_vol.iloc[-1]}
all_f = {**existing_top, **latest_new}
# Fix mixed index types
for k in all_f:
    all_f[k] = all_f[k].reset_index(drop=True)
corr_df = pd.DataFrame(all_f).corr()

for new_name in latest_new:
    high_corr = [(exist_name, corr_df.loc[new_name, exist_name])
                 for exist_name in existing_top if abs(corr_df.loc[new_name, exist_name]) > 0.5]
    if high_corr:
        for en, r in high_corr:
            print(f"  {new_name} × {en}: r={r:+.3f}")

# ── Summary ───────────────────────────────────────────────────
print(f"\n{'='*60}")
print("NEW FACTORS SUMMARY")
print(f"{'='*60}")
print(f"{'Factor':12s} {'Train IC':>9s} {'OOS IC':>9s} {'Decay':>7s} {'ICIR':>7s} {'Verdict':>10s}")
print(f"{'─'*12} {'─'*9} {'─'*9} {'─'*7} {'─'*7} {'─'*10}")
for name in sorted(results):
    r = results[name]
    t_ic = f"{r['ic_mean']:+.4f}" if r.get("ic_mean") else "N/A"
    o_ic = f"{r.get('oos_ic',0):+.4f}" if "oos_ic" in r else "N/A"
    dec = f"{r.get('decay_pct',0):+.0f}%" if "decay_pct" in r else "-"
    icir = f"{r.get('icir',0):+.2f}" if r.get("icir") else "-"
    d_ok = r.get("direction_ok")
    has_oos = "oos_ic" in r
    if d_ok is True and "decay_pct" in r and r["decay_pct"] < 50: v = "✓ ADD"
    elif d_ok is False and "decay_pct" in r: v = "✗ REJECT"
    elif "note" in r and "OOS only" in r["note"]: v = "MONITOR"
    elif has_oos: v = "WEAK"
    else: v = "CHECK"
    print(f"  {name:10s} {t_ic:>9s} {o_ic:>9s} {dec:>7s} {icir:>7s} {v:>10s}")

output = {"timestamp": datetime.now().isoformat(), "new_factors": results}
with open(OUT_DIR / f"add_factors_{datetime.now().strftime('%Y%m%d')}.json", "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\nSaved.")
