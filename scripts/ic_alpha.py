#!/usr/bin/env python3
"""全量因子 IC 分析 — 生存基础因子 + Alpha 因子，Qlib 表达式引擎"""
import sys, json, time, numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__":
    from quant.factors.value_factors import VALUE_FACTORS
    from quant.factors.momentum_factors import MOMENTUM_FACTORS
    from quant.factors.quality_factors import QUALITY_FACTORS
    from quant.factors.alpha_factors import ALL_ALPHA_FACTORS

    BASE_KEEP = {
        "REV_20D", "REV_30D", "REV_60D", "REV_10D",
        "MA_20D", "MA_30D", "MA_60D",
        "QTLD_20D", "QTLD_30D", "QTLD_60D",
        "QTLU_20D", "QTLU_30D", "QTLU_60D",
        "SUMD_20D", "SUMD_30D", "SUMD_60D",
        "SUMN_10D", "SUMN_20D", "SUMN_30D", "SUMN_60D", "SUMN_5D",
        "RANK_20D", "RANK_30D", "RANK_60D",
        "MAX_20D", "MAX_30D", "MAX_60D",
        "VMA_30D", "VMA_60D",
        "VSTD_20D", "VSTD_30D", "VSTD_60D",
    }

    effective_base = {}
    for category, factors in [("value", VALUE_FACTORS), ("momentum", MOMENTUM_FACTORS), ("quality", QUALITY_FACTORS)]:
        for name, expr in factors.items():
            if name in BASE_KEEP:
                effective_base[f"{category}_{name}"] = expr

    alpha_factors = {f"alpha_{k}": v for k, v in ALL_ALPHA_FACTORS.items()}
    all_factors = {**effective_base, **alpha_factors}
    print(f"[1] {len(effective_base)} base + {len(alpha_factors)} alpha = {len(all_factors)} total")

    import qlib
    from qlib.config import C
    from qlib.constant import REG_CN
    C["kernels"] = 1
    qlib_dir = str(Path.home() / ".qlib" / "qlib_data" / "cn_data")
    qlib.init(provider_uri=qlib_dir, region=REG_CN)
    print(f"[2] Qlib: {qlib_dir}")

    from qlib.data import D
    instruments = D.instruments("all")
    start, end = "2010-01-01", "2020-09-25"

    exprs = ["Ref($close, -20) / $close - 1"] + list(all_factors.values())
    names = ["fwd_20d"] + list(all_factors.keys())

    print(f"[3] Loading {len(exprs)} features ({start} ~ {end})...")
    t0 = time.time()
    raw = D.features(instruments, exprs, start_time=start, end_time=end)
    raw.columns = names
    print(f"    {len(raw):,} rows ({time.time()-t0:.0f}s)")

    print("[4] Computing IC...")
    t0 = time.time()
    fwd = raw["fwd_20d"]
    results = {}

    for i, name in enumerate(list(all_factors.keys())):
        try:
            feat = raw[name]
            common = fwd.index.intersection(feat.dropna().index)
            if len(common) < 100:
                results[name] = {"status": "insufficient_data"}
                continue
            fp = feat.loc[common].unstack(level="instrument")
            rp = fwd.loc[common].unstack(level="instrument")
            fr = fp.rank(axis=1); rr = rp.rank(axis=1)
            nv = fr.notna() & rr.notna()
            ic = fr.corrwith(rr, axis=1)
            ic = ic[nv.sum(axis=1) >= 30]
            ic = ic[ic.notna() & ~ic.isin([1.0, -1.0])]
            if len(ic) < 10:
                results[name] = {"status": "insufficient_dates"}
                continue
            m, s = float(ic.mean()), float(ic.std())
            results[name] = {"ic_mean": round(m, 4), "ic_std": round(s, 4),
                             "icir": round(m/s, 4) if s > 0 else None,
                             "n_dates": len(ic), "status": "ok"}
        except Exception as e:
            results[name] = {"status": f"err: {str(e)[:60]}"}
        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(all_factors)}]", flush=True)
    print(f"    Done ({time.time()-t0:.0f}s)")

    print("\n=== Results ===")
    eff = [(k, v) for k, v in results.items() if v.get("status") == "ok" and abs(v["ic_mean"]) > 0.02]
    eff.sort(key=lambda x: abs(x[1]["ic_mean"]), reverse=True)
    weak = [(k, v) for k, v in results.items() if v.get("status") == "ok" and abs(v["ic_mean"]) <= 0.02]
    errs = [(k, v) for k, v in results.items() if v.get("status") != "ok"]

    print(f"Effective (|IC|>0.02): {len(eff)}/{len(results)}")
    for name, r in eff[:20]:
        print(f"  {name:35s} IC={r['ic_mean']:+7.4f} ICIR={r['icir']:+7.2f}")
    if len(eff) > 20:
        print(f"  ... and {len(eff)-20} more")
    print(f"Weak: {len(weak)}  Errors: {len(errs)}")

    output = {
        "timestamp": datetime.now().isoformat(),
        "data_source": qlib_dir, "date_range": f"{start} ~ {end}",
        "n_base": len(effective_base), "n_alpha": len(alpha_factors),
        "n_total": len(all_factors), "n_effective": len(eff),
        "n_weak": len(weak), "n_errors": len(errs),
        "threshold": 0.02,
        "all_results": results,
        "effective_factors": [k for k, _ in eff],
    }

    outdir = PROJECT_ROOT / "data" / "quant_signals"
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / f"{datetime.now().strftime('%Y-%m-%d')}_alpha_factor_report.json"
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {outfile} ({len(eff)} effective)")
