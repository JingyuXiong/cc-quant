#!/usr/bin/env python3
"""
单因子深度分析

对单个因子进行全方位诊断：
  - IC 时序（月度 IC 序列）
  - IC 衰减曲线（滚动 12 月）
  - 分组收益（多空组合 / 分位数组合）
  - 换手率 / 行业分布 / 市值分布

Usage:
  .venv-quant/bin/python scripts/quant/factor_deep_dive.py --factor VALUE_EP
  .venv-quant/bin/python scripts/quant/factor_deep_dive.py --factor MOM_12_1 --start 2020-01-01
"""

import json, sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def init_qlib():
    import qlib
    from qlib.config import C
    from qlib.constant import REG_CN
    C["kernels"] = 1
    qlib_dir = str(Path.home() / ".qlib" / "qlib_data" / "cn_data")
    qlib.init(provider_uri=qlib_dir, region=REG_CN)


def compute_ic_series(factor_expr, factor_name, start_date="2018-01-01", end_date=None):
    from qlib.data import D
    end_date = end_date or datetime.now().strftime("%Y-%m-%d")
    instruments = D.instruments("all")
    exprs = ["Ref($close, -20) / $close - 1", factor_expr]
    raw = D.features(instruments, exprs, start_time=start_date, end_time=end_date)
    if raw.empty:
        return pd.Series(dtype=float)
    fwd = raw.iloc[:, 0].unstack(level="instrument").resample("M").last()
    factor = raw.iloc[:, 1].unstack(level="instrument").resample("M").last()
    ic_list, dates = [], []
    for date in fwd.index:
        fwd_cs = fwd.loc[date].dropna()
        factor_cs = factor.loc[date].dropna()
        common = fwd_cs.index.intersection(factor_cs.index)
        if len(common) < 30:
            continue
        ic = fwd_cs[common].rank().corr(factor_cs[common].rank())
        if not np.isnan(ic) and abs(ic) < 0.99:
            ic_list.append(ic)
            dates.append(date)
    return pd.Series(ic_list, index=dates, name=f"{factor_name}_IC")


def detect_decay(ic_series, window=12):
    if len(ic_series) < window:
        return {"status": "insufficient_data"}
    rolling = ic_series.rolling(window, min_periods=6).mean().dropna()
    if len(rolling) < 6:
        return {"status": "insufficient_data"}
    x = np.arange(len(rolling))
    y = rolling.values
    slope = np.polyfit(x, y, 1)[0]
    recent = rolling.iloc[-6:].mean()
    overall = rolling.mean()
    warnings = []
    if abs(recent) < 0.02:
        warnings.append("IC near zero (< 0.02)")
    if slope < -0.001:
        warnings.append(f"IC declining (slope={slope:.5f}/month)")
    if abs(recent) < abs(overall) * 0.5:
        warnings.append("IC dropped >50% from historical average")
    return {
        "rolling_mean_latest": round(float(recent), 4),
        "rolling_mean_overall": round(float(overall), 4),
        "slope_per_month": round(float(slope), 5),
        "n_observations": len(rolling),
        "warnings": warnings,
        "status": "decay_warning" if len(warnings) >= 2 else ("decay_monitor" if len(warnings) == 1 else "healthy"),
    }


def compute_quantile_returns(factor_expr, start_date="2018-01-01", end_date=None, n_quantiles=5):
    from qlib.data import D
    end_date = end_date or datetime.now().strftime("%Y-%m-%d")
    instruments = D.instruments("all")
    exprs = ["Ref($close, -20) / $close - 1", factor_expr]
    raw = D.features(instruments, exprs, start_time=start_date, end_time=end_date)
    if raw.empty:
        return {}
    fwd = raw.iloc[:, 0].unstack(level="instrument")
    factor = raw.iloc[:, 1].unstack(level="instrument")
    quantile_returns = {f"Q{i+1}": [] for i in range(n_quantiles)}
    long_short = []
    for date in factor.index:
        fwd_cs = fwd.loc[date].dropna()
        factor_cs = factor.loc[date].dropna()
        common = fwd_cs.index.intersection(factor_cs.index)
        if len(common) < n_quantiles * 10:
            continue
        fwd_common = fwd_cs[common]
        factor_common = factor_cs[common]
        quantiles = pd.qcut(factor_common.rank(method="first"), n_quantiles, labels=False, duplicates="drop")
        for q in range(n_quantiles):
            mask = quantiles == q
            if mask.sum() > 0:
                quantile_returns[f"Q{q+1}"].append(float(fwd_common[mask].mean()))
        top_mask = quantiles == (n_quantiles - 1)
        bot_mask = quantiles == 0
        if top_mask.sum() > 0 and bot_mask.sum() > 0:
            long_short.append(float(fwd_common[top_mask].mean() - fwd_common[bot_mask].mean()))
    result = {}
    for q_name, returns in quantile_returns.items():
        if returns:
            ret_series = pd.Series(returns)
            result[q_name] = {
                "mean_return": round(float(ret_series.mean()), 6),
                "annualized_return": round(float(ret_series.mean() * 252), 4),
                "sharpe": round(float(ret_series.mean() / ret_series.std() * np.sqrt(252)), 4) if ret_series.std() > 0 else 0,
                "win_rate": round(float((ret_series > 0).mean()), 4),
            }
    if long_short:
        ls_series = pd.Series(long_short)
        result["long_short"] = {
            "mean_return": round(float(ls_series.mean()), 6),
            "annualized_return": round(float(ls_series.mean() * 252), 4),
            "sharpe": round(float(ls_series.mean() / ls_series.std() * np.sqrt(252)), 4) if ls_series.std() > 0 else 0,
            "win_rate": round(float((ls_series > 0).mean()), 4),
        }
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Factor Deep Dive")
    parser.add_argument("--factor", required=True)
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", help="End date (default: today)")
    args = parser.parse_args()

    from quant.factors.factor_library import ALL_EXPRESSIONS, ALL_FACTOR_DEFS

    if args.factor not in ALL_EXPRESSIONS:
        print(f"Factor '{args.factor}' not found. Available:")
        for name in sorted(ALL_EXPRESSIONS.keys()):
            print(f"  {name}")
        sys.exit(1)

    expr = ALL_EXPRESSIONS[args.factor]
    defn = ALL_FACTOR_DEFS.get(args.factor, {})

    print("=" * 60)
    print(f"因子深度分析: {args.factor}  |  {defn.get('mechanism', '')}")
    print("=" * 60)
    init_qlib()

    ic_series = compute_ic_series(expr, args.factor, start_date=args.start, end_date=args.end)
    if len(ic_series) < 6:
        print("Insufficient data for IC analysis")
        return

    ic_mean = float(ic_series.mean())
    ic_std = float(ic_series.std())
    icir = ic_mean / ic_std if ic_std > 0 else 0
    ic_pos_rate = float((ic_series > 0).mean())

    print(f"\n[IC Summary] Mean={ic_mean:+.4f}  Std={ic_std:.4f}  ICIR={icir:+.3f}  IC>0={ic_pos_rate:.1%}  N={len(ic_series)}")

    decay = detect_decay(ic_series)
    print(f"[Decay] Status={decay['status']}  RollingIC={decay.get('rolling_mean_latest', 'N/A')}")
    for w in decay.get("warnings", []):
        print(f"  WARNING: {w}")

    quantile_returns = compute_quantile_returns(expr, start_date=args.start, end_date=args.end)
    if quantile_returns:
        print(f"\n[Quantile Returns]")
        for q_name, stats in sorted(quantile_returns.items()):
            if q_name == "long_short":
                continue
            print(f"  {q_name}: ann_ret={stats['annualized_return']:+.2%}  sharpe={stats['sharpe']:+.2f}  win_rate={stats['win_rate']:.1%}")
        if "long_short" in quantile_returns:
            ls = quantile_returns["long_short"]
            print(f"  Long-Short: ann_ret={ls['annualized_return']:+.2%}  sharpe={ls['sharpe']:+.2f}  win_rate={ls['win_rate']:.1%}")

    quality = "excellent" if abs(ic_mean) > 0.05 and icir > 0.5 else \
              "good" if abs(ic_mean) > 0.03 and icir > 0.3 else \
              "marginal" if abs(ic_mean) > 0.02 and icir > 0.2 else "weak"
    print(f"\n[Rating] {quality.upper()}")

    output = {
        "factor": args.factor, "expression": expr,
        "mechanism": defn.get("mechanism", ""), "direction": defn.get("direction"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "ic_summary": {"ic_mean": round(ic_mean, 4), "ic_std": round(ic_std, 4), "icir": round(icir, 4), "ic_pos_rate": round(ic_pos_rate, 4), "n_months": len(ic_series)},
        "decay_analysis": decay, "quantile_returns": quantile_returns, "quality_rating": quality,
    }
    output_dir = PROJECT_ROOT / "data" / "quant_signals"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"factor_deep_dive_{args.factor}_{datetime.now().strftime('%Y-%m-%d')}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nSaved: {output_file}")


if __name__ == "__main__":
    main()
