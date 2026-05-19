#!/usr/bin/env python3
"""
因子相关性分析 & 去重

计算所有因子的截面相关性矩阵，识别冗余因子：
  - 相关系数 > 0.7 → 高冗余，保留 IC 更高的
  - 同类别内相关系数 > 0.5 → 建议合并
  - 输出去重建议报告

Usage:
  .venv-quant/bin/python scripts/quant/factor_correlation.py
  .venv-quant/bin/python scripts/quant/factor_correlation.py --threshold 0.7
"""

import json
import sys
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


def load_factor_data(factor_expressions: dict) -> pd.DataFrame:
    from qlib.data import D
    instruments = D.instruments("all")
    exprs = list(factor_expressions.values())
    names = list(factor_expressions.keys())
    print(f"Loading {len(exprs)} factors...")
    raw = D.features(instruments, exprs)
    raw.columns = names
    return raw


def compute_cross_sectional_correlation(factor_data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(factor_data.index, pd.MultiIndex):
        raise ValueError("Expected MultiIndex (datetime, instrument)")
    dates = factor_data.index.get_level_values(0).unique()
    factor_names = factor_data.columns.tolist()
    n_factors = len(factor_names)
    corr_sum = np.zeros((n_factors, n_factors))
    corr_count = 0
    for date in dates:
        try:
            cross_section = factor_data.loc[date]
            if len(cross_section) < 30:
                continue
            corr = cross_section.corr().values
            corr_sum += np.nan_to_num(corr, 0)
            corr_count += 1
        except Exception:
            continue
    if corr_count == 0:
        raise ValueError("No valid dates for correlation computation")
    avg_corr = corr_sum / corr_count
    return pd.DataFrame(avg_corr, index=factor_names, columns=factor_names)


def find_redundant_pairs(corr_matrix: pd.DataFrame, threshold: float = 0.7) -> list:
    pairs = []
    names = corr_matrix.columns.tolist()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) >= threshold:
                pairs.append({
                    "factor_1": names[i], "factor_2": names[j],
                    "correlation": round(float(corr_val), 4),
                    "abs_correlation": round(abs(float(corr_val)), 4),
                })
    return sorted(pairs, key=lambda x: x["abs_correlation"], reverse=True)


def deduplicate(redundant_pairs, ic_values, factor_categories):
    recommendations = []
    for pair in redundant_pairs:
        f1, f2 = pair["factor_1"], pair["factor_2"]
        ic1 = abs(ic_values.get(f1, 0))
        ic2 = abs(ic_values.get(f2, 0))
        cat1 = factor_categories.get(f1, "unknown")
        cat2 = factor_categories.get(f2, "unknown")
        if ic1 >= ic2:
            keep, remove, keep_ic, remove_ic = f1, f2, ic1, ic2
        else:
            keep, remove, keep_ic, remove_ic = f2, f1, ic2, ic1
        rec = {
            "keep": keep, "remove": remove,
            "keep_ic": round(keep_ic, 4), "remove_ic": round(remove_ic, 4),
            "correlation": pair["correlation"],
            "same_category": cat1 == cat2,
            "action": "merge" if cat1 == cat2 else "remove",
            "reason": f"Corr={pair['correlation']:.2f}, keep '{keep}' (|IC|={keep_ic:.4f}), remove '{remove}' (|IC|={remove_ic:.4f})",
        }
        recommendations.append(rec)
    return recommendations


def main():
    from quant.factors.factor_library import ALL_EXPRESSIONS, ALL_FACTOR_DEFS
    factor_categories = {}
    for name, defn in ALL_FACTOR_DEFS.items():
        factor_categories[name] = defn.get("category", "unknown")
    ic_values = {}
    signal_dir = PROJECT_ROOT / "data" / "quant_signals"
    if signal_dir.exists():
        reports = sorted(signal_dir.glob("*_factor_report.json"))
        if reports:
            with open(reports[-1]) as f:
                ic_report = json.load(f)
                for name, result in ic_report.get("ic_results", {}).items():
                    ic_values[name] = result.get("ic_mean", 0)
    print("=" * 60)
    print("因子相关性分析 & 去重")
    print("=" * 60)
    init_qlib()
    data = load_factor_data(ALL_EXPRESSIONS)
    print(f"Loaded: {len(data):,} rows, {len(data.columns)} factors")
    corr_matrix = compute_cross_sectional_correlation(data)
    redundant = find_redundant_pairs(corr_matrix, threshold=0.7)
    print(f"\nRedundant pairs (|corr| > 0.7): {len(redundant)}")
    for pair in redundant:
        print(f"  {pair['factor_1']:15s} <-> {pair['factor_2']:15s}  r = {pair['correlation']:+.4f}")
    recommendations = deduplicate(redundant, ic_values, factor_categories)
    output = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "n_factors": len(ALL_EXPRESSIONS),
        "n_redundant_pairs": len(redundant),
        "redundant_pairs": redundant,
        "recommendations": recommendations,
        "correlation_matrix_summary": {
            "mean_abs_corr": round(float(np.abs(corr_matrix.values).mean()), 4),
        },
    }
    output_dir = PROJECT_ROOT / "data" / "quant_signals"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"factor_correlation_{datetime.now().strftime('%Y-%m-%d')}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nSaved: {output_file}")
    print(f"Mean |correlation|: {output['correlation_matrix_summary']['mean_abs_corr']:.4f}")
    if recommendations:
        print(f"\n=== Top Recommendations ===")
        for rec in recommendations[:10]:
            print(f"  {rec['action']:6s}: {rec['reason']}")


if __name__ == "__main__":
    main()
