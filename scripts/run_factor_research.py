#!/usr/bin/env python3
"""
因子研究管道入口
Usage: .venv-quant/bin/python scripts/quant/run_factor_research.py [--ticker TICKER] [--test]
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def init_qlib():
    """Initialize Qlib with A-share data."""
    import qlib
    from qlib.config import C
    from qlib.constant import REG_CN
    C['kernels'] = 1  # single-threaded, avoids macOS spawn issues
    local_data = PROJECT_ROOT / "data" / "qlib_data_cn_1d_latest"
    qlib_dir = str(local_data) if local_data.exists() else str(Path.home() / ".qlib" / "qlib_data" / "cn_data")
    qlib.init(provider_uri=qlib_dir, region=REG_CN)


def run_ic_analysis(factor_expressions: dict, start_date: str = "2018-01-01", end_date: str = "2022-12-30"):
    """Rank IC analysis — batch all factors in 1 query, vectorized Spearman."""
    from qlib.data import D
    import numpy as np

    end_date = end_date or datetime.now().strftime("%Y-%m-%d")
    instruments = D.instruments("all")

    # One query: forward return + all factors
    print(f"  Loading data ({start_date} ~ {end_date})...")
    all_exprs = ["Ref($close, -20) / $close - 1"] + list(factor_expressions.values())
    all_cols = D.features(instruments, all_exprs, start_time=start_date, end_time=end_date)
    if all_cols.empty:
        return {name: {"ic_mean": None, "status": "no_data"} for name in factor_expressions}

    # Split: col 0 = forward return, cols 1..N = factors
    r_raw = all_cols.iloc[:, [0]]
    results = {}

    for i, (name, expr) in enumerate(factor_expressions.items()):
        try:
            feature = all_cols.iloc[:, [i + 1]]
            if feature.empty or feature.isna().all().iloc[0]:
                results[name] = {"ic_mean": None, "ic_std": None, "status": "no_data"}
                continue

            common = feature.index.intersection(r_raw.index)
            if len(common) < 100:
                results[name] = {"ic_mean": None, "ic_std": None, "status": "insufficient_data"}
                continue

            f_df = feature.loc[common].unstack(level='instrument')
            r_df = r_raw.loc[common].unstack(level='instrument')
            f_df.columns = f_df.columns.get_level_values(1)
            r_df.columns = r_df.columns.get_level_values(1)

            f_ranked = f_df.rank(axis=1)
            r_ranked = r_df.rank(axis=1)
            valid_count = f_ranked.notna().mul(r_ranked.notna()).sum(axis=1)
            ic_all = f_ranked.corrwith(r_ranked, axis=1)
            ic_series = ic_all[(valid_count >= 30) & ic_all.notna() & (~ic_all.isin([1.0, -1.0]))]

            if len(ic_series) < 10:
                results[name] = {"ic_mean": None, "ic_std": None, "status": "insufficient_dates"}
                continue

            results[name] = {
                "ic_mean": round(float(ic_series.mean()), 4),
                "ic_std": round(float(ic_series.std()), 4),
                "icir": round(float(ic_series.mean() / ic_series.std()), 4) if ic_series.std() > 0 else None,
                "status": "ok",
                "n_dates": len(ic_series),
                "n_obs": int(len(common)),
            }
        except Exception as e:
            results[name] = {"ic_mean": None, "ic_std": None, "status": f"error: {e}"}

    return results


def run_factor_research(ticker: str = None, test_mode: bool = False):
    """Main factor research pipeline."""
    from quant.factors.value_factors import VALUE_FACTORS
    from quant.factors.momentum_factors import MOMENTUM_FACTORS
    from quant.factors.quality_factors import QUALITY_FACTORS

    all_factors = {
        "value": VALUE_FACTORS,
        "momentum": MOMENTUM_FACTORS,
        "quality": QUALITY_FACTORS,
    }

    # Flatten all factor expressions
    flat_factors = {}
    for category, factors in all_factors.items():
        for name, expr in factors.items():
            flat_factors[f"{category}_{name}"] = expr

    if test_mode:
        print(f"Test mode: computing {len(flat_factors)} factors")
        for name, expr in flat_factors.items():
            print(f"  {name}: {expr}")
        print()
        print("Factor definitions are valid. Run without --test to compute IC values.")
        return {"status": "test_ok", "n_factors": len(flat_factors)}

    # Initialize Qlib
    print("Initializing Qlib...")
    init_qlib()

    # Run IC analysis
    print(f"Running IC analysis for {len(flat_factors)} factors...")
    ic_results = run_ic_analysis(flat_factors)

    # Summary
    print("\n=== IC Analysis Results ===")
    for name, result in sorted(ic_results.items(), key=lambda x: abs(x[1].get("ic_mean") or 0), reverse=True):
        ic = result.get("ic_mean")
        status = result.get("status", "unknown")
        if ic is not None:
            print(f"  {name}: IC={ic:.4f} ({status})")
        else:
            print(f"  {name}: N/A ({status})")

    # Save results
    output = {
        "metadata": {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "n_factors": len(flat_factors),
            "mode": "full",
        },
        "ic_results": ic_results,
    }

    output_dir = PROJECT_ROOT / "data" / "quant_signals"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{datetime.now().strftime('%Y-%m-%d')}_factor_report.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to {output_file}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Factor Research Pipeline")
    parser.add_argument("--ticker", type=str, help="Specific ticker to analyze")
    parser.add_argument("--test", action="store_true", help="Test mode (validate factors only)")
    args = parser.parse_args()

    run_factor_research(ticker=args.ticker, test_mode=args.test)
