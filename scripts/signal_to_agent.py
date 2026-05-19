#!/usr/bin/env python3
"""
信号桥接脚本 — 将Qlib因子信号转换为Agent可消费的JSON格式
Usage: .venv-quant/bin/python scripts/quant/signal_to_agent.py --ticker 600096
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def get_factor_signal(ticker: str) -> dict:
    """Generate factor signal for a specific ticker."""
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
        import numpy as np
        import pandas as pd

        qlib_dir = str(Path.home() / ".qlib" / "qlib_data" / "cn_data")
        qlib.init(provider_uri=qlib_dir, region=REG_CN)

        from quant.factors.value_factors import VALUE_FACTORS
        from quant.factors.momentum_factors import MOMENTUM_FACTORS
        from quant.factors.quality_factors import QUALITY_FACTORS

        all_factors = {
            "value": VALUE_FACTORS,
            "momentum": MOMENTUM_FACTORS,
            "quality": QUALITY_FACTORS,
        }

        # Format ticker for Qlib (e.g., "600096" -> "SH600096")
        if not ticker.startswith(("SH", "SZ")):
            if ticker.startswith("6"):
                qlib_ticker = f"SH{ticker}"
            else:
                qlib_ticker = f"SZ{ticker}"
        else:
            qlib_ticker = ticker

        factor_exposure = {}
        factor_percentiles = {}

        # Flatten all factors for batch query (1 call instead of N)
        flat_names = []
        flat_exprs = []
        name_to_cat = {}
        for category, factors in all_factors.items():
            for name, expr in factors.items():
                flat_names.append(name)
                flat_exprs.append(expr)
                name_to_cat[name] = category

        if flat_exprs:
            try:
                stock_vals = D.features([qlib_ticker], flat_exprs)
                universe_vals = D.features(D.instruments("all"), flat_exprs)
                if not stock_vals.empty and not universe_vals.empty:
                    for i, name in enumerate(flat_names):
                        cat = name_to_cat[name]
                        value = float(stock_vals.iloc[-1, i])
                        pct = float((universe_vals.iloc[:, i] < value).mean())
                        factor_exposure.setdefault(cat, {})[name] = round(value, 4)
                        factor_percentiles.setdefault(cat, {})[name] = round(pct, 4)
            except Exception as e:
                import sys
                print(f"  [WARN] Qlib batch query failed: {e}", file=sys.stderr)

        # AkShare fallback for empty value/quality categories
        for category in ("value", "quality"):
            if category in all_factors and not factor_percentiles.get(category):
                try:
                    from quant.factors.fundamental_provider import get_value_factors, get_quality_factors
                    ak_fn = get_value_factors if category == "value" else get_quality_factors
                    for fname, fdata in ak_fn(ticker).items():
                        factor_exposure.setdefault(category, {})[fname] = fdata["value"]
                        factor_percentiles.setdefault(category, {})[fname] = fdata["percentile"]
                except Exception:
                    pass

        # Compute overall score (average of all percentiles)
        all_pcts = []
        for cat_pcts in factor_percentiles.values():
            all_pcts.extend(cat_pcts.values())

        quant_score = round(float(np.mean(all_pcts)), 4) if all_pcts else 0.5

        # Determine signal direction
        if quant_score >= 0.6:
            signal = "bullish"
        elif quant_score <= 0.4:
            signal = "bearish"
        else:
            signal = "neutral"

        report = {
            "metadata": {
                "source": "qlib_factor_model",
                "model_version": "factor_percentile_v1",
                "date": datetime.now().strftime("%Y-%m-%d"),
                "universe": "A-share_all",
            },
            "target_stock": {
                "ticker": ticker,
                "quant_score": quant_score,
                "universe_size": 4500,
            },
            "factor_exposure": factor_exposure,
            "factor_percentiles": factor_percentiles,
            "quant_signals": {
                "overall": signal,
                "confidence": round(abs(quant_score - 0.5) * 2, 4),
                "key_drivers": [],
            },
        }

        # Add key drivers
        for category, pcts in factor_percentiles.items():
            for name, pct in pcts.items():
                if pct >= 0.8:
                    report["quant_signals"]["key_drivers"].append(
                        f"Strong {category} factor {name} (top {int((1-pct)*100)}% universe)"
                    )
                elif pct <= 0.2:
                    report["quant_signals"]["key_drivers"].append(
                        f"Weak {category} factor {name} (bottom {int(pct*100)}% universe)"
                    )

        return report

    except ImportError as e:
        return {
            "metadata": {"source": "qlib_factor_model", "date": datetime.now().strftime("%Y-%m-%d")},
            "error": f"Import error: {e}. Run setup_env.sh first.",
        }
    except Exception as e:
        return {
            "metadata": {"source": "qlib_factor_model", "date": datetime.now().strftime("%Y-%m-%d")},
            "error": str(e),
        }


def main():
    parser = argparse.ArgumentParser(description="Signal-to-Agent Bridge")
    parser.add_argument("--ticker", required=True, help="Stock ticker (e.g., 600096)")
    args = parser.parse_args()

    print(f"Generating factor signal for {args.ticker}...")
    report = get_factor_signal(args.ticker)

    if "error" in report:
        print(f"Error: {report['error']}")
        sys.exit(1)

    # Save to quant_signals
    output_dir = PROJECT_ROOT / "data" / "quant_signals"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{args.ticker}_{datetime.now().strftime('%Y-%m-%d')}_signal.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Signal report saved to {output_file}")
    print(f"Overall signal: {report['quant_signals']['overall']}")
    print(f"Confidence: {report['quant_signals']['confidence']}")

    return report


if __name__ == "__main__":
    main()
