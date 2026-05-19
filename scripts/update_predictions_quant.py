#!/usr/bin/env python3
"""
预测交叉验证脚本 — 为predictions/*.json添加quant_validation字段
Usage: .venv-quant/bin/python scripts/quant/update_predictions_quant.py [--ticker TICKER]
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def get_quant_signal(ticker: str) -> dict:
    """Read the latest quant signal for a ticker from data/quant_signals/."""
    signals_dir = PROJECT_ROOT / "data" / "quant_signals"
    if not signals_dir.exists():
        return None

    # Find the latest signal file for this ticker
    pattern = f"{ticker}_*_signal.json"
    files = sorted(signals_dir.glob(pattern), reverse=True)
    if files:
        with open(files[0], "r") as f:
            return json.load(f)
    return None


def update_prediction(prediction_file: Path, force: bool = False) -> bool:
    """Add quant_validation field to a prediction file."""
    with open(prediction_file, "r") as f:
        data = json.load(f)

    # Skip if already has recent quant_validation
    if "quant_validation" in data and not force:
        added = data["quant_validation"].get("added_date", "")
        if added == datetime.now().strftime("%Y-%m-%d"):
            print(f"  Skipping {prediction_file.name} (already has today's validation)")
            return False

    # Extract ticker from filename or metadata
    ticker = data.get("metadata", {}).get("ticker", "")
    if not ticker:
        # Try to extract from filename
        parts = prediction_file.stem.split("_")
        if len(parts) >= 2:
            ticker = parts[1] if parts[1].isdigit() else parts[0]

    if not ticker:
        print(f"  Skipping {prediction_file.name} (cannot determine ticker)")
        return False

    # Get quant signal
    signal = get_quant_signal(ticker)
    if signal is None:
        data["quant_validation"] = {
            "added_date": datetime.now().strftime("%Y-%m-%d"),
            "status": "no_quant_signal",
            "notes": f"No quant signal found for {ticker}. Run signal_to_agent.py first.",
        }
    else:
        quant_score = signal.get("target_stock", {}).get("quant_score", 0.5)
        quant_signal = signal.get("quant_signals", {}).get("overall", "neutral")

        # Check alignment with qualitative prediction
        qual_direction = None
        scenarios = data.get("scenario_analysis") or data.get("scenarios", {})
        if scenarios:
            base = scenarios.get("base", {})
            if "target_price" in base:
                current = data.get("current_price") or data.get("price_at_prediction") or base.get("current_price", 0)
                target = base["target_price"]
                if current and current > 0:
                    qual_direction = "bullish" if target > current * 1.05 else "bearish" if target < current * 0.95 else "neutral"

        # Fallback: infer from weighted_target_price
        if not qual_direction:
            current = data.get("current_price", 0)
            wt = data.get("weighted_target_price", 0)
            if current and wt:
                qual_direction = "bullish" if wt > current * 1.05 else "bearish" if wt < current * 0.95 else "neutral"

        # Fallback: infer from logic_chains
        if not qual_direction:
            chains = data.get("logic_chains", [])
            bull = sum(1 for c in chains if c.get("direction") == "bullish" and c.get("confidence", 0) > 0.4)
            bear = sum(1 for c in chains if c.get("direction") == "bearish" and c.get("confidence", 0) > 0.4)
            qual_direction = "bullish" if bull > bear else "bearish" if bear > bull else "neutral"

        agreement = "unknown"
        if qual_direction and quant_signal:
            if qual_direction == quant_signal:
                agreement = "full"
            elif qual_direction == "neutral" or quant_signal == "neutral":
                agreement = "partial"
            else:
                agreement = "divergent"

        data["quant_validation"] = {
            "added_date": datetime.now().strftime("%Y-%m-%d"),
            "qlib_score": quant_score,
            "qlib_signal": quant_signal,
            "qual_direction": qual_direction,
            "quant_qual_agreement": agreement,
            "factor_percentiles": signal.get("factor_percentiles", {}),
            "notes": f"Quant model {quant_signal} (score={quant_score}), qualitative {qual_direction}. Agreement: {agreement}.",
        }

    # Save updated file
    with open(prediction_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"  Updated {prediction_file.name}: agreement={data['quant_validation'].get('quant_qual_agreement', 'N/A')}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Update predictions with quant validation")
    parser.add_argument("--ticker", type=str, help="Specific ticker to update")
    parser.add_argument("--force", action="store_true", help="Force update even if already done today")
    args = parser.parse_args()

    predictions_dir = PROJECT_ROOT / "predictions"
    if not predictions_dir.exists():
        print("No predictions directory found.")
        return

    if args.ticker:
        files = list(predictions_dir.glob(f"*{args.ticker}*_prediction.json"))
    else:
        files = list(predictions_dir.glob("*_prediction.json"))

    if not files:
        print("No prediction files found.")
        return

    print(f"Processing {len(files)} prediction files...")
    updated = 0
    for f in files:
        if update_prediction(f, force=args.force):
            updated += 1

    print(f"\nDone. Updated {updated}/{len(files)} files.")


if __name__ == "__main__":
    main()
