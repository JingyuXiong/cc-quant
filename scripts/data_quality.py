#!/usr/bin/env python3
"""
数据质量校验管道

检查项: 缺失值、异常值(IQR/MAD)、复权价格一致性、数据时效性

Usage:
  .venv-quant/bin/python scripts/quant/data_quality.py
  .venv-quant/bin/python scripts/quant/data_quality.py --prices data/600519_kline.csv
"""

import json, sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class DataQualityChecker:
    def check_missing_values(self, df, name="dataset"):
        missing = df.isna().sum()
        missing_pct = missing / len(df)
        high_missing = missing_pct[missing_pct > 0.05]
        issues = []
        for col, pct in high_missing.items():
            severity = "error" if pct > 0.20 else "warning" if pct > 0.10 else "info"
            issues.append({"column": col, "missing_pct": round(float(pct), 4),
                           "missing_count": int(missing[col]), "severity": severity})
        return {"dataset": name, "total_rows": len(df), "total_columns": len(df.columns),
                "columns_with_high_missing": len(high_missing),
                "issues": sorted(issues, key=lambda x: x["missing_pct"], reverse=True)}

    def check_outliers(self, df, name="dataset", method="iqr"):
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_summary = {}
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 10:
                continue
            if method == "iqr":
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
                outliers = series[(series < lower) | (series > upper)]
            else:
                median = series.median()
                mad = (series - median).abs().median()
                lower, upper = median - 5 * mad, median + 5 * mad
                outliers = series[(series < lower) | (series > upper)]
            if len(outliers) > 0:
                outlier_summary[col] = {"n_outliers": len(outliers),
                    "outlier_pct": round(float(len(outliers) / len(series)), 4),
                    "range": [float(outliers.min()), float(outliers.max())]}
        return {"dataset": name, "method": method, "columns_with_outliers": len(outlier_summary), "details": outlier_summary}

    def check_price_integrity(self, prices):
        issues = []
        if "close" in prices.columns:
            daily_ret = prices["close"].pct_change()
            extreme = daily_ret[abs(daily_ret) > 0.20]
            if len(extreme) > 0:
                issues.append({"type": "extreme_daily_return", "count": len(extreme),
                    "max": float(extreme.max()), "min": float(extreme.min())})
            invalid = prices[prices["close"] <= 0]
            if len(invalid) > 0:
                issues.append({"type": "invalid_price", "count": len(invalid)})
        return {"issues": issues, "status": "ok" if not issues else "issues_found"}

    def check_data_freshness(self, data_dir, max_age_days=3):
        if not data_dir.exists():
            return {"status": "no_data_directory"}
        files = list(data_dir.glob("*.json")) + list(data_dir.glob("*.csv"))
        now = datetime.now()
        stale = []
        for f in files:
            mtime = datetime.fromtimestamp(f.stat().st_mtime)
            age = (now - mtime).days
            if age > max_age_days:
                stale.append({"file": f.name, "last_modified": mtime.strftime("%Y-%m-%d"), "age_days": age})
        return {"status": "ok" if not stale else "stale_data", "max_age_days": max_age_days,
                "total_files": len(files), "stale_files": len(stale), "stale_details": stale[:20]}

    def run_all_checks(self, prices=None):
        report = {"date": datetime.now().strftime("%Y-%m-%d"), "checks": {}}
        report["checks"]["freshness"] = self.check_data_freshness(PROJECT_ROOT / "data")
        if prices is not None and not prices.empty:
            report["checks"]["missing_values"] = self.check_missing_values(prices, "prices")
            report["checks"]["outliers"] = self.check_outliers(prices, "prices")
            report["checks"]["price_integrity"] = self.check_price_integrity(prices)
        all_ok = all(c.get("status") in ("ok", "no_data_directory") for c in report["checks"].values())
        report["status"] = "PASS" if all_ok else "WARN"
        return report

    def save_report(self, report):
        output_dir = PROJECT_ROOT / "data" / "quality"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"data_quality_{report['date']}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        return str(output_file)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Data Quality Checker")
    parser.add_argument("--prices", help="Path to price CSV")
    args = parser.parse_args()
    checker = DataQualityChecker()
    prices = pd.read_csv(args.prices) if args.prices else None
    report = checker.run_all_checks(prices=prices)
    output_path = checker.save_report(report)
    print(f"Data Quality: {report['status']}")
    for check_name, check_result in report["checks"].items():
        print(f"  {check_name}: {check_result.get('status', '?')}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
