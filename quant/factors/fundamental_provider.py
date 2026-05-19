"""
基本面因子提供器 — 通过AkShare获取全A股财务截面数据
作为Qlib价格因子的补充，提供PE/PB/ROE等基本面因子
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "quant_fundamental"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _get_market_snapshot() -> pd.DataFrame:
    """获取全A股实时截面数据（PE/PB/PS/股息率等），带24小时缓存"""
    cache_file = CACHE_DIR / f"market_snapshot_{datetime.now().strftime('%Y-%m-%d')}.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file, dtype={"代码": str})

    import akshare as ak
    df = ak.stock_zh_a_spot_em()
    df.to_csv(cache_file, index=False)
    return df


def _get_financial_indicator(symbol: str) -> dict:
    """获取个股财务指标（ROE/ROA/毛利率等）"""
    cache_file = CACHE_DIR / f"financial_{symbol}_{datetime.now().strftime('%Y-%m-%d')}.json"
    if cache_file.exists():
        import json
        with open(cache_file) as f:
            return json.load(f)

    import akshare as ak
    try:
        df = ak.stock_financial_analysis_indicator(symbol=symbol)
        if df is not None and not df.empty:
            latest = df.iloc[0].to_dict()
            import json
            with open(cache_file, "w") as f:
                json.dump(latest, f, ensure_ascii=False, default=str)
            return latest
    except Exception:
        pass
    return {}


def get_value_factors(ticker: str) -> dict:
    """获取价值因子：EP/BP/DP/SP，含全市场百分位"""
    df = _get_market_snapshot()
    ticker_clean = ticker.replace("SH", "").replace("SZ", "").replace(".SH", "").replace(".SZ", "")

    result = {}
    row = df[df["代码"] == ticker_clean]
    if row.empty:
        return result
    row = row.iloc[0]

    def compute_percentile(series, value):
        valid = pd.to_numeric(series, errors="coerce").dropna()
        valid = valid[valid > 0]
        if len(valid) == 0:
            return 0.5
        return round(float((valid < value).sum() / len(valid)), 4)

    # EP = 1/PE
    pe = pd.to_numeric(row.get("市盈率-动态"), errors="coerce")
    if pe and pe > 0:
        ep = 1.0 / pe
        pct = compute_percentile(df["市盈率-动态"], pe)
        result["EP"] = {"value": round(ep, 6), "percentile": round(1 - pct, 4)}  # 高EP=低PE=好

    # BP = 1/PB
    pb = pd.to_numeric(row.get("市净率"), errors="coerce")
    if pb and pb > 0:
        bp = 1.0 / pb
        pct = compute_percentile(df["市净率"], pb)
        result["BP"] = {"value": round(bp, 6), "percentile": round(1 - pct, 4)}

    # DP = 股息率
    for col in df.columns:
        if "股息" in col:
            dv = pd.to_numeric(row.get(col), errors="coerce")
            if dv and dv > 0:
                pct = compute_percentile(df[col], dv)
                result["DP"] = {"value": round(dv, 6), "percentile": round(pct, 4)}
            break

    # SP = 1/PS (用PE近似)
    if "EP" not in result and pe and pe > 0:
        result["SP"] = {"value": round(1.0 / pe, 6), "percentile": 0.5}

    return result


def get_quality_factors(ticker: str) -> dict:
    """获取质量因子：ROE/ROA/GROSS_MARGIN/NET_MARGIN/CF_QUALITY/ACCRUALS"""
    ticker_clean = ticker.replace("SH", "").replace("SZ", "").replace(".SH", "").replace(".SZ", "")
    fin = _get_financial_indicator(ticker_clean)

    result = {}
    if not fin:
        return result

    def safe_float(val):
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    roe = safe_float(fin.get("净资产收益率(%)"))
    if roe is not None:
        result["ROE"] = {"value": round(roe, 4), "percentile": 0.5}

    roa = safe_float(fin.get("总资产收益率(%)"))
    if roa is not None:
        result["ROA"] = {"value": round(roa, 4), "percentile": 0.5}

    gm = safe_float(fin.get("销售毛利率(%)"))
    if gm is not None:
        result["GROSS_MARGIN"] = {"value": round(gm, 4), "percentile": 0.5}

    nm = safe_float(fin.get("销售净利率(%)"))
    if nm is not None:
        result["NET_MARGIN"] = {"value": round(nm, 4), "percentile": 0.5}

    ocf = safe_float(fin.get("经营现金流量净额(万元)"))
    ni = safe_float(fin.get("净利润(万元)"))
    if ocf and ni and ni > 0:
        result["CF_QUALITY"] = {"value": round(ocf / ni, 4), "percentile": 0.5}
        result["ACCRUALS"] = {"value": round((ni - ocf) / abs(ni), 4), "percentile": 0.5}

    return result


def get_all_fundamentals(ticker: str) -> dict:
    return {"value": get_value_factors(ticker), "quality": get_quality_factors(ticker)}
