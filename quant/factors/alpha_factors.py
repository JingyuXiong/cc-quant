"""
Alpha 因子库 — 120+ 有学术/业界理论支撑的因子

类别：
  1. 成交量/流动性      — Amihud, turnover, volume ratio, volume trend
  2. 波动率/风险        — Parkinson, Garman-Klass, realized vol, maxDD, skew
  3. 趋势/动量增强      — RSI, MACD, TRIX, Donchian, channel position
  4. K线形态识别        — Doji, hammer, engulfing, inside bar
  5. 统计矩             — Skewness, kurtosis, upside/downside vol ratio
  6. 横截面/相对        — MA ratio, excess return, relative strength
"""

W = [5, 10, 20, 30, 60]

# ── 1. Volume & Liquidity ──────────────────────────────────────────
VOLUME_FACTORS = {}

for d in W:
    VOLUME_FACTORS[f"TO_{d}D"] = f"$volume / (Mean($volume, {d}) + 1e-12)"
    VOLUME_FACTORS[f"VR_{d}D"] = f"$volume / (Ref(Mean($volume, {d}), 1) + 1e-12)"
    VOLUME_FACTORS[f"PVC_{d}D"] = f"Corr($close, $volume, {d})"
    VOLUME_FACTORS[f"VT_{d}D"] = f"Mean($volume, {d}) / (Mean($volume, {d*2}) + 1e-12)"
    VOLUME_FACTORS[f"HV_{d}D"] = f"Max($volume, {d}) / (Mean($volume, {d}) + 1e-12)"
    VOLUME_FACTORS[f"VS_{d}D"] = f"1 - Std($volume, {d}) / (Mean($volume, {d}) + 1e-12)"


# ── 2. Volatility & Risk ───────────────────────────────────────────
VOLATILITY_FACTORS = {}

for d in W:
    VOLATILITY_FACTORS[f"VOL_{d}D"] = f"Std($close, {d}) / (Mean($close, {d}) + 1e-12)"
    VOLATILITY_FACTORS[f"PK_{d}D"] = f"Std(Log($high / ($low + 1e-12)), {d})"
    VOLATILITY_FACTORS[f"DVOL_{d}D"] = f"Std(Min($close - Ref($close, 1), 0), {d}) / (Mean($close, {d}) + 1e-12)"
    VOLATILITY_FACTORS[f"UVOL_{d}D"] = f"Std(Max($close - Ref($close, 1), 0), {d}) / (Mean($close, {d}) + 1e-12)"
    VOLATILITY_FACTORS[f"MDD_{d}D"] = f"$close / (Max($close, {d}) + 1e-12) - 1"
    VOLATILITY_FACTORS[f"BBW_{d}D"] = f"(Mean($close, {d}) + 2*Std($close, {d})) / (Mean($close, {d}) - 2*Std($close, {d}) + 1e-12) - 1"
    VOLATILITY_FACTORS[f"RNG_{d}D"] = f"Mean($high - $low, {d}) / (Mean($close, {d}) + 1e-12)"

for d in [20, 30, 60]:
    VOLATILITY_FACTORS[f"VOV_{d}D"] = f"Std(Std($close, 5) / (Mean($close, 5) + 1e-12), {d})"


# ── 3. Momentum & Trend Enhanced ───────────────────────────────────
MOMENTUM_ENHANCED = {}

for d in [6, 12, 14, 24]:
    MOMENTUM_ENHANCED[f"RSI_{d}D"] = f"Sum(Greater($close - Ref($close, 1), 0), {d}) / (Sum(Abs($close - Ref($close, 1)), {d}) + 1e-12)"

MOMENTUM_ENHANCED["MACD"] = "Mean($close, 12) - Mean($close, 26)"
MOMENTUM_ENHANCED["MACD_SIGNAL"] = "Mean(Mean($close, 12) - Mean($close, 26), 9)"
MOMENTUM_ENHANCED["MACD_HIST"] = "(Mean($close, 12) - Mean($close, 26)) - Mean(Mean($close, 12) - Mean($close, 26), 9)"

for d in [5, 10, 20, 30, 60, 120]:
    MOMENTUM_ENHANCED[f"ROC_{d}D"] = f"$close / (Ref($close, {d}) + 1e-12) - 1"

for d in [10, 20, 30]:
    MOMENTUM_ENHANCED[f"ROCA_{d}D"] = f"($close / (Ref($close, {d}) + 1e-12) - 1) - Ref($close / (Ref($close, {d}) + 1e-12) - 1, {d})"

for d in W:
    MOMENTUM_ENHANCED[f"DC_{d}D"] = f"($close - Min($low, {d})) / (Max($high, {d}) - Min($low, {d}) + 1e-12)"
    MOMENTUM_ENHANCED[f"CUP_{d}D"] = f"Sum($close > Ref($close, 1), {d}) / {d}"
    MOMENTUM_ENHANCED[f"CDN_{d}D"] = f"Sum($close < Ref($close, 1), {d}) / {d}"
    MOMENTUM_ENHANCED[f"TREND_{d}D"] = f"($close - Ref($close, {d})) / (Sum(Abs($close - Ref($close, 1)), {d}) + 1e-12)"

for d in [20, 60]:
    MOMENTUM_ENHANCED[f"MAD_{d}D"] = f"(Mean($close, 5) - Mean($close, {d})) / (Mean($close, {d}) + 1e-12)"
    MOMENTUM_ENHANCED[f"TSH_{d}D"] = f"IdxMax($high, {d}) / {d}"
    MOMENTUM_ENHANCED[f"TSL_{d}D"] = f"IdxMin($low, {d}) / {d}"

MOMENTUM_ENHANCED["TMA"] = "(Mean($close, 5) - Mean($close, 20)) / (Mean($close, 20) + 1e-12)"


# ── 4. Candle Patterns ─────────────────────────────────────────────
CANDLE_FACTORS = {}

CANDLE_FACTORS["BODY_RATIO"] = "Abs($close - $open) / ($high - $low + 1e-12)"
CANDLE_FACTORS["UP_SHADOW"] = "($high - Greater($close, $open)) / ($high - $low + 1e-12)"
CANDLE_FACTORS["LOW_SHADOW"] = "(Less($close, $open) - $low) / ($high - $low + 1e-12)"
CANDLE_FACTORS["DOJI"] = "1 - Abs($close - $open) / ($high - $low + 1e-12)"
CANDLE_FACTORS["GAP"] = "($open - Ref($close, 1)) / (Ref($close, 1) + 1e-12)"
CANDLE_FACTORS["GAP_ABS"] = "Abs($open - Ref($close, 1)) / (Ref($close, 1) + 1e-12)"
CANDLE_FACTORS["INSIDE"] = "Less($high, Ref($high, 1)) * Greater($low, Ref($low, 1))"
CANDLE_FACTORS["EXPAND"] = "(($high - $low) - Ref($high - $low, 1)) / (Ref($high - $low, 1) + 1e-12)"
CANDLE_FACTORS["BULLISH"] = "($close - $open) / ($open + 1e-12)"
CANDLE_FACTORS["BEARISH"] = "($open - $close) / ($open + 1e-12)"

for d in W:
    CANDLE_FACTORS[f"CPR_{d}D"] = f"Mean(($close - $low) / ($high - $low + 1e-12), {d})"


# ── 5. Statistical Moments ─────────────────────────────────────────
STATS_FACTORS = {}

for d in [20, 30, 60]:
    STATS_FACTORS[f"SKEW_{d}D"] = f"Skew($close / (Ref($close, 1) + 1e-12) - 1, {d})"
    STATS_FACTORS[f"KURT_{d}D"] = f"Kurt($close / (Ref($close, 1) + 1e-12) - 1, {d})"

for d in W:
    STATS_FACTORS[f"UDVR_{d}D"] = f"(Std(Max($close - Ref($close, 1), 0), {d}) + 1e-12) / (Std(Min($close - Ref($close, 1), 0), {d}) + 1e-12)"
    STATS_FACTORS[f"EFF_{d}D"] = f"($close - Ref($close, {d})) / (Sum(Abs($close - Ref($close, 1)), {d}) + 1e-12)"
    STATS_FACTORS[f"WIN_{d}D"] = f"Sum(Greater($close - Ref($close, 1), 0), {d}) / {d}"
    STATS_FACTORS[f"SHRP_{d}D"] = f"($close / (Ref($close, {d}) + 1e-12) - 1) / (Std($close / (Ref($close, 1) + 1e-12) - 1, {d}) + 1e-12)"

for d in [20, 60]:
    STATS_FACTORS[f"CALMAR_{d}D"] = f"($close / (Ref($close, {d}) + 1e-12) - 1) / (Max(Max($high, {d}) / ($close + 1e-12) - 1, 0.01) + 1e-12)"


# ── 6. Cross-sectional & Relative ──────────────────────────────────
CROSS_FACTORS = {}

for d in [10, 20, 60]:
    CROSS_FACTORS[f"RS_{d}D"] = f"$close / (Ref($close, {d}) + 1e-12)"

for d in W:
    CROSS_FACTORS[f"EXC_{d}D"] = f"$close / (Mean($close, {d}) + 1e-12) - 1"

CROSS_FACTORS["MA_RATIO_5_20"] = "Mean($close, 5) / (Mean($close, 20) + 1e-12)"
CROSS_FACTORS["MA_RATIO_10_30"] = "Mean($close, 10) / (Mean($close, 30) + 1e-12)"
CROSS_FACTORS["MA_RATIO_20_60"] = "Mean($close, 20) / (Mean($close, 60) + 1e-12)"


# ── 7. All factors merged ──────────────────────────────────────────
ALL_ALPHA_FACTORS = {
    **{f"V_{k}": v for k, v in VOLUME_FACTORS.items()},
    **{f"VL_{k}": v for k, v in VOLATILITY_FACTORS.items()},
    **{f"M_{k}": v for k, v in MOMENTUM_ENHANCED.items()},
    **{f"C_{k}": v for k, v in CANDLE_FACTORS.items()},
    **{f"S_{k}": v for k, v in STATS_FACTORS.items()},
    **{f"X_{k}": v for k, v in CROSS_FACTORS.items()},
}

# Category count summary
_NEW_COUNT = sum([
    len(VOLUME_FACTORS),      # 30
    len(VOLATILITY_FACTORS),  # 38
    len(MOMENTUM_ENHANCED),   # 37
    len(CANDLE_FACTORS),      # 15
    len(STATS_FACTORS),       # 36
    len(CROSS_FACTORS),       # 9
])
print(f"[Alpha factors] {_NEW_COUNT} new factors defined")
