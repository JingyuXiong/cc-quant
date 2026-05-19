"""动量因子 — 价格动能、量价关系、极值位置"""
W = [5, 10, 20, 30, 60]
MOMENTUM_FACTORS = {
    # K线实体
    "KMID": "($close-$open)/$open",
    "KLEN": "($high-$low)/$open",
    "KSFT": "(2*$close-$high-$low)/$open",
    "KUP": "($high-Greater($open, $close))/$open",
    "KLOW": "(Less($open, $close)-$low)/$open",
    # 净涨跌力
    **{f"SUMP_{d}D": f"Sum(Greater($close-Ref($close, 1), 0), {d}) / (Sum(Abs($close-Ref($close, 1)), {d}) + 1e-12)" for d in W},
    **{f"SUMN_{d}D": f"Sum(Greater(Ref($close, 1)-$close, 0), {d}) / (Sum(Abs($close-Ref($close, 1)), {d}) + 1e-12)" for d in W},
    **{f"SUMD_{d}D": f"(Sum(Greater($close-Ref($close, 1), 0), {d}) - Sum(Greater(Ref($close, 1)-$close, 0), {d})) / (Sum(Abs($close-Ref($close, 1)), {d}) + 1e-12)" for d in W},
    # 距前高天数
    **{f"IMAX_{d}D": f"IdxMax($high, {d}) / {d}" for d in W},
    # 距前低天数
    **{f"IMIN_{d}D": f"IdxMin($low, {d}) / {d}" for d in W},
    # 量价相关性
    **{f"CORR_{d}D": f"Corr($close, $volume, {d})" for d in W},
}
MOMENTUM_FACTOR_DIRECTION = {
    "KMID": 1, "KLEN": -1, "KSFT": 1, "KUP": -1, "KLOW": 1,
    **{f"SUMP_{d}D": 1 for d in W},
    **{f"SUMN_{d}D": -1 for d in W},
    **{f"SUMD_{d}D": 1 for d in W},
    **{f"IMAX_{d}D": -1 for d in W},
    **{f"IMIN_{d}D": 1 for d in W},
    **{f"CORR_{d}D": 1 for d in W},
}
