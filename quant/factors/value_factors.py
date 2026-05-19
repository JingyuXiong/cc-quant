"""价值因子 — 价格反转、位置、分位数、均线"""
W = [5, 10, 20, 30, 60]
VALUE_FACTORS = {
    # 反转/动量
    **{f"REVERSAL_{d}D": f"Ref($close, {d}) / $close - 1" for d in W},
    # 价格位置 RSV
    **{f"RSV_{d}D": f"($close - Min($low, {d})) / (Max($high, {d}) - Min($low, {d}) + 1e-12)" for d in W},
    # 排名分位
    **{f"RANK_{d}D": f"Rank($close, {d})" for d in W},
    # 上分位数
    **{f"QTLU_{d}D": f"Quantile($close, {d}, 0.8) / $close" for d in W},
    # 下分位数
    **{f"QTLD_{d}D": f"Quantile($close, {d}, 0.2) / $close" for d in W},
    # 移动平均
    **{f"MA_{d}D": f"Mean($close, {d}) / $close" for d in W},
    # 最大值
    **{f"MAX_{d}D": f"Max($high, {d}) / $close" for d in W},
    # 最小值
    **{f"MIN_{d}D": f"Min($low, {d}) / $close" for d in W},
}
VALUE_FACTOR_DIRECTION = {
    **{f"REVERSAL_{d}D": -1 for d in W},
    **{f"RSV_{d}D": 1 for d in W},
    **{f"RANK_{d}D": 1 for d in W},
    **{f"QTLU_{d}D": -1 for d in W},
    **{f"QTLD_{d}D": 1 for d in W},
    **{f"MA_{d}D": -1 for d in W},
    **{f"MAX_{d}D": -1 for d in W},
    **{f"MIN_{d}D": 1 for d in W},
}
