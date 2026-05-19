"""质量因子 — 波动率、趋势质量、成交量特征"""
W = [5, 10, 20, 30, 60]
QUALITY_FACTORS = {
    # 波动率
    **{f"STD_{d}D": f"Std($close, {d}) / $close" for d in W},
    # 回归斜率
    **{f"BETA_{d}D": f"Slope($close, {d}) / $close" for d in W},
    # 趋势拟合度
    **{f"RSQR_{d}D": f"Rsquare($close, {d})" for d in W},
    # 趋势残差
    **{f"RESI_{d}D": f"Resi($close, {d}) / $close" for d in W},
    # 成交量均线
    **{f"VMA_{d}D": f"Mean($volume, {d}) / ($volume + 1e-12)" for d in W},
    # 成交量波动
    **{f"VSTD_{d}D": f"Std($volume, {d}) / ($volume + 1e-12)" for d in W},
    # 量价强度
    **{f"VSUMP_{d}D": f"Sum(Greater($volume-Ref($volume, 1), 0), {d}) / (Sum(Abs($volume-Ref($volume, 1)), {d}) + 1e-12)" for d in W},
}
QUALITY_FACTOR_DIRECTION = {
    **{f"STD_{d}D": -1 for d in W},
    **{f"BETA_{d}D": 1 for d in W},
    **{f"RSQR_{d}D": 1 for d in W},
    **{f"RESI_{d}D": -1 for d in W},
    **{f"VMA_{d}D": -1 for d in W},
    **{f"VSTD_{d}D": -1 for d in W},
    **{f"VSUMP_{d}D": 1 for d in W},
}
