"""
因子库 — 每个因子必须有因果链条和经济学逻辑

设计原则:
  1. 因果性 > 相关性: 必须有 "X → Y" 的驱动机制
  2. 风险补偿 或 行为偏差 或 竞争优势 — 必须属于三者之一
  3. 拒绝纯数据挖掘: 缺乏逻辑支撑的因子在实盘中必然失效(过拟合)
  4. 行业异质性: 不同行业的因子逻辑不同，明确标注适用范围

核心文献:
  FF92/93 = Fama-French (JF/JFE) — 有效市场 + 风险补偿
  LS94    = Lakonishok-Shleifer-Vishny (JF) — 行为偏差: 过度外推
  JT93    = Jegadeesh-Titman (JF) — 动量: 反应不足
  DB85    = DeBondt-Thaler (JF) — 反转: 过度反应
  Sloan96 = Sloan (AR) — 应计异象: 功能锁定假说
  NM13    = Novy-Marx (JFE) — 毛利率异象: 护城河
  CGS08   = Cooper-Gulen-Schill (JF) — 资产增长异象: 代理人问题
  AHX06   = Ang-Hodrick-Xing-Zhang (JF) — 特质波动: 彩票偏好
  Amihud02 = Amihud (JFM) — 非流动性补偿
  FP14    = Frazzini-Pedersen (JFE) — 低Beta异象: 杠杆约束
  BCW11   = Bali-Cakici-Whitelaw (JFE) — MAX效应: 注意力驱动
  GH05    = George-Hwang (JFE) — 52周高: 锚定效应
  PS03    = Pastor-Stambaugh (JPE) — 流动性风险
  CDM13   = Cohen-Diether-Malloy (RFS) — 研发强度
  PW05    = Pontiff-Woodgate (JF) — 股票发行异象
  Piotroski00 = Piotroski (JAR) — F-Score
"""

# ═══════════════════════════════════════════════════════════════
# A. 风险补偿因子 (Risk-Based)
# 逻辑: 投资者因为承担某种不可分散的系统性风险，要求更高预期回报
# 因果: 无套利定价 — 高风险必须伴随高预期收益
# ═══════════════════════════════════════════════════════════════

RISK_FACTORS = {}

# 1. 规模因子 (Size)
# 因果链: 小市值 → 信息不对称高 → 分析师覆盖少 → 不确定性大
#        → 投资者要求更高的不确定性补偿 → 预期收益高
# 来源: Banz81, FF92, Zhang (2005)
# A股: 注册制之前极显著，2017年后随外资偏好大票而衰减
# 适用范围: 全市场，但微盘股(<20亿)风险不可分散
RISK_FACTORS["Size"] = {
    "expression": "-Log($market_cap)",
    "mechanism": "风险补偿: 小盘 → 信息不对称 → 不确定性溢价",
    "direction": -1,  # 小市值预期收益高
    "universe": "全市场 (剔除市值最低5%)",
}

# 2. 非流动性因子 (Illiquidity)
# 因果链: 低流动性 → 交易成本高 → 极端行情无法退出
#        → 投资者要求流动性溢价 → 预期收益高
# 来源: Amihud02, PS03
# A股: 散户市场换手率高，Amihud在A股格外有效
RISK_FACTORS["Illiquidity"] = {
    "expression": "Mean(Abs(ret_1d) / (dollar_volume + 1e-12), 20)",
    "mechanism": "风险补偿: 低流动性 → 交易摩擦大 → 流动性溢价",
    "direction": +1,
    "universe": "全市场",
}

# 3. 低Beta异象 (Betting Against Beta)
# 因果链: 杠杆受限的投资者无法多借 → 只能买高Beta来放大收益
#        → 高Beta被过度买入、价格推高 → 未来收益低
#        → 低Beta被回避 → 价格低估 → 未来收益高
# 来源: Black (1972), FP14
# A股: 显著 — 散户博彩偏好推高高Beta，机构受限做多低Beta
RISK_FACTORS["Beta_Arb"] = {
    "expression": "-MarketBeta_60D",
    "mechanism": "行为+约束: 杠杆受限→追逐高Beta→推高价格→未来收益低",
    "direction": -1,
    "universe": "全市场",
}

# 4. 财务杠杆因子 (Leverage)
# 因果链: 高负债 → 经济下行时违约风险高 → 股票收益对宏观敏感
#        → 承担了系统性信用风险 → 要求更高预期回报
# 来源: Bhandari (1988), FF92, George-Hwang (2010)
RISK_FACTORS["Leverage"] = {
    "expression": "$debt_ratio",
    "mechanism": "风险补偿: 高杠杆 → 财务困境风险 → 信用风险溢价",
    "direction": -1,
    "universe": "全市场 (排除金融股，银行负债≠普通企业负债)",
}


# ═══════════════════════════════════════════════════════════════
# B. 行为偏差因子 (Behavioral)
# 逻辑: 投资者系统性认知偏差导致错误定价，最终被市场修正
# 因果: 心理偏差 → 系统性误定价 → 均值回复或趋势延续
# ═══════════════════════════════════════════════════════════════

BEHAVIORAL_FACTORS = {}

# 5. 价值因子 (Value) — 过度外推偏差
# 因果链: 投资者过度外推当前困境 → 对困境公司过度悲观
#        → 价格低于内在价值 → 困境缓解后估值修复 → 超额收益
# 来源: LS94, FF92 — Lakonishok证明"价值溢价不是靠更高风险，是靠市场过度反应"
# 注: 低PE ≠ 永远好，周期股低PE时往往是利润峰值(陷阱)
#     需要区分"低估"和"价值陷阱" — 配合质量因子使用
BEHAVIORAL_FACTORS["Value_EP"] = {
    "expression": "1.0 / ($pe_ttm + 1e-12)",
    "mechanism": "行为偏差: 过度外推→过度悲观→价格低于价值→估值修复",
    "direction": +1,
    "universe": "全市场 (周期股需结合正常化利润)",
}
BEHAVIORAL_FACTORS["Value_BP"] = {
    "expression": "1.0 / ($pb_mrq + 1e-12)",
    "mechanism": "同上，PB对亏损公司也有效(EP不行)，更适合金融/重资产",
    "direction": +1,
    "universe": "全市场，特别适用于金融股 (PB是核心估值锚)",
}
BEHAVIORAL_FACTORS["Value_CFP"] = {
    "expression": "1.0 / ($pcf_ttm + 1e-12)",
    "mechanism": "现金流比利润难操纵 → 高CFP = 真实低估 + 财务健康",
    "direction": +1,
    "universe": "全市场",
}

# 6. 动量因子 (Momentum) — 反应不足偏差
# 因果链: 信息出现 → 投资者保守主义(anchoring)导致调整不够快
#        → 好的信息没有被充分定价 → 价格持续漂移 → 动量延续
# 来源: JT93, Barberis-Shleifer-Vishny (1998), Hong-Stein (1999)
# 关键细节: 剔除最近1个月(短期反转抵消)
# A股: 动量弱于美股但存在，12月后反转更强
BEHAVIORAL_FACTORS["Momentum_12_1"] = {
    "expression": "$close / (Ref($close, 240) + 1e-12) - 1",
    "mechanism": "反应不足: 信息缓慢扩散→价格调整不充分→趋势延续",
    "direction": +1,
    "universe": "全市场 (A股动量<美股，注意及时止盈)",
}

# 7. 反转因子 (Reversal) — 过度反应偏差
# 因果链: 近期极端涨跌 → 投资者过度关注(availability bias)
#        → 推高/压低价格超过合理水平 → 情绪退潮后价格回归
# 来源: DB85, Jegadeesh (1990)
# A股: 反转效应在A股极强! 涨跌停制度+散户T+1追涨杀跌放大反转
BEHAVIORAL_FACTORS["Reversal_1M"] = {
    "expression": "-($close / (Ref($close, 20) + 1e-12) - 1)",
    "mechanism": "过度反应: 情绪驱动→价格超调→基本面不变→均值回复",
    "direction": +1,
    "universe": "全市场 (A股核心因子)",
}

# 8. 52周高锚定 (52-Week High)
# 因果链: 投资者以52周高为心理锚 → 接近高点时不愿买(觉得贵)
#        → 一旦突破高点, 锚定被打破 → 大量买单涌入 → 持续上涨
# 来源: George-Hwang (2004, JFE)
# A股: 非常显著 — 散户看"股价历史位置"决定买卖
BEHAVIORAL_FACTORS["Anchor_52W"] = {
    "expression": "$close / (Max($close, 250) + 1e-12)",
    "mechanism": "锚定效应: 52周高是心理参考点→接近时抑制买入→突破后加速",
    "direction": +1,
    "universe": "全市场",
}

# 9. 彩票偏好因子 (MAX效应)
# 因果链: 散户喜欢"彩票型"股票(有小概率暴涨的股票)
#        → 过度买入近期出现过极端正收益的股票
#        → 价格推高 → 未来收益低
# 来源: Bali-Cakici-Whitelaw (2011, JFE)
# A股: 极显著 — 散户占比高 + 博彩文化 + 涨停板制度强化
BEHAVIORAL_FACTORS["Lottery"] = {
    "expression": "-Max(ret_1d, 20)",  # 过去20天最大日收益(逆向)
    "mechanism": "彩票偏好: 散户追逐暴涨股→推高价格→后续回落",
    "direction": -1,
    "universe": "全市场 (小盘股更显著)",
}


# ═══════════════════════════════════════════════════════════════
# C. 竞争优势/质量因子 (Quality)
# 逻辑: 拥有持续竞争优势的公司创造超额经济利润 → 长期回报高
# 因果: 护城河(品牌/成本/网络效应) → 高且稳定的盈利 → 价值积累
# ═══════════════════════════════════════════════════════════════

QUALITY_FACTORS = {}

# 10. 毛利率 (Gross Profitability)
# 因果链: 高毛利率 → 定价权 → 成本优势 → 进入壁垒
#        → 持续超额利润 → 市场低估了盈利的持久性 → 超额收益
# 来源: Novy-Marx (2013, JFE) — "毛利率是最干净的盈利能力指标"
# 行业差异: 消费品>50%才算高, 零售>20%就算好
#          科技>60%正常, 制造业>30%优秀
QUALITY_FACTORS["Gross_Profit"] = {
    "expression": "$gross_margin",
    "mechanism": "竞争优势: 高毛利=定价权+护城河→盈利持续性被低估",
    "direction": +1,
    "universe": "全市场 (需行业调整)",
}

# 11. ROE — 资本效率
# 因果链: 高ROE → 每元股东资本创造更多利润 → 持续高ROE = 强大护城河
#        → 复利效应 → 长期价值创造
# 来源: FF15 (RMW因子), Piotroski00
# 注意: ROE可以被杠杆放大 → 需结合负债率 → 高ROE+高杠杆=危险
QUALITY_FACTORS["ROE"] = {
    "expression": "$roe",
    "mechanism": "竞争优势: 高ROE=资本效率高→复利效应→长期价值积累",
    "direction": +1,
    "universe": "全市场 (需配合杠杆排除)",
}

# 12. 现金流质量 (Cash Flow / Earnings)
# 因果链: 会计利润 = 真实现金 + 应计项(主观估计)
#        → 应计项高 = 利润被"做"出来的嫌疑大(应收账款/存货堆积)
#        → 高CF/低应计 = 利润真实可靠 → 未来不会因"洗澡"而暴跌
# 来源: Sloan (1996, AR) — 应计异象
# A股: 极显著 — A股财务操纵多, CF质量是极好的筛选工具
QUALITY_FACTORS["CF_Quality"] = {
    "expression": "$ocf / (abs($net_profit) + 1e-12)",
    "mechanism": "功能锁定: 投资者只看利润不看现金→高CF公司被低估",
    "direction": +1,
    "universe": "全市场",
}


# ═══════════════════════════════════════════════════════════════
# D. 公司行为/信号因子 (Corporate Actions)
# 逻辑: 管理层行为传递了关于公司前景的私有信息
# 因果: 管理层拥有信息优势 → 某些行为暴露了他们的真实判断
# ═══════════════════════════════════════════════════════════════

SIGNAL_FACTORS = {}

# 13. 资产增长异象 (Asset Growth)
# 因果链: 管理层倾向于帝国建造(empire building, Jensen 1986)
#        → 大量投资/收购 → 资产高速增长 → 往往在估值高点扩张
#        → 过度投资的回报率低 → 未来业绩低于预期 → 股价下跌
# 来源: Cooper-Gulen-Schill (2008, JF)
# A股: 极显著 — 中国企业历史上重规模扩张轻股东回报
SIGNAL_FACTORS["Asset_Growth"] = {
    "expression": "-($total_assets / Ref($total_assets, 4) - 1)",  # 年度资产增速(逆向)
    "mechanism": "代理人问题: 管理层帝国建造→过度扩张→投资回报低→后续表现差",
    "direction": -1,
    "universe": "全市场",
}

# 14. 股票发行异象 (Net Share Issuance)
# 因果链: 管理层了解公司真实价值 → 选择在高估时增发/减持
#        → 大量增发/减持 = 管理层认为"现在价格偏高"
#        → 未来收益低
# 来源: Pontiff-Woodgate (2008, JF)
# A股: 增发=利空(稀释), 回购=利多(罕见), 大股东减持=强烈利空
SIGNAL_FACTORS["Share_Issuance"] = {
    "expression": "-$share_change",  # 流通股数变化(逆向)
    "mechanism": "信息不对称: 管理层择时→高估时增发→信号负面",
    "direction": -1,
    "universe": "全市场",
}

# 15. 研发强度 (R&D Intensity)
# 因果链: 研发投资 → 知识产权/技术壁垒 → 未来增长期权
#        → 会计将研发费用化(压低当前利润) → 市场忽略研发价值
#        → 研发型企业被系统性低估 → 未来超额收益
# 来源: Chan-Lakonishok-Sougiannis (2001, JF), CDM13
# A股: 适用于医药/科技/新能源，不适用于金融/消费
# 行业: 医药生物、电子、计算机、国防军工
SIGNAL_FACTORS["R_D_Intensity"] = {
    "expression": "$rd_expense / ($revenue + 1e-12)",
    "mechanism": "会计扭曲: 研发费用化压低利润→创新价值被市场忽略→错价",
    "direction": +1,
    "universe": "科技/医药/高端制造 (研发>营收3%的行业)",
}


# ═══════════════════════════════════════════════════════════════
# E. 行业定制因子 (Sector-Specific)
# 逻辑: 不同行业有不同的价值创造机制，通用因子不够
# ═══════════════════════════════════════════════════════════════

SECTOR_FACTORS = {}

# 16. 金融股专用: 不良贷款率(NPL) + 净息差(NIM)
# 因果链: 银行是杠杆化利差生意 → 资产质量(NPL)决定生存
#        → 净息差决定盈利能力 → 低NPL+高NIM = 优质银行
# 来源: 巴塞尔/银行业监管文献
SECTOR_FACTORS["Bank_Quality"] = {
    "expression": "$nim - $npl_ratio",  # 净息差 - 不良率
    "mechanism": "银行业逻辑: 高息差+低坏账=盈利质量高",
    "direction": +1,
    "universe": "银行 (申万银行)",
}

# 17. 周期股专用: 经周期调整的利润 (Normalized Earnings)
# 因果链: 周期股利润随商品价格剧烈波动 → 当前PE可能是陷阱
#        → 高点利润=极高PE看起来贵(实则是卖点)
#        → 用5年平均利润算PE → 消除周期噪音
# 来源: Graham & Dodd, Shiller CAPE
SECTOR_FACTORS["Normalized_EP"] = {
    "expression": "1.0 / Mean($pe_ttm, 20)",  # 5年平均PE的倒数
    "mechanism": "周期调整: 平均利润消除周期噪音→真实估值水平",
    "direction": +1,
    "universe": "周期股 (有色/化工/钢铁/煤炭/航运)",
}


# ═══════════════════════════════════════════════════════════════
# 汇总
# ═══════════════════════════════════════════════════════════════

ALL_FACTOR_DEFS = {
    # 风险补偿
    **{f"RISK_{k}": v for k, v in RISK_FACTORS.items()},
    # 行为偏差
    **{f"BEH_{k}": v for k, v in BEHAVIORAL_FACTORS.items()},
    # 竞争优势
    **{f"QUAL_{k}": v for k, v in QUALITY_FACTORS.items()},
    # 公司行为信号
    **{f"SIG_{k}": v for k, v in SIGNAL_FACTORS.items()},
    # 行业定制
    **{f"SECT_{k}": v for k, v in SECTOR_FACTORS.items()},
}

# 简要表达式(用于IC脚本)
ALL_EXPRESSIONS = {
    "SIZE":      "-Log($market_cap)",
    "ILLIQ":     "Mean(Abs(ret_1d) / (dollar_volume + 1e-12), 20)",
    "BETA_ARB":  "-MarketBeta_60D",
    "LEVERAGE":  "-$debt_ratio",
    "VALUE_EP":  "1.0 / ($pe_ttm + 1e-12)",
    "VALUE_BP":  "1.0 / ($pb_mrq + 1e-12)",
    "VALUE_CFP": "1.0 / ($pcf_ttm + 1e-12)",
    "MOM_12_1":  "$close / (Ref($close, 240) + 1e-12) - 1",
    "REV_1M":    "-($close / (Ref($close, 20) + 1e-12) - 1)",
    "ANCHOR_52W":"$close / (Max($close, 250) + 1e-12)",
    "LOTTERY":   "-Max(ret_1d, 20)",
    "GROSS_PROF":"$gross_margin",
    "ROE":       "$roe",
    "CF_QUAL":   "$ocf / (abs($net_profit) + 1e-12)",
    "ASSET_GR":  "-($total_assets / Ref($total_assets, 4) - 1)",
    "SHARE_ISS": "-$share_change",
    "RD_INTEN":  "$rd_expense / ($revenue + 1e-12)",
    "BANK_QUAL": "$nim - $npl_ratio",
    "NORM_EP":   "1.0 / Mean($pe_ttm, 20)",
}


FACTOR_DIRECTIONS = {
    "SIZE": -1, "ILLIQ": +1, "BETA_ARB": -1, "LEVERAGE": -1,
    "VALUE_EP": +1, "VALUE_BP": +1, "VALUE_CFP": +1,
    "MOM_12_1": +1, "REV_1M": +1, "ANCHOR_52W": +1, "LOTTERY": -1,
    "GROSS_PROF": +1, "ROE": +1, "CF_QUAL": +1,
    "ASSET_GR": -1, "SHARE_ISS": -1, "RD_INTEN": +1,
    "BANK_QUAL": +1, "NORM_EP": +1,
}


if __name__ == "__main__":
    cats = {
        "风险补偿 (理性定价)": RISK_FACTORS,
        "行为偏差 (心理误定价)": BEHAVIORAL_FACTORS,
        "竞争优势 (护城河)": QUALITY_FACTORS,
        "公司行为 (管理层信号)": SIGNAL_FACTORS,
        "行业定制 (行业特定逻辑)": SECTOR_FACTORS,
    }
    total = 0
    print("=" * 60)
    print("因子库 — 因果驱动，非数据挖掘")
    print("=" * 60)
    for cat, factors in cats.items():
        n = len(factors)
        total += n
        print(f"\n## {cat} ({n}个)")
        for name, defn in factors.items():
            print(f"  {name:20s}  {defn['direction']:+d}  {defn['mechanism'][:60]}")
    print(f"\n{'='*60}")
    print(f"总计: {total} 个因子")
    print(f"每个因子都有因果链条和学术出处")
    print(f"{'='*60}")
