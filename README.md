# CC Quant — A股多因子量化交易系统

12 因子、6 类经济逻辑、52 个月 OOS 验证。

## 系统架构

```
数据层 → 因子层 → IC验证 → 行业中性 → Alpha模型 → 回测
```

## 核心脚本

| 功能 | 脚本 | 说明 |
|------|------|------|
| 因子全量验证 | `scripts/all_factors_final.py` | 102因子→IC+OOS+去重 |
| 行业中性化 | `scripts/industry_neutral.py` | 剥离行业Beta |
| 市场中性回测 | `scripts/market_neutral.py` | 多空对冲纯Alpha |
| 现实回测 | `scripts/realistic_backtest.py` | 含交易/融券成本 |
| Alpha模型 | `scripts/alpha_model.py` | IC_IR加权组合 |
| 因子库 | `quant/factors/factor_library.py` | 学术因果因子定义 |

## 数据下载

| 脚本 | 数据 |
|------|------|
| `download_baostock.py` | 日线行情 |
| `download_pe_pb_full.py` | PE/PB/PS/PCF 2010-2022 |
| `download_profit_history.py` | ROE/毛利率 2010-2021(断点续传) |
| `convert_to_qlib.py` | parquet→Qlib binary |

## 快速开始

```bash
pip install -r requirements.txt
python scripts/all_factors_final.py
```

需要 Qlib 数据：`~/.qlib/qlib_data/cn_data/` 和 `data/qlib_data_cn_1d_latest/`

## 当前状态

12因子(反转/流动性/尾部/价值/成交量/质量)，2010-2018训练，2021-2026 OOS，市场中性Net Sharpe 0.55

详见 `量化系统现状与路线图.md`
