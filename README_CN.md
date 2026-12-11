# M4 最终 ETF Universe 交接包

此包整体替换此前模型包。市场数据截至 2025-12-31；不是实时行情或真实资金交易系统。模型流程与原课堂流程图相同，仅适配最终 ETF 范围、重算结果并更新接口示例。

## 最终范围

| Universe | 可投资 ETF | 现金 |
|---|---|---|
| U1 | XIC、XBB、CGL.C | CASH |
| U2 | XIC、XUS、XFH、XBB、CGL.C、CGR、CIF、XEC | CASH |

依据新工作簿 `universes` 表：XSP 被 XUS 替换，CGL 被 CGL.C 替换，U2 新增 XEC。CMR 只用于相关性候选分析，不在声明的投资范围内。CASH 仍是零名义收益的账户现金；没有用 CMR 代理现金。

XUS 与 XSP、CGL.C 与 CGL 是不同的基金/份额，不能只改代码后沿用旧价格。CGL.C 为未对冲黄金份额；源数据代码为 CGL-C.TO，接口代码固定为 CGL.C。

## 启动与复现

在本目录执行：

```bash
python -m pip install -r requirements.txt
python serve_portfolio_api.py --port 8000
```

打开 `http://127.0.0.1:8000/` 查看现有演示页面。

```bash
python run_model.py
```

后一个命令重跑无定投、每月 CAD500 两种历史比较，生成接口示例、未来金额假设估算并执行检查。已附本次结果，启动网站不必先跑完整回测。

## 保留的方法与明确的适配假设

沿用 Ridge 预测、25%预测与75%历史均值混合、历史 Ledoit–Wolf 协方差、均值方差效用、SLSQP、分散基准附近有限调整、交易费用及不交易区间。参数没有为新结果重新调优。各策略使用同一套最终数据、日期、客户现金流及实际费率；已看过的历史期间仍属于开发比较，不能称为独立的新测试。

新表只提供范围，没有规定分散基准权重。为延续原来的 50%股票及行业ETF、35%债券、15%黄金结构，采用以下透明政策，比例为 ETF 部分内部权重：

| ETF | U1 | U2 |
|---|---:|---:|
| XIC | 50% | 15% |
| XUS | — | 15% |
| XFH | — | 5% |
| XBB | 35% | 35% |
| CGL.C | 15% | 15% |
| CGR | — | 5% |
| CIF | — | 5% |
| XEC | — | 5% |

U2 原 XFH 的10%均分为 XFH5%与XEC5%，其余基准比例保留。这是事先声明的政策假设，不是数据给出的最优比例。账户总权重还包括应急现金，因此不等于此表。初始金融资产 CAD20,100，现金目标 CAD10,000；贷款不直接从账户本金扣除。

预设市场冲击沿用原情景：旧 XSP/CGL 的假设分别转到 XUS/CGL.C，新增 XEC 采用与 XFH 相同的示例股票冲击。它们是人为压力情景，并非新闻预测或经数据估计的 ETF 特定冲击。

## 数据与结果

`data/model_source.xlsx` 保留上传文件原样。有效价格来自 `adjusted_close_cad`；八个资产的日收益均与 `correlation_daily_returns` 核对一致。月收益从同一套调整后价格生成，共130个完整月；保留2015年用于训练预热。新表中旧 Readme、etf_list、日/月收益旧表及摘要仍存在旧代码，它们不定义本次范围；旧月收益只核对未变资产。20个给定相关性值复核通过，全样本相关性仅用于审计，未用于历史决策。

`results/data_audit.json` 记录范围、日期、数据哈希和核对误差。数值一致不等于所有外部来源都已独立核实；CGR/CIF 原始供应商摘录仍未提供，保留此前来源限制。

- `results/no_flows/`：历史主比较，无定期转入/转出。
- `results/monthly_500/`：每月末投入 CAD500 的另一个情景。
- `results/all_metrics_with_principal.csv`：全部策略指标、外部投入与账户增值。
- `results/presentation_metrics.csv`：AI、同约束无AI、固定分散配置三项主要比较。
- 各情景下 `backtest_metrics.csv`、`portfolio_history.csv`、`allocation_targets.csv`、`trades.csv`：指标、曲线、目标和实际交易。
- `results/five_year_illustration.json`：历史区块重抽样、固定当前配置政策的五年假设估算；不是未来AI滚动调仓的历史回测，也不是收益保证。
- `results/validation.json`：本次自动检查结果。M4 自己的网站仍需在其浏览器验收。

比较中保留普通 Markowitz 与其他现有对照策略。本次范围更新没有额外加入新的外部指数 benchmark。

用户的模型 workflow 单页及讲稿没有列具体代码、数量或绩效数值，因此不用改。组内其他位置如出现旧 ETF 名单、对冲描述、旧权重或旧收益数值，需要使用本包替换。
