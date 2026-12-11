# M4 接口交接：最终范围

请整体使用此包的后端、配置、数据及示例响应；不要与旧版结果混用。接口 schema_version 为 `1.3`，universe_version 为 `final_2026_12_10`。既有客户表单字段和端点不变，资产键及数组有更新。

## 网站需要改的部分

1. 从 `GET /api/meta` 的 `universes` 动态生成列表：U1 三只、U2 八只 ETF；现金另列。删除旧 XSP/CGL，新增 XUS/CGL.C/XEC。资产输出字典统一含8个ETF加现金；U1中未参与资产为0。
2. 从 `asset_metadata` 读资产说明，不把 CGL.C 显示为 CAD 对冲黄金。访问对象时使用 `weights['CGL.C']`；不要写 `weights.CGL.C` 或按小数点拆分代码。
3. 替换旧的预存 JSON、曲线与指标。调用接口重新计算当前输入；不可把旧数字继续标为本次结果。CASH 不改成 CMR。
4. 元数据提供 `base_sleeve_weights`，仅为 ETF 内部分散基准；实际账户权重由客户现金目标、优化和费用决定，直接显示返回的 `weights` / `amounts_cad`。
5. 修改输入后清除或标记旧结果；只展示最近一次请求成功返回的内容。金额为 CAD，权重和收益为小数，展示百分比时乘100。

## 端点

| 请求 | 用途 |
|---|---|
| GET /api/meta | 范围、默认客户、资产说明、预设情景、基准权重及数据日期 |
| POST /api/calculate | 当前目标配置，以及可选的人为情景/现金流路径 |
| POST /api/backtest | 按本次客户输入重新计算历史绩效；不要传未来假设冲击 |
| POST /api/project | 未来金额的历史重抽样假设估算；不能称为实现收益 |

完整请求和新响应见 `web_examples/*.json`。框架无关的 fetch 示例见 `web_examples/frontend_api_example.js`，可运行的演示见 `portfolio_demo.html` / `.js`。

最小请求：

```json
{"universe":"U2","strategies":["AI_Overlay","Anchored_Historical","Markowitz"]}
```

预算模式需明确税后月收入、必要支出、其他支出和投入规则，不能由税前年薪自动推算。每月 CAD500 的完整例子为 `request_confirmed_contribution.json`。贷款余额作为负债披露，不再次从已给金融资产本金扣除。

如前端端口为5173：

```bash
python serve_portfolio_api.py --port 8000 --allow-origin http://localhost:5173
```

同源演示可直接打开后端根路径，不需要 CORS 参数。Python UI 可直接导入 `PortfolioService`；同一个实例复用数据与缓存。

## M4 验收

确认 U2 的配置表可出现 XUS、CGL.C、XEC；U1只使用XIC/XBB/CGL.C及现金。切换U1/U2、改金额或风险厌恶后结果应重新计算；市场情景请求中不再出现旧 XSP/CGL。结果含现金且总权重约为100%，费用后的金额合计对应返回的账户总额。输入错误时显示错误，不能保留旧结果作为成功结果。

后端已附数据、会计、时序、无未来数据泄漏、HTTP接口和投影的自动检查。此包没有代替 M4 验收其自己网站的布局或发布状态。
