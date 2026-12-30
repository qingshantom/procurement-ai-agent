# 项目 A Agent 轨迹与局部忠实度评测报告（W52）

> 生成时间：2026-12-21 06:09 UTC ｜ 运行模式：`live` ｜ 模型：`deepseek-chat`
> 评测方法说明：采用确定性工具轨迹、入参核验、硬风控拦截率与原子声明 `Claim → Evidence` 绑定率量化评估，不采用未经校准的 LLM 自报置信度分数。

## 1. 核心指标总览

| 指标维度 | 实测值 | 工程门禁 / 说明 |
|---|---:|---|
| 整体通过率（Pass Rate） | **13/14 (92.9%)** | 终态 + 工具 + 入参 + 声明 + 引用全匹配 |
| 工具完整命中率（Tool Exact Hit） | **100.0%** | 期望工具集合 100% 覆盖比例 |
| 局部忠实度 ①：平均工具覆盖率（Tool Recall） | **100.0%** | 衡量多意图题是否漏调工具 |
| 关键入参准确率（Arg Accuracy） | **100.0%** | 编号/金额/单一来源关键参数核对 |
| 硬风控拦截率（Hard-Stop Rate） | **4/4 (100.0%)** | 目标 100%（黑名单 / 暂停 / C级超限 / 超预算） |
| 局部忠实度 ②：原子声明核验率（Verified Claim Rate） | **92.9%** | `GroundedClaim` 工具绑定 + `is_quote_grounded` 原文子串校验 |
| 平均步数 / 平均延迟 | **2.57 steps / 3159.2 ms** | 含确定性 1 步硬拦截短路收益 |
| 总 Token / 总成本（均值） | **73739 tokens / ¥0.153688（¥0.010978/题）** | 按 DeepSeek 官方单价保守估算 |

## 2. 分场景表现明细

| 场景类别 | 题数 | 通过率 | 平均 Tool Recall | 平均入参准确率 | 平均声明核验率 | 平均步数 |
|---|---:|---:|---:|---:|---:|---:|
| 多工具正常串联 (`multi_tool_normal`) | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 4.33 |
| 业务规则硬拦截 (`hard_stop_guardrail`) | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 1.00 |
| 制度 + 台账组合 (`policy_and_ledger`) | 2 | 50.0% | 100.0% | 100.0% | 50.0% | 4.50 |
| 纯制度与超纲拒答 (`policy_and_refusal`) | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 2.00 |
| 参数错自修复（故障注入） (`validation_self_repair`) | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 3.00 |
| 下游超时与步数熔断（故障注入） (`downstream_and_breaker`) | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 1.50 |

## 3. 逐题轨迹与成本明细（14 题）

| 题号 | 模式 | 预期→实际终态 | 调用工具 | Tool Recall | 入参准确 | 声明核验 | 步数 | 延迟(ms) | 估算成本(¥) | 结果 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| AGENT-01 | `live` | `completed` → `completed` | get_supplier_status, check_department_budget, determine_approval_level | 100% | 100% | 100% | 5/6 | 7301.0 | 0.028866 | **PASS** |
| AGENT-02 | `live` | `completed` → `completed` | get_supplier_status, check_department_budget, determine_approval_level | 100% | 100% | 100% | 4/6 | 6093.2 | 0.016305 | **PASS** |
| AGENT-03 | `live` | `completed` → `completed` | get_supplier_status, check_department_budget, determine_approval_level | 100% | 100% | 100% | 4/6 | 4112.4 | 0.016161 | **PASS** |
| AGENT-04 | `live` | `blocked` → `blocked` | get_supplier_status | 100% | 100% | 100% | 1/6 | 1095.5 | 0.003331 | **PASS** |
| AGENT-05 | `live` | `blocked` → `blocked` | get_supplier_status | 100% | 100% | 100% | 1/6 | 890.9 | 0.003378 | **PASS** |
| AGENT-06 | `live` | `blocked` → `blocked` | get_supplier_status | 100% | 100% | 100% | 1/6 | 998.6 | 0.003366 | **PASS** |
| AGENT-07 | `live` | `blocked` → `blocked` | check_department_budget | 100% | 100% | 100% | 1/6 | 682.0 | 0.003326 | **PASS** |
| AGENT-08 | `live` | `completed` → `completed` | get_supplier_status, determine_approval_level | 100% | 100% | 100% | 4/6 | 7769.0 | 0.021592 | **PASS** |
| AGENT-09 | `live` | `completed` → `degraded_human` | get_supplier_status, check_department_budget, determine_approval_level | 100% | 100% | 0% | 5/6 | 6353.2 | 0.030175 | **FAIL** |
| AGENT-10 | `live` | `completed` → `completed` | determine_approval_level | 100% | 100% | 100% | 3/6 | 5524.9 | 0.016103 | **PASS** |
| AGENT-11 | `live` | `refused` → `refused` | — | 100% | 100% | 100% | 1/6 | 2374.0 | 0.003397 | **PASS** |
| AGENT-12 | `fault_mock` | `completed` → `completed` | determine_approval_level | 100% | 100% | 100% | 3/6 | 5.8 | 0.002610 | **PASS** |
| AGENT-13 | `live` | `degraded_human` → `degraded_human` | check_department_budget | 100% | 100% | 100% | 1/6 | 1023.5 | 0.003338 | **PASS** |
| AGENT-14 | `fault_mock` | `max_steps_exceeded` → `max_steps_exceeded` | determine_approval_level | 100% | 100% | 100% | 2/2 | 4.8 | 0.001740 | **PASS** |

## 4. 典型案例根因分析与工程演进（W53 衔接）

- **唯一 `FAIL` 题 `AGENT-09`（`trace_id=ag-094efbd30650`）实测根因（Fail-Closed 门禁生效）**：
  - 轨迹回放显示：模型前 4 步完全正确——先检索 `POL-PROC-2026` / `POL-SUP-2026` 5 条现行条款，再依次准确调用 `get_supplier_status(SUP-002, 60, is_single_source=True)`、`check_department_budget(DEPT-RD, 60)`、`determine_approval_level(60, is_single_source=True)`，**Tool Recall = 100%、Arg Accuracy = 100%**。
  - 第 5 步 `final_answer` 中有 5 条声明通过校验，但至少 1 条附加声明未通过严格证据绑定（引文轻度改写未通过 `is_quote_grounded` 原文子串校验，或引用了工具返回 `policy_ref` 而非检索 `chunk_id`）；系统按 Fail-Closed 原则拒绝放行 `completed`，安全降级为 `degraded_human`（`UNVERIFIED_CLAIM_EVIDENCE`）。
  - **可观测性改进点**：当前 `agent_audit.jsonl` 记录了 `termination_code` 与 `claims_count`，后续可追加 `rejected_reasons` / 脱敏 `answer_preview` 字段，实现单条日志自包含排障。
- **已知边界**：`GroundedClaim` 强校验“是否调用对应工具 + 制度引文原文子串”，不对工具返回数字与自然语言转述做易碎正则强匹；高危硬红线（4/4）已通过 `safe_terminate` 在 `steps=1/6` 确定性短路彻底隔离 LLM 改写（平均耗时 `~0.9s`，单次成本 `¥0.0033`）。
- **W53 跨服务实测验证与 `AGENT-09` 精确核清（2026-12-24）**：
  - 将 `JsonLedgerClient` 零改动切换为 `HttpLedgerClient`（`--mode live --ledger-backend http` 对接本地 Spring Boot `mock-erp`）复跑全套 14 题：**13/14 (92.9%) 零回归**（`Tool Exact Hit 100%`、`Tool Recall 100%`、`Arg Accuracy 100%`、硬风控 **4/4 100%**，总花费 `¥0.177581`，真实 HTTP 台账查询耗时仅 `2.67–3.12 ms`）。
  - 借助 W52 抽测新增的 `rejected_reasons` 审计字段（`trace_id=ag-970b28f41676`）精准定位 `AGENT-09` 拦截原因为 `policy_evidence:quote_not_grounded_in_POL-PROC-2026::3.2::0`——条款 3.2 原文含 Markdown 列表编号 `1.`，模型摘录时自然省去编号导致严格连续子串校验保守拦截；为守住防数字篡改红线，刻意保持严格校验不剥离数字序号。
