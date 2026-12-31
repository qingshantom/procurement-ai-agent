# 《企业采购与供应链 AI Agent》架构设计与版本演进（v1.0）

> 版本：v1.0（2026-12）｜ 状态：已完成封板交付
> 数据声明：本项目所有制度、询比价单与供应商/预算台账均为 **100% 虚构演示数据**（虚构主体：星辰智造科技有限公司），严禁混入任何真实企业或个人隐私数据。

---

## 1. 业务痛点与核心场景（聚焦 3 个高合规闭环）

企业招采日常存在“制度条款多且跨文档、旧版制度易混淆、业务员询比价易踩合规红线、查供应商状态与预算需跨系统”四大痛点。本项目聚焦最能体现 **企业后端工程 + AI 治理落地能力** 的 3 个只读闭环：

1. **采购制度合规问答（Hybrid RAG + 强引用 + 拒答）**
   - 输入自然语言问题 → 返回带精确《文档名 + 条款号 + 原文摘录》的 Pydantic 结构化回答；
   - 默认过滤已废止制度（`status="active"`），知识库无依据时显式拒答，严禁胡编阈值。
2. **采购询比价单合规审查（确定性 4 步工作流）**
   - 输入询比价单 → 固定 4 步流水线（解析单据 → 检索现行制度 → Python 硬规则初检 → LLM 摘要与引文核验），自动核对金额招标阈值、去重三家报价、预付款比例与保函、审批权限及黑名单提示，命中任一 `high` 风险强制覆写结论为 `reject`。
3. **动态台账查询与风控编排（LangGraph + 受控工具调用 + 审计）**
   - 结合 3 个只读业务工具（`get_supplier_status`、`check_department_budget`、`determine_approval_level`），在 5 节点显式状态机里完成“结构化 JSON 规划 + 查制度 + 查台账 + 代码第 1 步硬风控拦截 + 脱敏审计落盘”。

---

## 2. 极简五层架构与技术选型

```text
[FastAPI + Pydantic v2]  /  [官方 MCP Python SDK (MCPServer · stdio 独立协议进程)]
          │
[LangGraph StateGraph]   ← 5 节点显式状态机（plan_step / retrieve_policy / execute_tool / finalize / safe_terminate）
     ├──► [Hybrid Retriever]  Qdrant (本地模式或独立容器 QDRANT_URL) + Embedder 协议 (默认 fastembed ONNX)
     │                        + jieba/BM25 + 确定性 RRF (k=60) + Metadata Filter (status="active")
     ├──► [Business Tools]    LedgerClient Protocol ⇄ JsonLedgerClient / HttpLedgerClient (Spring Boot 3 只读模拟 ERP)
     └──► [DeepSeek Adapter]  OpenAI SDK (deepseek-chat, response_format=json_object, max_retries=0)
```

- **关键架构决策**：
  - **Python 运行时**：独立 `.venv` + **Python `3.12`**（由 `.python-version` 锁定），与 Java 21 / Spring Boot 3 只读模拟 ERP 组成跨栈工程底座。
  - **Embedding 接口解耦**：定义统一 `Embedder` Protocol，默认实现 `FastEmbedder`（本地 ONNX `BAAI/bge-small-zh-v1.5`，零额外 API Key、离线评测可复现），预留第三方 Embedding API 适配器扩展口。
  - **软硬分离原则**：语义理解与摘要交给 DeepSeek（统一 `json_object` 结构化 JSON 规划）；黑名单禁入、预算超限、审批阈值核算、引用子串/数字边界核验与 `max_steps` / `recursion_limit` 熔断一律写在确定性 Python 代码中。
  - **跨服务协议解耦**：通过 `LedgerClient` Protocol 解耦台账数据源，支持 `LEDGER_BACKEND=json|http` 切换至 Spring Boot 3 只读模拟 ERP（透传 `X-Trace-Id` 至 SLF4J MDC、常量时间 `X-Internal-Api-Key` 鉴权、受控故障注入）；`HttpLedgerClient` 支持 `0–2` 次瞬态有界重试（默认 `0`）。

---

## 3. 质量门禁与离线评测体系（Eval）

- **检索层离线评测（30 题零 LLM 成本）**：初始 25 题，v1.0 扩充至 **30 题**（**25 道可答题** + **5 道超纲拒答题**，含 5 道 2024 废止制度干扰题与 5 道零原词口语改写题）及 8 题真实模型端到端抽样，详见 [EVAL-REPORT-W51.md](EVAL-REPORT-W51.md)。
- **Agent 轨迹与跨服务回归评测（14 题）**：由 **12 例真实模型（`live`）+ 2 例模拟规划故障注入（`fault_mock`）** 组成，量化校验工具覆盖率、关键入参准确率、4 个违规场景第 1 步硬拦截与原子声明核验，并在本地 JSON 与 HTTP 模拟 ERP 切换前后回归对比，详见 [EVAL-REPORT-W52.md](EVAL-REPORT-W52.md)。

---

## 4. 版本演进记录（v0.1 → v1.0）

- **v0.1（基础与语料底座）**：锁定 Python 3.12 独立环境，建立 8 份全虚构招采语料（含废止对照制度、埋入违规点的询比价样例与供应商/预算台账 JSON）及完整性校验单测。
- **v0.2（Hybrid RAG 问答闭环）**：落地结构化 Markdown 切块（38 块）、Qdrant + `fastembed` + `jieba`/BM25 + 确定性 RRF 混合检索及 `POST /api/v1/qa`（强引用、幻觉拦截、拒答与脱敏审计）。
- **v0.3（离线 Eval、成本观测与固定 RFQ 工作流）**：补齐 Token 与成本审计落盘、检索离线评测引擎、轻量纯文字 `pypdf` 提取器及确定性 4 步询比价合规审查接口 `POST /api/v1/rfq/review`。
- **v0.4（受控 LangGraph Agent 与轨迹评估）**：落地 `LedgerClient` Protocol、3 个只读招采工具与 3 类失败分类、5 节点 LangGraph `StateGraph`（步数熔断 + `grounding.py` 引文/数字边界核验 + 原子 `GroundedClaim` + `rejected_reasons` 脱敏审计）及 14 题轨迹评测引擎。
- **v0.5（Python + Java 跨服务集成与官方 MCP）**：落地 `services/mock-erp/` Spring Boot 3 只读模拟 ERP（Java 21，8 项 MockMvc 单测）、Python `HttpLedgerClient`（`LEDGER_BACKEND=json|http` 切换与跨服务 14 题回归）及官方 MCP Python SDK（`MCPServer` / `stdio`，117 行）独立协议测试。
- **v1.0（三容器交付与评测补强）**：补齐 `QDRANT_URL` 适配、双服务非 root 多阶段 Dockerfile、三容器 `docker-compose.yml`（含 `mem_limit`、`no-new-privileges`、JVM `-XX:MaxRAMPercentage=75.0 -XX:MaxMetaspaceSize=128m` 与停服降级验证）、5 道零原词口语改写评测题与 `test_docker_config.py`（总计 Python 166 项 + Java 8 项测试通过）。

---

## 5. 明确边界清单（v1.0 不包含项）

- 不包含重型前端页面（提供 FastAPI Swagger UI 与 CLI 冒烟脚本）；
- 不包含扫描件 OCR、Cross-Encoder Rerank、多 Agent 编排、K8s/Helm 或 Prometheus 监控栈；
- 不包含真实写入型 ERP / 审批 / 支付接口（所有工具与 MCP 严格保持只读查询边界）。
