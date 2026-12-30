# 《企业采购与供应链 AI Agent》1 页纸 MVP 设计（v1.0）

> 日期：2026-12-04 ｜ 定位：唯一 P0 求职主线作品 ｜ 硬窗口：春节后首批简历投递  
> 数据声明：本项目所有制度、询比价单与供应商/预算台账均为 **100% 虚构演示数据**（虚构主体：星辰智造科技有限公司），严禁混入任何真实企业或个人隐私数据。

---

## 1. 业务痛点与核心场景（聚焦 3 个高价值闭环）

企业招采日常存在“制度条款多且跨文档、旧版制度易混淆、业务员询比价易踩合规红线、查供应商状态与预算需跨系统”四大痛点。MVP 只做最能体现 **后端工程 + 企业级 AI 落地能力** 的 3 个场景：

1. **采购制度合规问答（Hybrid RAG + 强引用 + 拒答）**
   - 输入自然语言问题 → 返回带精确《文档名 + 条款号 + 原文摘录》的 Pydantic 结构化回答；
   - 自动过滤已废止制度（`status="active"`），知识库无依据时显式拒答，严禁胡编阈值。
2. **采购询比价单合规审查（跨条款规则核对）**
   - 输入询比价单 → 自动核对金额是否触发公开招标阈值、付款比例是否违规、是否存在拆分采购或黑名单供应商风险，输出结构化风险清单与依据条款。
3. **动态台账查询与风控编排（LangGraph + Tool Calling + 审计）**
   - 结合只读业务工具（`get_supplier_status`、`check_department_budget`、`determine_approval_level`），在确定性状态机里完成“查制度 + 查台账 + 代码硬风控拦截 + 脱敏审计落盘”。

---

## 2. 极简五层架构与技术选型

```text
[FastAPI + Pydantic v2]  ← 强类型 API 契约、依赖注入、异常脱敏
          │
[LangGraph StateGraph]   ← 显式状态机（路由 / 检索 / 工具调用 / 硬风控 / 熔断 / 审计）
     ├──► [Hybrid Retriever]  Qdrant(本地模式) + Embedder接口(默认 fastembed ONNX)
     │                        + jieba/BM25 + RRF融合 + Metadata Filter(status=active)
     ├──► [Business Tools]    供应商状态 / 部门预算 / 审批级次核算（确定性代码校验）
     └──► [DeepSeek Adapter]  OpenAI SDK(deepseek-chat, json_object, max_retries=0)
```

- **关键架构决策**：
  - **Python 运行时**：独立 `.venv` + **Python `3.12.16`**（由 `.python-version` 锁定；相比 Python 3.14 的 `langsmith` 弃用警告与旧生态波动，3.12 实测 78 个依赖及 8 项冒烟测试全部通过、0 条框架弃用警告）。
  - **Embedding 接口解耦**：定义统一 `Embedder` Protocol，MVP 默认实现 `FastEmbedder`（本地 ONNX，零额外 API Key、数据不出机、离线评测免费可复现），预留 `OpenAICompatibleEmbedder` 适配器以支持按需切换第三方中文大参数 Embedding API。
  - **软硬分离原则**：语义理解与摘要交给 DeepSeek；黑名单禁入、预算超限、审批阈值核算与最大步数熔断一律写在确定性 Python 代码中。

---

## 3. 质量门禁与简历量化指标（离线评测 Eval）

构建 **25 条招采离线评测集**（覆盖单条款事实、多文档综合、废止版本干扰、超纲拒答与工具联动），每周改动必须跑基线对比：

| 维度 | 核心指标 | MVP 目标 |
|---|---|---|
| 检索质量（零 API 成本） | `Hit Rate@5` / `Recall@5` / `MRR` | 混合检索显著优于纯向量；`Hit Rate@5 >= 90%` |
| 生成忠实度 | 条款引用准确率 / 超纲拒答准确率 | 引用准确率 `>= 90%`；超纲拒答 `>= 90%` |
| 工程与安全 | P95 延迟 / 单次 Token 成本 / 密钥零泄露 | 全流程审计可追溯，M7 安全检查 100% 通过 |

---

## 4. 倒排里程碑（W49–W54 交付闭环，对齐 2027 春节前窗口）

- **W49（第 3 周·已完成）**：环境实测定型（Python 3.12）+ 1 页纸 MVP 设计 + 首批 8 份虚构招采语料。
- **W50（第 4 周·已完成）**：Markdown 结构化切块（38 块）→ Qdrant + `fastembed` + `jieba`/BM25 + 本人主笔确定性 RRF → `POST /api/v1/qa`（强引用/幻觉拦截/拒答/`min_score`/审计，54 passed + 3 条真实 E2E 全通）。
- **W51（第 5 周·已完成）**：Token 与成本核算落盘 → 25 题招采离线 Eval（废止文档泄漏 `100% -> 0%`、`min_score` 刻度实证）+ 8 题真实 E2E（8/8、均价 `¥0.0031`）→ 确定性 4 步 RFQ 审查（实测查出 6 项风险）+ 轻量 `pypdf` 解析（76 passed，RAG 与离线评估晋级 `L3 / Independent`）。
- **W52（第 6 周·已完成）**：`LedgerClient` Protocol & 3 只读工具 + 5 节点 LangGraph `StateGraph`（步数熔断 + 红队 `grounding.py` / 原子 `GroundedClaim` + `agent_audit.jsonl`）+ 14 题轨迹评测（13/14、Tool Recall/入参 100%、硬风控 4/4 在 1 步短路，单次成本直降 88% 至 ¥0.0033；140 passed，`Agent / Tool Calling` 跃升 `L2 / Independent`）。
- **W53（第 7 周·已完成）**：`services/mock-erp/` 极简 Spring Boot 3 只读 ERP（414 行，8 项 MockMvc）+ Python `HttpLedgerClient` 零改动切换（跨服务 14 题回归 13/14、HTTP `2.7–3.1 ms`、`AGENT-09` 借 `rejected_reasons` 闭环）+ 轻量只读 `mcp_server.py`（117 行，159 passed，`Agent / Tool Calling / MCP` 晋级 `L3 / Independent`）。
- **W54（第 8 周·已完成，v1.0 正式封板）**：WSL2 + Docker Desktop 装通 + `http_ledger_client.py` 退避修补 + `QDRANT_URL` 适配 + 双多阶段非 root `Dockerfile` + 三容器 `docker-compose.yml`（含 `mem_limit`/`no-new-privileges`/`-XX:MaxMetaspaceSize=128m`，12.2s 全 Healthy，INFRA 5/5 + LIVE 4/4）+ 30 题口语改写 Eval（`Hybrid 80% vs BM25 40%`）+ 166 passed，`Docker` 达标 `L2 / Independent`（7/7 能力收官，项目 A v1.0 正式封板，W55 起全面转入求职变现）。

---

## 5. 明确“不做”清单（严格防范围膨胀）

- 不做重型前端（仅提供 FastAPI Swagger UI + 极简 CLI/演示脚本）；
- 不做多租户 RBAC 后台、自建任务调度工作台或分布式微服务拆分；
- 不在 MVP 阶段接入真实写入型 ERP/支付接口（所有工具保持只读模拟 + 审批建议输出）。
