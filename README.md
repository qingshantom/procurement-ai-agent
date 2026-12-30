# 企业采购与供应链 AI Agent（Procurement Agent v1.0）

面向企业招采合规问答、询比价单自动化审核与受控工具编排的 AI Agent 工程作品（**全部制度语料、询比价单与供应商/预算台账均为 100% 虚构演示数据**）。

> 项目定位：以传统企业级 Java 后端工程治理思维（接口契约、事务边界、Fail-Closed 门禁、跨服务容错、离线评测与容器化交付）构建可观测、可验证、可追责的企业级 AI Agent 系统。

---

## 1. 五层系统架构

```mermaid
flowchart TB
    subgraph L1["1. 接口与接入层 (FastAPI + MCP)"]
        API["FastAPI (:8000)<br/>/health | /api/v1/qa | /api/v1/rfq/review | /api/v1/agent/query"]
        MCP["Read-Only MCP Server (stdio)<br/>FastMCP 协议壳 · 零业务代码重复"]
    end

    subgraph L2["2. 编排与风控层 (LangGraph + Deterministic Guardrails)"]
        GRAPH["LangGraph StateGraph (5 节点)<br/>retrieve_policy → plan_or_answer → execute_tool<br/>→ verify_and_finalize / safe_terminate"]
        GUARD["Fail-Closed 门禁<br/>• 业务红线 1 步硬拦截短路 (黑名单/暂停/C级超限/超预算)<br/>• 原子声明 Claim → Evidence 绑定 + 原文子串防篡改<br/>• max_steps / 重试熔断 + 敏感信息脱敏审计 JSONL"]
        RFQ["确定性规则引擎 + LLM 摘要<br/>RFQ 违规校验 (含供应商去重三家报价检查)"]
    end

    subgraph L3["3. 混合检索层 (Hybrid RAG)"]
        HYBRID["HybridRetriever (RRF k=60)<br/>默认 status='active' 元数据过滤"]
        VEC["Vector Store<br/>FastEmbed (bge-small-zh-v1.5) + Qdrant"]
        BM25["BM25 Retriever<br/>jieba 中文分词 + 精确编号召回"]
    end

    subgraph L4["4. 业务工具与台账契约层 (Protocol DIP)"]
        TOOLS["ProcurementToolkit (3 个只读工具)<br/>get_supplier_status | check_department_budget | determine_approval_level"]
        PROTO["LedgerClient Protocol<br/>JsonLedgerClient (离线) ⇄ HttpLedgerClient (跨服务有界重试+线性退避)"]
    end

    subgraph L5["5. 基础设施与外部系统 (Docker Compose 三容器)"]
        QDRANT[("Qdrant Container (:6333)<br/>独立向量库 + 持久化卷")]
        ERP["Spring Boot 3 Mock-ERP (:8081)<br/>Java 21 · X-Trace-Id 透传 · X-Internal-Api-Key 鉴权"]
        LLM["DeepSeek API (deepseek-chat)<br/>Structured JSON Output"]
    end

    API --> GRAPH & RFQ & HYBRID
    MCP --> TOOLS
    GRAPH --> GUARD & HYBRID & TOOLS & LLM
    RFQ --> HYBRID & LLM
    HYBRID --> VEC & BM25
    VEC --> QDRANT
    TOOLS --> PROTO
    PROTO -->|"HTTP + X-Trace-Id + X-Internal-Api-Key"| ERP
```

---

## 2. 核心量化成绩单（全部为可复现命令实测数据）

### 2.1 检索层离线评测（[EVAL-REPORT-W51.md](docs/EVAL-REPORT-W51.md)，30 题零 LLM 成本）

> 数据集：`data/eval/rag_eval_25.json`（6 大类 × 5 题 = 30 题：25 道可答题 + 5 道超纲拒答题，含 W54 增补 5 道“零原词口语改写题”）。

| 检索策略 | `status_filter` | Hit Rate@5 | Recall@5 | MRR@5 | 零原词口语改写 Hit@5 | 2024 废止文档泄漏（5题） |
|---|---|---:|---:|---:|---:|---:|
| Vector Only (active) | `active` | 100.0% | 91.3% | 0.8600 | 100% | **0/5 (0%)** |
| BM25 Only (active) | `active` | 88.0% | 81.7% | 0.8280 | **40%** | 0/5 (0%) |
| **Hybrid RRF (active)** | `active` | **96.0%** | **89.7%** | **0.8567** | **80%** | **0/5 (0%)** |
| Vector Only (unfiltered) | `None` | 100.0% | 89.3% | 0.8333 | 100% | **5/5 (100%)** |
| Hybrid RRF (unfiltered) | `None` | 96.0% | 89.7% | 0.8200 | 80% | **5/5 (100%)** |

- **端到端抽样 Eval（W51，8 题 `deepseek-chat`）**：通过率 **8/8 (100.0%)**、拒答准确率 **100.0%**、废止文档误引 **0 次**、平均延迟 `1270.23 ms`、总估算成本 `¥0.0251`。

### 2.2 Agent 轨迹与跨服务联调评测（[EVAL-REPORT-W52.md](docs/EVAL-REPORT-W52.md)，14 题实测）

| 指标 | 本地 JSON 台账 (`W52`) | 跨服务 Spring Boot HTTP 台账 (`W53`) | 说明 |
|---|---:|---:|---|
| 整体通过率（Pass Rate） | **13/14 (92.9%)** | **13/14 (92.9%)** | 零回归；唯一 FAIL `AGENT-09` 为 Fail-Closed 严格子串门禁保守降级 |
| 工具完整命中率 / Tool Recall | **100.0% / 100.0%** | **100.0% / 100.0%** | 14 题多意图零漏调 |
| 关键入参准确率（Arg Accuracy） | **100.0%** | **100.0%** | 供应商编号、金额、单一来源标记全准确 |
| 业务红线硬拦截率（Hard-Stop） | **4/4 (100.0%)** | **4/4 (100.0%)** | `steps=1/6` 确定性短路，隔绝 LLM 改写 |
| 跨服务单次 HTTP 台账耗时 | — | **2.67–3.12 ms** | 含 `X-Trace-Id` 透传与内部 Key 校验 |

### 2.3 工程自动化与容器交付基线

- **Python 离线测试与静态检查**：`ruff check src tests` 0 告警；`pytest -q` **166 passed**（含 Grounding 原文子串防篡改、RFQ 去重三家报价、冷启动 DCL 并发锁、HTTP 有界重试与退避、`QDRANT_URL` 切换、MCP Server 集成单测及 `test_docker_config.py` 容器资源/安全契约校验）。
- **Java Mock-ERP 测试**：Spring Boot 3.4.3 / Java 21（业务代码 414 行），`mvn test` **8/8 MockMvc 通过**。
- **双服务多阶段镜像（非 root + 内存配额 + 防提权加固）**：
  - `procurement-agent:dev`（`python:3.12-slim` + `uv`，`uid=999(appuser)`，`mem_limit: 1536m`、`no-new-privileges:true`，**751MB**）
  - `mock-erp:dev`（`maven:3.9.9` → `eclipse-temurin:21-jre-alpine`，`uid=100(appuser)`，`mem_limit: 512m`、`-XX:MaxRAMPercentage=75.0 -XX:MaxMetaspaceSize=128m` 实测 cgroup 384MB 堆感知、`no-new-privileges:true`，**335MB**）
- **三容器端到端实测（2026-12-28，`docker compose up -d --wait`，12.2s 全部 `Healthy`）**：
  - `INFRA` 5/5 通过：`Qdrant points_count=38`、`/health` 均 200、`mock-erp` 未带 Key 401 拦截与 `X-Trace-Id` 透传；
  - `CASE-1 QA`（`qa-e5f11553e5bc`，`1779.3ms`，引用 `POL-FAQ-2026#Q5`）、`CASE-2 RFQ`（`rfq-a3ce327e3492`，`reject`，`high_rules=5 / risks=5`，`¥0.0121`）、`CASE-3 Agent`（`ag-28a067b5c7af`，`completed`，跨容器调用 `mock-erp` 全部 3 工具，`claims=6`，`¥0.0285`）、`CASE-4 Outage`（停掉 `mock-erp` → `ag-1d368c72b235`，优雅降级 `degraded_human / LEDGER_UNAVAILABLE`，`¥0.0033`，零密钥泄漏）。

---

## 3. 三容器一键启动（Docker Compose）

在项目根目录下执行（参考 [.env.example](.env.example)，**严禁将真实 API Key 写入 Git**）：

```powershell
# 1. 在当前终端会话临时注入环境变量（不落盘）
$env:DEEPSEEK_API_KEY = "sk-your-deepseek-key"
$env:ERP_INTERNAL_API_KEY = "local-dev-erp-key"
$env:FASTEMBED_CACHE_DIR = "$env:USERPROFILE\.cache\fastembed"  # 复用本地 ONNX 模型缓存，免冷启动拉取

# 2. 一键构建并拉起三容器（qdrant + mock-erp + procurement-agent），自动等待全部 healthy
docker compose up --build -d --wait
docker compose ps
```

> **端口说明**：为避免与 Windows 11 Hyper-V / WSL2 动态保留端口区间（`7933–8831`）冲突，宿主机默认映射 `127.0.0.1:18000`（Agent）、`127.0.0.1:18081`（Mock-ERP）、`127.0.0.1:16333`（Qdrant），均可通过环境变量 `AGENT_HOST_PORT` / `ERP_HOST_PORT` / `QDRANT_HOST_PORT` 覆盖；容器内部网络 `procurement-net` 仍使用标准端口 `8000` / `8081` / `6333`。

### 一键端到端冒烟验证

```powershell
# 零 LLM 成本：核验三容器 /health、Qdrant points_count=38 与 Mock-ERP 401/200 鉴权边界
.\.venv\Scripts\python.exe scripts\smoke_compose.py --mode infra

# 真实跨三容器联调（QA / RFQ / Agent 调 Spring Boot mock-erp）
.\.venv\Scripts\python.exe scripts\smoke_compose.py --mode live

# 模拟 mock-erp 宕机验证跨容器降级转人工（degraded_human / LEDGER_UNAVAILABLE）
docker compose stop mock-erp
.\.venv\Scripts\python.exe scripts\smoke_compose.py --mode outage
docker compose start mock-erp

# 停止并清理容器（保留 Qdrant 持久化卷 qdrant_data）
docker compose down
```

---

## 4. 本地开发与离线测试

```powershell
# 同步 Python 3.12 虚拟环境
uv sync

# Python 代码检查与 166 项离线单测
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\pytest.exe -q

# 重跑 30 题检索层离线评测（零 LLM 成本）
.\.venv\Scripts\python.exe -m procurement_agent.eval_rag

# Java Mock-ERP 单元测试（需 JDK 21 + Maven 3.9+）
Set-Location services\mock-erp
mvn test
```

---

## 5. 目录结构

```text
procurement-ai-agent/
├── docker-compose.yml              # 三容器编排（qdrant + mock-erp + procurement-agent）
├── Dockerfile                      # Python 多阶段构建（python:3.12-slim + uv + 非 root）
├── .env.example                    # 环境变量占位模板（零真实密钥）
├── data/
│   ├── corpus/                     # 8 份全虚构招采制度、询比价单与供应商/预算 JSON 台账
│   └── eval/                       # 30 题 RAG 评测集 + 14 题 Agent 轨迹评测集
├── docs/
│   ├── MVP-DESIGN.md               # MVP 架构与技术选型设计文档
│   ├── EVAL-REPORT-W51.md          # 检索层 30 题离线评测 + 端到端抽样基线
│   └── EVAL-REPORT-W52.md          # Agent 14 题轨迹评测 + W53 跨服务零回归报告
├── scripts/
│   └── smoke_compose.py            # 三容器 infra / live 一键端到端验证脚本
├── services/
│   └── mock-erp/                   # Spring Boot 3 只读模拟 ERP（Java 21 + 多阶段 Dockerfile）
├── src/procurement_agent/          # RAG、RFQ、LangGraph Agent、Tools、HttpLedgerClient、MCP Server
└── tests/                          # 166 项离线单元测试与容器契约校验
```

---

## 6. 已知边界与工程权衡（v1.0 封板声明）

1. **只读数据面**：当前 3 个业务工具与 MCP Server 均严格限定为只读查询（无写库/发标/审批回写副作用），写操作须经人工确认与独立审批流。
2. **严格引用防篡改与保守降级**：`is_quote_grounded` 采用原文连续子串 + 数字边界校验，会刻意拦截模型轻度改写（如 `AGENT-09` 省去 Markdown 序号 `1.`）并降级为 `degraded_human`，宁可保守转人工也不放行潜在数字篡改。
3. **工具数值转述边界**：`GroundedClaim` 强校验“结论是否绑定实际调用的工具”与“制度引文是否逐字落于原文”，未对工具返回的自然语言数字转述编写易碎正则硬匹，而是通过 1 步确定性硬拦截短路隔离高危风控决策，并由离线轨迹评测与审计日志（`agent_audit.jsonl`）兜底抽检。
4. **v1.0 范围边界**：本版本正式封板，聚焦核心后端与 AI Agent 工程闭环，刻意不包含 K8s/Helm、前端页面、多 Agent 复杂编排与 Prometheus 监控栈。
