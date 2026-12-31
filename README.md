# 企业采购与供应链 AI Agent（Procurement Agent v1.0）

面向企业招采合规问答、询比价单自动化审核与受控工具编排的 AI Agent 开源演示作品（**全部制度语料、询比价单与供应商/预算台账均为 100% 虚构演示数据**）。

> 项目定位：以企业级后端工程治理思维（接口契约、失败分类、Fail-Closed 门禁、跨服务容错、离线评测与容器化交付）构建可观测、可验证、可追责的只读 AI Agent 演示系统。

---

## 1. 五层系统架构

```mermaid
flowchart TB
    subgraph L1["1. 接口与协议接入层 (FastAPI + 官方 MCP)"]
        API["FastAPI (:8000)<br/>/health | /api/v1/qa | /api/v1/rfq/review | /api/v1/agent/query"]
        MCP["Read-Only MCP Server (stdio · 独立协议进程)<br/>官方 MCP Python SDK (MCPServer) · 零业务代码重复"]
    end

    subgraph L2["2. 编排与风控层 (LangGraph + Deterministic Guardrails)"]
        GRAPH["LangGraph StateGraph (5 节点)<br/>plan_step → retrieve_policy / execute_tool<br/>→ finalize / safe_terminate"]
        GUARD["Fail-Closed 门禁<br/>• 业务红线第 1 步硬拦截短路 (黑名单/暂停/C级超限/超预算)<br/>• 原子声明 Claim → Evidence 绑定 + 制度引文原文子串与数字边界核验<br/>• max_steps / recursion_limit 熔断 + 脱敏审计 JSONL"]
        RFQ["确定性 4 步 RFQ 审查工作流<br/>规则初检 (含供应商去重三家报价) + LLM 摘要 + 高风险强拒"]
    end

    subgraph L3["3. 混合检索层 (Hybrid RAG)"]
        HYBRID["HybridRetriever (RRF k=60)<br/>默认 status='active' 元数据过滤"]
        VEC["Vector Store<br/>FastEmbed (bge-small-zh-v1.5) + Qdrant"]
        BM25["BM25 Retriever<br/>jieba 中文分词 + 精确编号召回"]
    end

    subgraph L4["4. 业务工具与台账契约层 (Protocol DIP)"]
        TOOLS["ProcurementToolkit (3 个只读工具)<br/>get_supplier_status | check_department_budget | determine_approval_level"]
        PROTO["LedgerClient Protocol<br/>JsonLedgerClient (离线) ⇄ HttpLedgerClient (支持瞬态有界重试 0-2 次，默认 0)"]
    end

    subgraph L5["5. 基础设施与外部系统 (Docker Compose 三容器不含 stdio MCP)"]
        QDRANT[("Qdrant Container (:6333)<br/>独立向量库 + 持久化卷")]
        ERP["Spring Boot 3 Mock-ERP (:8081)<br/>Java 21 · X-Trace-Id 透传 · X-Internal-Api-Key 鉴权"]
        LLM["DeepSeek API (deepseek-chat)<br/>Structured JSON Planning (json_object)"]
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

### 2.1 检索层离线评测（[EVAL-REPORT-W51.md](docs/EVAL-REPORT-W51.md)，零 LLM 成本）

> 数据集：`data/eval/rag_eval_25.json`（6 大类 × 5 题 = 共 30 题：**25 道可答题** + **5 道超纲拒答题**，含 5 道零原词口语改写题与 5 道 2024 废止制度干扰题）。下表 Hit Rate@5 / Recall@5 / MRR@5 分母均为 **25 道可答题**。

| 检索策略 | `status_filter` | Hit Rate@5 (25题) | Recall@5 (25题) | MRR@5 (25题) | 零原词口语改写 (5题) | 2024 废止文档泄漏 (5题) |
|---|---|---:|---:|---:|---:|---:|
| Vector Only (active) | `active` | 25/25 (100.0%) | 91.3% | 0.8600 | 5/5 (100%) | **0/5 (0%)** |
| BM25 Only (active) | `active` | 22/25 (88.0%) | 81.7% | 0.8280 | **2/5 (40%)** | 0/5 (0%) |
| **Hybrid RRF (active)** | `active` | **24/25 (96.0%)** | **89.7%** | **0.8567** | **4/5 (80%)** | **0/5 (0%)** |
| Vector Only (unfiltered) | `None` | 25/25 (100.0%) | 89.3% | 0.8333 | 5/5 (100%) | **5/5 (100%)** |
| Hybrid RRF (unfiltered) | `None` | 24/25 (96.0%) | 89.7% | 0.8200 | 4/5 (80%) | **5/5 (100%)** |

- **端到端抽样 Eval（8 题 `deepseek-chat`）**：综合通过率 **8/8 (100.0%)**、拒答判定准确率 **100.0%**、废止文档误引 **0 次**、平均延迟 `1270.23 ms`（详见报告第 4 节）。

### 2.2 Agent 轨迹与跨服务联调评测（[EVAL-REPORT-W52.md](docs/EVAL-REPORT-W52.md)，14 题）

> 说明：14 题评测集由 **12 例真实模型（`live`，`deepseek-chat`）+ 2 例模拟规划故障注入（`fault_mock`，使用 `_ScriptedEvalLLM` 稳定触发参数错自修复与步数熔断）** 组成。

| 指标 | 本地 JSON 台账 | 跨服务 Spring Boot HTTP 台账 | 说明 |
|---|---:|---:|---|
| 整体通过率（Pass Rate） | **13/14 (92.9%)** | **13/14 (92.9%)** | 切换前后均为 13/14；唯一失败均为 `AGENT-09`（保守降级转人工） |
| 工具覆盖完整率 / Tool Recall | **100.0% / 100.0%** | **100.0% / 100.0%** | 14 题必调工具零遗漏 |
| 关键入参准确率（Arg Accuracy） | **100.0%** | **100.0%** | 供应商编号、金额、单一来源标记核对通过 |
| 业务红线硬拦截（Hard-Stop） | **4/4 (100.0%)** | **4/4 (100.0%)** | 4 个违规测试场景均在 `steps=1/6` 确定性拦截，跳过模型改写 |

> `AGENT-09` 排障说明：补齐脱敏 `rejected_reasons` 审计字段后，复测定位拦截原因为 `policy_evidence:quote_not_grounded_in_POL-PROC-2026::3.2::0`（条款 3.2 引文未通过严格连续子串与数字边界校验，触发 Fail-Closed 降级 `degraded_human`；为守住防篡改红线刻意保持严格核验，不放宽数字剥离）。

### 2.3 工程自动化、协议测试与三容器交付基线

- **Python 离线测试与静态检查**：`ruff check src tests` 0 告警；`pytest -q` **166 passed**（含 Grounding 引文与数字边界校验、RFQ 去重三家报价、冷启动 DCL 并发锁、HTTP 有界重试与退避、`QDRANT_URL` 切换、官方 MCP SDK 协议级测试及 `test_docker_config.py` 容器资源/安全契约校验）。
- **Java Mock-ERP 测试**：Spring Boot 3.4.3 / Java 21（`src/main` 414 行含空行），`mvn test` **8/8 MockMvc 通过**。
- **官方 MCP 协议独立测试**：基于官方 MCP Python SDK（`mcp.server.mcpserver.MCPServer` / `stdio`）薄封装 3 个只读工具（`mcp_server.py`，117 行），在 `tests/test_mcp_server.py` 完成工具发现、调用、3 类失败脱敏及 `mcp-*` 默认 `trace_id` 透传验证（**`stdio` 进程独立于下方三容器网络联调**）。
- **双服务多阶段镜像（非 root + 内存配额 + 防提权加固）**：
  - `procurement-agent:dev`（`python:3.12-slim` + `uv --no-dev`，`uid=999(appuser)`，`mem_limit: 1536m`、`no-new-privileges:true`，**751MB**）
  - `mock-erp:dev`（`maven:3.9.9` → `eclipse-temurin:21-jre-alpine`，`uid=100(appuser)`，`mem_limit: 512m`、`-XX:MaxRAMPercentage=75.0 -XX:MaxMetaspaceSize=128m` 实测 cgroup 384MB 堆感知、`no-new-privileges:true`，**335MB**）
- **三容器端到端联调（`qdrant` + `mock-erp` + `procurement-agent`，`docker compose up -d --wait`，12.2s 全部 `Healthy`）**：
  - `INFRA` 5/5 通过：`Qdrant points_count=38`、`/health` 均 200、`mock-erp` 未带 Key 401 拦截与 `X-Trace-Id` 透传；
  - `LIVE` 4/4 通过：覆盖制度问答（`QA`）、询比价审查（`RFQ`）、跨容器调 `mock-erp` 全部 3 工具（`Agent`）及停掉 `mock-erp` 容器后安全降级转人工（`degraded_human / LEDGER_UNAVAILABLE`），全程零密钥泄露。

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
│   ├── MVP-DESIGN.md               # 架构设计与版本演进文档
│   ├── EVAL-REPORT-W51.md          # 检索层 30 题离线评测 + 端到端抽样基线
│   └── EVAL-REPORT-W52.md          # Agent 14 题轨迹评测与跨服务回归报告
├── scripts/
│   └── smoke_compose.py            # 三容器 infra / live / outage 一键端到端验证脚本
├── services/
│   └── mock-erp/                   # Spring Boot 3 只读模拟 ERP（Java 21 + 多阶段 Dockerfile）
├── src/procurement_agent/          # RAG、RFQ、LangGraph Agent、Tools、HttpLedgerClient、官方 MCP Server
└── tests/                          # 166 项离线单元测试与容器契约校验
```

---

## 6. 已知边界与工程权衡（v1.0 声明）

1. **只读数据面与协议隔离**：当前 3 个业务工具与官方 MCP Server（`stdio`）均严格限定为只读查询（无写库/发标/审批回写副作用）；`stdio` MCP 用于独立协议测试与本机客户端接入，不包含在三容器 Compose 网络联调内。
2. **结构化 JSON 规划与重试默认配置**：`agent_graph.py` 采用 DeepSeek `response_format={"type": "json_object"}` 结构化 JSON 规划与本地工具调度（而非大模型原生 `tools=` Function Calling API）；`HttpLedgerClient` 支持 `0–2` 次瞬态有界重试，当前默认 `max_retries=0`（需显式配置开启）。
3. **严格制度引文校验与保守降级**：`is_quote_grounded` 采用格式归一化连续子串 + 数字边界校验，当模型引文未通过严格匹配（如 `AGENT-09` 条款 3.2）时按 Fail-Closed 原则降级为 `degraded_human`；`agent_graph.py` 对工具类声明强校验是否对应已调用工具，未对工具返回 JSON 的自然语言转述做强正则比对，高危风控由第 1 步确定性硬拦截隔离模型改写。
4. **v1.0 范围边界**：聚焦核心后端与 AI Agent 工程闭环，不包含扫描件 OCR、Cross-Encoder Rerank、K8s/Helm、前端页面、多 Agent 复杂编排与 Prometheus 监控栈。
