# 首批虚构招采语料清单（MANIFEST）

> 说明：以下全部 8 份语料均以虚构公司 **星辰智造科技有限公司** 为主体编造，不含任何真实雇主、客户或个人敏感信息，用于驱动项目 A 的 RAG 切块检索、版本过滤、条款合规审查、离线评测与 Agent Tool Calling。

| 序号 | 文件名 | `doc_id` | 类型 | 状态 | 生效日期 | 核心验证场景 |
|---:|---|---|---|---|---|---|
| 1 | `01-procurement-policy.md` | `POL-PROC-2026` | `policy` | `active` | `2026-01-01` | 现行金额阈值（5万/50万）、单一来源例外、90天防拆分、分级审批矩阵 |
| 2 | `02-procurement-policy-2024-deprecated.md` | `POL-PROC-2024` | `policy` | `deprecated` | `2024-01-01` | **干扰/对照文档**：旧阈值（3万/30万），专测 Qdrant `status=active` 元数据过滤 |
| 3 | `03-supplier-management-policy.md` | `POL-SUP-2026` | `policy` | `active` | `2026-01-01` | 供应商准入、A/B/C/D 分级（C级单笔限额20万、D级暂停6个月）、黑名单3年禁入 |
| 4 | `04-bidding-evaluation-rules.md` | `POL-BID-2026` | `policy` | `active` | `2026-02-01` | 等标期10工作日、评委会≥5人单数、技术/商务权重（60/40 vs 30/70）、废标与公示 |
| 5 | `05-contract-payment-sla.md` | `POL-CON-2026` | `policy` | `active` | `2026-01-15` | 3-6-1 付款比例、>30% 预付须 CFO 特批+银行保函、质保12个月、逾期0.1%/日上限5% |
| 6 | `06-compliance-redlines-and-faq.md` | `POL-FAQ-2026` | `faq` | `active` | `2026-03-01` | 200元礼品红线、2年离职冷却期、6条跨文档高频问答（测语义+关键词混合召回） |
| 7 | `07-sample-it-rfq-comparison.md` | `SAMPLE-RFQ-018` | `sample_rfq` | `active` | `2026-11-18` | **合规审查演示单**：故意埋入 4 处违规点（超50万未公开招标、SUP-003黑名单、SUP-004超预算且50%预付无保函+C级限额20万、越权审批） |
| 8 | `08-suppliers-and-budgets.json` | `DATA-LEDGER-2026` | `ledger` | `active` | `2026-12-01` | **Agent 工具底座**：5 家虚构供应商状态台账 + 3 个部门 2026 年度预算余额 |
