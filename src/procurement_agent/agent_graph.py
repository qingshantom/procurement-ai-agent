"""Single controlled LangGraph StateGraph for Enterprise Procurement Agent (W52 Day 2+).

Graph topology (5 explicit deterministic nodes):
    START -> plan_step
    plan_step --(retrieve_policy)--> retrieve_policy -> plan_step
    plan_step --(call_tool)--------> execute_tool
        execute_tool --(ok / 1st validation_error self-repair)--> plan_step
        execute_tool --(hard_stop / downstream / repair exhausted)--> safe_terminate -> finalize
    plan_step --(max_steps / planner error)--> safe_terminate -> finalize
    plan_step --(final_answer)---------------> finalize -> END

Hard engineering guardrails:
- Explicit ``max_steps`` circuit breaker before every planner LLM turn.
- Bounded ``validation_error`` self-repair (default ``max_validation_repairs=1``).
- ``business_rule_violation`` & ``downstream_unavailable`` short-circuit directly to
  deterministic ``safe_terminate`` without calling the LLM again (zero hallucination risk).
- Atomic ``Claim -> Evidence`` structural binding in ``finalize``:
  every non-refusal conclusion must be declared as a ``GroundedClaim`` bound either to a
  tool in ``called_tools`` or to an active retrieved chunk passing ``is_quote_grounded``.
  Final user-facing ``answer`` is deterministically assembled from verified claims only,
  eliminating free-text smuggling without brittle synonym regexes.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any, Literal, Self, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from procurement_agent.chunker import DocumentChunk
from procurement_agent.grounding import is_quote_grounded
from procurement_agent.hybrid_retriever import ChunkRetriever
from procurement_agent.llm_client import (
    LLMClient,
    LLMError,
    LLMGeneration,
    TokenUsage,
    estimate_cost_cny,
    sanitize_secret_text,
)
from procurement_agent.schemas import Citation
from procurement_agent.tools import (
    ALLOWED_TOOL_NAMES,
    FailureCategory,
    ProcurementToolkit,
    ToolResult,
)

DEFAULT_MAX_STEPS = 6
DEFAULT_MAX_VALIDATION_REPAIRS = 1

AgentStatus = Literal[
    "completed",
    "refused",
    "blocked",
    "degraded_human",
    "max_steps_exceeded",
]
PlannerActionType = Literal["retrieve_policy", "call_tool", "final_answer"]
ClaimType = Literal["supplier_status", "budget_check", "approval_level", "policy_rule"]
EvidenceType = Literal["tool", "policy"]

AGENT_PLANNER_SYSTEM_PROMPT = """你是星辰智造科技有限公司的企业采购与供应链合规 AI Agent 调度器。
你每次只能输出一个合法 JSON 对象，决定下一步动作：检索现行采购制度、调用一个只读台账工具，或输出原子化证据绑定的最终结论。

可用只读业务工具（严禁编造其他工具名）：
1. get_supplier_status: 查询供应商台账状态、评级与准入红线（参数：supplier_query，可选 order_amount_wan、is_single_source）
2. check_department_budget: 核验部门年度剩余可用预算（参数：department_query、requested_amount_wan，可选 fiscal_year，默认 2026）
3. determine_approval_level: 按 2026 版制度核算采购方式与审批链（参数：amount_wan，可选 is_single_source）

JSON 输出格式（严格遵守字段名，禁止额外字段）：
{
  "thought": "简短一步决策说明",
  "action": "retrieve_policy | call_tool | final_answer",
  "retrieval_query": "当 action=retrieve_policy 时必填，否则为 null",
  "tool_name": "当 action=call_tool 时必填（3 个允许工具之一），否则为 null",
  "tool_args": {"...": "..."},
  "refused": false,
  "answer": "仅当 refused=true 时必填拒答说明；非拒答场景系统将直接由已核验的 claims 拼装最终答复",
  "claims": [
    {
      "claim_type": "supplier_status | budget_check | approval_level | policy_rule",
      "statement": "一条原子化、完整清晰的业务结论陈述",
      "evidence_type": "tool | policy",
      "evidence_id": "当 evidence_type=tool 时填已成功调用的工具名；当 evidence_type=policy 时原样复制已检索证据的 chunk_id",
      "quote": "当 evidence_type=policy 时必填，必须从该 chunk 原文逐字摘录关键句子（严禁篡改数字或条件）；evidence_type=tool 时为 null"
    }
  ]
}

硬性纪律：
1. 涉及供应商状态、部门预算、审批金额级次时，必须先调用对应只读工具核实，严禁在未调用对应工具时输出该类型的 claim。
2. 涉及采购制度条款或合规依据时，先执行 retrieve_policy；所有 policy_rule 声明必须绑定本轮真实检索到的 chunk_id 且 quote 为原文逐字摘录。
3. 若上一步工具返回 validation_error，请根据字段错误提示修正参数后重试。
4. 若问题超出采购合规范围或无有效依据，输出 action="final_answer"、refused=true、claims=[] 并填写拒答 answer。"""


class AgentRunRequest(BaseModel):
    """Input contract for running the Procurement LangGraph Agent."""

    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)
    max_steps: int | None = Field(default=None, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def _strip_and_check_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty or whitespace-only.")
        return cleaned


class GroundedClaim(BaseModel):
    """Immutable atomic conclusion explicitly verified against a tool or active policy chunk."""

    model_config = ConfigDict(frozen=True)

    claim_type: ClaimType
    statement: str = Field(min_length=1)
    evidence_type: EvidenceType
    evidence_id: str = Field(min_length=1)
    quote: str | None = None


class AgentTraceStep(BaseModel):
    """Immutable audit record for a single node/tool execution inside the graph."""

    model_config = ConfigDict(frozen=True)

    step: int = Field(ge=0)
    node: str = Field(min_length=1)
    action: str = Field(min_length=1)
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    ok: bool | None = None
    failure_category: FailureCategory | None = None
    error_code: str | None = None
    policy_ref: str | None = None
    summary: str = Field(min_length=1)
    latency_ms: float = Field(default=0.0, ge=0.0)


class AgentRunResult(BaseModel):
    """Structured immutable output returned by ProcurementAgentGraph.run()."""

    model_config = ConfigDict(frozen=True)

    trace_id: str = Field(min_length=1)
    status: AgentStatus
    answer: str = Field(min_length=1)
    claims: list[GroundedClaim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    tool_trace: list[AgentTraceStep] = Field(default_factory=list)
    steps_used: int = Field(ge=0)
    max_steps: int = Field(ge=1)
    validation_repairs: int = Field(default=0, ge=0)
    hard_stopped: bool = False
    degraded_to_human: bool = False
    termination_code: str | None = None
    policy_ref: str | None = None
    latency_ms: float = Field(ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_cny: float = Field(default=0.0, ge=0.0)
    rejected_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _enforce_status_invariants(self) -> Self:
        if self.status == "blocked":
            if not self.hard_stopped or self.degraded_to_human:
                raise ValueError("blocked status requires hard_stopped=True, degraded=False.")
        elif self.status == "degraded_human":
            if not self.degraded_to_human or self.hard_stopped:
                raise ValueError("degraded_human status requires degraded_to_human=True.")
        elif self.status in ("completed", "refused") and (
            self.hard_stopped or self.degraded_to_human
        ):
            raise ValueError(f"{self.status} status cannot set hard_stopped or degraded flags.")
        return self


class _PlannerClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_type: ClaimType
    statement: str = Field(min_length=1)
    evidence_type: EvidenceType
    evidence_id: str = Field(min_length=1)
    quote: str | None = None


class _PlannerAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thought: str = Field(default="", max_length=500)
    action: PlannerActionType
    retrieval_query: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    answer: str | None = None
    refused: bool = False
    claims: list[_PlannerClaim] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_action_payload(self) -> Self:
        if self.action == "retrieve_policy":
            if not (self.retrieval_query and self.retrieval_query.strip()):
                raise ValueError("retrieval_query is required when action='retrieve_policy'.")
        elif self.action == "call_tool":
            if not (self.tool_name and self.tool_name.strip()):
                raise ValueError("tool_name is required when action='call_tool'.")
        elif (
            self.action == "final_answer"
            and self.refused
            and not (self.answer and self.answer.strip())
        ):
            raise ValueError("answer is required when action='final_answer' and refused=True.")
        return self


class AgentState(TypedDict):
    """Explicit LangGraph state shared across the 5 deterministic graph nodes."""

    trace_id: str
    question: str
    top_k: int
    max_steps: int
    max_validation_repairs: int
    step_count: int
    validation_repairs: int
    called_tools: list[str]
    next_action: str
    pending_query: str | None
    pending_tool_name: str | None
    pending_tool_args: dict[str, Any] | None
    pending_answer: str | None
    pending_refused: bool
    pending_claims: list[dict[str, Any]]
    retrieved_chunks: dict[str, DocumentChunk]
    observations: list[str]
    last_tool_result: ToolResult | None
    trace_steps: list[AgentTraceStep]
    terminal_status: AgentStatus | None
    terminal_code: str | None
    terminal_message: str | None
    terminal_policy_ref: str | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    started_at: float
    result: AgentRunResult | None


def _sanitize_nested_value(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_secret_text(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_nested_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_nested_value(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_nested_value(item) for item in value]
    return value


def _sanitize_args_for_trace(args: dict[str, Any] | None) -> dict[str, Any] | None:
    if args is None:
        return None
    return {str(key): _sanitize_nested_value(value) for key, value in args.items()}


def _format_planner_user_prompt(state: AgentState) -> str:
    remaining = max(0, state["max_steps"] - state["step_count"])
    tool_schemas_json = json.dumps(
        ProcurementToolkit.openai_tool_schemas(),
        ensure_ascii=False,
    )
    called_tools_label = ", ".join(state["called_tools"]) if state["called_tools"] else "无"
    if state["observations"]:
        obs_text = "\n\n".join(state["observations"])
    else:
        obs_text = "（尚无历史检索或工具执行记录，请根据用户问题规划第一步动作。）"

    return (
        f"【用户问题】\n{state['question']}\n\n"
        f"【运行约束】\n"
        f"当前步数：{state['step_count']} / {state['max_steps']}（剩余可用规划步数：{remaining}）；"
        f"已用参数自修复次数：{state['validation_repairs']} / {state['max_validation_repairs']}；"
        f"已成功调用工具：{called_tools_label}；"
        f"允许工具：{', '.join(ALLOWED_TOOL_NAMES)}\n\n"
        f"【工具参数 Schema】\n{tool_schemas_json}\n\n"
        f"【已有观察与证据】\n{obs_text}"
    )


def _format_retrieved_observation(query: str, chunks: list[DocumentChunk]) -> str:
    if not chunks:
        return f"[retrieve_policy] 查询「{query}」未命中现行有效制度条款。"
    blocks: list[str] = [f"[retrieve_policy] 查询「{query}」命中 {len(chunks)} 条现行有效条款："]
    for idx, chunk in enumerate(chunks, start=1):
        clause_label = chunk.clause_id or "无编号章节"
        section = " > ".join(chunk.section_path) if chunk.section_path else chunk.doc_title
        blocks.append(
            f"  ({idx}) chunk_id={chunk.chunk_id} | doc_id={chunk.doc_id} | "
            f"doc_title={chunk.doc_title} | clause_id={clause_label} | section={section}\n"
            f"      content: {chunk.content}"
        )
    return "\n".join(blocks)


class ProcurementAgentGraph:
    """Controlled single-graph LangGraph Agent with explicit guardrails & circuit breaker."""

    def __init__(
        self,
        retriever: ChunkRetriever,
        toolkit: ProcurementToolkit,
        llm_client: LLMClient,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_validation_repairs: int = DEFAULT_MAX_VALIDATION_REPAIRS,
        audit_log_path: Path | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        if max_validation_repairs < 0:
            raise ValueError("max_validation_repairs must be non-negative.")

        self._retriever = retriever
        self._toolkit = toolkit
        self._llm_client = llm_client
        self._default_max_steps = max_steps
        self._max_validation_repairs = max_validation_repairs
        self._audit_log_path = audit_log_path
        self._audit_lock = Lock()
        self._graph = self._build_graph()

    @property
    def model_name(self) -> str:
        return self._llm_client.model_name

    @property
    def default_max_steps(self) -> int:
        return self._default_max_steps

    def run(self, request: AgentRunRequest) -> AgentRunResult:
        """Execute the compiled LangGraph StateGraph for one user procurement query."""
        effective_max_steps = (
            min(request.max_steps, self._default_max_steps)
            if request.max_steps is not None
            else self._default_max_steps
        )
        initial_state: AgentState = {
            "trace_id": f"ag-{uuid.uuid4().hex[:12]}",
            "question": request.question,
            "top_k": request.top_k,
            "max_steps": effective_max_steps,
            "max_validation_repairs": self._max_validation_repairs,
            "step_count": 0,
            "validation_repairs": 0,
            "called_tools": [],
            "next_action": "",
            "pending_query": None,
            "pending_tool_name": None,
            "pending_tool_args": None,
            "pending_answer": None,
            "pending_refused": False,
            "pending_claims": [],
            "retrieved_chunks": {},
            "observations": [],
            "last_tool_result": None,
            "trace_steps": [],
            "terminal_status": None,
            "terminal_code": None,
            "terminal_message": None,
            "terminal_policy_ref": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "started_at": time.perf_counter(),
            "result": None,
        }
        # Ensure our explicit max_steps breaker always fires before LangGraph's generic limit.
        recursion_limit = max(25, effective_max_steps * 4 + 10)
        final_state = self._graph.invoke(initial_state, config={"recursion_limit": recursion_limit})
        result = final_state.get("result")
        if result is None:
            raise RuntimeError("Agent graph finished without producing an AgentRunResult.")
        self._write_audit_log(
            question=request.question,
            called_tools=list(final_state.get("called_tools", [])),
            result=result,
        )
        return result

    def _write_audit_log(
        self, *, question: str, called_tools: list[str], result: AgentRunResult
    ) -> None:
        if self._audit_log_path is None:
            return
        cited_doc_ids = list(dict.fromkeys(c.doc_id for c in result.citations))
        sanitized_trace = [
            {
                "step": item.step,
                "node": item.node,
                "action": item.action,
                "tool_name": item.tool_name,
                "tool_args": _sanitize_args_for_trace(item.tool_args),
                "ok": item.ok,
                "failure_category": item.failure_category,
                "error_code": item.error_code,
                "policy_ref": item.policy_ref,
                "summary": sanitize_secret_text(item.summary)[:160],
                "latency_ms": item.latency_ms,
            }
            for item in result.tool_trace
        ]
        record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "trace_id": result.trace_id,
            "model": self._llm_client.model_name,
            "question_preview": sanitize_secret_text(" ".join(question.split()))[:120],
            "status": result.status,
            "termination_code": result.termination_code,
            "hard_stopped": result.hard_stopped,
            "degraded_to_human": result.degraded_to_human,
            "steps_used": result.steps_used,
            "max_steps": result.max_steps,
            "validation_repairs": result.validation_repairs,
            "tools_called": called_tools,
            "tool_trace": sanitized_trace,
            "claims_count": len(result.claims),
            "cited_doc_ids": cited_doc_ids,
            "policy_ref": result.policy_ref,
            "latency_ms": result.latency_ms,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
            "estimated_cost_cny": result.estimated_cost_cny,
            "rejected_reasons": result.rejected_reasons,
            "answer_preview": sanitize_secret_text(" ".join(result.answer.split()))[:120],
        }
        with self._audit_lock:
            self._audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._audit_log_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _build_graph(self) -> Any:
        builder: StateGraph[AgentState] = StateGraph(AgentState)
        builder.add_node("plan_step", self._node_plan_step)
        builder.add_node("retrieve_policy", self._node_retrieve_policy)
        builder.add_node("execute_tool", self._node_execute_tool)
        builder.add_node("safe_terminate", self._node_safe_terminate)
        builder.add_node("finalize", self._node_finalize)

        builder.add_edge(START, "plan_step")
        builder.add_conditional_edges(
            "plan_step",
            self._route_after_plan,
            {
                "retrieve_policy": "retrieve_policy",
                "execute_tool": "execute_tool",
                "safe_terminate": "safe_terminate",
                "finalize": "finalize",
            },
        )
        builder.add_edge("retrieve_policy", "plan_step")
        builder.add_conditional_edges(
            "execute_tool",
            self._route_after_tool,
            {
                "plan_step": "plan_step",
                "safe_terminate": "safe_terminate",
            },
        )
        builder.add_edge("safe_terminate", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile()

    def _invoke_llm(self, system_prompt: str, user_prompt: str) -> LLMGeneration:
        with_usage_fn = getattr(self._llm_client, "generate_json_with_usage", None)
        if callable(with_usage_fn):
            result = with_usage_fn(system_prompt, user_prompt)
            if isinstance(result, LLMGeneration):
                return result
        raw_json = self._llm_client.generate_json(system_prompt, user_prompt)
        return LLMGeneration(content=raw_json, usage=TokenUsage())

    def _node_plan_step(self, state: AgentState) -> dict[str, Any]:
        """Node 1: Enforce max_steps circuit breaker, then ask LLM for the next action."""
        if state["step_count"] >= state["max_steps"]:
            return {
                "next_action": "terminate",
                "terminal_status": "max_steps_exceeded",
                "terminal_code": "MAX_STEPS_EXCEEDED",
                "terminal_message": (
                    f"已达到最大推理步数上限（max_steps={state['max_steps']}），"
                    "系统触发显式熔断并终止执行，请细化问题或转人工处理。"
                ),
            }

        t0 = time.perf_counter()
        next_step_num = state["step_count"] + 1
        user_prompt = _format_planner_user_prompt(state)

        try:
            generation = self._invoke_llm(AGENT_PLANNER_SYSTEM_PROMPT, user_prompt)
        except LLMError as exc:
            return {
                "step_count": next_step_num,
                "next_action": "terminate",
                "terminal_status": "degraded_human",
                "terminal_code": "LLM_PLANNER_UNAVAILABLE",
                "terminal_message": (
                    f"推理模型调用失败（{sanitize_secret_text(str(exc))}），"
                    "系统已安全降级，请转人工核验。"
                ),
            }

        usage = generation.usage
        updated_prompt_tokens = state["prompt_tokens"] + usage.prompt_tokens
        updated_completion_tokens = state["completion_tokens"] + usage.completion_tokens
        updated_total_tokens = state["total_tokens"] + usage.total_tokens

        try:
            raw_payload = json.loads(generation.content)
            action = _PlannerAction.model_validate(raw_payload)
        except (json.JSONDecodeError, ValidationError):
            return {
                "step_count": next_step_num,
                "prompt_tokens": updated_prompt_tokens,
                "completion_tokens": updated_completion_tokens,
                "total_tokens": updated_total_tokens,
                "next_action": "terminate",
                "terminal_status": "degraded_human",
                "terminal_code": "LLM_PLANNER_MALFORMED_OUTPUT",
                "terminal_message": (
                    "调度器返回了不符合契约的结构化动作，系统已安全降级，请转人工核验。"
                ),
            }

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        plan_trace = AgentTraceStep(
            step=next_step_num,
            node="plan_step",
            action=action.action,
            tool_name=action.tool_name.strip() if action.tool_name else None,
            tool_args=_sanitize_args_for_trace(action.tool_args)
            if action.action == "call_tool"
            else None,
            ok=True,
            summary=sanitize_secret_text(action.thought.strip() or f"planned {action.action}"),
            latency_ms=latency_ms,
        )

        return {
            "step_count": next_step_num,
            "prompt_tokens": updated_prompt_tokens,
            "completion_tokens": updated_completion_tokens,
            "total_tokens": updated_total_tokens,
            "next_action": action.action,
            "pending_query": action.retrieval_query.strip() if action.retrieval_query else None,
            "pending_tool_name": action.tool_name.strip() if action.tool_name else None,
            "pending_tool_args": dict(action.tool_args) if action.tool_args is not None else {},
            "pending_answer": action.answer.strip() if action.answer else None,
            "pending_refused": action.refused,
            "pending_claims": [c.model_dump() for c in action.claims],
            "trace_steps": [*state["trace_steps"], plan_trace],
        }

    def _node_retrieve_policy(self, state: AgentState) -> dict[str, Any]:
        """Node 2: Retrieve active-only policy/FAQ chunks and merge into evidence store."""
        t0 = time.perf_counter()
        query = (state["pending_query"] or state["question"]).strip()
        hits = self._retriever.search(query, top_k=state["top_k"], status_filter="active")
        active_chunks: list[DocumentChunk] = [
            hit.chunk
            for hit in hits
            if hit.chunk.status == "active" and hit.chunk.doc_type != "sample_rfq"
        ]

        merged_chunks = dict(state["retrieved_chunks"])
        for chunk in active_chunks:
            merged_chunks[chunk.chunk_id] = chunk

        observation = _format_retrieved_observation(query, active_chunks)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        step_record = AgentTraceStep(
            step=state["step_count"],
            node="retrieve_policy",
            action="retrieve_policy",
            ok=bool(active_chunks),
            summary=f"检索「{sanitize_secret_text(query)}」命中 {len(active_chunks)} 条现行有效条款。",
            latency_ms=latency_ms,
        )
        return {
            "retrieved_chunks": merged_chunks,
            "observations": [*state["observations"], observation],
            "trace_steps": [*state["trace_steps"], step_record],
        }

    def _node_execute_tool(self, state: AgentState) -> dict[str, Any]:
        """Node 3: Invoke a read-only business tool and classify the 3 failure modes."""
        t0 = time.perf_counter()
        tool_name = (state["pending_tool_name"] or "").strip()
        tool_args = state["pending_tool_args"] or {}
        tool_result = self._toolkit.execute(tool_name, tool_args, trace_id=state["trace_id"])
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        step_record = AgentTraceStep(
            step=state["step_count"],
            node="execute_tool",
            action="call_tool",
            tool_name=tool_result.tool_name,
            tool_args=_sanitize_args_for_trace(tool_args),
            ok=tool_result.ok,
            failure_category=tool_result.failure_category,
            error_code=tool_result.error_code,
            policy_ref=tool_result.policy_ref,
            summary=tool_result.message,
            latency_ms=latency_ms,
        )
        updated_trace = [*state["trace_steps"], step_record]

        if tool_result.ok:
            obs = (
                f"[tool_ok] {tool_result.tool_name} 返回成功：\n"
                f"{tool_result.model_dump_json(exclude_none=True)}"
            )
            called_tools = list(state["called_tools"])
            if tool_result.tool_name not in called_tools:
                called_tools.append(tool_result.tool_name)
            return {
                "called_tools": called_tools,
                "last_tool_result": tool_result,
                "observations": [*state["observations"], obs],
                "trace_steps": updated_trace,
                "next_action": "continue",
            }

        if tool_result.failure_category == "validation_error":
            new_repairs = state["validation_repairs"] + 1
            if new_repairs <= state["max_validation_repairs"]:
                remaining_repairs = state["max_validation_repairs"] - new_repairs
                obs = (
                    f"[tool_validation_error] 工具 {tool_result.tool_name} 参数校验失败"
                    f"（error_code={tool_result.error_code}）：{tool_result.message}。"
                    f"请严格按 Schema 修正参数后重试（剩余自修复机会：{remaining_repairs}）。"
                )
                return {
                    "validation_repairs": new_repairs,
                    "last_tool_result": tool_result,
                    "observations": [*state["observations"], obs],
                    "trace_steps": updated_trace,
                    "next_action": "continue",
                }
            return {
                "validation_repairs": new_repairs,
                "last_tool_result": tool_result,
                "trace_steps": updated_trace,
                "next_action": "terminate",
                "terminal_status": "degraded_human",
                "terminal_code": "VALIDATION_REPAIR_EXHAUSTED",
                "terminal_message": (
                    f"工具 {tool_result.tool_name} 连续参数校验失败，已超过自修复上限"
                    f"（max_validation_repairs={state['max_validation_repairs']}），"
                    "系统已终止重试并转人工处理。"
                ),
            }

        if tool_result.failure_category == "business_rule_violation":
            return {
                "last_tool_result": tool_result,
                "trace_steps": updated_trace,
                "next_action": "terminate",
                "terminal_status": "blocked",
                "terminal_code": tool_result.error_code,
                "terminal_message": tool_result.message,
                "terminal_policy_ref": tool_result.policy_ref,
            }

        return {
            "last_tool_result": tool_result,
            "trace_steps": updated_trace,
            "next_action": "terminate",
            "terminal_status": "degraded_human",
            "terminal_code": tool_result.error_code or "LEDGER_UNAVAILABLE",
            "terminal_message": tool_result.message,
        }

    def _node_safe_terminate(self, state: AgentState) -> dict[str, Any]:
        """Node 4: Deterministic guardrail terminal node (never invokes the LLM)."""
        status: AgentStatus = state["terminal_status"] or "degraded_human"
        code = state["terminal_code"] or "SAFE_TERMINATED"
        message = sanitize_secret_text(
            state["terminal_message"] or "系统触发确定性风控保护并安全终止，请转人工核验。"
        )
        step_record = AgentTraceStep(
            step=state["step_count"],
            node="safe_terminate",
            action=status,
            ok=False,
            error_code=code,
            policy_ref=state["terminal_policy_ref"],
            summary=message,
        )
        return {
            "terminal_status": status,
            "terminal_code": code,
            "terminal_message": message,
            "trace_steps": [*state["trace_steps"], step_record],
        }

    def _node_finalize(self, state: AgentState) -> dict[str, Any]:
        """Node 5: Verify atomic Claim->Evidence bindings, aggregate cost, build result."""
        usage = TokenUsage(
            prompt_tokens=state["prompt_tokens"],
            completion_tokens=state["completion_tokens"],
            total_tokens=state["total_tokens"],
        )
        cost_cny = estimate_cost_cny(usage)
        latency_ms = round((time.perf_counter() - state["started_at"]) * 1000, 2)

        if state["terminal_status"] is not None:
            status = state["terminal_status"]
            result = AgentRunResult(
                trace_id=state["trace_id"],
                status=status,
                answer=state["terminal_message"] or "流程已安全终止。",
                claims=[],
                citations=[],
                tool_trace=list(state["trace_steps"]),
                steps_used=state["step_count"],
                max_steps=state["max_steps"],
                validation_repairs=state["validation_repairs"],
                hard_stopped=(status == "blocked"),
                degraded_to_human=(status == "degraded_human"),
                termination_code=state["terminal_code"],
                policy_ref=state["terminal_policy_ref"],
                latency_ms=latency_ms,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                estimated_cost_cny=cost_cny,
            )
            return {"result": result}

        if state["pending_refused"]:
            result = AgentRunResult(
                trace_id=state["trace_id"],
                status="refused",
                answer=sanitize_secret_text(
                    state["pending_answer"] or "抱歉，当前问题超出采购制度核验范围。"
                ),
                claims=[],
                citations=[],
                tool_trace=list(state["trace_steps"]),
                steps_used=state["step_count"],
                max_steps=state["max_steps"],
                validation_repairs=state["validation_repairs"],
                hard_stopped=False,
                degraded_to_human=False,
                termination_code="POLICY_OUT_OF_SCOPE",
                policy_ref=None,
                latency_ms=latency_ms,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                estimated_cost_cny=cost_cny,
            )
            return {"result": result}

        verified_claims, verified_citations, rejected_reasons = self._verify_claims(
            state["pending_claims"],
            called_tools=set(state["called_tools"]),
            retrieved_chunks=state["retrieved_chunks"],
        )

        policy_refs = list(
            dict.fromkeys(
                ref
                for step in state["trace_steps"]
                if step.policy_ref
                for ref in (part.strip() for part in step.policy_ref.split(","))
                if ref
            )
        )
        policy_ref_str = ", ".join(policy_refs) if policy_refs else None

        if rejected_reasons:
            has_tool_claim_error = any(r.startswith("tool_evidence:") for r in rejected_reasons)
            if not verified_claims and not has_tool_claim_error:
                status: AgentStatus = "refused"
                degraded = False
                termination_code: str | None = "UNVERIFIED_CITATIONS_REFUSED"
                answer_text = (
                    "抱歉，模型输出的制度条款引用未通过原文一致性核验，系统已拦截无依据回答。"
                )
            else:
                status = "degraded_human"
                degraded = True
                termination_code = "UNVERIFIED_CLAIM_EVIDENCE"
                answer_text = (
                    "系统拦截到未通过证据绑定的业务结论（"
                    f"{'; '.join(rejected_reasons)}"
                    "），已安全降级转人工复核，禁止输出未经核实结论。"
                )
        elif not verified_claims:
            status = "refused"
            degraded = False
            termination_code = "UNVERIFIED_CITATIONS_REFUSED"
            answer_text = "抱歉，当前未提供可核验的原子证据声明，系统已拦截无依据回答。"
        else:
            status = "completed"
            degraded = False
            termination_code = None
            # Deterministically assemble final answer strictly from verified claims (no smuggling).
            answer_text = "\n".join(claim.statement for claim in verified_claims)

        result = AgentRunResult(
            trace_id=state["trace_id"],
            status=status,
            answer=answer_text,
            claims=verified_claims,
            citations=verified_citations,
            tool_trace=list(state["trace_steps"]),
            steps_used=state["step_count"],
            max_steps=state["max_steps"],
            validation_repairs=state["validation_repairs"],
            hard_stopped=False,
            degraded_to_human=degraded,
            termination_code=termination_code,
            policy_ref=policy_ref_str,
            latency_ms=latency_ms,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            estimated_cost_cny=cost_cny,
            rejected_reasons=rejected_reasons,
        )
        return {"result": result}

    @staticmethod
    def _route_after_plan(state: AgentState) -> str:
        action = state["next_action"]
        if action == "retrieve_policy":
            return "retrieve_policy"
        if action == "call_tool":
            return "execute_tool"
        if action == "final_answer":
            return "finalize"
        return "safe_terminate"

    @staticmethod
    def _route_after_tool(state: AgentState) -> str:
        if state["next_action"] == "continue":
            return "plan_step"
        return "safe_terminate"

    @staticmethod
    def _verify_claims(
        raw_claims: list[dict[str, Any]],
        *,
        called_tools: set[str],
        retrieved_chunks: dict[str, DocumentChunk],
    ) -> tuple[list[GroundedClaim], list[Citation], list[str]]:
        """Verify every atomic Claim -> Evidence binding deterministically."""
        verified_claims: list[GroundedClaim] = []
        verified_citations: list[Citation] = []
        seen_citation_ids: set[str] = set()
        rejected_reasons: list[str] = []

        required_tool_by_claim: dict[str, str] = {
            "supplier_status": "get_supplier_status",
            "budget_check": "check_department_budget",
        }

        for item in raw_claims:
            claim_type = str(item.get("claim_type", "")).strip()
            statement = sanitize_secret_text(str(item.get("statement", "")).strip())
            evidence_type = str(item.get("evidence_type", "")).strip()
            evidence_id = str(item.get("evidence_id", "")).strip()
            raw_quote = item.get("quote")
            quote = str(raw_quote).strip() if raw_quote is not None else None

            if not statement or not evidence_id:
                rejected_reasons.append("malformed_claim:empty_statement_or_evidence_id")
                continue

            # 1. Tool-mandatory business facts (supplier_status / budget_check)
            if claim_type in required_tool_by_claim:
                required_tool = required_tool_by_claim[claim_type]
                if evidence_type != "tool" or evidence_id != required_tool:
                    rejected_reasons.append(f"tool_evidence:{claim_type}_must_bind_{required_tool}")
                    continue
                if required_tool not in called_tools:
                    rejected_reasons.append(
                        f"tool_evidence:{claim_type}_missing_called_tool_{required_tool}"
                    )
                    continue
                verified_claims.append(
                    GroundedClaim(
                        claim_type=claim_type,  # type: ignore[arg-type]
                        statement=statement,
                        evidence_type="tool",
                        evidence_id=required_tool,
                        quote=None,
                    )
                )
                continue

            # 2. Approval level may come from determine_approval_level tool OR active policy chunk
            if claim_type == "approval_level" and evidence_type == "tool":
                if evidence_id != "determine_approval_level":
                    rejected_reasons.append(
                        "tool_evidence:approval_level_must_bind_determine_approval_level"
                    )
                    continue
                if "determine_approval_level" not in called_tools:
                    rejected_reasons.append(
                        "tool_evidence:approval_level_missing_called_tool_determine_approval_level"
                    )
                    continue
                verified_claims.append(
                    GroundedClaim(
                        claim_type="approval_level",
                        statement=statement,
                        evidence_type="tool",
                        evidence_id="determine_approval_level",
                        quote=None,
                    )
                )
                continue

            # 3. Policy-grounded claims (policy_rule, or policy-backed approval_level)
            if claim_type in ("policy_rule", "approval_level") and evidence_type == "policy":
                if evidence_id not in retrieved_chunks:
                    rejected_reasons.append(f"policy_evidence:unknown_chunk_{evidence_id}")
                    continue
                chunk = retrieved_chunks[evidence_id]
                if not quote or not is_quote_grounded(quote, chunk.content):
                    rejected_reasons.append(f"policy_evidence:quote_not_grounded_in_{evidence_id}")
                    continue
                verified_claims.append(
                    GroundedClaim(
                        claim_type=claim_type,  # type: ignore[arg-type]
                        statement=statement,
                        evidence_type="policy",
                        evidence_id=evidence_id,
                        quote=quote,
                    )
                )
                if evidence_id not in seen_citation_ids:
                    seen_citation_ids.add(evidence_id)
                    verified_citations.append(
                        Citation(
                            doc_id=chunk.doc_id,
                            doc_title=chunk.doc_title,
                            clause_id=chunk.clause_id,
                            section_path=chunk.section_path,
                            quote=quote,
                        )
                    )
                continue

            rejected_reasons.append(f"policy_evidence:invalid_binding_{claim_type}_{evidence_type}")

        return (
            verified_claims,
            verified_citations,
            [sanitize_secret_text(r) for r in rejected_reasons],
        )
