"""LangGraph 编排：意图识别 → 工具取数 → 政策检索 → 资格判定 → 人工审批 → 生成答复。

图分两段编译：
- intake：跑到"需要审批"就停，状态落库；
- resume：审批结果回来后，从 respond 节点继续。

之所以不用 in-memory checkpointer 做 interrupt：审批可能要隔几小时才回来，
进程重启后内存态就没了。把 state 序列化进数据库，任何实例都能接着跑，
这也是生产环境里 human-in-the-loop 更常见的做法。
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session

from . import handoff as handoff_mod
from . import tools, trace as call_trace
from .guard import assess, mask_sensitive
from .llm import AGENT_SYSTEM_V1, LLMCallError, MockModel
from .retrieval import BM25Index

# 二次开发（D9）：模型驱动 Tool Calling 的开关与循环上限
# 规则模型（MockModel）没有 chat_tools，自动走原来的固定取数路径
USE_TOOL_AGENT = os.getenv("USE_TOOL_AGENT", "1") != "0"
MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "6"))
# 二次开发（D10）：多轮槽位开关，设为 0 用于消融对比（等同于改造前的单轮行为）
USE_MULTITURN = os.getenv("USE_MULTITURN", "1") != "0"
BUSINESS_INTENTS = {"return_refund", "exchange", "repair"}

INTENT_CATEGORY = {
    "return_refund": "return",
    "exchange": "exchange",
    "repair": "warranty",
    # policy_qa 不限定品类：问"退款多久到账"属于 refund，问"能不能退"属于 return，
    # 提前按意图锁品类会把正确答案过滤掉。
}

# 意图级查询扩展：用户说"退掉"，条款里写的是"退货"，中文二元组不重合会导致召回为空。
# 把意图的规范表述拼进查询，比调 BM25 阈值更稳，也不会引入不相关的条款。
# policy_qa 例外——用户的问题本身就是检索语义，再拼通用词只会把不相关条款拉上来。
INTENT_QUERY_HINT = {
    "return_refund": "退货 退款 七天 无理由",
    "exchange": "换货 换新 十五天",
    "repair": "维修 质量问题 保修 故障",
    "order_query": "订单 物流 发货 签收",
}


class AgentState(TypedDict, total=False):
    tenant_id: int
    customer_id: int
    message: str
    intent: str
    confidence: float
    order_no: str
    order_no_hint: str
    order: dict[str, Any] | None
    shipment: dict[str, Any] | None
    evidence: list[dict[str, Any]]
    decision: str
    reasons: list[str]
    risk: str
    requires_approval: bool
    citations: list[str]
    cited_clauses: list[dict[str, Any]]
    reply: str
    approval_decision: str
    approval_note: str
    # 二次开发（D9）：Tool Calling 轨迹
    agent_messages: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    tool_rounds: int
    agent_mode: str
    # 二次开发（D10）：多轮上下文（由 api 层从上一轮 state 带入）
    prev_intent: str
    prev_decision: str
    prev_order_no: str
    inherited: dict[str, Any]
    # 二次开发（P012）：模型抽取的“是否质量问题”；None 表示没有该字段，guard 回退到关键词
    quality_issue: bool | None
    prev_quality_issue: bool | None
    # 二次开发（F008）：转人工。轮次与最近客户消息由 api 层带入，摘要随状态落库
    customer_rounds: int
    customer_messages: list[str]
    escalation: str
    handoff_triggers: list[str]
    handoff: dict[str, Any] | None


_ORDER_ONLY_FILLER = {"订单", "订单号", "单号", "这个", "这单", "是", "的", "订单是", "就是", "那", "嗯", "哦", "好的"}
_ANAPHORA = ("这单", "那单", "这个订单", "那笔", "这笔", "它", "这台", "这个", "那个", "上面那个")


def is_order_only(message: str) -> bool:
    """消息里除订单号和语气词外没有别的内容（用户只是在补订单号）。"""
    rest = tools.ORDER_NO_RE.sub("", message.upper())
    rest = "".join(ch for ch in rest if ch.strip() and ch not in "，。,.!！?？~、")
    return rest in _ORDER_ONLY_FILLER or rest == ""


def build_intake_graph(session: Session, tenant: dict, index: BM25Index, model):
    def classify(state: AgentState) -> AgentState:
        msg = state["message"]
        explicit = tools.extract_order_no(msg)
        prev_intent = state.get("prev_intent", "")
        prev_decision = state.get("prev_decision", "")
        prev_order = state.get("prev_order_no", "")
        prev_quality = state.get("prev_quality_issue")
        if not USE_MULTITURN:
            prev_intent = prev_decision = prev_order = ""
            prev_quality = None
        order_only = is_order_only(msg)

        # D10：只补了订单号且上一轮有业务意图 → 沿用上一轮意图，不再让模型对着一个订单号猜
        # P012：这一轮没调模型，“是否质量问题”也沿用上一轮（上一轮没有该字段时为 None，guard 回退关键词）
        if order_only and prev_intent in BUSINESS_INTENTS:
            intent, confidence, inherited_intent = prev_intent, 0.9, True
            quality = prev_quality
        else:
            context = ""
            if prev_intent:
                context = f"上一轮意图：{prev_intent}（仅作参考；如果本轮换了话题，以本轮为准）"
            result = model.classify(msg, order_hint=explicit or prev_order, context=context)
            intent, confidence, inherited_intent = result["intent"], result.get("confidence", 0.5), False
            quality = result.get("is_quality_issue")

        # D10：订单号槽位。本轮明确给了就用新的；否则在“同一话题 / 补信息 / 指代”时沿用上一轮，
        # 换了话题且没给订单号时不沿用（修 P004）
        if explicit:
            order_no = explicit
        elif prev_order and (
            order_only
            or inherited_intent
            or prev_decision in {"need_info", "approve", "pending_approval"}
            or any(w in msg for w in _ANAPHORA)
        ):
            order_no = prev_order
        else:
            order_no = ""

        return {
            "intent": intent,
            "confidence": confidence,
            "order_no": order_no,
            "quality_issue": quality,
            "inherited": {
                "intent": inherited_intent,
                "order_no": bool(order_no and not explicit),
                "prev_intent": prev_intent,
            },
        }

    def gather(state: AgentState) -> AgentState:
        """工具调用：订单、物流、政策检索。三者在一次节点里完成，
        因为售后场景下它们几乎总是同时需要，拆成三个节点只会多两次状态拷贝。"""
        tenant_id = state["tenant_id"]
        order_no = state.get("order_no", "")
        def fixed(name: str, fn, **kw):  # 二次开发（F006）：固定流程的取数也记入调用轨迹
            t0 = time.time()
            out = fn()
            call_trace.record(kind="tool", node="gather", name=name, source="fixed", args=kw, ok=bool(out),
                              message="未查到结果", elapsed_ms=int((time.time() - t0) * 1000))
            return out

        order = shipment = None
        if order_no:
            order = fixed("get_order", lambda: tools.get_order(session, tenant_id, order_no), order_no=order_no)
            shipment = fixed("get_shipment", lambda: tools.get_shipment(session, tenant_id, order_no),
                             order_no=order_no)

        category = INTENT_CATEGORY.get(state["intent"])
        hint = INTENT_QUERY_HINT.get(state["intent"], "")
        query = f"{state['message']} {hint}".strip()
        evidence = fixed("search_policy", lambda: tools.search_policy(index, query, category=category, k=3),
                         query=query, category=category)

        return {"order": order, "shipment": shipment, "evidence": evidence}

    def judge(state: AgentState) -> AgentState:
        result = assess(
            message=state["message"],
            intent=state["intent"],
            order=state.get("order"),
            tenant=tenant,
            evidence=state.get("evidence", []),
            customer_id=state["customer_id"],
            quality_issue=state.get("quality_issue"),  # 二次开发（P012）
        )
        out: AgentState = {
            "decision": result["decision"],
            "reasons": result["reasons"],
            "risk": result["risk"],
            "requires_approval": result["requires_approval"],
            "citations": result["citations"],
            "escalation": result.get("escalation", ""),
        }
        # 二次开发（F008）：转人工原因在这里一次算定，后续分支与摘要都读它，避免同一套规则算两遍
        out["handoff_triggers"] = handoff_mod.detect_triggers(
            message=state["message"],
            intent=state["intent"],
            requires_approval=result["requires_approval"],
            escalation=result.get("escalation", ""),
            decision=result["decision"],
            rounds=int(state.get("customer_rounds") or 1),
        )
        # 二次开发：他人订单只用于判定，不进入后续节点、落库和前端（P003）
        order = state.get("order")
        if order and order.get("customer_id") != state["customer_id"]:
            out.update({"order": None, "shipment": None, "order_no": ""})
        # 二次开发（D4，P010）：把 guard 实际引用的条款原文交给回复节点，
        # 而不是检索 top3；随 state 落库，审批续跑时也能用
        by_code = {c.code: c for c in index.clauses}
        out["cited_clauses"] = [
            {"code": code, "title": by_code[code].title, "content": by_code[code].content}
            for code in result["citations"]
            if code in by_code
        ]
        return out

    def await_approval(state: AgentState) -> AgentState:
        order = state.get("order") or {}
        order_no = order.get("order_no", "")
        if order_no:
            tail = f"（订单 {order_no}，金额 ¥{float(order.get('amount', 0) or 0):.2f}）"
        else:
            tail = "（本条为投诉/无单据诉求，已按紧急程度排序）"
        return {
            "reply": "您的申请已提交人工审核，审核通过后会立即为您办理。" + tail
        }

    def respond(state: AgentState) -> AgentState:
        ctx = dict(state)
        if state.get("approval_decision"):
            ctx["decision"] = state["approval_decision"]
        text = model.compose(ctx)
        return {"reply": mask_sensitive(text)}

    # ---------------- 二次开发（F008）：转人工交接 ----------------
    def handoff(state: AgentState) -> AgentState:
        """生成交接摘要。事实全部来自状态，概述可选由模型写、校验不过就回退模板。"""
        triggers = list(state.get("handoff_triggers") or [])
        return {"handoff": handoff_mod.build(state, triggers, model)}

    def handoff_ack(state: AgentState) -> AgentState:
        """客户侧答复：已转接人工。措辞固定，不走模型，避免承诺处理时限。"""
        return {"reply": mask_sensitive(handoff_mod.ack_reply(state))}

    def branch(state: AgentState) -> str:
        return "handoff" if state.get("handoff_triggers") else "respond"

    def handoff_branch(state: AgentState) -> str:
        # 需要审批的沿用原审批队列；其余（主动要求人工 / 多轮未解决）进入人工待办
        return "await_approval" if state.get("requires_approval") else "handoff_ack"

    # ---------------- 二次开发（D9）：模型驱动 Tool Calling 的 agent 循环 ----------------
    def agent(state: AgentState) -> AgentState:
        """模型带工具定义决策：有 tool_calls 就去执行，没有就结束。"""
        msgs = state.get("agent_messages")
        if not msgs:
            msgs = [
                {"role": "system", "content": AGENT_SYSTEM_V1},
                {
                    "role": "user",
                    "content": (
                        f"意图：{state.get('intent', 'other')}\n"
                        f"订单号：{state.get('order_no') or '未提供'}\n"
                        f"客户消息：{state['message']}"
                    ),
                },
            ]
        try:
            resp = model.chat_tools(msgs, tools.TOOL_SCHEMAS, temperature=0.0, node="agent")
        except LLMCallError as e:
            call_trace.mark_degraded("agent", f"改用固定流程补查：{e}")
            # 模型不可用：不中断，交给 ensure_facts 按固定流程补查（等价于降级回原路径）
            return {"agent_messages": msgs, "agent_mode": "tool_agent_degraded"}
        return {"agent_messages": msgs + [resp], "agent_mode": "tool_agent"}

    def agent_branch(state: AgentState) -> str:
        msgs = state.get("agent_messages") or []
        last = msgs[-1] if msgs else {}
        if last.get("tool_calls") and state.get("tool_rounds", 0) < MAX_TOOL_ROUNDS:
            return "tools"
        return "ensure_facts"

    def run_tools(state: AgentState) -> AgentState:
        msgs = list(state.get("agent_messages") or [])
        last = msgs[-1]
        box = tools.ToolBox(session, state["tenant_id"], index, state["customer_id"])
        trace = list(state.get("tool_calls") or [])
        patch: AgentState = {}
        for tc in last.get("tool_calls", []):
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
                res = {"ok": False, "data": None, "message": "参数不是合法 JSON", "patch": {}}
                trace.append({"round": state.get("tool_rounds", 0) + 1, "name": name, "args": args,
                              "ok": False, "message": res["message"], "elapsed_ms": 0})
            else:
                t0 = time.time()
                res = box.execute(name, args)
                elapsed = int((time.time() - t0) * 1000)
                trace.append({
                    "round": state.get("tool_rounds", 0) + 1, "name": name, "args": args,
                    "ok": res["ok"], "message": res["message"][:120], "elapsed_ms": elapsed,
                })
            last_call = trace[-1]
            call_trace.record(kind="tool", node="tools", name=name, source="model",
                              args=args if isinstance(args, dict) else {"raw": args}, ok=res["ok"],
                              message=res["message"], elapsed_ms=last_call["elapsed_ms"])
            for k, v in res["patch"].items():
                if k == "evidence":
                    cur = list(patch.get("evidence") or state.get("evidence") or [])
                    have = {e["code"] for e in cur}
                    patch["evidence"] = cur + [e for e in v if e["code"] not in have]
                else:
                    patch[k] = v
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": res["message"]})
        patch.update(agent_messages=msgs, tool_calls=trace, tool_rounds=state.get("tool_rounds", 0) + 1)
        return patch

    def ensure_facts(state: AgentState) -> AgentState:
        """必要事实兜底：模型漏调工具时按固定流程补齐，保证 guard 的输入不缺失。
        这是防回归的安全网——模型可以多查少查，但判定所需的事实一定在。"""
        patch: AgentState = {}
        trace = list(state.get("tool_calls") or [])
        order_no = state.get("order_no", "")
        intent = state.get("intent", "other")

        def auto(name: str, fn, **kw):
            t0 = time.time()
            out = fn()
            trace.append({"round": 0, "name": name, "args": kw, "ok": out is not None,
                          "message": "auto_fallback", "elapsed_ms": int((time.time() - t0) * 1000)})
            call_trace.record(kind="tool", node="ensure_facts", name=name, source="auto_fallback", args=kw,
                              ok=bool(out), message="未查到结果", elapsed_ms=trace[-1]["elapsed_ms"])
            return out

        called = {c.get("name") for c in trace if c.get("message") != "auto_fallback"}
        if intent in BUSINESS_INTENTS | {"order_query"} and order_no and state.get("order") is None \
                and "get_order" not in called:
            patch["order"] = auto("get_order", lambda: tools.get_order(session, state["tenant_id"], order_no),
                                  order_no=order_no)
        if intent == "order_query" and order_no and state.get("shipment") is None and patch.get("order", state.get("order")) \
                and "get_shipment" not in called:
            patch["shipment"] = auto("get_shipment",
                                     lambda: tools.get_shipment(session, state["tenant_id"], order_no),
                                     order_no=order_no)
        if intent == "policy_qa" and not (patch.get("evidence") or state.get("evidence")):
            hint = INTENT_QUERY_HINT.get(intent, "")
            query = f"{state['message']} {hint}".strip()
            patch["evidence"] = auto(
                "search_policy",
                lambda: tools.search_policy(index, query, category=INTENT_CATEGORY.get(intent), k=3),
                query=query,
            ) or []
        if patch:
            patch["tool_calls"] = trace
        return patch

    graph = StateGraph(AgentState)
    graph.add_node("classify", classify)
    graph.add_node("judge", judge)
    graph.add_node("handoff", handoff)
    graph.add_node("handoff_ack", handoff_ack)
    graph.add_node("await_approval", await_approval)
    graph.add_node("respond", respond)
    graph.set_entry_point("classify")

    if USE_TOOL_AGENT and hasattr(model, "chat_tools"):
        graph.add_node("agent", agent)
        graph.add_node("tools", run_tools)
        graph.add_node("ensure_facts", ensure_facts)
        graph.add_edge("classify", "agent")
        graph.add_conditional_edges("agent", agent_branch, {"tools": "tools", "ensure_facts": "ensure_facts"})
        graph.add_edge("tools", "agent")
        graph.add_edge("ensure_facts", "judge")
    else:
        # 原项目的固定取数路径（规则模型、或 USE_TOOL_AGENT=0 的消融对比）
        graph.add_node("gather", gather)
        graph.add_edge("classify", "gather")
        graph.add_edge("gather", "judge")

    graph.add_conditional_edges("judge", branch, {"handoff": "handoff", "respond": "respond"})
    graph.add_conditional_edges("handoff", handoff_branch,
                                {"await_approval": "await_approval", "handoff_ack": "handoff_ack"})
    graph.add_edge("await_approval", END)
    graph.add_edge("handoff_ack", END)
    graph.add_edge("respond", END)

    return graph.compile()


def build_resume_graph(model):
    """审批后只跑生成节点。判定结果已经在审批时确定，不再重新评估。"""

    def respond(state: AgentState) -> AgentState:
        ctx = dict(state)
        if state.get("approval_decision"):
            ctx["decision"] = state["approval_decision"]
        text = model.compose(ctx)
        return {"reply": mask_sensitive(text)}

    graph = StateGraph(AgentState)
    graph.add_node("respond", respond)
    graph.set_entry_point("respond")
    graph.add_edge("respond", END)
    return graph.compile()


def run_intake(
    session: Session,
    tenant: dict,
    index: BM25Index,
    model,
    *,
    customer_id: int,
    message: str,
    order_hint: str = "",
    context: dict | None = None,
) -> AgentState:
    """context（D10）：上一轮工单状态 {"intent","decision","order_no","quality_issue"}，用于多轮槽位继承。
    二次开发（F008）：context 还可带 customer_rounds（本轮是第几条客户消息）与 customer_messages
    （最近几条客户消息），用于“多轮未解决”判定和交接摘要。
    """
    graph = build_intake_graph(session, tenant, index, model or MockModel())
    ctx = context or {}
    messages = [m for m in (ctx.get("customer_messages") or []) if m] or [message]
    if messages[-1] != message:
        messages = messages + [message]
    state: AgentState = {
        "tenant_id": tenant["id"],
        "customer_id": customer_id,
        "message": message,
        "order_no_hint": order_hint,
        "prev_intent": ctx.get("intent", ""),
        "prev_decision": ctx.get("decision", ""),
        "prev_order_no": ctx.get("order_no", "") or order_hint,
        "prev_quality_issue": ctx.get("quality_issue"),
        "customer_rounds": int(ctx.get("customer_rounds") or 1),
        "customer_messages": messages[-3:],
    }
    return graph.invoke(state)


def run_resume(model, state: AgentState, approval_decision: str, note: str = "") -> AgentState:
    graph = build_resume_graph(model or MockModel())
    merged: AgentState = {**state, "approval_decision": approval_decision, "approval_note": note}
    return graph.invoke(merged)
