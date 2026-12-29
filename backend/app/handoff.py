"""二次开发（F008）：转人工与交接摘要。

为什么需要这一层：答复里会出现“建议联系人工客服确认”，但系统里原来没有对应的入口——
客户说“转人工”只能被当成普通消息再跑一遍 Agent，投诉也只能进审批队列而没有任何交接信息。
人工客服打开工单时，需要一眼看到：为什么转过来、客户要什么、查到了什么、判定理由、下一步做什么。

分工与项目主线一致：
- 什么时候转人工：确定性规则（投诉、客户主动要求、多轮未解决、原有需审批的四类），不交给模型判断；
- 摘要里的诉求、订单、已查事实、判定理由、待办：全部取自判定链路已有数据，不由模型补充；
- 给人工看的一句话概述：可以由模型生成（更像人写的），但必须通过 check_handoff_digest 校验，
  不通过或模型不可用时回退到模板，且降级原因写进 agent_calls。

未解决的定义：同一工单里客户已经发了 3 条消息，本轮判定仍然是 need_info（还在追问），
说明 Agent 没能把信息补全，继续追问只会让客户更烦，交给人工。
"""
from __future__ import annotations

import re
from datetime import datetime

from . import trace
from .guard import days_since, mask_sensitive
from .llm import INTENT_LABEL, check_handoff_digest

# 客户主动要求人工。只认“要转接”的说法，单纯问人工客服的电话/上班时间不算。
_HUMAN_REQUEST_VERBS = re.compile(
    r"(转人工|转接人工|找人工|要人工|接人工|换人工|转客服|转接客服|找专员|转专员"
    r"|找你们主管|叫你们主管|找你们经理|叫你们经理)"
)
_HUMAN_REQUEST_NOUNS = re.compile(r"(人工客服|人工服务|人工坐席|真人客服)")
_HUMAN_FAQ = re.compile(r"(电话|号码|几点|工作时间|上班时间|地址|在哪|怎么联系|如何联系|怎样联系)")

UNRESOLVED_ROUNDS = 3  # 客户发满 3 条仍在追问，视为多轮未解决

TRIGGER_LABEL = {
    "complaint": "投诉升级",
    "amount_limit": "金额超审批上限",
    "custom_item": "定制商品需人工确认",
    "quality_over_30d": "质量问题超 30 天",
    "human_request": "客户要求转人工",
    "unresolved_rounds": "多轮未解决",
    "approval": "需人工审批",
}

# 每类转人工原因对应的待办；人工客服打开工单先做什么，比“已转人工”有用
NEXT_ACTIONS = {
    "complaint": [
        "优先回访客户，核实投诉的具体环节与诉求",
        "按投诉流程记录处理结论与补偿方案，必要时上报主管",
    ],
    "amount_limit": [
        "复核退款金额是否可特批（超出自动审批上限）",
        "审批通过后按原路退款；驳回需向客户说明依据",
    ],
    "custom_item": [
        "确认定制商品是否可退、是否需要重做或折价",
        "与客户确认处理方案后再答复",
    ],
    "quality_over_30d": [
        "评估超出 30 天的质量问题是否可维修、换新或折价",
        "必要时安排检测，并向客户说明可选方案",
    ],
    "human_request": [
        "接管会话，确认客户要解决的具体问题",
        "按客户已提供的信息直接处理，避免重复追问",
    ],
    "unresolved_rounds": [
        "查看历史对话，补齐缺失信息后直接处理",
        "仍无法办理时向客户说明原因与可选方案",
    ],
    "approval": ["由人工复核后给出结论"],
}

DECISION_LABEL = {
    "approve": "符合条件，可自动办理",
    "reject": "不符合条件",
    "need_info": "信息不足，仍需追问",
    "pending_approval": "需人工审批",
}

ORDER_STATUS_LABEL = {
    "paid": "已付款",
    "shipped": "已发货",
    "delivered": "已签收",
    "closed": "已完成",
}

BUSINESS_INTENTS = {"return_refund", "exchange", "repair"}


def requests_human(message: str) -> bool:
    """客户是否在要求转人工（不包括问人工客服的联系方式/上班时间）。"""
    text = message or ""
    if _HUMAN_REQUEST_VERBS.search(text):
        return True
    if _HUMAN_REQUEST_NOUNS.search(text):
        return not _HUMAN_FAQ.search(text)
    return False


def detect_triggers(
    *,
    message: str,
    intent: str,
    requires_approval: bool,
    escalation: str = "",
    decision: str = "",
    rounds: int = 1,
) -> list[str]:
    """返回命中的转人工原因（按优先级去重）；空列表表示不转人工。

    escalation 由 guard 在“需人工审批”的分支上给出，说明是哪条规则升级的；
    客户主动要求人工和多轮未解决是本次新增的入口，不需要审批也能转人工。
    """
    triggers: list[str] = []
    if escalation:
        triggers.append(escalation)
    if requests_human(message):
        triggers.append("human_request")
    if decision == "need_info" and rounds >= UNRESOLVED_ROUNDS:
        triggers.append("unresolved_rounds")
    if requires_approval and not triggers:
        triggers.append("approval")
    return list(dict.fromkeys(triggers))


def _order_brief(order: dict | None) -> dict | None:
    if not order:
        return None
    delivered_days = days_since(order.get("delivered_at"))
    return {
        "order_no": order.get("order_no", ""),
        "sku_name": order.get("sku_name", ""),
        "amount": float(order.get("amount", 0) or 0),
        "status": order.get("status", ""),
        "status_label": ORDER_STATUS_LABEL.get(order.get("status", ""), order.get("status", "")),
        "delivered_days": delivered_days,
        "activated": bool(order.get("activated")),
        "cross_border": bool(order.get("cross_border")),
    }


def _facts(state: dict) -> list[str]:
    """已查事实：只写链路里真的查到的东西，查不到也如实写。"""
    facts: list[str] = []
    order = state.get("order")
    brief = _order_brief(order)
    if brief:
        tail = f"，{brief['status_label']}"
        if brief["delivered_days"] is not None:
            tail += f"（{brief['delivered_days']} 天前签收）"
        if brief["activated"]:
            tail += "，已激活"
        if brief["cross_border"]:
            tail += "，跨境订单"
        facts.append(f"订单 {brief['order_no']} {brief['sku_name']} ¥{brief['amount']:.2f}{tail}")
    elif state.get("order_no"):
        facts.append(f"订单 {state['order_no']} 未查到或不属于当前客户")
    else:
        facts.append("客户未提供订单号")

    shipment = state.get("shipment")
    if shipment:
        facts.append(
            f"物流 {shipment.get('carrier', '')} {shipment.get('tracking_no', '')}："
            f"{shipment.get('status', '')}"
        )

    citations = state.get("citations") or []
    if citations:
        facts.append("引用条款 " + "、".join(citations))
    elif state.get("evidence"):
        facts.append(f"政策召回 {len(state['evidence'])} 条，本次未引用")

    quality = state.get("quality_issue")
    if quality is not None and state.get("intent") in BUSINESS_INTENTS:
        facts.append("是否质量问题：" + ("是" if quality else "否"))

    names = [c.get("name") for c in state.get("tool_calls") or [] if c.get("name")]
    if names:
        facts.append("调用的工具：" + "、".join(dict.fromkeys(names)))
    return facts


def _request_brief(state: dict) -> dict:
    intent = state.get("intent", "other")
    messages = state.get("customer_messages") or [state.get("message", "")]
    messages = [mask_sensitive(m)[:200] for m in messages if m][-3:]
    return {
        "intent": intent,
        "intent_label": INTENT_LABEL.get(intent, "其他") if intent != "other" else "诉求不明",
        "messages": messages,
    }


def _next_actions(triggers: list[str]) -> list[str]:
    out: list[str] = []
    for t in triggers:
        for action in NEXT_ACTIONS.get(t, []):
            if action not in out:
                out.append(action)
    return out[:4]


def _digest_prompt(record: dict) -> str:
    """给模型的输入：只喂结构化事实，不喂原始对话（避免模型从无关内容里发挥）。"""
    order = record.get("order")
    if order:
        order_line = (
            f"{order['order_no']} {order['sku_name']} ¥{order['amount']:.2f} "
            f"{order['status_label']}"
            + (f"（{order['delivered_days']} 天前签收）" if order["delivered_days"] is not None else "")
            + ("，已激活" if order["activated"] else "")
            + ("，跨境订单" if order["cross_border"] else "")
        )
    else:
        order_line = "无关联订单"
    lines = [
        f"转人工原因：{'、'.join(record['trigger_labels'])}",
        f"客户诉求：{record['request']['intent_label']}（客户共 {record['rounds']} 条消息）",
        f"客户最近消息：{' / '.join(record['request']['messages'])}",
        f"订单：{order_line}",
        f"已查事实：{'；'.join(record['facts'])}",
        f"判定结论：{record['judgment']['decision_label']}",
        f"判定理由：{'；'.join(record['judgment']['reasons']) or '无'}",
        f"待办：{'；'.join(record['next_actions']) or '无'}",
    ]
    return "\n".join(lines)


def template_digest(record: dict) -> str:
    """模型不可用或概述没通过校验时的模板。只用结构化事实拼，不做推测。"""
    labels = "、".join(record["trigger_labels"])
    order = record.get("order")
    order_text = f"{order['order_no']} {order['sku_name']} ¥{order['amount']:.2f}" if order else "无关联订单"
    text = (
        f"{labels}｜客户诉求：{record['request']['intent_label']}｜"
        f"订单：{order_text}｜结论：{record['judgment']['decision_label']}"
    )
    return text[:140]


def compose_digest(record: dict, model=None) -> tuple[str, str]:
    """返回（概述，来源）。来源 model / template。校验不通过不能让转人工失败。"""
    text = ""
    if model is not None and hasattr(model, "summarize_handoff"):
        try:
            text = (model.summarize_handoff(_digest_prompt(record)) or "").strip()
        except Exception as e:  # 摘要生成失败不影响转人工本身
            trace.mark_degraded("handoff", f"交接概述生成失败，改用模板：{type(e).__name__}")
            text = ""
    order = record.get("order")
    problem = check_handoff_digest(
        text,
        allowed_codes=list(record["judgment"].get("citations") or []),
        order_no=(order or {}).get("order_no", ""),
    )
    if problem:
        if text or (model is not None and hasattr(model, "summarize_handoff")):
            trace.mark_degraded("handoff", f"交接概述未采用，改用模板：{problem}｜原话：{text[:60]}")
        return template_digest(record), "template"
    return text, "model"


def build(state: dict, triggers: list[str], model=None) -> dict:
    """生成交接摘要。state 是图状态，triggers 是 detect_triggers 的结果。"""
    request = _request_brief(state)
    reasons = list(state.get("reasons") or [])
    record = {
        "trigger": triggers[0] if triggers else "approval",
        "triggers": list(triggers),
        "trigger_labels": [TRIGGER_LABEL.get(t, t) for t in triggers],
        "rounds": int(state.get("customer_rounds") or 1),
        "request": request,
        "order": _order_brief(state.get("order")),
        "facts": _facts(state),
        "judgment": {
            "decision": state.get("decision", ""),
            "decision_label": DECISION_LABEL.get(state.get("decision", ""), state.get("decision", "")),
            "reasons": reasons,
            "citations": list(state.get("citations") or []),
            "risk": state.get("risk", "low"),
        },
        "next_actions": _next_actions(triggers),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    record["digest"], record["digest_source"] = compose_digest(record, model)
    return record


def ack_reply(state: dict) -> str:
    """客户侧的转人工提示。只说明已转接，不承诺处理时限。"""
    order = state.get("order") or {}
    if order.get("order_no"):
        tail = f"（订单 {order['order_no']}，金额 ¥{float(order.get('amount', 0) or 0):.2f}）"
    else:
        tail = ""
    return "已为您转接人工客服，客服会尽快接手处理。" + tail
