"""Agent 可调用的工具集合。

工具只做"取数"，不做判断——判断在 guard.py。这样评估时可以单独测工具召回，
也可以单独测判定逻辑，不会混在一起。
"""
from __future__ import annotations

import json
import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import models
from .retrieval import BM25Index, Clause

ORDER_NO_RE = re.compile(r"SO\d{8}")

TOOL_SPECS = [
    {
        "name": "get_order",
        "description": "按订单号查询订单详情（商品、金额、状态、签收时间、是否激活）",
        "args": {"order_no": "string"},
    },
    {
        "name": "get_shipment",
        "description": "按订单号查询物流承运商、运单号与最新轨迹",
        "args": {"order_no": "string"},
    },
    {
        "name": "search_policy",
        "description": "检索售后政策条款，返回条款编号与原文",
        "args": {"query": "string", "category": "string?"},
    },
]


def extract_order_no(message: str) -> str:
    match = ORDER_NO_RE.search(message.upper())
    return match.group(0) if match else ""


def get_order(session: Session, tenant_id: int, order_no: str) -> dict | None:
    """按租户过滤，跨租户查询一律返回 None。"""
    order = session.scalar(
        select(models.Order).where(
            models.Order.tenant_id == tenant_id, models.Order.order_no == order_no
        )
    )
    if order is None:
        return None
    return {
        "order_no": order.order_no,
        "customer_id": order.customer_id,
        "sku_name": order.sku_name,
        "category": order.category,
        "amount": order.amount,
        "status": order.status,
        "paid_at": order.paid_at.isoformat(timespec="minutes"),
        "delivered_at": order.delivered_at.isoformat(timespec="minutes") if order.delivered_at else None,
        "activated": order.activated,
        "cross_border": order.cross_border,
    }


def get_shipment(session: Session, tenant_id: int, order_no: str) -> dict | None:
    order = session.scalar(
        select(models.Order).where(
            models.Order.tenant_id == tenant_id, models.Order.order_no == order_no
        )
    )
    if order is None:
        return None
    ship = session.scalar(select(models.Shipment).where(models.Shipment.order_id == order.id))
    if ship is None:
        return None
    return {
        "tracking_no": ship.tracking_no,
        "carrier": ship.carrier,
        "status": ship.status,
        "events": [line for line in ship.events.split("\n") if line.strip()],
    }


def build_index(session: Session, tenant_id: int) -> BM25Index:
    rows = session.scalars(
        select(models.Policy).where(models.Policy.tenant_id == tenant_id)
    ).all()
    clauses = [
        Clause(
            code=r.code,
            title=r.title,
            category=r.category,
            content=r.content,
            applies_to=r.applies_to,
        )
        for r in rows
    ]
    return BM25Index(clauses)


def search_policy(
    index: BM25Index, query: str, category: str | None = None, k: int = 3
) -> list[dict]:
    hits = index.search(query, k=k, category=category)
    return [
        {
            "code": h.clause.code,
            "title": h.clause.title,
            "category": h.clause.category,
            "content": h.clause.content,
            "score": h.score,
            "matched": h.matched[:5],
        }
        for h in hits
    ]


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 二次开发（D7）：暴露给模型的工具定义（OpenAI function calling 格式）与统一执行器
# - 工具只取数，不做判断；判定仍在 guard.py
# - 统一返回 {ok, data, message}；查无记录明确返回 ok=False，不让模型猜
# - 租户 / 客户归属在工具内部校验：他人的订单对模型表现为“查不到”，
#   原始记录只放进 state 供 guard 判定（guard 规则 2），模型看不到
# ---------------------------------------------------------------------------
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "按订单号查询订单详情：商品、品类、金额、状态、签收时间、是否已激活、是否跨境。"
                           "当客户给出订单号，或诉求涉及退货、换货、维修、投诉、查询订单状态时调用。",
            "parameters": {
                "type": "object",
                "properties": {"order_no": {"type": "string", "description": "订单号，形如 SO20260001"}},
                "required": ["order_no"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_shipment",
            "description": "按订单号查询物流承运商、运单号和最新轨迹。"
                           "当客户问物流、快递、到哪了、发货了吗、什么时候到、签收情况时调用。",
            "parameters": {
                "type": "object",
                "properties": {"order_no": {"type": "string", "description": "订单号，形如 SO20260001"}},
                "required": ["order_no"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "按关键词检索售后政策条款，返回条款编号与原文。"
                           "当需要引用规则（退换货条件、时限、运费、审批阈值、退款到账时效、某类商品的规则）时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词：客户诉求 + 规范业务词，如“退货 七天 无理由”"},
                    "category": {
                        "type": "string",
                        "description": "可选：条款分类。退货类 return，换货 exchange，质量/维修 warranty，退款审批与时效 refund",
                        "enum": ["return", "exchange", "warranty", "refund"],
                    },
                },
                "required": ["query"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SCHEMAS]


def _fail(message: str, patch: dict | None = None) -> dict:
    return {"ok": False, "data": None, "message": message, "patch": patch or {}}


class ToolBox:
    """单次请求内的工具执行器。session 不出这个类，模型只拿到文本结果。"""

    def __init__(self, session: Session, tenant_id: int, index: BM25Index, customer_id: int):
        self.session = session
        self.tenant_id = tenant_id
        self.index = index
        self.customer_id = customer_id

    def execute(self, name: str, args: dict | None) -> dict:
        args = args if isinstance(args, dict) else {}
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return _fail(f"未知工具：{name}")
        try:
            return handler(**args)
        except TypeError as e:
            return _fail(f"参数错误：{e}")

    def _tool_get_order(self, order_no: str = "") -> dict:
        order_no = str(order_no or "").strip().upper()
        if not order_no:
            return _fail("缺少参数 order_no")
        order = get_order(self.session, self.tenant_id, order_no)
        if order is None:
            return _fail(f"未找到订单 {order_no}", {"order_no": order_no})
        if order.get("customer_id") != self.customer_id:
            # 对模型表现为查不到；原始记录放进 patch，仅供 guard 规则 2 判定
            return _fail("未查询到与该账号关联的订单", {"order_no": order_no, "order": order})
        brief = {k: order.get(k) for k in
                 ("order_no", "sku_name", "category", "amount", "status", "delivered_at", "activated", "cross_border")}
        return {"ok": True, "data": brief, "message": dumps(brief), "patch": {"order_no": order_no, "order": order}}

    def _tool_get_shipment(self, order_no: str = "") -> dict:
        order_no = str(order_no or "").strip().upper()
        if not order_no:
            return _fail("缺少参数 order_no")
        order = get_order(self.session, self.tenant_id, order_no)
        if order is None or order.get("customer_id") != self.customer_id:
            return _fail("未查询到与该账号关联的订单")
        ship = get_shipment(self.session, self.tenant_id, order_no)
        if ship is None:
            return _fail(f"订单 {order_no} 暂无物流信息", {"shipment": None})
        return {"ok": True, "data": ship, "message": dumps(ship), "patch": {"shipment": ship}}

    def _tool_search_policy(self, query: str = "", category: str | None = None) -> dict:
        query = str(query or "").strip()
        if not query:
            return _fail("缺少参数 query")
        if category not in (None, "", "return", "exchange", "warranty", "refund"):
            category = None
        hits = search_policy(self.index, query, category=category or None, k=3)
        if not hits:
            return _fail("未检索到相关条款", {"evidence": []})
        brief = [{"code": h["code"], "title": h["title"], "content": h["content"]} for h in hits]
        return {"ok": True, "data": brief, "message": dumps(brief), "patch": {"evidence": hits}}
