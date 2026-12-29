"""HTTP 接口层。

鉴权说明：演示环境用 `user_id` 查询参数模拟登录态，生产应替换为真实会话。
但**租户隔离是真的**——所有查询都带 tenant_id，跨租户访问返回 404。
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from . import graph as agent_graph
from . import handoff as handoff_mod
from . import models, tools, trace
from .db import get_session
from .guard import mask_sensitive
from .llm import build_model

router = APIRouter(prefix="/api")
MODEL = build_model()


# ---------------------------------------------------------------- 基础信息
@router.get("/health")
def health() -> dict:
    return {"ok": True, "model": MODEL.name, "ts": datetime.now().isoformat(timespec="seconds")}


@router.get("/bootstrap")
def bootstrap(session: Session = Depends(get_session)) -> dict:
    tenants = session.scalars(select(models.Tenant)).all()
    users = session.scalars(select(models.User)).all()
    return {
        "model": MODEL.name,
        "tenants": [{"id": t.id, "code": t.code, "name": t.name} for t in tenants],
        "users": [
            {"id": u.id, "name": u.name, "role": u.role, "tenant_id": u.tenant_id}
            for u in users
        ],
    }


def _tenant(session: Session, tenant_id: int) -> dict:
    t = session.get(models.Tenant, tenant_id)
    if t is None:
        raise HTTPException(404, "tenant not found")
    return {
        "id": t.id,
        "code": t.code,
        "name": t.name,
        "refund_limit": t.refund_limit,
        "return_window_days": t.return_window_days,
    }


def _user(session: Session, user_id: int) -> models.User:
    u = session.get(models.User, user_id)
    if u is None:
        raise HTTPException(404, "user not found")
    return u


# ---------------------------------------------------------------- 工单
def _is_staff(user: models.User) -> bool:
    return user.role != "customer"


def _ticket_dict(t: models.Ticket, staff: bool = True) -> dict:
    out = {
        "id": t.id,
        "ticket_no": t.ticket_no,
        "order_no": t.order_no,
        "intent": t.intent,
        "status": t.status,
        "decision": t.decision,
        "risk": t.risk,
        "requires_approval": t.requires_approval,
        "created_at": t.created_at.isoformat(timespec="minutes"),
        "updated_at": t.updated_at.isoformat(timespec="minutes"),
    }
    if not staff:
        # 二次开发（F009）：风险等级是内部分级，客户不可见
        out.pop("risk")
    return out


def _public_clauses(state: dict) -> list[dict]:
    """二次开发（F009）：客户只看回复里实际引用的条款原文，不看检索召回的分数、命中词和未引用条款。"""
    cited = state.get("cited_clauses")
    if cited is None:
        codes = set(state.get("citations") or [])
        cited = [e for e in state.get("evidence") or [] if e.get("code") in codes]
    return [{"code": c.get("code", ""), "title": c.get("title", ""), "content": c.get("content", "")}
            for c in cited]


@router.get("/tickets")
def list_tickets(
    user_id: int = Query(...),
    status: str | None = Query(None),
    session: Session = Depends(get_session),
) -> dict:
    user = _user(session, user_id)
    stmt = select(models.Ticket).where(models.Ticket.tenant_id == user.tenant_id)
    if user.role == "customer":
        stmt = stmt.where(models.Ticket.customer_id == user.id)
    if status:
        stmt = stmt.where(models.Ticket.status == status)
    tickets = session.scalars(stmt.order_by(models.Ticket.updated_at.desc()).limit(50)).all()
    return {"items": [_ticket_dict(t, _is_staff(user)) for t in tickets]}


@router.get("/tickets/{ticket_id}")
def get_ticket(
    ticket_id: int, user_id: int = Query(...), session: Session = Depends(get_session)
) -> dict:
    user = _user(session, user_id)
    ticket = session.get(models.Ticket, ticket_id)
    if ticket is None or ticket.tenant_id != user.tenant_id:
        raise HTTPException(404, "ticket not found")
    if user.role == "customer" and ticket.customer_id != user.id:
        raise HTTPException(404, "ticket not found")

    messages = session.scalars(
        select(models.Message)
        .where(models.Message.ticket_id == ticket.id)
        .order_by(models.Message.id)
    ).all()
    approval = session.scalar(
        select(models.Approval)
        .where(models.Approval.ticket_id == ticket.id)
        .order_by(models.Approval.id.desc())
    )
    run = session.scalar(
        select(models.Run).where(models.Run.ticket_id == ticket.id).order_by(models.Run.id.desc())
    )
    state = json.loads(run.state_json) if run else {}

    order = None
    if ticket.order_no:
        order = tools.get_order(session, user.tenant_id, ticket.order_no)
        # 二次开发：订单必须属于工单的客户（P003）
        if order and order.get("customer_id") != ticket.customer_id:
            order = None
        if order:
            order.pop("customer_id", None)

    staff = _is_staff(user)
    if not staff:
        # 二次开发（F009）：客户视图只给对话、本人订单/物流、处理状态和回复引用的条款。
        # 判定理由、风险、检索分数、审批意见、交接摘要都是内部信息，客户侧不返回。
        return {
            "ticket": _ticket_dict(ticket, staff=False),
            "messages": [
                {
                    "id": m.id,
                    "role": m.role,
                    "content": m.content,
                    "citations": json.loads(m.citations or "[]"),
                    "created_at": m.created_at.isoformat(timespec="minutes"),
                }
                for m in messages
            ],
            "order": order,
            "shipment": state.get("shipment"),
            "evidence": _public_clauses(state),
            "reasons": [],
            "citations": state.get("citations", []),
            "approval": None,
            "handoff": None,
        }

    return {
        "ticket": _ticket_dict(ticket),
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "citations": json.loads(m.citations or "[]"),
                "created_at": m.created_at.isoformat(timespec="minutes"),
            }
            for m in messages
        ],
        "order": order,
        "shipment": state.get("shipment"),
        "evidence": state.get("evidence", []),
        "reasons": state.get("reasons", []),
        "citations": state.get("citations", []),
        "approval": (
            {
                "id": approval.id,
                "reason": approval.reason,
                "decision": approval.decision,
                "note": approval.note,
                "created_at": approval.created_at.isoformat(timespec="minutes"),
            }
            if approval
            else None
        ),
        # 二次开发（F008）：交接摘要是内部信息（含待办、判定理由），只给客服与主管看
        "handoff": state.get("handoff"),
    }


def _run_agent(session: Session, ticket: models.Ticket, customer: models.User, message: str):
    tenant = _tenant(session, ticket.tenant_id)
    index = tools.build_index(session, ticket.tenant_id)
    # 二次开发（D10）：从上一轮运行态读取多轮上下文（上一轮意图 / 判定 / 订单号槽位）
    last_run = session.scalar(
        select(models.Run).where(models.Run.ticket_id == ticket.id).order_by(models.Run.id.desc())
    )
    context = {}
    if last_run is not None:
        try:
            prev = json.loads(last_run.state_json)
        except (TypeError, ValueError):
            prev = {}
        context = {
            "intent": prev.get("intent", ""),
            "decision": prev.get("decision", ""),
            "order_no": prev.get("order_no", "") or ticket.order_no or "",
            "quality_issue": prev.get("quality_issue"),  # 二次开发（P012）
        }
    # 二次开发（F008）：本轮是第几条客户消息 + 最近几条客户消息，用于“多轮未解决”与交接摘要
    # 当前消息还没有落库，所以先统计已存的消息再 +1
    prior_rounds = session.scalar(
        select(func.count(models.Message.id)).where(
            models.Message.ticket_id == ticket.id, models.Message.role == "customer"
        )
    ) or 0
    recent = session.scalars(
        select(models.Message)
        .where(models.Message.ticket_id == ticket.id, models.Message.role == "customer")
        .order_by(models.Message.id.desc())
        .limit(3)
    ).all()
    context["customer_rounds"] = int(prior_rounds) + 1
    context["customer_messages"] = [m.content for m in reversed(recent)]
    state = agent_graph.run_intake(
        session,
        tenant,
        index,
        MODEL,
        customer_id=customer.id,
        message=message,
        order_hint=context.get("order_no", "") or ticket.order_no or "",
        context=context,
    )
    return state


def _persist(
    session: Session, ticket: models.Ticket, state: dict, customer_msg: str, calls: list[dict]
) -> None:
    now = datetime.now()
    session.add(
        models.Message(
            ticket_id=ticket.id, role="customer", content=customer_msg, citations="[]", created_at=now
        )
    )
    # 二次开发（F008）：转人工提示只说明已转接，不引用条款，消息上不挂条款标签
    handed_off = bool(state.get("handoff")) and not state.get("requires_approval")
    session.add(
        models.Message(
            ticket_id=ticket.id,
            role="agent",
            content=state.get("reply", ""),
            citations="[]" if handed_off else json.dumps(state.get("citations", []), ensure_ascii=False),
            created_at=now,
        )
    )

    ticket.intent = state.get("intent", "")
    ticket.decision = state.get("decision", "")
    ticket.risk = state.get("risk", "low")
    ticket.requires_approval = bool(state.get("requires_approval"))
    # 二次开发（D10）：订单号槽位以本轮结果为准（换了话题会清空，不再一直沿用旧订单号）
    ticket.order_no = state.get("order_no", "") or ""
    ticket.updated_at = now
    if state.get("requires_approval"):
        ticket.status = "pending_approval"
        session.add(
            models.Approval(
                ticket_id=ticket.id,
                reason="；".join(state.get("reasons", [])),
                decision="pending",
                created_at=now,
            )
        )
    elif state.get("handoff"):
        # 二次开发（F008）：转到人工客服待办（主动要求人工 / 多轮未解决），等人工接手
        ticket.status = "handed_off"
    elif state.get("decision") == "need_info":
        # 二次开发（P007）：追问中的工单不是“已解决”，客户补信息后还要继续跑
        ticket.status = "pending_info"
    elif state.get("decision") == "reject":
        # 二次开发（P007）：规则拒绝和审批驳回一样，是“已驳回”，不是“已解决”
        ticket.status = "rejected"
    else:
        ticket.status = "resolved"

    run = models.Run(
        ticket_id=ticket.id,
        stage="awaiting_approval" if state.get("requires_approval") else "responded",
        state_json=json.dumps(state, ensure_ascii=False),
        created_at=now,
    )
    session.add(run)
    trace.save(session, ticket, run, calls)  # 二次开发（F006）
    session.commit()


def _chunks(text: str, size: int = 3):
    """把整段答复切成小片下发，模拟流式观感。接真实模型后由模型自己的 stream 取代。"""
    for i in range(0, len(text), size):
        yield text[i : i + size]

PENDING_NOTICE = "您的申请正在人工审核中，审核结果出来后会第一时间通知您。"
HANDOFF_NOTICE = "已为您转接人工客服，客服会尽快接手处理，请稍候。"

def _stream_pending_notice(session: Session, ticket: models.Ticket, customer_msg: str,
                           notice: str = PENDING_NOTICE, requires_approval: bool = True):
    """二次开发（P006）：待审批工单的新消息只记录，不重跑 Agent、不改状态。
    二次开发（F008）：已转人工的工单同理，客户补充的信息留给人工看。"""
    now = datetime.now()
    session.add(models.Message(ticket_id=ticket.id, role="customer", content=customer_msg,
                               citations="[]", created_at=now))
    session.add(models.Message(ticket_id=ticket.id, role="agent", content=notice,
                               citations="[]", created_at=now))
    session.commit()

    async def event_stream():
        meta = {"meta": {"ticket_id": ticket.id, "intent": ticket.intent, "decision": ticket.decision,
                         "status": ticket.status, "requires_approval": requires_approval,
                         "citations": [], "evidence": [], "reasons": []}}
        yield f"data: {json.dumps(meta, ensure_ascii=False)}\n\n"
        for piece in _chunks(notice):
            yield f"data: {json.dumps({'delta': piece}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.018)
        yield f"data: {json.dumps({'done': True}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _stream_reply(session: Session, ticket: models.Ticket, customer: models.User, message: str):
    """跑一遍 Agent、落库，再把答复按 SSE 分片下发。

    首条消息与后续追问共用这一条链路，前端不需要区分两种协议。
    演示用的规则模型不支持逐 token 生成，所以是"整段生成 + 分片下发"；
    接真实模型时把 _chunks(reply) 换成模型的 stream 迭代器即可，协议不变。
    """
    with trace.collect() as calls:
        state = _run_agent(session, ticket, customer, message)
    _persist(session, ticket, state, message, calls)
    reply = state.get("reply", "")

    async def event_stream():
        # 二次开发（F009）：这条流只发给客户本人，不带判定理由和检索分数
        meta = {
            "meta": {
                "ticket_id": ticket.id,
                "intent": state.get("intent"),
                "decision": state.get("decision"),
                "status": ticket.status,
                "requires_approval": state.get("requires_approval"),
                "citations": state.get("citations", []),
                "evidence": _public_clauses(state),
                "reasons": [],
            }
        }
        yield f"data: {json.dumps(meta, ensure_ascii=False)}\n\n"
        for piece in _chunks(reply):
            yield f"data: {json.dumps({'delta': piece}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.018)
        yield f"data: {json.dumps({'done': True}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/tickets")
def create_ticket(
    user_id: int = Query(...),
    body: dict = None,
    session: Session = Depends(get_session),
) -> dict:
    body = body or {}
    message = (body.get("message") or "").strip()
    if not message:
        raise HTTPException(400, "message required")

    customer = _user(session, user_id)
    if customer.role != "customer":
        raise HTTPException(403, "只有客户可以发起工单")

    now = datetime.now()
    seq = session.scalar(select(models.Ticket.id).order_by(models.Ticket.id.desc())) or 0
    ticket = models.Ticket(
        tenant_id=customer.tenant_id,
        ticket_no=f"TK{now:%y%m%d}{(seq + 1):04d}",
        customer_id=customer.id,
        created_at=now,
        updated_at=now,
    )
    session.add(ticket)
    session.commit()

    return _stream_reply(session, ticket, customer, message)


@router.post("/tickets/{ticket_id}/message")
async def send_message(
    ticket_id: int,
    user_id: int = Query(...),
    body: dict = None,
    session: Session = Depends(get_session),
):
    """客户追加消息，Agent 处理后以 SSE 流式返回答复。

    说明：演示用的规则模型不支持逐 token 生成，所以这里是"整段生成 + 分片下发"；
    接真实模型时把 `_chunks(reply)` 换成模型的 stream 迭代器即可，协议不变。
    """
    body = body or {}
    message = (body.get("message") or "").strip()
    if not message:
        raise HTTPException(400, "message required")

    customer = _user(session, user_id)
    ticket = session.get(models.Ticket, ticket_id)
    if ticket is None or ticket.tenant_id != customer.tenant_id:
        raise HTTPException(404, "ticket not found")
    # 二次开发：只有工单本人（客户）能追加消息（P005）
    if customer.role != "customer":
        raise HTTPException(403, "只有客户可以追加消息")
    if ticket.customer_id != customer.id:
        raise HTTPException(404, "ticket not found")
    # 二次开发：待审批期间不重跑 Agent，避免覆盖审批状态（P006）
    if ticket.status == "pending_approval":
        return _stream_pending_notice(session, ticket, message)
    # 二次开发（F008）：已转人工的工单同样只记录消息，等人工接手，不再自动判定
    if ticket.status == "handed_off":
        return _stream_pending_notice(session, ticket, message, notice=HANDOFF_NOTICE,
                                      requires_approval=False)

    return _stream_reply(session, ticket, customer, message)



@router.post("/tickets/{ticket_id}/decision")
def decide(
    ticket_id: int,
    user_id: int = Query(...),
    body: dict = None,
    session: Session = Depends(get_session),
) -> dict:
    body = body or {}
    decision = body.get("decision", "")
    note = (body.get("note") or "").strip()
    if decision not in {"approve", "reject"}:
        raise HTTPException(400, "decision must be approve or reject")

    approver = _user(session, user_id)
    if approver.role not in {"approver", "agent"}:
        raise HTTPException(403, "需要审批权限")

    ticket = session.get(models.Ticket, ticket_id)
    if ticket is None or ticket.tenant_id != approver.tenant_id:
        raise HTTPException(404, "ticket not found")
    if ticket.status != "pending_approval":
        raise HTTPException(409, "该工单不在待审批状态")

    run = session.scalar(
        select(models.Run).where(models.Run.ticket_id == ticket.id).order_by(models.Run.id.desc())
    )
    if run is None:
        raise HTTPException(409, "缺少运行态，无法续跑")
    state = json.loads(run.state_json)

    # 二次开发（P015）：生成回复要几秒，必须先占住审批再调模型，否则这期间重复点击会多次审批，
    # 甚至“通过”和“驳回”同时生效。条件更新由数据库保证只有一个请求成功。
    now = datetime.now()
    claimed = session.execute(
        update(models.Ticket)
        .where(models.Ticket.id == ticket.id, models.Ticket.status == "pending_approval")
        .values(status="resolved" if decision == "approve" else "rejected", decision=decision, updated_at=now)
    )
    if claimed.rowcount != 1:
        session.rollback()
        raise HTTPException(409, "该工单已被审批，请刷新查看结果")
    approval = session.scalar(
        select(models.Approval)
        .where(models.Approval.ticket_id == ticket.id)
        .order_by(models.Approval.id.desc())
    )
    if approval:
        approval.decision = decision
        approval.approver_id = approver.id
        approval.note = note
        approval.decided_at = now
    session.commit()

    try:
        with trace.collect() as calls:
            resumed = agent_graph.run_resume(MODEL, state, decision, note)
    except Exception:
        # 模型失败已在 compose 内降级，走到这里是意外错误：退回待审批，允许重新审批
        ticket.status, ticket.decision = "pending_approval", state.get("decision", "")
        if approval:
            approval.decision, approval.approver_id = "pending", None
            approval.note, approval.decided_at = "", None
        session.commit()
        raise
    reply = resumed.get("reply", "")
    now = datetime.now()

    session.add(
        models.Message(
            ticket_id=ticket.id,
            role="agent",
            content=reply,
            citations=json.dumps(state.get("citations", []), ensure_ascii=False),
            created_at=now,
        )
    )
    ticket.updated_at = now
    resumed_run = models.Run(
        ticket_id=ticket.id,
        stage="responded",
        state_json=json.dumps({**state, "decision": decision, "reply": reply}, ensure_ascii=False),
        created_at=now,
    )
    session.add(resumed_run)
    trace.save(session, ticket, resumed_run, calls)  # 二次开发（F006）
    session.commit()
    return {"ticket_id": ticket.id, "reply": mask_sensitive(reply)}


@router.post("/tickets/{ticket_id}/handoff/complete")
def complete_handoff(
    ticket_id: int,
    user_id: int = Query(...),
    body: dict = None,
    session: Session = Depends(get_session),
) -> dict:
    """二次开发（F008）：人工客服接手处理完毕后标记完成。

    转人工是客户侧能感知的状态，必须有人工关闭的入口，否则工单会一直挂在待人工队列里。
    条件更新保证并发下只有一次成功（与 P015 的审批抢占同一思路）。
    """
    body = body or {}
    note = (body.get("note") or "").strip()
    staff = _user(session, user_id)
    if staff.role == "customer":
        raise HTTPException(403, "客户不能标记人工处理完成")

    ticket = session.get(models.Ticket, ticket_id)
    if ticket is None or ticket.tenant_id != staff.tenant_id:
        raise HTTPException(404, "ticket not found")
    if ticket.status != "handed_off":
        raise HTTPException(409, "该工单不在待人工接手状态")

    now = datetime.now()
    claimed = session.execute(
        update(models.Ticket)
        .where(models.Ticket.id == ticket.id, models.Ticket.status == "handed_off")
        .values(status="resolved", updated_at=now)
    )
    if claimed.rowcount != 1:
        session.rollback()
        raise HTTPException(409, "该工单已被处理，请刷新查看结果")
    content = "人工客服已接手处理完毕" + (f"：{note}" if note else "。")
    session.add(models.Message(ticket_id=ticket.id, role="system", content=content,
                               citations="[]", created_at=now))
    session.commit()
    return {"ticket_id": ticket.id, "status": "resolved"}


# ---------------------------------------------------------------- 评估
@router.get("/eval/report")
def eval_report() -> dict:
    from .eval.runner import load_report

    report = load_report()
    if report is None:
        raise HTTPException(404, "尚未生成评估报告，请先执行 POST /api/eval/run")
    return report


@router.post("/eval/run")
def eval_run(user_id: int = Query(...), session: Session = Depends(get_session)) -> dict:
    """二次开发（F009）：接真实模型时跑一次评测要消耗大量 token，原来任何人都能触发；限客服/主管。"""
    if not _is_staff(_user(session, user_id)):
        raise HTTPException(403, "客户无权运行评测")
    from .eval.runner import run_eval

    return run_eval()


@router.get("/tickets/{ticket_id}/trace")
def ticket_trace(
    ticket_id: int, user_id: int = Query(...), session: Session = Depends(get_session)
) -> dict:
    """把一次 Agent 执行拆成可读的节点序列。

    LangGraph 的状态里已经存了每个节点的产出，这里只是按执行顺序重排并加上
    人话摘要。售后场景最常被问的问题是"它为什么这么判"，这个接口就是答案。
    """
    user = _user(session, user_id)
    ticket = session.get(models.Ticket, ticket_id)
    if ticket is None or ticket.tenant_id != user.tenant_id:
        raise HTTPException(404, "ticket not found")
    if user.role == "customer" and ticket.customer_id != user.id:
        raise HTTPException(404, "ticket not found")
    # 二次开发（F009）：执行链路含意图置信度、风险、判定理由、模型名，是给客服/主管的排查工具
    if user.role == "customer":
        raise HTTPException(403, "客户无权查看执行链路")

    run = session.scalar(
        select(models.Run).where(models.Run.ticket_id == ticket.id).order_by(models.Run.id.desc())
    )
    if run is None:
        raise HTTPException(404, "该工单还没有执行记录")
    st = json.loads(run.state_json)

    intent = st.get("intent", "")
    order = st.get("order")
    evidence = st.get("evidence") or []
    steps = [
        {
            "node": "classify",
            "title": "意图识别",
            "summary": f"判定为「{intent}」，置信度 {st.get('confidence', 0):.0%}"
            + (f"，提取到订单号 {st['order_no']}" if st.get("order_no") else "，未提供订单号"),
            "output": {"intent": intent, "confidence": st.get("confidence"), "order_no": st.get("order_no"),
                       "quality_issue": st.get("quality_issue")},  # 二次开发（P012）：None=未抽取，guard 用关键词
        },
        {
            "node": "gather",
            "title": "工具取数 + 政策检索",
            "summary": (
                f"订单{'命中' if order else '未命中'}"
                f"，物流{'命中' if st.get('shipment') else '无'}"
                f"，政策召回 {len(evidence)} 条"
            ),
            "output": {
                "order": (order or {}).get("order_no"),
                "sku": (order or {}).get("sku_name"),
                "amount": (order or {}).get("amount"),
                "evidence": [{"code": e["code"], "score": e["score"]} for e in evidence],
            },
        },
        {
            "node": "judge",
            "title": "资格判定",
            "summary": f"结论「{st.get('decision')}」，风险 {st.get('risk')}，"
            + ("转人工审批" if st.get("requires_approval") else "自动放行"),
            "output": {
                "decision": st.get("decision"),
                "reasons": st.get("reasons", []),
                "citations": st.get("citations", []),
                "requires_approval": st.get("requires_approval"),
            },
        },
        {
            "node": "respond",
            "title": "生成答复",
            "summary": f"输出 {len(st.get('reply', ''))} 字，引用条款 "
            + ("、".join(st.get("citations", [])) or "无"),
            "output": {"reply": st.get("reply", "")},
        },
    ]
    # 二次开发（F008）：转人工的工单多一步——告诉人工为什么转、要做什么
    handoff = st.get("handoff")
    if handoff:
        steps.insert(3, {
            "node": "handoff",
            "title": "转人工交接",
            "summary": f"{'、'.join(handoff.get('trigger_labels') or [])}｜{handoff.get('digest', '')}",
            "output": handoff,
        })
    return {
        "ticket_id": ticket.id,
        "stage": run.stage,
        "model": MODEL.name,
        "steps": steps,
    }


@router.get("/tickets/{ticket_id}/calls")
def ticket_calls(
    ticket_id: int, user_id: int = Query(...), session: Session = Depends(get_session)
) -> dict:
    """二次开发（F006）：工单的模型调用与工具调用明细，跨多轮和审批续跑，按发生顺序排列。

    仅客服 / 主管可看：里面有失败原因、模型名、token 等内部信息。
    """
    user = _user(session, user_id)
    if user.role == "customer":
        raise HTTPException(403, "客户无权查看调用明细")
    ticket = session.get(models.Ticket, ticket_id)
    if ticket is None or ticket.tenant_id != user.tenant_id:
        raise HTTPException(404, "ticket not found")

    calls = session.scalars(
        select(models.AgentCall).where(models.AgentCall.ticket_id == ticket.id).order_by(models.AgentCall.id)
    ).all()
    model_calls = [c for c in calls if c.kind == "model"]
    tool_calls = [c for c in calls if c.kind == "tool"]
    return {
        "ticket_id": ticket.id,
        "summary": {
            "model_calls": len(model_calls),
            "model_failed": sum(not c.ok for c in model_calls),
            "model_retries": sum(c.attempts - 1 for c in model_calls),
            "degraded": sum(bool(c.degraded) for c in model_calls),
            "tool_calls": len(tool_calls),
            "auto_fallback": sum(c.source == "auto_fallback" for c in tool_calls),
            "prompt_tokens": sum(c.prompt_tokens for c in model_calls),
            "completion_tokens": sum(c.completion_tokens for c in model_calls),
            "elapsed_ms": sum(c.elapsed_ms for c in calls),
        },
        "items": [
            {
                "run_id": c.run_id, "seq": c.seq, "kind": c.kind, "node": c.node, "name": c.name,
                "source": c.source, "args": c.args_json, "ok": c.ok, "message": c.message,
                "degraded": c.degraded, "elapsed_ms": c.elapsed_ms, "attempts": c.attempts,
                "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
                "created_at": c.created_at.isoformat(timespec="seconds"),
            }
            for c in calls
        ],
    }


@router.get("/stats/overview")
def stats_overview(
    user_id: int = Query(...), days: int = Query(7, le=30), session: Session = Depends(get_session)
) -> dict:
    """运营看板：客服主管关心的四个数——量、转人工率、处理时长、积压。

    全部按租户隔离；客户身份无权查看。
    """
    user = _user(session, user_id)
    if user.role == "customer":
        raise HTTPException(403, "客户无权查看运营数据")

    tickets = session.scalars(
        select(models.Ticket).where(models.Ticket.tenant_id == user.tenant_id)
    ).all()
    total = len(tickets)
    if total == 0:
        return {"total": 0, "empty": True}

    now = datetime.now()
    by_status: dict[str, int] = {}
    by_intent: dict[str, int] = {}
    by_risk: dict[str, int] = {}
    for t in tickets:
        by_status[t.status or "open"] = by_status.get(t.status or "open", 0) + 1
        by_intent[t.intent or "other"] = by_intent.get(t.intent or "other", 0) + 1
        by_risk[t.risk or "low"] = by_risk.get(t.risk or "low", 0) + 1

    escalated = sum(1 for t in tickets if t.requires_approval or t.status == "handed_off")
    durations = [
        (t.updated_at - t.created_at).total_seconds() / 60
        for t in tickets
        if t.status in {"resolved", "rejected"}
    ]
    # 二次开发（F008）：待审批与转人工都算“挂在人工手里”，一起进积压
    pending = [t for t in tickets if t.status in {"pending_approval", "handed_off"}]
    oldest_pending_h = (
        round(max((now - t.created_at).total_seconds() / 3600 for t in pending), 1) if pending else 0
    )

    def _handoff_reason(ticket: models.Ticket) -> str:
        run = session.scalar(
            select(models.Run).where(models.Run.ticket_id == ticket.id).order_by(models.Run.id.desc())
        )
        if run is not None:
            try:
                record = (json.loads(run.state_json) or {}).get("handoff") or {}
            except (TypeError, ValueError):
                record = {}
            labels = record.get("trigger_labels") or []
            if labels:
                return "、".join(labels)
        return "转人工待接手"

    # 近 N 天按天聚合，用于趋势
    buckets: dict[str, int] = {}
    for i in range(days - 1, -1, -1):
        buckets[(now - timedelta(days=i)).strftime("%m-%d")] = 0
    for t in tickets:
        key = t.created_at.strftime("%m-%d")
        if key in buckets:
            buckets[key] += 1

    # 积压 Top5：主管打开看板第一件事是"哪几条压最久"，光给一个总数不够用
    backlog = []
    for t in sorted(pending, key=lambda x: x.created_at)[:5]:
        if t.status == "handed_off":
            reason = _handoff_reason(t)
        else:
            approval = session.scalar(
                select(models.Approval)
                .where(models.Approval.ticket_id == t.id)
                .order_by(models.Approval.id.desc())
            )
            reason = (approval.reason if approval else "") or "—"
        backlog.append(
            {
                "id": t.id,
                "ticket_no": t.ticket_no,
                "intent": t.intent or "other",
                "risk": t.risk or "low",
                "status": t.status,
                "hours": round((now - t.created_at).total_seconds() / 3600, 1),
                "reason": reason,
            }
        )

    return {
        "total": total,
        "by_status": by_status,
        "by_intent": dict(sorted(by_intent.items(), key=lambda x: -x[1])),
        "by_risk": by_risk,
        "escalated": escalated,
        "escalation_rate": round(escalated / total, 4),
        "auto_rate": round(1 - escalated / total, 4),
        "avg_handle_minutes": round(sum(durations) / len(durations), 1) if durations else None,
        "pending_count": len(pending),
        "handed_off_count": sum(1 for t in tickets if t.status == "handed_off"),
        "oldest_pending_hours": oldest_pending_h,
        "trend": [{"day": k, "count": v} for k, v in buckets.items()],
        "backlog": backlog,
    }
