"""二次开发（F006）：单次请求内的调用轨迹采集与落库。

一次 Agent 执行里的每次模型调用、工具调用都记一行（agent_calls 表），用来回答：
调了什么、参数是什么、多慢、花了多少 token、有没有失败或降级。

- 用 ContextVar 按请求隔离，并发请求互不串号；没有开启采集时（如离线评测）record 不做任何事
- 参数脱敏后入库；工具返回的业务数据不重复存（runs.state_json 里已有），只存失败原因
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime

from sqlalchemy.orm import Session

from . import models
from .guard import mask_sensitive

_current: ContextVar[list[dict] | None] = ContextVar("agent_calls", default=None)
_KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-*]+")


def _clean(text: str, limit: int) -> str:
    return mask_sensitive(_KEY_RE.sub("sk-***", text))[:limit]


@contextmanager
def collect() -> Iterator[list[dict]]:
    records: list[dict] = []
    token = _current.set(records)
    try:
        yield records
    finally:
        _current.reset(token)


def record(
    *, kind: str, node: str, name: str, ok: bool, elapsed_ms: int, source: str = "", args: dict | None = None,
    message: str = "", attempts: int = 1, prompt_tokens: int = 0, completion_tokens: int = 0,
) -> None:
    """kind：model / tool。source（仅工具）：model 模型选择 / auto_fallback 兜底补查 / fixed 固定流程。"""
    records = _current.get()
    if records is None:
        return
    records.append({
        "kind": kind, "node": node[:24], "name": name[:64], "source": source, "ok": ok,
        "args_json": _clean(json.dumps(args or {}, ensure_ascii=False), 1000),
        "message": "" if ok else _clean(message, 300),
        "elapsed_ms": elapsed_ms, "attempts": attempts,
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "degraded": "", "created_at": datetime.now(),
    })


def mark_degraded(node: str, reason: str) -> None:
    """标记该节点最近一次模型调用的结果没有被采用（失败、无法解析或校验不通过）。"""
    for r in reversed(_current.get() or []):
        if r["kind"] == "model" and r["node"] == node:
            r["degraded"] = _clean(reason, 200)
            return


def save(session: Session, ticket: models.Ticket, run: models.Run, records: list[dict]) -> None:
    """与 Run 在同一事务内写入，由调用方提交。"""
    session.flush()  # 取得 run.id
    session.add_all(
        models.AgentCall(tenant_id=ticket.tenant_id, ticket_id=ticket.id, run_id=run.id, seq=i, **r)
        for i, r in enumerate(records, 1)
    )
