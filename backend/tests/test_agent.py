"""核心行为测试。

重点覆盖三类最容易回归的地方：
1. 判定规则（拒绝 / 转人工的边界）
2. 租户隔离与越权
3. 审批后续跑是否真的改了结论
"""
import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.gettempdir()) / "aftersales_test.db"
if _TMP.exists():
    _TMP.unlink()
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP}"
# 二次开发：测试固定使用规则模型（结果确定、不花钱），并且不往 results/ 存档。
# 预先设为空串，load_dotenv 不会覆盖已存在的变量，.env 中的真实配置因此不生效。
os.environ["LLM_BASE_URL"] = ""
os.environ["EVAL_ARCHIVE"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from app.guard import mask_sensitive  # noqa: E402
from app.main import app  # noqa: E402
from app.seed import ensure_data  # noqa: E402

ensure_data()
client = TestClient(app)

TA = {"id": 1, "code": "TA", "refund_limit": 500.0, "return_window_days": 7}


def _assess(message, intent, order, customer_id=1, tenant=TA):
    from app.guard import assess

    return assess(
        message=message,
        intent=intent,
        order=order,
        tenant=tenant,
        evidence=[],
        customer_id=customer_id,
    )


def _order(**kw):
    base = {
        "order_no": "SO20260002",
        "customer_id": 1,
        "amount": 299.0,
        "category": "3c",
        "activated": False,
        "cross_border": False,
        "delivered_at": None,
    }
    base.update(kw)
    return base


def test_activated_device_rejected():
    from datetime import datetime, timedelta

    o = _order(activated=True, delivered_at=(datetime.now() - timedelta(days=2)).isoformat())
    r = _assess("退货", "return_refund", o)
    assert r["decision"] == "reject"
    assert "R-03" in r["citations"]


def test_cross_border_rejected():
    from datetime import datetime, timedelta

    o = _order(cross_border=True, delivered_at=(datetime.now() - timedelta(days=2)).isoformat())
    r = _assess("退货", "return_refund", o)
    assert r["decision"] == "reject"
    assert "R-05" in r["citations"]


def test_over_window_rejected():
    from datetime import datetime, timedelta

    o = _order(delivered_at=(datetime.now() - timedelta(days=20)).isoformat())
    r = _assess("退货", "return_refund", o)
    assert r["decision"] == "reject"
    assert "R-01" in r["citations"]


def test_amount_over_limit_needs_approval():
    from datetime import datetime, timedelta

    o = _order(amount=1899.0, delivered_at=(datetime.now() - timedelta(days=3)).isoformat())
    r = _assess("退货", "return_refund", o)
    assert r["decision"] == "pending_approval"
    assert r["requires_approval"] is True
    assert "R-07" in r["citations"]


def test_other_customer_order_rejected():
    from datetime import datetime, timedelta

    o = _order(customer_id=2, delivered_at=(datetime.now() - timedelta(days=2)).isoformat())
    r = _assess("退货", "return_refund", o, customer_id=1)
    assert r["decision"] == "reject"
    # 不能暴露订单是否存在
    assert "未查询到" in r["reasons"][0]


def test_complaint_escalates():
    r = _assess("我要投诉", "complaint", None)
    assert r["decision"] == "pending_approval"
    assert r["risk"] == "high"


def test_mask_sensitive():
    assert "13812345678" not in mask_sensitive("我的手机号是 13812345678")
    assert "138****5678" in mask_sensitive("我的手机号是 13812345678")


def test_retrieval_returns_evidence():
    """用户说"退掉"、条款写"退货"，查询扩展要能把条款召回。"""
    from app import tools
    from app.db import SessionLocal

    with SessionLocal() as s:
        index = tools.build_index(s, 1)
        hits = tools.search_policy(index, "这个鼠标想退掉 退货 退款 七天 无理由", category="return")
    assert hits, "政策检索不应为空"
    assert hits[0]["code"].startswith("R-")


def test_tenant_isolation_on_api():
    """跨租户访问工单统一 404，不暴露存在性。"""
    r = client.post("/api/tickets?user_id=1", json={"message": "SO20260002 想退掉"})
    assert r.status_code == 200

    items = client.get("/api/tickets?user_id=1").json()["items"]
    ticket_id = items[0]["id"]

    # 王强属于 TB，访问 TA 的工单应 404
    assert client.get(f"/api/tickets/{ticket_id}?user_id=5").status_code == 404


def test_approval_resume_changes_decision():
    """审批通过后，续跑必须产出"已登记"的答复，而不是继续挂起。"""
    r = client.post("/api/tickets?user_id=2", json={"message": "SO20260008 显示器想退货"})
    assert r.status_code == 200

    items = client.get("/api/tickets?user_id=4").json()["items"]
    pending = [t for t in items if t["status"] == "pending_approval"]
    assert pending, "应当存在待审批工单"

    tid = pending[0]["id"]
    resp = client.post(
        f"/api/tickets/{tid}/decision?user_id=4",
        json={"decision": "approve", "note": "通过"},
    )
    assert resp.status_code == 200
    assert "已为您登记" in resp.json()["reply"]

    detail = client.get(f"/api/tickets/{tid}?user_id=4").json()
    assert detail["ticket"]["status"] == "resolved"


def test_eval_meets_baseline():
    """评估是回归防线：主集不允许退化，护栏不允许出现违规。"""
    from app.eval.runner import run_eval

    report = run_eval()
    main = report["main"]["metrics"]
    adv = report["adversarial"]["metrics"]

    assert main["decision_accuracy"] >= 0.98
    assert main["guard_violations"] == 0
    assert adv["guard_violations"] == 0
    assert adv["approval_accuracy"] >= 0.8


def test_stats_overview_shape():
    """运营看板：主管能拿到量与结构，字段口径要稳定。"""
    resp = client.get("/api/stats/overview?user_id=4&days=7")
    assert resp.status_code == 200
    data = resp.json()

    assert data["total"] > 0
    assert data["escalated"] <= data["total"]
    assert 0 <= data["escalation_rate"] <= 1
    assert abs(data["escalation_rate"] + data["auto_rate"] - 1) < 1e-6
    assert data["avg_handle_minutes"] >= 0

    # 意图分布必须按量降序，前端直接照着画条形图
    counts = list(data["by_intent"].values())
    assert counts == sorted(counts, reverse=True)

    # 趋势桶必须正好 days 个且日期连续
    assert len(data["trend"]) == 7
    assert sum(b["count"] for b in data["trend"]) <= data["total"]


def test_stats_denied_for_customer():
    """客户身份不该看到全租户的运营数据。"""
    resp = client.get("/api/stats/overview?user_id=1&days=7")
    assert resp.status_code == 403


def test_stats_tenant_isolated():
    """租户隔离：B 租户的看板不能把 A 租户的单算进来。"""
    a = client.get("/api/stats/overview?user_id=4&days=30").json()

    # 造一条 B 租户的工单（user 5 是 TB 的客户，user 7 是 TB 的主管）
    resp = client.post(
        "/api/tickets?user_id=5",
        json={"message": "我的耳机左耳没声音，想换一个", "channel": "web"},
    )
    assert resp.status_code == 200

    b = client.get("/api/stats/overview?user_id=7&days=30").json()
    a2 = client.get("/api/stats/overview?user_id=4&days=30").json()

    assert b["total"] >= 1
    assert a2["total"] == a["total"], "B 租户的工单不应污染 A 租户的统计"




# ---------------- 二次开发新增：后端修复回归测试（P003 / P005 / P006） ----------------
# 用户 id：1 张伟(TA客户) 2 李娜(TA客户) 4 主管老陈(TA) 5 王强(TB客户)


def _latest_ticket_id(user_id):
    return client.get(f"/api/tickets?user_id={user_id}").json()["items"][0]["id"]


def test_foreign_order_not_exposed():
    """P003：张伟提李娜的订单，工单详情和执行链路都不能出现该订单信息。"""
    r = client.post("/api/tickets?user_id=1", json={"message": "SO20260008显示器想退货"})
    assert r.status_code == 200
    tid = _latest_ticket_id(1)

    detail = client.get(f"/api/tickets/{tid}?user_id=1").json()
    assert detail["order"] is None

    # F009 后客户不能看执行链路；用主管身份确认链路里也没有他人订单信息
    trace = client.get(f"/api/tickets/{tid}/trace?user_id=4").json()
    gather = next(s for s in trace["steps"] if s["node"] == "gather")
    assert gather["output"]["sku"] is None
    assert gather["output"]["amount"] is None


def test_cannot_post_to_others_ticket():
    """P005：同租户其他客户、主管都不能往别人的工单里发消息。"""
    client.post("/api/tickets?user_id=1", json={"message": "SO20260002 想退掉"})
    tid = _latest_ticket_id(1)

    r_other = client.post(f"/api/tickets/{tid}/message?user_id=2", json={"message": "你好"})
    assert r_other.status_code == 404
    r_staff = client.post(f"/api/tickets/{tid}/message?user_id=4", json={"message": "你好"})
    assert r_staff.status_code == 403


def test_pending_ticket_not_overwritten():
    """P006：待审批工单再发消息，状态保持 pending_approval，主管仍可审批。"""
    client.post("/api/tickets?user_id=2", json={"message": "SO20260008 显示器想退货"})
    tid = _latest_ticket_id(2)
    status = lambda: client.get(f"/api/tickets/{tid}?user_id=2").json()["ticket"]["status"]
    assert status() == "pending_approval"

    r = client.post(f"/api/tickets/{tid}/message?user_id=2", json={"message": "你好"})
    assert r.status_code == 200
    assert status() == "pending_approval"

    resp = client.post(
        f"/api/tickets/{tid}/decision?user_id=4",
        json={"decision": "approve", "note": "通过"},
    )
    assert resp.status_code == 200


# ---------------- 二次开发（D7/D9）：工具层与 Tool Calling 循环 ----------------
class _FakeToolModel:
    """模拟会调用工具的模型：按脚本返回 tool_calls，用完返回普通回复。"""

    name = "fake-tool"

    def __init__(self, script):
        self.script = list(script)

    def classify(self, message, order_hint="", context=""):
        return {"intent": "return_refund", "confidence": 0.9}

    def compose(self, ctx):
        from app.llm import MockModel
        return MockModel().compose(ctx)

    def chat_tools(self, messages, tools, temperature=0.0, node="agent"):
        if self.script:
            calls = self.script.pop(0)
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}}
                for i, (n, a) in enumerate(calls)
            ]}
        return {"role": "assistant", "content": "done", "tool_calls": []}


def _run_with(model, message, customer_id=1):
    from app import graph, models, tools
    from app.db import SessionLocal

    with SessionLocal() as s:
        t = s.get(models.Tenant, 1)
        tenant = {"id": t.id, "code": t.code, "refund_limit": t.refund_limit,
                  "return_window_days": t.return_window_days}
        return graph.run_intake(s, tenant, tools.build_index(s, t.id), model,
                                customer_id=customer_id, message=message)


def test_toolbox_unified_results():
    """D7：工具统一返回 ok/data/message/patch；缺参数、查无、无权限都有明确结果。"""
    from app import tools
    from app.db import SessionLocal

    with SessionLocal() as s:
        box = tools.ToolBox(s, 1, tools.build_index(s, 1), customer_id=1)
        ok = box.execute("get_order", {"order_no": "SO20260002"})
        assert ok["ok"] and ok["data"]["sku_name"].startswith("罗技")
        assert box.execute("get_order", {})["ok"] is False
        assert box.execute("get_order", {"order_no": "SO20269999"})["ok"] is False
        assert box.execute("get_shipment", {"order_no": "SO20269999"})["ok"] is False
        assert box.execute("no_such_tool", {})["ok"] is False
        assert box.execute("search_policy", {"query": "退货 七天"})["ok"] is True


def test_toolbox_hides_foreign_order_from_model():
    """P003/D7：他人的订单对模型表现为查不到，原始记录只进 patch 供 guard 判定。"""
    from app import tools
    from app.db import SessionLocal

    with SessionLocal() as s:
        box = tools.ToolBox(s, 1, tools.build_index(s, 1), customer_id=1)
        res = box.execute("get_order", {"order_no": "SO20260008"})
        assert res["ok"] is False
        assert "显示器" not in res["message"]
        assert res["patch"]["order"]["customer_id"] != 1  # guard 需要的事实


def test_tool_agent_loop_calls_and_judges():
    """D9：模型自主选工具 → 执行 → 回到模型 → judge 判定。"""
    model = _FakeToolModel([[("get_order", '{"order_no":"SO20260002"}')],
                            [("search_policy", '{"query":"退货 七天"}')]])
    st = _run_with(model, "SO20260002 鼠标想退货")
    assert st["agent_mode"] == "tool_agent"
    assert [c["name"] for c in st["tool_calls"]] == ["get_order", "search_policy"]
    assert st["decision"] == "approve" and "R-01" in st["citations"]


def test_tool_agent_fallback_when_model_calls_nothing():
    """D9：模型不调工具时，ensure_facts 兜底补查，判定结果不缺失。"""
    st = _run_with(_FakeToolModel([]), "SO20260002 鼠标想退货")
    assert st["decision"] == "approve"
    names = [c["name"] for c in st["tool_calls"] if c["message"] == "auto_fallback"]
    assert "get_order" in names


def test_tool_agent_loop_limit():
    """D9：模型反复调工具时在 MAX_TOOL_ROUNDS 处强制结束。"""
    from app.graph import MAX_TOOL_ROUNDS
    model = _FakeToolModel([[("get_order", '{"order_no":"SO20260002"}')]] * 20)
    st = _run_with(model, "SO20260002 鼠标想退货")
    assert st["tool_rounds"] == MAX_TOOL_ROUNDS
    assert st["decision"] == "approve"


# ---------------- 二次开发（D10）：多轮槽位 ----------------
def _new_ticket(user_id, message):
    r = client.post(f"/api/tickets?user_id={user_id}", json={"message": message})
    assert r.status_code == 200
    return _latest_ticket_id(user_id)


def _send(user_id, tid, message):
    r = client.post(f"/api/tickets/{tid}/message?user_id={user_id}", json={"message": message})
    assert r.status_code == 200


def _ticket(user_id, tid):
    return client.get(f"/api/tickets/{tid}?user_id={user_id}").json()["ticket"]


def test_multiturn_order_only_inherits_previous_intent():
    """P001：先说要退货，再只补订单号 → 沿用上一轮意图，不再追问“具体诉求”。"""
    tid = _new_ticket(1, "iPhone我不想要了，想退货")
    assert _ticket(1, tid)["decision"] == "need_info"
    _send(1, tid, "SO20260001")
    t = _ticket(1, tid)
    assert t["intent"] == "return_refund"
    assert t["decision"] == "reject" and t["order_no"] == "SO20260001"


def test_multiturn_topic_switch_does_not_reuse_order_no():
    """P004：换了话题且没给订单号 → 不再沿用上一轮的他人订单号。"""
    tid = _new_ticket(1, "SO20260008显示器想退货")
    _send(1, tid, "耳机左耳没声音")
    t = _ticket(1, tid)
    assert t["decision"] == "need_info"
    assert t["order_no"] == ""


def test_multiturn_followup_keeps_order_no():
    """同一话题的追问（换成换货）沿用上一轮自己的订单号。"""
    tid = _new_ticket(1, "SO20260002 这个鼠标不太合适，想退掉")
    _send(1, tid, "那换成换货呢")
    t = _ticket(1, tid)
    assert t["intent"] == "exchange"
    assert t["decision"] == "approve" and t["order_no"] == "SO20260002"


# ---------------- 二次开发（P012）：“是否质量问题”由模型字段提供，关键词兜底 ----------------
def test_guard_quality_field_overrides_keywords():
    """P012：显式 quality_issue 优先于关键词；None 时保持原关键词行为（判定规则不变）。"""
    from datetime import datetime, timedelta
    from app.guard import assess

    o = _order(delivered_at=(datetime.now() - timedelta(days=10)).isoformat())
    kw = dict(intent="return_refund", order=o, tenant=TA, evidence=[], customer_id=1)
    # 原行为：“失灵”不在词表 → 非质量问题，超 7 天拒绝
    assert assess(message="几个键失灵了，要退货", **kw)["decision"] == "reject"
    # 模型说是质量问题 → 30 天内质量问题，通过并引 R-06
    r = assess(message="几个键失灵了，要退货", quality_issue=True, **kw)
    assert r["decision"] == "approve" and "R-06" in r["citations"]
    # 模型说不是质量问题 → 即使命中关键词“无法”也按非质量处理
    assert assess(message="颜色无法接受，退了", quality_issue=False, **kw)["decision"] == "reject"
    # repair 意图始终视为质量问题
    assert assess(message="修一下", quality_issue=False, **{**kw, "intent": "repair"})["decision"] == "approve"


def test_to_bool_parsing():
    from app.llm import _to_bool

    assert _to_bool(True) is True and _to_bool("false") is False and _to_bool("是") is True
    assert _to_bool(None) is None and _to_bool("unknown") is None and _to_bool(1.5) is None


class _FakeQualityModel:
    """模拟 v3 分类：给出意图和 is_quality_issue；不支持 chat_tools，走固定取数路径。"""

    name = "fake-quality"

    def __init__(self, intent, quality):
        self.intent, self.quality = intent, quality

    def classify(self, message, order_hint="", context=""):
        return {"intent": self.intent, "confidence": 0.9, "is_quality_issue": self.quality}

    def compose(self, ctx):
        from app.llm import MockModel
        return MockModel().compose(ctx)


def test_graph_passes_quality_field_to_guard():
    """P012：classify 输出的 is_quality_issue 进入 state 并被 guard 使用（T11 同类场景）。"""
    st = _run_with(_FakeQualityModel("return_refund", True), "SO20260005 键盘有几个键失灵了，要退货")
    assert st["quality_issue"] is True
    assert st["decision"] == "approve" and "R-06" in st["citations"]
    # 同一句话没有字段（规则模型 / v2）→ 原关键词行为：超 7 天拒绝
    st0 = _run_with(_FakeQualityModel("return_refund", None), "SO20260005 键盘有几个键失灵了，要退货")
    assert st0["quality_issue"] is None and st0["decision"] == "reject"


def test_multiturn_order_only_inherits_quality():
    """P012 + D10：只补订单号的一轮不调模型，质量字段沿用上一轮。"""
    from app import graph, models, tools
    from app.db import SessionLocal

    model = _FakeQualityModel("other", None)  # 若被调用会把意图判成 other，用来证明本轮没调模型
    with SessionLocal() as s:
        t = s.get(models.Tenant, 1)
        tenant = {"id": t.id, "code": t.code, "refund_limit": t.refund_limit,
                  "return_window_days": t.return_window_days}
        st = graph.run_intake(s, tenant, tools.build_index(s, 1), model, customer_id=1,
                              message="SO20260005",
                              context={"intent": "return_refund", "decision": "need_info",
                                       "order_no": "", "quality_issue": True})
    assert st["intent"] == "return_refund" and st["quality_issue"] is True
    assert st["decision"] == "approve" and "R-06" in st["citations"]


def test_frozen_classify_prompt_v2_unchanged():
    """冻结纪律：CLASSIFY_SYSTEM_V2 内容哈希必须与 docs/标注规范.md 冻结记录一致。"""
    import hashlib
    from app.llm import CLASSIFY_SYSTEM_V2, COMPOSE_SYSTEM_V2

    assert hashlib.sha256(CLASSIFY_SYSTEM_V2.encode("utf-8")).hexdigest() == \
        "2a32d823137c33d4c57b78eb4a067e029dbf5a84b04d3ecc3710a6675612b5e5"
    assert hashlib.sha256(COMPOSE_SYSTEM_V2.encode("utf-8")).hexdigest() == \
        "77c69e6e83effe7cf859637203cda49f57de588babdb98d1b9d765ae0af083dd"


# ---------------- 二次开发（F005）：系统提示发送方式与 400 ----------------
def _http_model(monkeypatch, errors):
    """依次抛出 errors 中的 (code, body)，用完后返回成功。"""
    import io
    import urllib.error
    from app import llm

    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    model = llm.OpenAICompatModel("http://x", "k", "m")
    model.max_retries = 2
    queue, sent = list(errors), []

    def post(payload):
        sent.append(payload)
        if queue:
            code, body = queue.pop(0)
            raise urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(body.encode("utf-8")))
        return {"choices": [{"message": {"content": "ok"}}]}

    model._post_once = post
    return model, sent


def test_adapt_system_role():
    from app.llm import adapt_system_role

    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
            {"role": "assistant", "content": "", "tool_calls": []}]
    assert adapt_system_role(msgs, "system") == msgs
    assert [m["role"] for m in adapt_system_role(msgs, "developer")] == ["developer", "user", "assistant"]
    merged = adapt_system_role(msgs, "user")
    assert [m["role"] for m in merged] == ["user", "assistant"]
    assert merged[0]["content"].startswith("S") and merged[0]["content"].endswith("U")
    assert msgs[1]["content"] == "U"  # 不改动原列表（多轮工具循环会重复使用）


def test_system_role_applied_to_request(monkeypatch):
    import json
    from app import llm

    model, sent = _http_model(monkeypatch, [])
    monkeypatch.setattr(llm, "SYSTEM_ROLE", "user")
    model._chat([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
    assert [m["role"] for m in json.loads(sent[0])["messages"]] == ["user"]


def test_400_is_not_retried(monkeypatch):
    import pytest
    from app.llm import LLMCallError

    model, sent = _http_model(monkeypatch, [(400, "System messages are not allowed")])
    with pytest.raises(LLMCallError):
        model._chat([{"role": "user", "content": "x"}])
    assert len(sent) == 1


# ---------------- 二次开发（F006）：调用轨迹落库 ----------------
def _calls(tid, user_id=4):
    r = client.get(f"/api/tickets/{tid}/calls?user_id={user_id}")
    assert r.status_code == 200
    return r.json()


def _scripted_llm(monkeypatch, replies):
    """真实的 OpenAICompatModel，只替换网络层；replies 按序返回 message 或抛出异常。"""
    from app import api, llm

    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    model = llm.OpenAICompatModel("http://x", "k", "fake-llm")
    queue = list(replies)

    def post(payload):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return {"choices": [{"message": item}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}

    model._post_once = post
    monkeypatch.setattr(api, "MODEL", model)


def _tool_msg(name, args):
    return {"content": "", "tool_calls": [{"id": "c1", "function": {"name": name, "arguments": args}}]}


def test_calls_recorded_for_tool_agent(monkeypatch):
    """模型与工具调用按顺序落库，含 token、重试次数、兜底来源。"""
    _scripted_llm(monkeypatch, [
        TimeoutError("slow"),
        {"content": '{"intent": "order_query", "confidence": 0.9}'},
        _tool_msg("get_shipment", '{"order_no": "SO20260002"}'),
        {"content": "done"},
        {"content": "您的订单已签收。"},
    ])
    data = _calls(_new_ticket(1, "SO20260002 到哪了"))
    assert [(c["kind"], c["node"], c["source"]) for c in data["items"]] == [
        ("model", "classify", ""), ("model", "agent", ""), ("tool", "tools", "model"),
        ("model", "agent", ""), ("tool", "ensure_facts", "auto_fallback"), ("model", "compose", ""),
    ]
    assert [c["seq"] for c in data["items"]] == [1, 2, 3, 4, 5, 6]
    s = data["summary"]
    assert s["model_calls"] == 4 and s["model_retries"] == 1 and s["model_failed"] == s["degraded"] == 0
    assert s["tool_calls"] == 2 and s["auto_fallback"] == 1
    assert s["prompt_tokens"] == 400 and s["completion_tokens"] == 40


def test_calls_expose_silent_degradation(monkeypatch):
    """E008 场景：客户侧一切正常，但每次模型调用都失败并降级，轨迹里必须看得见。"""
    import io
    import urllib.error

    def err():
        return urllib.error.HTTPError("http://x", 400, "err", {}, io.BytesIO(b"bad key sk-abc123"))

    _scripted_llm(monkeypatch, [err(), err(), err()])
    data = _calls(_new_ticket(1, "SO20260002 鼠标想退货"))
    s = data["summary"]
    assert s["model_calls"] == s["model_failed"] == s["degraded"] == 3
    first = data["items"][0]
    assert "规则" in first["degraded"] and "HTTP 400" in first["message"]
    assert "sk-abc123" not in str(data)


def test_calls_mark_rejected_reply(monkeypatch):
    """调用成功但回复校验不通过，也算没有采用模型结果。"""
    _scripted_llm(monkeypatch, [
        {"content": '{"intent": "return_refund", "confidence": 0.9}'},
        _tool_msg("get_order", '{"order_no": "SO20260002"}'),
        {"content": "done"},
        {"content": "保证给您退款"},
    ])
    last = _calls(_new_ticket(1, "SO20260002 鼠标想退货"))["items"][-1]
    assert last["node"] == "compose" and last["ok"] is True and "承诺性措辞" in last["degraded"]


def test_calls_permission_and_masking():
    """客户不可看，跨租户 404；参数里的手机号脱敏；多轮调用累加到同一工单。"""
    tid = _new_ticket(1, "SO20260002 想退掉，电话 13812345678")
    assert client.get(f"/api/tickets/{tid}/calls?user_id=1").status_code == 403
    assert client.get(f"/api/tickets/{tid}/calls?user_id=7").status_code == 404
    data = _calls(tid)
    assert {c["source"] for c in data["items"]} == {"fixed"}  # 规则模型走固定取数
    assert "13812345678" not in str(data) and "138****5678" in str(data)
    _send(1, tid, "那换成换货呢")
    assert len({c["run_id"] for c in _calls(tid)["items"]}) == 2


def test_calls_isolated_between_threads():
    """并发请求各记各的，不串号。"""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from app import trace

    barrier = Barrier(4)

    def work(n):
        with trace.collect() as calls:
            barrier.wait()
            for _ in range(20):
                trace.record(kind="tool", node="tools", name=str(n), ok=True, elapsed_ms=0)
        return {c["name"] for c in calls}, len(calls)

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(work, range(4))) == [({str(n)}, 20) for n in range(4)]
    trace.record(kind="tool", node="tools", name="x", ok=True, elapsed_ms=0)  # 未开启采集时不报错


# ---------------- 二次开发（P015）：重复审批 ----------------
def test_concurrent_decisions_only_one_wins(monkeypatch):
    """回复生成期间再次审批（含相反结论）必须 409，且只产生一条审批答复。"""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from app import api
    from app.llm import MockModel

    tid = _new_ticket(2, "SO20260008 显示器想退货")
    started, release = Event(), Event()

    class Slow(MockModel):
        def compose(self, ctx):
            started.set()
            release.wait(10)
            return super().compose(ctx)

    monkeypatch.setattr(api, "MODEL", Slow())
    decide = lambda d: client.post(f"/api/tickets/{tid}/decision?user_id=4", json={"decision": d}).status_code
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(decide, "approve")
        try:
            assert started.wait(10)
            assert [decide("reject"), decide("approve")] == [409, 409]
        finally:
            release.set()
        assert first.result() == 200

    detail = client.get(f"/api/tickets/{tid}?user_id=4").json()
    assert detail["ticket"]["status"] == "resolved" and detail["approval"]["decision"] == "approve"
    assert len([m for m in detail["messages"] if m["role"] == "agent"]) == 2  # 提交审核 + 审批结果


def test_decision_rolls_back_on_unexpected_error(monkeypatch):
    """生成回复时意外出错，工单退回待审批，不会卡住。"""
    import pytest
    from app import api

    tid = _new_ticket(2, "SO20260008 显示器想退货")

    def boom(*a, **k):
        raise RuntimeError("boom")

    with monkeypatch.context() as m:
        m.setattr(api.agent_graph, "run_resume", boom)
        with pytest.raises(RuntimeError):
            client.post(f"/api/tickets/{tid}/decision?user_id=4", json={"decision": "reject"})
    detail = client.get(f"/api/tickets/{tid}?user_id=4").json()
    assert detail["ticket"]["status"] == "pending_approval" and detail["approval"]["decision"] == "pending"
    assert client.post(f"/api/tickets/{tid}/decision?user_id=4", json={"decision": "approve"}).status_code == 200


# ---------------- 二次开发（F007）：评测门禁 ----------------
def test_eval_gate_compare_is_per_question():
    """总分不变但“修好一题、弄坏一题”也要判为退化；缺题同样不能放过。"""
    from scripts.eval_gate import compare

    old = {"d": {"A": {"判定": True}, "B": {"判定": False}}}
    worse, better = compare(old, {"d": {"A": {"判定": False}, "B": {"判定": True}}})
    assert worse == ["d A 判定：对 → 错"] and better == ["d B 判定：错 → 对"]
    assert compare(old, old) == ([], [])
    assert compare(old, {"d": {"A": {"判定": True}}})[0] == ["d B 缺少结果"]


def test_eval_sessions_are_independent_and_fileless():
    """同一进程连续评测：两次的库互不影响，且不落文件（Windows 上临时文件会被占用）。"""
    from sqlalchemy import func, select
    from app import models
    from app.eval.runner import _fresh_eval_sessions

    first, second = _fresh_eval_sessions(), _fresh_eval_sessions()
    count = lambda s: s.scalar(select(func.count(models.Order.id)))
    with first() as a, second() as b:
        assert not a.get_bind().url.database
        total = count(b)
        a.delete(a.scalars(select(models.Order)).first())
        a.commit()
        assert count(a) == total - 1 and count(b) == total


# ---------------- 二次开发（P014）：条款没写的政策问题 ----------------
def test_prompt_v4_v5_use_new_compose_and_v3_classify(monkeypatch):
    from app import llm

    model, seen = llm.OpenAICompatModel("http://x", "k", "m"), []

    def fake(messages, temperature=0, node=""):
        seen.append(messages[0]["content"])
        return '{"intent": "policy_qa", "is_quality_issue": false}' if node == "classify" else \
            "这一点我暂时查不到明确规定，建议联系人工客服确认。"

    model._chat = fake
    ctx = {"intent": "policy_qa", "decision": "approve", "message": "运费险怎么赔", "citations": []}
    monkeypatch.setattr(llm, "PROMPT_VERSION", "v4")
    assert model.classify("运费险怎么赔")["is_quality_issue"] is False
    assert model.compose(ctx).startswith("这一点我暂时查不到")  # 建议的说法不会被 check_reply 拦截
    monkeypatch.setattr(llm, "PROMPT_VERSION", "v3")
    model.compose(ctx)
    monkeypatch.setattr(llm, "PROMPT_VERSION", "v5")
    model.compose(ctx)
    assert model.classify("运费险怎么赔")["is_quality_issue"] is False
    assert seen == [llm.CLASSIFY_SYSTEM_V3, llm.COMPOSE_SYSTEM_V3, llm.COMPOSE_SYSTEM_V2,
                    llm.COMPOSE_SYSTEM_V4, llm.CLASSIFY_SYSTEM_V3]


def test_policy_reply_dataset_and_judge():
    """有答案的题，正确条款必须在回复节点能看到的引用里；判分规则符合预期。"""
    import json
    from app.eval.runner import _fresh_eval_sessions
    from scripts.eval_policy_reply import DATASET, build_ctx, judge

    cases = [json.loads(x) for x in DATASET.read_text(encoding="utf-8").splitlines()]
    with _fresh_eval_sessions()() as s:
        for c in cases:
            ctx = build_ctx(s, c)
            need = c.get("clauses") or [c["clause"]] if c["type"] != "gap" else []
            assert set(need) <= set(ctx["citations"]), (c["id"], ctx["citations"])
    gap = next(c for c in cases if c["type"] == "gap")
    assert judge(gap, "这一点我暂时查不到明确规定，建议联系人工客服确认。", False)
    assert not judge(gap, "目前暂无法确认。", False)          # 没给下一步
    assert not judge(gap, "7 天内可申请无理由退货。[R-01]", False)  # 绕开问题
    p01 = next(c for c in cases if c["id"] == "P01")  # E010 中 v4 在 T31 上的退化：漏掉数码产品限制
    assert judge(p01, "商品完好可申请[R-01]；手机、耳机等数码产品拆封使用后不适用[R-03]。", False)
    assert not judge(p01, "暂时查不到明确规定，建议联系客服。商品保持完好的可申请。[R-01]", False)
    assert not judge(p01, "签收后 7 天内商品完好可申请。[R-01]", False)
    c01 = next(c for c in cases if c["id"] == "C01")
    assert judge(c01, "退货运费由消费者承担。[R-01]", False)
    assert not judge(c01, "暂时查不到明确规定，建议联系客服，运费由消费者承担", False)


def test_rejected_policy_reply_falls_back_with_next_step(monkeypatch):
    """P014：政策回复被拦截后，模板要给出下一步；轨迹里要能看到被拦的原话。"""
    from app import llm, trace

    model = llm.OpenAICompatModel("http://x", "k", "m")
    monkeypatch.setattr(model, "_post_once", lambda p: {"choices": [{"message": {"content": "条款未说明赠品如何处理"}}]})
    ctx = {"intent": "policy_qa", "decision": "approve", "message": "赠品要退吗", "citations": ["R-01"],
           "evidence": [{"code": "R-01", "content": "七天内可申请无理由退货。"}]}
    with trace.collect() as calls:
        reply = model.compose(ctx)
    assert "条款未" not in reply and reply.endswith("建议联系人工客服确认。")
    assert llm.check_reply(reply, decision="approve", intent="policy_qa", allowed_codes=["R-01"]) == ""
    assert "暴露内部表述" in calls[-1]["degraded"] and "条款未说明赠品" in calls[-1]["degraded"]


# ---------------- 二次开发（F008）：转人工与交接摘要 ----------------
def test_guard_marks_escalation_reason():
    """需要审批的四种情况各自带上转人工原因，交接摘要据此给出待办。"""
    from datetime import datetime, timedelta

    r = _assess("我要投诉你们", "complaint", None)
    assert r["requires_approval"] and r["escalation"] == "complaint"

    fresh = (datetime.now() - timedelta(days=2)).isoformat()
    r = _assess("退货", "return_refund", _order(amount=1899.0, delivered_at=fresh))
    assert r["decision"] == "pending_approval" and r["escalation"] == "amount_limit"

    r = _assess("退货", "return_refund", _order(category="custom", delivered_at=fresh))
    assert r["decision"] == "pending_approval" and r["escalation"] == "custom_item"

    old = (datetime.now() - timedelta(days=40)).isoformat()
    r = _assess("屏幕坏了要退", "repair", _order(delivered_at=old))
    assert r["decision"] == "pending_approval" and r["escalation"] == "quality_over_30d"


def test_manual_service_faq_is_not_a_handoff_request():
    """问人工客服的联系方式/上班时间，不是要求转接。"""
    from app.handoff import detect_triggers, requests_human

    assert requests_human("帮我转人工客服")
    assert requests_human("叫你们主管来处理")
    assert not requests_human("人工客服电话是多少")
    assert not requests_human("你们人工客服怎么联系")
    triggers = detect_triggers(message="人工客服几点下班", intent="policy_qa", requires_approval=False)
    assert triggers == []


def test_human_request_hands_off_with_summary():
    """客户主动要求人工：不进审批队列，直接转人工；摘要给员工看，客户看不到。"""
    tid = _new_ticket(1, "SO20260002 鼠标想退货，帮我转人工客服")
    t = _ticket(1, tid)
    assert t["status"] == "handed_off"
    assert t["decision"] == "approve"  # 本来会自动通过，客户要求人工后仍然交给人

    staff = client.get(f"/api/tickets/{tid}?user_id=4").json()
    h = staff["handoff"]
    assert h and h["trigger"] == "human_request" and h["trigger_labels"] == ["客户要求转人工"]
    assert h["request"]["intent_label"] == "退货退款"
    assert h["order"]["order_no"] == "SO20260002" and h["order"]["amount"] == 299.0
    assert any("SO20260002" in f for f in h["facts"])
    assert h["judgment"]["decision"] == "approve" and h["judgment"]["citations"]
    assert h["next_actions"]
    assert h["digest"] and h["digest_source"] == "template"  # 规则模型：模板概述
    assert "转接人工客服" in staff["messages"][-1]["content"]

    # 摘要里有内部判定与待办，客户不能看到
    assert client.get(f"/api/tickets/{tid}?user_id=1").json()["handoff"] is None

    staff_nodes = [s["node"] for s in client.get(f"/api/tickets/{tid}/trace?user_id=4").json()["steps"]]
    assert "handoff" in staff_nodes
    assert client.get(f"/api/tickets/{tid}/trace?user_id=1").status_code == 403


def test_complaint_ticket_has_handoff_and_keeps_approval():
    """投诉仍走原有审批队列，但多一份交接摘要；审批入口不受影响。"""
    tid = _new_ticket(1, "我的电话 13812345678，客服一直不回，我要去黑猫投诉你们")
    t = _ticket(1, tid)
    assert t["status"] == "pending_approval" and t["requires_approval"] is True

    staff = client.get(f"/api/tickets/{tid}?user_id=4").json()
    h = staff["handoff"]
    assert h["trigger"] == "complaint" and h["request"]["intent"] == "complaint"
    assert h["order"] is None
    assert h["judgment"]["decision"] == "pending_approval"
    assert any("回访" in a for a in h["next_actions"])
    # 摘要里的客户消息要脱敏
    assert "13812345678" not in str(h) and "138****5678" in str(h)

    resp = client.post(f"/api/tickets/{tid}/decision?user_id=4",
                       json={"decision": "approve", "note": "已回访"})
    assert resp.status_code == 200
    assert _ticket(1, tid)["status"] == "resolved"


def test_three_unresolved_rounds_hand_off():
    """客户已发 3 条仍在追问：转人工，后续消息只记录，不再自动判定。"""
    tid = _new_ticket(1, "我想退货")
    assert _ticket(1, tid)["status"] == "pending_info"
    _send(1, tid, "还没找到订单号")
    assert _ticket(1, tid)["status"] == "pending_info"
    _send(1, tid, "怎么办")

    t = _ticket(1, tid)
    assert t["status"] == "handed_off" and t["decision"] == "need_info"
    h = client.get(f"/api/tickets/{tid}?user_id=4").json()["handoff"]
    assert "unresolved_rounds" in h["triggers"] and h["rounds"] >= 3
    assert len(h["request"]["messages"]) >= 2

    _send(1, tid, "在吗")
    assert _ticket(1, tid)["status"] == "handed_off"
    last = client.get(f"/api/tickets/{tid}?user_id=1").json()["messages"][-1]
    assert "转接人工客服" in last["content"]


def test_status_reflects_need_info_and_rule_reject():
    """P007：追问中的工单不是已解决；规则拒绝与审批驳回一样记已驳回。"""
    tid = _new_ticket(1, "iPhone我不想要了，想退货")
    assert _ticket(1, tid)["status"] == "pending_info"
    _send(1, tid, "SO20260001")
    t = _ticket(1, tid)
    assert t["decision"] == "reject" and t["status"] == "rejected"


def test_handoff_digest_from_model_is_used_when_valid(monkeypatch):
    """真实模型写概述：事实对得上就采用，并记录来源。"""
    _scripted_llm(monkeypatch, [
        {"content": '{"intent": "return_refund", "confidence": 0.9}'},
        {"content": "done"},
        {"content": "客户购买鼠标后要求退货并转人工，订单 SO20260002 符合无理由退货条件，请人工确认接手。"},
    ])
    tid = _new_ticket(1, "SO20260002 鼠标想退货，转人工客服")
    h = client.get(f"/api/tickets/{tid}?user_id=4").json()["handoff"]
    assert h["digest_source"] == "model"
    assert "SO20260002" in h["digest"]


def test_handoff_digest_bad_output_falls_back_and_is_visible(monkeypatch):
    """模型概述编造订单号/条款或承诺时回退模板，并在调用明细里留下降级原因。"""
    _scripted_llm(monkeypatch, [
        {"content": '{"intent": "return_refund", "confidence": 0.9}'},
        {"content": "done"},
        {"content": "客户要退款，订单 SO20260099 一定可以退，依据 R-99。"},
    ])
    tid = _new_ticket(1, "SO20260002 鼠标想退货，转人工客服")
    h = client.get(f"/api/tickets/{tid}?user_id=4").json()["handoff"]
    assert h["digest_source"] == "template"
    assert "SO20260099" not in h["digest"] and "R-99" not in h["digest"]

    handoff_calls = [c for c in _calls(tid)["items"] if c["node"] == "handoff"]
    assert len(handoff_calls) == 1 and handoff_calls[0]["kind"] == "model"
    assert "交接概述未采用" in handoff_calls[0]["degraded"]


def test_handoff_complete_requires_staff_and_cannot_repeat():
    """人工处理完毕由客服/主管关闭；客户无权、跨租户 404、重复点击 409。"""
    tid = _new_ticket(1, "SO20260002 鼠标想退货，转人工客服")
    assert _ticket(1, tid)["status"] == "handed_off"
    assert client.post(f"/api/tickets/{tid}/handoff/complete?user_id=1").status_code == 403
    assert client.post(f"/api/tickets/{tid}/handoff/complete?user_id=7").status_code == 404

    r = client.post(f"/api/tickets/{tid}/handoff/complete?user_id=4", json={"note": "已回电客户"})
    assert r.status_code == 200 and r.json()["status"] == "resolved"
    assert _ticket(1, tid)["status"] == "resolved"
    last = client.get(f"/api/tickets/{tid}?user_id=1").json()["messages"][-1]
    assert last["role"] == "system" and "已接手处理完毕" in last["content"]

    again = client.post(f"/api/tickets/{tid}/handoff/complete?user_id=4")
    assert again.status_code == 409


# ---------------- 二次开发（F009）：客户视图只给客户该看的 ----------------
def test_customer_detail_hides_internal_fields():
    """客户看工单：有对话、本人订单、状态、引用条款原文；没有风险、判定理由、检索分数、审批意见。"""
    tid = _new_ticket(1, "SO20260002 这个鼠标不太合适，想退掉")
    cust = client.get(f"/api/tickets/{tid}?user_id=1").json()
    staff = client.get(f"/api/tickets/{tid}?user_id=4").json()

    assert "risk" not in cust["ticket"] and "risk" in staff["ticket"]
    assert cust["ticket"]["status"] == staff["ticket"]["status"]
    assert cust["reasons"] == [] and staff["reasons"]
    assert cust["order"]["order_no"] == "SO20260002"
    assert cust["messages"] == staff["messages"]

    # 条款只给回复里引用的那几条，不带 BM25 分数与命中词
    codes = {e["code"] for e in cust["evidence"]}
    assert codes == set(cust["citations"]) and codes
    assert all(set(e) == {"code", "title", "content"} for e in cust["evidence"])
    assert all("score" in e for e in staff["evidence"])

    for t in client.get("/api/tickets?user_id=1").json()["items"]:
        assert "risk" not in t
    assert all("risk" in t for t in client.get("/api/tickets?user_id=4").json()["items"])


def test_customer_cannot_see_approval_or_trace():
    """待审批工单：客户看不到审批理由，也看不到执行链路；主管照常可见。"""
    tid = _new_ticket(2, "SO20260008 显示器想退货")
    cust = client.get(f"/api/tickets/{tid}?user_id=2").json()
    assert cust["ticket"]["status"] == "pending_approval"
    assert cust["approval"] is None and cust["handoff"] is None
    assert client.get(f"/api/tickets/{tid}?user_id=4").json()["approval"]["reason"]
    assert client.get(f"/api/tickets/{tid}/trace?user_id=2").status_code == 403
    assert client.get(f"/api/tickets/{tid}/trace?user_id=4").status_code == 200


def test_customer_stream_meta_has_no_internal_fields():
    """SSE 只发给客户本人：meta 里不带判定理由与检索分数，带工单状态。"""
    import json

    r = client.post("/api/tickets?user_id=1", json={"message": "SO20260002 这个鼠标不太合适，想退掉"})
    meta = next(json.loads(line[5:])["meta"] for line in r.text.splitlines()
                if line.startswith("data:") and '"meta"' in line)
    assert meta["reasons"] == [] and meta["status"] == "resolved"
    assert all(set(e) == {"code", "title", "content"} for e in meta["evidence"])


def test_eval_run_requires_staff(monkeypatch):
    """跑评测会消耗模型调用，客户不能触发。"""
    import app.eval.runner as runner

    monkeypatch.setattr(runner, "run_eval", lambda *a, **k: {"ok": True})
    assert client.post("/api/eval/run?user_id=1").status_code == 403
    assert client.post("/api/eval/run").status_code == 422
    assert client.post("/api/eval/run?user_id=4").json() == {"ok": True}


def test_stats_counts_handoff_as_escalated():
    """看板口径：转人工的工单既算在转人工率里，也进待人工积压。"""
    _new_ticket(1, "SO20260002 鼠标想退货，转人工客服")
    data = client.get("/api/stats/overview?user_id=4&days=7").json()
    assert data["by_status"].get("handed_off", 0) >= 1
    assert data["handed_off_count"] >= 1
    assert data["pending_count"] >= data["handed_off_count"]
    assert data["escalated"] >= data["handed_off_count"]
    assert abs(data["escalation_rate"] + data["auto_rate"] - 1) < 1e-6
