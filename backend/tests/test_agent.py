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

    trace = client.get(f"/api/tickets/{tid}/trace?user_id=1").json()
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