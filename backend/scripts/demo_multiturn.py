"""二次开发（D10）：多轮对话演示脚本（真实模型下验证槽位继承）。

用法（backend 目录）：uv run python scripts\\demo_multiturn.py
每个场景新建临时库，按顺序发消息，每轮把上一轮的 intent/decision/order_no 作为上下文传入。
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 用独立的临时库，不影响网页演示数据
_db = Path(tempfile.gettempdir()) / "aftersales_demo_multiturn.db"
if _db.exists():
    _db.unlink()
os.environ["DATABASE_URL"] = f"sqlite:///{_db}"

from sqlalchemy import select  # noqa: E402

from app import graph, models, tools  # noqa: E402
from app.db import SessionLocal  # noqa: E402
from app.llm import build_model  # noqa: E402
from app.seed import ensure_data  # noqa: E402

SCENARIOS = [
    ("P001 先诉求、后补订单号", "张伟", ["iPhone我不想要了，想退货", "SO20260001"]),
    ("P004 换话题，不应沿用旧订单号", "张伟", ["SO20260008显示器想退货", "耳机左耳没声音"]),
    ("同话题追问", "张伟", ["SO20260002 这个鼠标不太合适，想退掉", "那换成换货呢"]),
    ("只发订单号", "李娜", ["显示器想退货", "SO20260008"]),
]


def main() -> None:
    ensure_data()
    model = build_model()
    print(f"模型：{model.name} / {getattr(model, 'model', 'mock')}\n")
    with SessionLocal() as s:
        for title, user_name, messages in SCENARIOS:
            user = s.scalar(select(models.User).where(models.User.name == user_name))
            t = s.get(models.Tenant, user.tenant_id)
            tenant = {"id": t.id, "code": t.code, "refund_limit": t.refund_limit,
                      "return_window_days": t.return_window_days}
            index = tools.build_index(s, t.id)
            ctx: dict = {}
            print(f"== {title}（{user_name}）")
            for msg in messages:
                st = graph.run_intake(s, tenant, index, model, customer_id=user.id,
                                      message=msg, order_hint=ctx.get("order_no", ""), context=ctx)
                print(f"  客户：{msg}")
                print(f"    → 意图 {st.get('intent')} | 判定 {st.get('decision')} | 订单号 {st.get('order_no') or '-'}"
                      f" | 继承 {st.get('inherited')} | 工具 {[c['name'] for c in st.get('tool_calls', [])]}")
                print(f"    回复：{st.get('reply', '')}")
                ctx = {"intent": st.get("intent", ""), "decision": st.get("decision", ""),
                       "order_no": st.get("order_no", "")}
            print()


if __name__ == "__main__":
    main()
