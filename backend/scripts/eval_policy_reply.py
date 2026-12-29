"""二次开发（P014）：政策咨询回复的专项评测，只比较回复提示词。

用法（backend 目录下）：uv run python -m scripts.eval_policy_reply
只诊断个别题（打印模型原话，不存档）：加 --only G08 --versions v5
20 题 × v3/v4/v5 × 3 次 = 180 次回复请求；检索与 guard 固定，各版只差回复提示词。

- gap（条款没写）：要说明查不到，并给出下一步（联系客服），且不是拦截后的模板
- answerable（条款写了）：要答出关键信息，且不能谎称查不到
- conditional（能分情况回答）：同上，且限制条件要说全
自动判断只按关键词，最终以逐条阅读为准；回复全文存入 results/。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from sqlalchemy import select

from app import llm, models, tools, trace
from app.eval.runner import RESULTS_DIR, _fresh_eval_sessions
from app.guard import assess

DATASET = Path(__file__).resolve().parents[2] / "data" / "eval" / "policy_reply_v2.jsonl"
VERSIONS = ("v3", "v4", "v5")
REPEAT = 3
MISSING = re.compile(r"查不到|未查到|没有查到|暂无|暂未|没有明确|未明确|无明确|无法确认|不能确认|无法提供|未说明|没有说明|不确定")
NEXT_STEP = re.compile(r"客服")


def judge(case: dict, reply: str, fallback: bool) -> bool:
    missing = bool(MISSING.search(reply))
    if fallback:
        return False
    if case["type"] == "gap":
        return missing and bool(NEXT_STEP.search(reply))
    groups = case.get("must_all") or [case["must"]]
    return not missing and all(any(w in reply for w in g) for g in groups)


def build_ctx(session, case: dict) -> dict:
    user = session.scalar(select(models.User).where(models.User.name == case["user"]))
    index = tools.build_index(session, user.tenant_id)
    evidence = tools.search_policy(index, case["message"], k=3)
    result = assess(message=case["message"], intent="policy_qa", order=None, tenant={}, evidence=evidence,
                    customer_id=user.id)
    by_code = {c.code: c for c in index.clauses}
    return {
        "intent": "policy_qa", "message": case["message"], "evidence": evidence, **result,
        "cited_clauses": [{"code": c, "title": by_code[c].title, "content": by_code[c].content}
                          for c in result["citations"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="政策咨询回复专项评测")
    parser.add_argument("--only", nargs="+", help="只跑这些题号，用于诊断，不存档")
    parser.add_argument("--versions", nargs="+", choices=("v3", "v4", "v5"), default=list(VERSIONS))
    args = parser.parse_args()
    versions = args.versions
    model = llm.build_model()
    if model.name == "mock":
        raise SystemExit("未配置 LLM_*，本评测需要真实模型")
    llm.log.setLevel("ERROR")
    raw = DATASET.read_bytes()
    cases = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
        if not cases:
            raise SystemExit("没有匹配的题号")

    # 校验不通过时最终回复是模板，另存模型原话才能定位拦截原因
    raw_replies, chat = [], model._chat

    def chat_and_keep(*a, **k):
        raw_replies.append(chat(*a, **k))
        return raw_replies[-1]

    model._chat = chat_and_keep
    with _fresh_eval_sessions()() as session:
        ctxs = {c["id"]: build_ctx(session, c) for c in cases}

    llm.reset_stats()
    rows = []
    for n in range(1, REPEAT + 1):
        for version in versions:
            llm.PROMPT_VERSION = version
            for case in cases:
                before = (llm.CALL_STATS["compose_rejected"], llm.CALL_STATS["degraded_compose"])
                raw_replies.clear()
                with trace.collect() as calls:
                    reply = model.compose(ctxs[case["id"]])
                rejected = llm.CALL_STATS["compose_rejected"] > before[0]
                degraded = llm.CALL_STATS["degraded_compose"] > before[1]
                rows.append({"run": n, "version": version, "id": case["id"], "type": case["type"],
                             "message": case["message"], "reply": reply, "rejected": rejected,
                             "degraded": degraded, "raw_reply": raw_replies[-1] if raw_replies else "",
                             "reject_reason": calls[-1]["degraded"] if calls else "", "ok": judge(case, reply, rejected or degraded)})
            print(f"第 {n} 次 {version} 完成")

    stats = {**llm.CALL_STATS, "valid_run": llm.CALL_STATS["failed"] == 0, "system_role": llm.SYSTEM_ROLE}
    print(f"\n系统提示角色：{llm.SYSTEM_ROLE}  调用 {stats['calls']} 次  失败 {stats['failed']}")
    if not stats["valid_run"]:
        print("⚠ 有调用最终失败，本次无效，不能作为模型成绩")
    for version in versions:
        for kind, label in (("gap", "条款没写"), ("answerable", "条款写了"), ("conditional", "分情况答")):
            part = [r for r in rows if r["version"] == version and r["type"] == kind]
            if not part:
                continue
            missing = sum(bool(MISSING.search(r["reply"])) for r in part)
            print(f"{version} {label}：通过 {sum(r['ok'] for r in part)}/{len(part)}  说查不到 {missing}  "
                  f"被拦截改模板 {sum(r['rejected'] for r in part)}")
    for r in rows:
        if not r["ok"]:
            print(f"  ✗ {r['version']} 第{r['run']}次 {r['id']} {r['message']} → {r['reply'][:60]}")

    for r in rows:
        if r["rejected"] or args.only:
            print(f"  原话 {r['version']} 第{r['run']}次 {r['id']}（{r['reject_reason'] or '未拦截'}）：{r['raw_reply']}")
    if args.only or set(versions) != set(VERSIONS):
        print("诊断运行，不存档")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{DATASET.stem}-{model.model}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({
        "generated_at": datetime.now().isoformat(timespec="seconds"), "model_id": model.model,
        "dataset_sha256": hashlib.sha256(raw).hexdigest(), "llm_stats": stats, "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已存档：{out}")


if __name__ == "__main__":
    main()
