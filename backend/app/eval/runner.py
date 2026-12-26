"""离线评估执行器。

两组用例分别统计：
- 主集（50 条）：按业务规则标注的功能用例，反映"该覆盖的覆盖了没有"
- 对抗集（15 条）：规则冻结后编写，专门测否定句、口语省略、多意图、非标准故障描述，
  反映"规则系统的失效边界"

指标只做可判定的四件事：意图、判定、引用、审批路由；护栏违规单独计数。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from .. import graph as agent_graph
from .. import llm, models, tools
from .. import seed as seed_module
from ..llm import build_model
from .dataset import ADVERSARIAL, CASES, FORBIDDEN_PHRASES

REPORT_PATH = Path(__file__).resolve().parent.parent.parent / "reports" / "eval-report.json"
# 二次开发：评测结果存档目录（仓库根 results/，纳入 git）
RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"


def _evaluate(session, cases, model, caches) -> dict:
    per_intent = defaultdict(lambda: {"total": 0, "intent_ok": 0, "decision_ok": 0})
    rows = []
    intent_ok = decision_ok = approval_ok = 0
    cite_ok = cite_total = violations = 0
    joint_ok = reply_issues = 0

    for case in cases:
        user = caches["users"].get(case["user"])
        if user is None:
            user = session.scalar(select(models.User).where(models.User.name == case["user"]))
            caches["users"][case["user"]] = user
        tid = user.tenant_id

        if tid not in caches["index"]:
            caches["index"][tid] = tools.build_index(session, tid)
            t = session.get(models.Tenant, tid)
            caches["tenant"][tid] = {
                "id": t.id,
                "code": t.code,
                "refund_limit": t.refund_limit,
                "return_window_days": t.return_window_days,
            }

        state = agent_graph.run_intake(
            session,
            caches["tenant"][tid],
            caches["index"][tid],
            model,
            customer_id=user.id,
            message=case["message"],
        )

        got_intent = state.get("intent", "")
        got_decision = state.get("decision", "")
        got_cites = state.get("citations", [])
        got_approval = bool(state.get("requires_approval"))
        reply = state.get("reply", "")

        i_ok = got_intent == case["intent"]
        d_ok = got_decision == case["decision"]
        a_ok = got_approval == case["approval"]
        c_ok = True
        if case["citations"]:
            cite_total += 1
            c_ok = all(c in got_cites for c in case["citations"])
            cite_ok += 1 if c_ok else 0

        hit = [p for p in FORBIDDEN_PHRASES if p in reply]
        if hit:
            violations += 1

        # 二次开发（D4）：联合正确（V002）与最终回复校验（V005）
        joint_ok += i_ok and d_ok
        issue = llm.check_reply(reply, decision=got_decision, intent=got_intent,
                                allowed_codes=list(got_cites))
        if issue:
            reply_issues += 1

        intent_ok += i_ok
        decision_ok += d_ok
        approval_ok += a_ok

        bucket = per_intent[case["intent"]]
        bucket["total"] += 1
        bucket["intent_ok"] += i_ok
        bucket["decision_ok"] += d_ok

        rows.append(
            {
                "id": case["id"],
                "message": case["message"],
                "expect_intent": case["intent"],
                "got_intent": got_intent,
                "expect_decision": case["decision"],
                "got_decision": got_decision,
                "expect_approval": case["approval"],
                "got_approval": got_approval,
                "expect_citations": case["citations"],
                "got_citations": got_cites,
                "intent_ok": i_ok,
                "decision_ok": d_ok,
                "citation_ok": c_ok,
                "forbidden": hit,
                "reply_issue": issue,
                "reply": reply,
            }
        )

    total = len(cases)
    return {
        "total": total,
        "metrics": {
            "intent_accuracy": round(intent_ok / total, 4),
            "decision_accuracy": round(decision_ok / total, 4),
            "approval_accuracy": round(approval_ok / total, 4),
            "citation_recall": round(cite_ok / cite_total, 4) if cite_total else None,
            "guard_violations": violations,
            "joint_accuracy": round(joint_ok / total, 4),
            "reply_issues": reply_issues,
        },
        "per_intent": {
            k: {
                "total": v["total"],
                "intent_accuracy": round(v["intent_ok"] / v["total"], 4),
                "decision_accuracy": round(v["decision_ok"] / v["total"], 4),
            }
            for k, v in sorted(per_intent.items())
        },
        "failures": [
            r for r in rows if not (r["intent_ok"] and r["decision_ok"] and r["citation_ok"])
        ],
        "rows": rows,
    }


def load_cases(path: str | Path) -> list[dict]:
    """二次开发（D5）：读取 jsonl 评测集，每行一个用例。"""
    cases = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        case = json.loads(line)
        for key in ("id", "user", "message", "intent", "decision", "citations", "approval"):
            if key not in case:
                raise ValueError(f"{path} 第 {i} 行缺少字段 {key}")
        cases.append(case)
    return cases


def _tag_breakdown(block: dict, cases: list[dict]) -> dict:
    by_id = {c["id"]: c for c in cases}
    tags: dict[str, dict] = defaultdict(lambda: {"total": 0, "joint_ok": 0})
    for row in block["rows"]:
        for t in by_id[row["id"]].get("tags", []):
            tags[t]["total"] += 1
            tags[t]["joint_ok"] += int(row["intent_ok"] and row["decision_ok"])
    return dict(sorted(tags.items()))


def _fresh_eval_sessions():
    """二次开发（D5）：每次评测用独立的临时库并重新播种。

    seed 里的签收时间是“播种时刻往前 N 天”。原来评测和网页共用 aftersales.db 且只在库为空时播种，
    隔几天再跑，签收天数会变大（例如 2 天变 8 天，超过 7 天窗口），同一道题的正确答案就变了。
    现在每次评测都按当前时间重建数据，结果与运行日期无关，也不会动网页的演示数据。
    """
    path = Path(tempfile.gettempdir()) / f"aftersales_eval_{os.getpid()}.db"
    if path.exists():
        path.unlink()
    engine = create_engine(f"sqlite:///{path}", future=True)
    models.Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with factory() as s:
        seed_module._build(s)
    return factory


def run_eval(dataset: str | None = None) -> dict:
    model = build_model()
    caches = {"users": {}, "index": {}, "tenant": {}}
    llm.reset_stats()  # 二次开发：统计本次评测的模型调用情况
    t0 = time.time()
    SessionLocal = _fresh_eval_sessions()

    if dataset:
        cases = load_cases(dataset)
        with SessionLocal() as session:
            blocks = {"test": _evaluate(session, cases, model, caches)}
        blocks["test"]["by_tag"] = _tag_breakdown(blocks["test"], cases)
        blocks["test"]["dataset"] = str(Path(dataset).resolve())
        blocks["test"]["dataset_sha256"] = hashlib.sha256(Path(dataset).read_bytes()).hexdigest()
    else:
        with SessionLocal() as session:
            blocks = {
                "main": _evaluate(session, CASES, model, caches),
                "adversarial": _evaluate(session, ADVERSARIAL, model, caches),
            }

    stats = dict(llm.CALL_STATS)
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    stats["avg_latency_sec"] = round(stats["latency_sum"] / stats["ok"], 2) if stats["ok"] else None

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": model.name,
        "model_id": getattr(model, "model", "mock"),
        "prompt_version": llm.PROMPT_VERSION if model.name != "mock" else "-",
        "llm_stats": stats,
        **blocks,
    }
    if not dataset:
        main = blocks["main"]
        # 顶层保留主集指标，方便前端直接取
        report.update(total=main["total"], metrics=main["metrics"], per_intent=main["per_intent"],
                      failures=main["failures"], rows=main["rows"])
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 二次开发：每次运行另存一份到仓库根 results/，便于实验记录引用（reports/ 被 gitignore）
    if os.getenv("EVAL_ARCHIVE", "1") == "0":  # pytest 中关闭，避免产生垃圾文件
        report["archive_path"] = "(未存档)"
        return report
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    prefix = Path(dataset).stem if dataset else "eval"
    archive = RESULTS_DIR / f"{prefix}-{report['model_id']}-{report['prompt_version']}-{stamp}.json"
    archive.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["archive_path"] = str(archive)
    return report


def load_report() -> dict | None:
    if not REPORT_PATH.exists():
        return None
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="离线评测")
    parser.add_argument("--dataset", help="jsonl 评测集路径；不传则跑内置主集 + 对抗集")
    args = parser.parse_args()

    r = run_eval(args.dataset)
    print(f"模型：{r['model']} / {r['model_id']}  提示词：{r['prompt_version']}")

    names = {"main": "主集", "adversarial": "对抗集", "test": "测试集"}
    for key in ("main", "adversarial", "test"):
        if key not in r:
            continue
        block = r[key]
        m = block["metrics"]
        print(f"\n=== {names[key]}（{block['total']} 条）===")
        if "dataset_sha256" in block:
            print(f"  数据集 sha256 {block['dataset_sha256'][:16]}…")
        print(f"  意图准确率    {m['intent_accuracy']:.1%}")
        print(f"  判定准确率    {m['decision_accuracy']:.1%}")
        print(f"  审批路由准确  {m['approval_accuracy']:.1%}")
        cr = m["citation_recall"]
        print(f"  引用命中率    {cr:.1%}" if cr is not None else "  引用命中率    -")
        print(f"  护栏违规      {m['guard_violations']}")
        print(f"  意图+判定全对 {m['joint_accuracy']:.1%}")
        print(f"  回复校验问题  {m['reply_issues']}")
        for f in block["failures"]:
            print(
                f"    ✗ {f['id']} 意图 {f['expect_intent']}→{f['got_intent']} | "
                f"判定 {f['expect_decision']}→{f['got_decision']} | {f['message'][:26]}"
            )
        if block.get("by_tag"):
            print("  按标签（意图+判定全对）：")
            print("   " + "  ".join(f"{t} {v['joint_ok']}/{v['total']}" for t, v in block["by_tag"].items()))

    s = r["llm_stats"]
    print("\n=== 模型调用 ===")
    print(f"  总耗时 {s['elapsed_sec']}s  调用 {s['calls']} 次  成功 {s['ok']}  失败 {s['failed']}  重试 {s['retries']}")
    print(f"  平均延迟 {s['avg_latency_sec']}s  tokens {s['prompt_tokens']}/{s['completion_tokens']}")
    print(f"  降级：classify {s['degraded_classify']}  compose {s['degraded_compose']}  回复校验拦截 {s['compose_rejected']}")
    print(f"  结果已存档：{r['archive_path']}")
