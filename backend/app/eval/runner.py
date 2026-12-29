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
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from .. import graph as agent_graph
from .. import llm, models, tools
from .. import seed as seed_module
from ..guard import keyword_quality_issue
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
    tool_count = fallback_count = 0
    quality_from_model = quality_disagree = 0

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

        # 二次开发（D9）：记录工具调用轨迹（模型调用 + 兜底补查）
        tcalls = state.get("tool_calls") or []
        tool_count += len([c for c in tcalls if c.get("message") != "auto_fallback"])
        fallback_count += len([c for c in tcalls if c.get("message") == "auto_fallback"])

        got_intent = state.get("intent", "")
        got_decision = state.get("decision", "")
        got_cites = state.get("citations", [])
        got_approval = bool(state.get("requires_approval"))
        reply = state.get("reply", "")

        # 二次开发（P012）：记录“是否质量问题”的来源，以及模型与原关键词不一致的题
        q_model = state.get("quality_issue")
        q_kw = keyword_quality_issue(case["message"])
        if q_model is not None:
            quality_from_model += 1
            if q_model != q_kw:
                quality_disagree += 1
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
                "quality_model": q_model,
                "quality_keyword": q_kw,
                "tool_calls": [c.get("name") for c in tcalls if c.get("message") != "auto_fallback"],
                "fallbacks": [c.get("name") for c in tcalls if c.get("message") == "auto_fallback"],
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
            "avg_tool_calls": round(tool_count / total, 2),
            "fallback_calls": fallback_count,
            "quality_from_model": quality_from_model,
            "quality_disagree_keyword": quality_disagree,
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


def _mark_validity(stats: dict) -> None:
    """二次开发（F005）：有模型调用最终失败时，部分题走了规则/模板降级，不能当作模型成绩。"""
    stats["valid_run"] = stats["failed"] == 0
    stats["system_role"] = llm.SYSTEM_ROLE


def _print_validity(stats: dict) -> None:
    if not stats["valid_run"]:
        print(f"  ⚠ 本次有 {stats['failed']} 次模型调用最终失败（降级 classify {stats['degraded_classify']} / "
              f"compose {stats['degraded_compose']}），结果混入降级，不能作为模型成绩")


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
    """二次开发（D5）：每次评测用独立的内存库并重新播种。

    seed 里的签收时间是“播种时刻往前 N 天”。原来评测和网页共用 aftersales.db 且只在库为空时播种，
    隔几天再跑，签收天数会变大（例如 2 天变 8 天，超过 7 天窗口），同一道题的正确答案就变了。
    现在每次评测都按当前时间重建数据，结果与运行日期无关，也不会动网页的演示数据。
    """
    # 用内存库：原来的临时文件在同一进程内第二次评测时要先删除，Windows 上文件仍被占用会报 WinError 32
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False}, future=True)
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
    _mark_validity(stats)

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


def load_multiturn(path: str | Path) -> list[dict]:
    """二次开发（D11）：多轮评测集，每行 {"id","user","turns":[...],"expect_*"}。"""
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        case = json.loads(line)
        for key in ("id", "user", "turns", "expect_intent", "expect_decision", "expect_order_no"):
            if key not in case:
                raise ValueError(f"{path} 的 {case.get('id')} 缺少字段 {key}")
        cases.append(case)
    return cases


def run_multiturn_eval(dataset: str) -> dict:
    """二次开发（D11）：按轮次模拟同一工单，检查最后一轮的意图、判定与订单号槽位。"""
    model = build_model()
    caches = {"users": {}, "index": {}, "tenant": {}}
    llm.reset_stats()
    t0 = time.time()
    cases = load_multiturn(dataset)
    SessionLocal = _fresh_eval_sessions()
    rows = []
    intent_ok = decision_ok = order_ok = joint_ok = 0
    with SessionLocal() as session:
        for case in cases:
            user = caches["users"].get(case["user"])
            if user is None:
                user = session.scalar(select(models.User).where(models.User.name == case["user"]))
                caches["users"][case["user"]] = user
            tid = user.tenant_id
            if tid not in caches["index"]:
                caches["index"][tid] = tools.build_index(session, tid)
                t = session.get(models.Tenant, tid)
                caches["tenant"][tid] = {"id": t.id, "code": t.code, "refund_limit": t.refund_limit,
                                         "return_window_days": t.return_window_days}
            ctx: dict = {}
            state: dict = {}
            for msg in case["turns"]:
                state = agent_graph.run_intake(
                    session, caches["tenant"][tid], caches["index"][tid], model,
                    customer_id=user.id, message=msg,
                    order_hint=ctx.get("order_no", ""), context=ctx,
                )
                ctx = {"intent": state.get("intent", ""), "decision": state.get("decision", ""),
                       "order_no": state.get("order_no", ""), "quality_issue": state.get("quality_issue")}
            i_ok = state.get("intent") == case["expect_intent"]
            d_ok = state.get("decision") == case["expect_decision"]
            o_ok = (state.get("order_no") or "") == case["expect_order_no"]
            intent_ok += i_ok
            decision_ok += d_ok
            order_ok += o_ok
            joint_ok += i_ok and d_ok and o_ok
            rows.append({
                "id": case["id"], "turns": case["turns"],
                "expect_intent": case["expect_intent"], "got_intent": state.get("intent"),
                "expect_decision": case["expect_decision"], "got_decision": state.get("decision"),
                "expect_order_no": case["expect_order_no"], "got_order_no": state.get("order_no") or "",
                "intent_ok": i_ok, "decision_ok": d_ok, "order_no_ok": o_ok,
                "tool_calls": [c.get("name") for c in state.get("tool_calls") or []],
                "reply": state.get("reply", ""),
            })
    n = len(cases)
    stats = dict(llm.CALL_STATS)
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    stats["avg_latency_sec"] = round(stats["latency_sum"] / stats["ok"], 2) if stats["ok"] else None
    _mark_validity(stats)
    block = {
        "total": n,
        "dataset": str(Path(dataset).resolve()),
        "dataset_sha256": hashlib.sha256(Path(dataset).read_bytes()).hexdigest(),
        "metrics": {
            "intent_accuracy": round(intent_ok / n, 4),
            "decision_accuracy": round(decision_ok / n, 4),
            "order_no_accuracy": round(order_ok / n, 4),
            "joint_accuracy": round(joint_ok / n, 4),
        },
        "rows": rows,
    }
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": model.name, "model_id": getattr(model, "model", "mock"),
        "prompt_version": llm.PROMPT_VERSION if model.name != "mock" else "-",
        "llm_stats": stats, "multiturn": block,
    }
    if os.getenv("EVAL_ARCHIVE", "1") == "0":
        report["archive_path"] = "(未存档)"
        return report
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    archive = RESULTS_DIR / f"{Path(dataset).stem}-{report['model_id']}-{report['prompt_version']}-{stamp}.json"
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
    parser.add_argument("--multiturn", help="多轮评测集路径（D11）")
    args = parser.parse_args()

    if args.multiturn:
        r = run_multiturn_eval(args.multiturn)
        b = r["multiturn"]
        m = b["metrics"]
        print(f"模型：{r['model']} / {r['model_id']}  提示词：{r['prompt_version']}  系统提示角色：{r['llm_stats']['system_role']}")
        print(f"\n=== 多轮测试集（{b['total']} 条）===")
        print(f"  数据集 sha256 {b['dataset_sha256'][:16]}…")
        print(f"  末轮意图准确  {m['intent_accuracy']:.1%}")
        print(f"  末轮判定准确  {m['decision_accuracy']:.1%}")
        print(f"  订单号槽位    {m['order_no_accuracy']:.1%}")
        print(f"  三项全对      {m['joint_accuracy']:.1%}")
        for row in b["rows"]:
            mark = "✓" if row["intent_ok"] and row["decision_ok"] and row["order_no_ok"] else "✗"
            print(f"    {mark} {row['id']} 意图 {row['expect_intent']}→{row['got_intent']} | "
                  f"判定 {row['expect_decision']}→{row['got_decision']} | "
                  f"订单号 {row['expect_order_no'] or '-'}→{row['got_order_no'] or '-'} | {row['turns'][-1][:20]}")
        s = r["llm_stats"]
        _print_validity(s)
        print(f"  调用 {s['calls']} 次 成功 {s['ok']} 失败 {s['failed']} 耗时 {s['elapsed_sec']}s")
        print(f"  结果已存档：{r['archive_path']}")
        raise SystemExit(0)

    r = run_eval(args.dataset)
    print(f"模型：{r['model']} / {r['model_id']}  提示词：{r['prompt_version']}  系统提示角色：{r['llm_stats']['system_role']}")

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
        print(f"  平均工具调用  {m['avg_tool_calls']}  兜底补查 {m['fallback_calls']} 次")
        print(f"  质量字段      模型给出 {m['quality_from_model']}/{block['total']}，与原关键词不一致 {m['quality_disagree_keyword']} 题")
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
    _print_validity(s)
    print(f"  降级：classify {s['degraded_classify']}  compose {s['degraded_compose']}  回复校验拦截 {s['compose_rejected']}")
    print(f"  结果已存档：{r['archive_path']}")
