"""二次开发（F007）：评测门禁。用规则模型跑冻结评测集，与基线逐题比对，有退化就失败。

用法（backend 目录下）：
    uv run python -m scripts.eval_gate            # 检查，退化时退出码为 1
    uv run python -m scripts.eval_gate --update   # 确认变化合理后更新基线

- 逐题比对而不是只看总分：修好一题又弄坏一题时总分不变，但属于退化
- 固定用规则模型：结果确定、不花钱、不需要 Key。它守护的是规则、取数、多轮和评测代码，不衡量真实模型的效果
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# 必须在导入 app 之前设置：固定规则模型与默认开关，不受本机 .env 影响，不写 results/
os.environ.update(LLM_BASE_URL="", USE_MULTITURN="1", EVAL_ARCHIVE="0")

from app.eval.runner import run_eval, run_multiturn_eval  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parents[2] / "data" / "eval"
BASELINE = EVAL_DIR / "baseline_mock.json"
# 冻结哈希写在代码里，--update 也改不了；与 docs/标注规范.md 一致
FROZEN = {
    "test_v1": "29b727dec1f9d4075bda58fa886b8638652f661d6c3fa58f32ad757d65c291d3",
    "multiturn_v1": "2c3a7b72b39c66578618149529ad2af78d3c3b11b049d7aff431e3492929d739",
}
CHECKS = {
    "test_v1": {"意图": "intent_ok", "判定": "decision_ok", "审批": "approval_ok", "引用": "citation_ok"},
    "multiturn_v1": {"意图": "intent_ok", "判定": "decision_ok", "订单号": "order_no_ok"},
}


def collect() -> tuple[dict, list[str]]:
    """返回 {数据集: {题号: {检查项: 是否正确}}} 和与基线无关的硬性错误。"""
    blocks = {
        "test_v1": run_eval(str(EVAL_DIR / "test_v1.jsonl"))["test"],
        "multiturn_v1": run_multiturn_eval(str(EVAL_DIR / "multiturn_v1.jsonl"))["multiturn"],
    }
    errors, current = [], {}
    for name, block in blocks.items():
        if block["dataset_sha256"] != FROZEN[name]:
            errors.append(f"{name} 内容与冻结哈希不一致：冻结的评测集不能修改，需要新题请另建文件")
        for row in block["rows"]:
            row.setdefault("approval_ok", row.get("got_approval") == row.get("expect_approval"))
        current[name] = {
            row["id"]: {label: bool(row[key]) for label, key in CHECKS[name].items()} for row in block["rows"]
        }
    for key, label in (("guard_violations", "护栏违规"), ("reply_issues", "回复校验问题")):
        if blocks["test_v1"]["metrics"][key]:
            errors.append(f"test_v1 {label} {blocks['test_v1']['metrics'][key]} 条，应为 0")
    return current, errors


def compare(baseline: dict, current: dict) -> tuple[list[str], list[str]]:
    """返回（退化，改进）。基线里有、现在没有的题也算退化。"""
    worse, better = [], []
    for name in sorted(baseline.keys() | current.keys()):
        old_rows, new_rows = baseline.get(name, {}), current.get(name, {})
        for qid in sorted(old_rows.keys() | new_rows.keys()):
            if qid not in new_rows:
                worse.append(f"{name} {qid} 缺少结果")
                continue
            if qid not in old_rows:
                worse.append(f"{name} {qid} 不在基线中")
                continue
            for label, ok in new_rows[qid].items():
                was = old_rows[qid].get(label, False)
                if was and not ok:
                    worse.append(f"{name} {qid} {label}：对 → 错")
                elif ok and not was:
                    better.append(f"{name} {qid} {label}：错 → 对")
    return worse, better


def _all_ok(rows: dict) -> str:
    return f"{sum(all(r.values()) for r in rows.values())}/{len(rows)}"


def main() -> int:
    parser = argparse.ArgumentParser(description="规则模型评测门禁")
    parser.add_argument("--update", action="store_true", help="用当前结果覆盖基线")
    args = parser.parse_args()

    current, errors = collect()
    if args.update and not errors:
        lines = [
            f'  "{name}": {{\n' + ",\n".join(
                f'    "{qid}": {json.dumps(r, ensure_ascii=False)}' for qid, r in rows.items()) + "\n  }"
            for name, rows in current.items()
        ]
        BASELINE.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")
        print(f"基线已更新：{BASELINE.name}")
        return 0

    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    worse, better = compare(baseline, current)
    out = ["## 评测门禁（规则模型）", "", "| 评测集 | 基线各项全对 | 本次各项全对 |", "|---|---|---|"]
    out += [f"| {n} | {_all_ok(baseline.get(n, {}))} | {_all_ok(rows)} |" for n, rows in current.items()]
    for title, items in (("硬性错误", errors), ("退化", worse), ("改进（确认后可用 --update 更新基线）", better)):
        if items:
            out += ["", f"**{title}**", ""] + [f"- {i}" for i in items]
    failed = bool(errors or worse)
    out += ["", "结果：" + ("❌ 未通过" if failed else "✅ 通过，无退化")]
    text = "\n".join(out)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")
    return int(failed)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
