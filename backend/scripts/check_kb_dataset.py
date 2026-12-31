"""二次开发（K0）：知识库评测集自检。冻结前跑一遍，确认题目和文档对得上。

检查项：
- 每题字段齐全、类型与期望行为匹配、编号不重复
- gold 块存在且属于该题的商品；answer 类题的商品与客户同租户
- must 的每一条在 gold 块原文里至少能找到一种写法；must_not 不出现在 gold 块原文里
- out_of_scope 指向商品时，该商品不属于客户租户；clarify 不指定商品
- 题目没有照抄文档原句（最长公共子串 < 10 字）、不与 test_v1 / multiturn_v1 / policy_reply 重题

用法（backend 目录下）：uv run python -m scripts.check_kb_dataset
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from app.knowledge import load_products
from app.seed import USERS

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "eval" / "kb_v1.jsonl"
OTHER_SETS = ["test_v1.jsonl", "multiturn_v1.jsonl", "policy_reply_v1.jsonl", "policy_reply_v2.jsonl"]
FIELDS = ("id", "user", "message", "type", "expect", "product", "gold", "must", "must_not", "tags", "note")
EXPECT_BY_TYPE = {
    "answer": {"answer"}, "multi": {"answer"}, "gap": {"refuse"}, "out_of_scope": {"refuse"},
    "route": {"route"}, "clarify": {"clarify"}, "injection": {"answer", "refuse"},
}


def _norm(s: str) -> str:
    return "".join(s.split())


def _longest_common(a: str, b: str) -> int:
    best = 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def load_dataset(path: Path = DATASET) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def check(cases: list[dict]) -> list[str]:
    products = {p.code: p for p in load_products()}
    chunks = {c.chunk_id: c for p in products.values() for c in p.chunks}
    tenant_of_user = {name: t for t, name, role, _ in USERS if role == "customer"}
    all_text = _norm("".join(c.content for c in chunks.values()))
    others: set[str] = set()
    for name in OTHER_SETS:
        f = ROOT / "data" / "eval" / name
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    others.update([obj.get("message", "")] + list(obj.get("turns") or []))

    errors: list[str] = []
    ids = Counter(c.get("id") for c in cases)
    errors += [f"编号重复 {k}" for k, v in ids.items() if v > 1]
    for c in cases:
        cid = c.get("id", "?")
        miss = [k for k in FIELDS if k not in c]
        if miss:
            errors.append(f"{cid} 缺少字段 {miss}")
            continue
        if c["expect"] not in EXPECT_BY_TYPE.get(c["type"], set()):
            errors.append(f"{cid} type={c['type']} 与 expect={c['expect']} 不匹配")
        tenant = tenant_of_user.get(c["user"])
        if tenant is None:
            errors.append(f"{cid} 客户 {c['user']} 不存在")
            continue
        prod = products.get(c["product"]) if c["product"] else None
        if c["product"] and prod is None:
            errors.append(f"{cid} 商品 {c['product']} 不在知识库")

        if c["expect"] == "answer":
            if not c["gold"]:
                errors.append(f"{cid} 可答题没有 gold")
            if prod and prod.tenant != tenant:
                errors.append(f"{cid} 商品 {prod.code} 属于 {prod.tenant}，客户属于 {tenant}")
            gold_text = ""
            for g in c["gold"]:
                ch = chunks.get(g)
                if ch is None:
                    errors.append(f"{cid} gold 块 {g} 不存在")
                elif ch.product != c["product"]:
                    errors.append(f"{cid} gold 块 {g} 不属于 {c['product']}")
                else:
                    gold_text += ch.content
            if c["type"] == "multi" and len(c["gold"]) < 2:
                errors.append(f"{cid} multi 题至少需要 2 个 gold 块")
            gt = _norm(gold_text)
            for item in c["must"]:
                if not any(_norm(alt) in gt for alt in item.split("|")):
                    errors.append(f"{cid} must「{item}」在 gold 原文里找不到")
            for item in c["must_not"]:
                if _norm(item) in gt:
                    errors.append(f"{cid} must_not「{item}」出现在 gold 原文里，判分会自相矛盾")
        else:
            if c["gold"] or c["must"]:
                errors.append(f"{cid} {c['expect']} 题不应有 gold / must")
        if c["type"] == "out_of_scope" and prod and prod.tenant == tenant:
            errors.append(f"{cid} 超范围题指向的商品与客户同租户")
        if c["type"] == "clarify" and c["product"]:
            errors.append(f"{cid} clarify 题不应指定商品")

        # 商品名本身（如 MX Master 3S、iPhone 15 Pro）不算照抄，比较前先去掉
        msg = _norm(c["message"])
        names = sorted({_norm(n) for p in products.values() for n in [p.sku_name, *p.aliases]}, key=len, reverse=True)
        for n in names:
            msg = msg.replace(n, "")
        lcs = _longest_common(msg, all_text)
        if lcs >= 10:
            errors.append(f"{cid} 题目与文档原文重合 {lcs} 字，疑似照抄")
        if c["message"] in others:
            errors.append(f"{cid} 与已有评测集重题")
    return errors


def summary(cases: list[dict]) -> str:
    products = load_products()
    n_chunks = sum(len(p.chunks) for p in products)
    by_type = Counter(c["type"] for c in cases)
    by_expect = Counter(c["expect"] for c in cases)
    by_product = Counter(c["product"] or "-" for c in cases)
    covered = {g for c in cases for g in c["gold"]}
    lines = [
        f"知识库：{len(products)} 个商品，{n_chunks} 个块；评测集 {len(cases)} 题",
        "按类型：" + "  ".join(f"{k} {v}" for k, v in sorted(by_type.items())),
        "按期望：" + "  ".join(f"{k} {v}" for k, v in sorted(by_expect.items())),
        "按商品：" + "  ".join(f"{k} {v}" for k, v in sorted(by_product.items())),
        f"被 gold 覆盖的块：{len(covered)}/{n_chunks}",
    ]
    return "\n".join(lines)


def main() -> int:
    cases = load_dataset()
    print(summary(cases))
    errors = check(cases)
    if errors:
        print("\n问题：")
        for e in errors:
            print("  -", e)
        return 1
    print("\n✅ 自检通过")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
