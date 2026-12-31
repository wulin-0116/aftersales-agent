"""二次开发（K1/K2）：知识库检索评测（只测检索，不调对话模型）。

对 kb_v1 的每道题：
1. 商品识别：客户说的是哪件商品（别名最长匹配 / 订单号对应的商品），与标注的 product 比对；
2. 检索召回：可答题的 gold 块是否出现在 top-k；多块题要求全部出现；
3. 观察项：拒答题的 top1 分数，为 K3 拒答设计提供依据（本脚本不设阈值）。

K2 起支持三种检索方式对比：bm25 / vector / hybrid（RRF 融合）。向量模型为本地 fastembed，
没装时只跑 bm25。BM25 与向量的结果都是确定的，同一机器上重复运行结果一致，不需要跑 3 次。

用法（backend 目录下）：
    uv run python -m scripts.eval_kb_retrieval              # 三种方式都跑（没装 fastembed 时只跑 bm25）
    uv run python -m scripts.eval_kb_retrieval --mode bm25
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from sqlalchemy import select

from app import models
from app.eval.runner import _fresh_eval_sessions
from app.knowledge import KBIndex, resolve_product
from app.seed import USERS
from app.tools import extract_order_no

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "eval" / "kb_v1.jsonl"
RESULTS_DIR = ROOT / "results"
FROZEN = "bfd6951ed1dce1b1300633c7b001324eb98ccec6d5cb89585041984704afbeae"
TOP_K = 3


def load_cases(path: Path = DATASET) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def evaluate(top_k: int = TOP_K, mode: str = "bm25", index: KBIndex | None = None) -> dict:
    cases = load_cases()
    sha = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    if sha != FROZEN:
        raise SystemExit(f"kb_v1 与冻结哈希不一致：{sha}；冻结的评测集不能修改，需要新题请另建文件")
    tenant_of = {name: t for t, name, role, _ in USERS if role == "customer"}
    index = index or KBIndex()
    products = index.products
    SessionLocal = _fresh_eval_sessions()
    rows = []
    t0 = time.time()
    with SessionLocal() as s:
        orders = {o.order_no: o.sku_name for o in s.scalars(select(models.Order)).all()}
        for c in cases:
            tenant = tenant_of[c["user"]]
            res = resolve_product(c["message"], tenant, products,
                                  order_sku=orders.get(extract_order_no(c["message"]), ""))
            product = res["product"]
            hits = index.search(tenant, c["message"], product=product or None, k=top_k, mode=mode)
            hit_ids = [h.chunk.chunk_id for h in hits]
            gold = c["gold"]
            recall = (sum(g in hit_ids for g in gold) / len(gold)) if gold else None
            full = all(g in hit_ids for g in gold) if gold else None
            if c["type"] == "clarify":
                prod_ok = not product  # 应识别不出商品（或歧义），由上层追问
            elif c["type"] == "out_of_scope" and c["product"]:
                prod_ok = product != c["product"]  # 他租户商品不能被识别出来（租户隔离）
            else:
                prod_ok = product == c["product"]
            rows.append({
                "id": c["id"], "type": c["type"], "expect": c["expect"], "message": c["message"],
                "expect_product": c["product"], "got_product": product, "product_reason": res["reason"],
                "candidates": res["candidates"], "product_ok": prod_ok,
                "gold": gold, "hits": hit_ids,
                "hit_scores": [{"id": h.chunk.chunk_id, "score": h.score, "bm25": h.bm25, "cosine": h.cosine}
                               for h in hits],
                "top1_score": hits[0].score if hits else 0.0,
                "recall": recall, "full_recall": full,
            })
    answer_rows = [r for r in rows if r["expect"] == "answer"]
    n = len(answer_rows)
    # 二次开发（K2）：top-3 在“每件商品只有 4–6 块”时区分度有限，补充更严的 top-1 与 MRR（只算单块题）
    single = [r for r in answer_rows if len(r["gold"]) == 1]
    top1 = sum(r["hits"][:1] == r["gold"] for r in single)
    mrr = sum(1 / (r["hits"].index(r["gold"][0]) + 1) for r in single if r["gold"][0] in r["hits"])
    metrics = {
        "mode": mode,
        "total": len(rows),
        "product_accuracy": round(sum(r["product_ok"] for r in rows) / len(rows), 4),
        "answer_questions": n,
        "recall_at_k": round(sum(r["recall"] for r in answer_rows) / n, 4) if n else None,
        "full_recall_at_k": round(sum(bool(r["full_recall"]) for r in answer_rows) / n, 4) if n else None,
        "top1_hits": f"{top1}/{len(single)}",
        "mrr_at_k": round(mrr / len(single), 4) if single else None,
        "top_k": top_k,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return {
        "dataset_sha256": sha, "metrics": metrics, "rows": rows,
        "refuse_top1_scores": sorted(round(r["top1_score"], 3) for r in rows if r["expect"] == "refuse"),
        "answer_top1_scores": sorted(round(r["top1_score"], 3) for r in answer_rows),
    }


def _print_block(r: dict) -> None:
    m = r["metrics"]
    print(f"\n--- {m['mode']} ---")
    miss = [x for x in r["rows"] if x["full_recall"] is False]
    for x in miss:
        print(f"  ✗ {x['id']} gold {x['gold']} 命中 {x['hits']} | {x['message'][:26]}")
    if not miss:
        print("  可答题全部命中")
    print("  可答题 top1 分数：", r["answer_top1_scores"])
    print("  拒答题 top1 分数：", r["refuse_top1_scores"])


def main() -> int:
    parser = argparse.ArgumentParser(description="知识库检索评测")
    parser.add_argument("--mode", choices=["bm25", "vector", "hybrid", "all"], default="all")
    parser.add_argument("--k", type=int, default=TOP_K)
    args = parser.parse_args()

    embedder = None
    if args.mode != "bm25":
        try:
            from app.knowledge import FastEmbedder
            t0 = time.time()
            embedder = FastEmbedder()
            print(f"向量模型：{embedder.name}（加载 {time.time() - t0:.1f}s）")
        except ImportError:
            if args.mode != "all":
                raise SystemExit("未安装 fastembed：uv pip install fastembed")
            print("未安装 fastembed，只跑 bm25")
        except Exception as e:  # 模型下载失败等：all 模式退回 bm25，不整体报错
            if args.mode != "all":
                raise SystemExit(f"向量模型加载失败：{e}")
            print(f"向量模型加载失败，只跑 bm25：{e}")
    t0 = time.time()
    index = KBIndex(embedder=embedder)
    if embedder:
        print(f"文档向量：{len(index.chunks)} 块，{time.time() - t0:.1f}s")

    modes = [args.mode] if args.mode != "all" else (["bm25", "vector", "hybrid"] if embedder else ["bm25"])
    results = {m: evaluate(top_k=args.k, mode=m, index=index) for m in modes}

    print(f"\n=== 知识库检索评测 kb_v1（49 题，top-{args.k}）===")
    print("| 方式 | 商品识别 | 块召回率 | 全块命中 | 单块题 top-1 | MRR | 耗时 |")
    print("|---|---|---|---|---|---|---|")
    for m, r in results.items():
        x = r["metrics"]
        hit = sum(bool(row["full_recall"]) for row in r["rows"] if row["expect"] == "answer")
        print(f"| {m} | {x['product_accuracy']:.1%} | {x['recall_at_k']:.1%} | "
              f"{x['full_recall_at_k']:.1%}（{hit}/{x['answer_questions']}） | {x['top1_hits']} | "
              f"{x['mrr_at_k']:.3f} | {x['elapsed_sec']}s |")
    for r in results.values():
        _print_block(r)

    # 与 bm25 逐题对比：哪些题修好了、哪些题变坏了
    if "bm25" in results and len(results) > 1:
        base = {row["id"]: row["full_recall"] for row in results["bm25"]["rows"]}
        for m, r in results.items():
            if m == "bm25":
                continue
            fixed = [row["id"] for row in r["rows"] if row["full_recall"] and base[row["id"]] is False]
            broke = [row["id"] for row in r["rows"] if row["full_recall"] is False and base[row["id"]]]
            print(f"\n{m} 相对 bm25：修好 {fixed or '无'}，变坏 {broke or '无'}")

    if os.getenv("EVAL_ARCHIVE", "1") != "0":
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = RESULTS_DIR / f"kb_retrieval_v1-{'-'.join(modes)}-{stamp}.json"
        path.write_text(json.dumps({
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "embed_model": getattr(embedder, "name", None), "top_k": args.k, "results": results,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已存档：{path}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
