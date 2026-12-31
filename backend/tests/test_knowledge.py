"""二次开发（K1）：知识库解析、商品识别与检索的单元测试。不调模型。"""
import hashlib
import json
from pathlib import Path

from app.knowledge import KBIndex, load_products, resolve_product

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "eval" / "kb_v1.jsonl"
FROZEN = "bfd6951ed1dce1b1300633c7b001324eb98ccec6d5cb89585041984704afbeae"


def test_kb_documents_parse():
    products = load_products()
    assert len(products) == 10
    chunks = [c for p in products for c in p.chunks]
    assert len(chunks) == 49 and len({c.chunk_id for c in chunks}) == 49
    assert {p.code: p.tenant for p in products}["P09"] == "TB"
    assert all(c.content and c.title for c in chunks)
    # 商品文档不写售后政策（资格判定归 guard，知识库不碰）
    for c in chunks:
        assert "七天无理由" not in c.content and "保修期" not in c.content


def test_kb_v1_frozen_hash():
    assert hashlib.sha256(DATASET.read_bytes()).hexdigest() == FROZEN
    cases = [json.loads(x) for x in DATASET.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(cases) == 49


def test_resolve_product_longest_alias_wins():
    products = load_products()
    # 同时命中“AirPods”和“手机”时取更长的 AirPods，不判成 iPhone
    r = resolve_product("AirPods Pro 2 能连安卓手机吗", "TA", products)
    assert r["product"] == "P06" and r["reason"] == "alias"


def test_resolve_product_respects_tenant():
    products = load_products()
    msg = "象印电饭煲能直接插家里插座用吗"
    assert resolve_product(msg, "TB", products)["product"] == "P09"
    # TA 没有象印的文档：只能落到同品类的美的（P07），不会识别出 TB 的商品
    assert resolve_product(msg, "TA", products)["product"] != "P09"


def test_resolve_product_ambiguous_and_none():
    products = load_products()
    r = resolve_product("鼠标和键盘怎么配对", "TA", products)
    assert r["product"] == "" and r["reason"] == "ambiguous" and set(r["candidates"]) == {"P02", "P05"}
    assert resolve_product("这个怎么清洁", "TA", products)["reason"] == "none"
    assert resolve_product("蓝牙怎么配对", "TA", products)["product"] == ""


def test_resolve_product_by_order_sku():
    products = load_products()
    r = resolve_product("SO20260005 这个怎么切到 Mac 模式", "TA", products, order_sku="机械键盘 87 键")
    assert r["product"] == "P05" and r["reason"] == "order"
    # 他人订单（另一租户）的商品不会因为订单号被识别出来
    r = resolve_product("SO20260005 这个怎么切", "TB", products, order_sku="机械键盘 87 键")
    assert r["product"] == ""


def test_kb_search_hits_gold_and_isolates_tenant():
    index = KBIndex()
    hits = index.search("TA", "MX Master 3S 充满一次电大概能用几天", product="P02", k=3)
    assert "K-0203" in [h.chunk.chunk_id for h in hits]
    # TA 租户搜不到 TB 的块（“按键”只能命中 TA 自己的块）
    hits = index.search("TA", "象印电饭煲 面板 日文 按键", k=3)
    assert all(h.chunk.tenant == "TA" for h in hits)
    # 跨租户查询也不会返回
    assert all(h.chunk.tenant == "TA" for h in index.search("TA", "护肤套装", k=3))


# ---------------- K2：向量与混合检索（用假向量模型，不依赖 fastembed） ----------------
class _FakeEmbedder:
    """按“同义词组”出向量：同一组的词映射到同一维，用来模拟“说法不同、意思相同”。"""

    name = "fake"
    GROUPS = [("灯", "背光"), ("挂墙", "壁挂"), ("水冲", "水洗"), ("续航", "撑多久", "能用多久")]

    def _vec(self, text):
        return [1.0 if any(w in text for w in g) else 0.0 for g in self.GROUPS] + [0.01]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def test_rrf_fuse_orders_by_rank():
    from app.knowledge import rrf_fuse

    fused = [i for i, _ in rrf_fuse([1, 2, 3], [3, 1])]
    assert fused[0] == 1 and fused[1] == 3 and fused[2] == 2  # 两路都靠前的排第一
    assert rrf_fuse([], []) == []


def test_vector_and_hybrid_find_synonym_chunk():
    """BM25 一个词都没重合（K13 型），向量能找到；混合检索把它也带进 top-k。"""
    index = KBIndex(embedder=_FakeEmbedder())
    q = "机械键盘开着灯能撑多久"
    assert index.default_mode == "hybrid"
    assert "K-0503" not in [h.chunk.chunk_id for h in index.search("TA", q, product="P05", mode="bm25")]
    vec = index.search("TA", q, product="P05", mode="vector")
    assert vec[0].chunk.chunk_id == "K-0503" and vec[0].cosine > 0.5
    hyb = index.search("TA", q, product="P05", mode="hybrid")
    assert "K-0503" in [h.chunk.chunk_id for h in hyb]
    # 混合检索仍然遵守租户隔离
    assert all(h.chunk.tenant == "TA" for h in index.search("TA", "灯 挂墙 水洗", k=10))


def test_hybrid_requires_embedder_and_falls_back(monkeypatch):
    import pytest
    from app import knowledge

    index = KBIndex()
    assert index.default_mode == "bm25"
    with pytest.raises(ValueError):
        index.search("TA", "键盘", mode="hybrid")
    monkeypatch.setenv("KB_RETRIEVAL", "bm25")
    assert knowledge.load_embedder() is None


def test_kb_retrieval_eval_baseline(monkeypatch):
    """K1 基线：BM25 检索召回率锁定，改检索代码后不应悄悄退化。"""
    from scripts.eval_kb_retrieval import evaluate

    m = evaluate(mode="bm25")["metrics"]
    assert m["product_accuracy"] == 1.0
    assert m["recall_at_k"] >= 0.89 and m["full_recall_at_k"] >= 0.87
