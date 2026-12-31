"""二次开发（K0/K1）：商品知识库文档加载。

文档格式见 docs/知识库标注规范.md：
- 每个商品一份 markdown，front-matter 记 code / tenant / sku_name / aliases；
- 正文章节标题形如 `## [K-0203] 续航与充电`，一个章节就是一个检索块，编号写在文档里，
  评测集的标准答案因此不随切块代码变化。

这里只负责解析，不做检索；检索在 K1 实现。不依赖第三方库（front-matter 只用到简单的 key: value 和 [a, b] 列表）。
"""
from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

KB_DIR = Path(__file__).resolve().parents[2] / "data" / "kb"
log = logging.getLogger("aftersales.kb")

_FRONT_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)
_SECTION_RE = re.compile(r"^##\s*\[(K-\d{4})\]\s*(.+?)\s*$", re.M)


@dataclass(frozen=True)
class KBChunk:
    chunk_id: str        # K-0203
    product: str         # P02
    tenant: str          # TA / TB
    sku_name: str
    title: str           # 章节标题
    content: str         # 章节正文


@dataclass
class KBProduct:
    code: str
    tenant: str
    sku_name: str
    aliases: list[str] = field(default_factory=list)
    chunks: list[KBChunk] = field(default_factory=list)


def _parse_front(text: str) -> dict:
    out: dict = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            out[key.strip()] = [v.strip() for v in value[1:-1].split(",") if v.strip()]
        else:
            out[key.strip()] = value
    return out


def parse_document(text: str, source: str = "") -> KBProduct:
    m = _FRONT_RE.match(text)
    if not m:
        raise ValueError(f"{source} 缺少 front-matter")
    meta = _parse_front(m.group(1))
    for key in ("code", "tenant", "sku_name"):
        if not meta.get(key):
            raise ValueError(f"{source} front-matter 缺少 {key}")
    product = KBProduct(code=meta["code"], tenant=meta["tenant"], sku_name=meta["sku_name"],
                        aliases=list(meta.get("aliases") or []))
    body = text[m.end():]
    heads = list(_SECTION_RE.finditer(body))
    if not heads:
        raise ValueError(f"{source} 没有带编号的章节")
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
        content = body[h.end():end].strip()
        chunk_id = h.group(1)
        if chunk_id[2:4] != product.code[1:]:
            raise ValueError(f"{source} 块编号 {chunk_id} 与商品 {product.code} 不一致")
        product.chunks.append(KBChunk(chunk_id=chunk_id, product=product.code, tenant=product.tenant,
                                      sku_name=product.sku_name, title=h.group(2), content=content))
    return product


def load_products(kb_dir: Path | str = KB_DIR) -> list[KBProduct]:
    products = [parse_document(p.read_text(encoding="utf-8"), p.name)
                for p in sorted(Path(kb_dir).glob("*.md"))]
    seen: set[str] = set()
    for p in products:
        for c in p.chunks:
            if c.chunk_id in seen:
                raise ValueError(f"块编号重复：{c.chunk_id}")
            seen.add(c.chunk_id)
    return products


# ---------------------------------------------------------------------------
# 二次开发（K1）：检索
# - 先识别客户说的是哪件商品（别名最长匹配；没有别名时用订单号对应的商品）
# - 再在该租户、该商品的块里做 BM25（标题 + 正文），中文二元组切分，复用政策检索的 tokenize
# 商品识别不出来或有多个候选时返回候选列表，由上层决定追问（clarify）
# ---------------------------------------------------------------------------
def _norm(text: str) -> str:
    return "".join(text.lower().split())


@dataclass(frozen=True)
class KBHit:
    chunk: KBChunk
    score: float              # 本次排序用的分数：bm25 模式为 BM25 分，vector 为余弦，hybrid 为 RRF 分
    matched: list[str]        # BM25 命中词（可解释性）
    bm25: float = 0.0
    cosine: float = 0.0


# ---------------------------------------------------------------------------
# 二次开发（K2）：本地向量模型 + 混合检索
# - 中转没有 embeddings 接口（K0 探测 5 个常见模型名均 404），改用 fastembed 在本地 CPU 跑 bge-small-zh-v1.5
# - fastembed 是可选依赖：没装、模型下载失败或 KB_RETRIEVAL=bm25 时自动退回纯 BM25，
#   和“没有 Key 就用规则模型”同一思路；pytest / CI 不依赖它
# - 49 个块不需要向量数据库，纯 Python 余弦即可；生产规模可换 pgvector / Milvus，上层接口不变
# ---------------------------------------------------------------------------
EMBED_MODEL = os.getenv("KB_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
# bge 中文模型推荐给“查询”加的指令前缀；文档侧不加
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
EMBED_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "fastembed"
RRF_K = 60  # Reciprocal Rank Fusion 常用常数


class FastEmbedder:
    """fastembed 封装。构造时加载（首次会下载模型到 backend/.cache/fastembed）。"""

    def __init__(self, model_name: str = EMBED_MODEL):
        from fastembed import TextEmbedding  # 可选依赖，没装时抛 ImportError

        self.name = model_name
        # 网络下载不了时，可以手动下载模型文件到本地目录，用 KB_EMBED_MODEL_PATH 指过去
        local = os.getenv("KB_EMBED_MODEL_PATH", "")
        if local:
            self.model = TextEmbedding(model_name=model_name, specific_model_path=local)
        else:
            self.model = TextEmbedding(model_name=model_name, cache_dir=str(EMBED_CACHE_DIR))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in next(iter(self.model.embed([QUERY_PREFIX + text])))]


def load_embedder():
    """按配置加载向量模型；不可用时返回 None（检索退回 BM25），不让服务因此起不来。"""
    if os.getenv("KB_RETRIEVAL", "hybrid").lower() == "bm25":
        return None
    try:
        return FastEmbedder()
    except ImportError:
        log.info("未安装 fastembed，知识库检索使用 BM25")
    except Exception as e:  # 模型下载失败、文件损坏等
        log.warning("向量模型加载失败，知识库检索退回 BM25：%s", e)
    return None


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def rrf_fuse(*rankings: list[int], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion：只用名次合并多路结果，不需要把 BM25 分和余弦归一到同一量纲。"""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def resolve_product(
    message: str,
    tenant: str,
    products: list[KBProduct],
    order_sku: str = "",
) -> dict:
    """返回 {"product": 编号或空, "candidates": [编号...], "reason": alias/order/ambiguous/none}。

    别名匹配取“最长命中”：客户说“AirPods Pro 2 能连安卓手机吗”，命中“airpodspro2”和“手机”时
    取更长的 AirPods，而不是判成两台商品。同一长度命中多个商品才算歧义。
    """
    text = _norm(message)
    hits: list[tuple[int, str]] = []  # (别名长度, 商品编号)
    for p in products:
        if p.tenant != tenant:
            continue
        names = {_norm(n) for n in [p.sku_name, *p.aliases] if n}
        best = max((len(n) for n in names if n and n in text), default=0)
        if best:
            hits.append((best, p.code))
    if hits:
        top = max(h[0] for h in hits)
        codes = sorted({code for length, code in hits if length == top})
        if len(codes) == 1:
            return {"product": codes[0], "candidates": codes, "reason": "alias"}
        return {"product": "", "candidates": codes, "reason": "ambiguous"}
    if order_sku:
        for p in products:
            if p.tenant == tenant and p.sku_name == order_sku:
                return {"product": p.code, "candidates": [p.code], "reason": "order"}
    return {"product": "", "candidates": [], "reason": "none"}


class KBIndex:
    """知识库块索引。全部文档在内存里（几十个块），每次查询先按租户 / 商品过滤。

    mode：bm25 / vector / hybrid。传了 embedder 时默认 hybrid，否则只能 bm25。
    """

    def __init__(self, products: list[KBProduct] | None = None, k1: float = 1.5, b: float = 0.75,
                 embedder=None):
        from .retrieval import tokenize

        self.k1, self.b = k1, b
        self.embedder = embedder
        self.products = products if products is not None else load_products()
        self.chunks: list[KBChunk] = [c for p in self.products for c in p.chunks]
        self.docs = [tokenize(f"{c.title} {c.content}") for c in self.chunks]
        self.doc_len = [len(d) for d in self.docs]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.docs else 0.0
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for doc in self.docs:
            counter: dict[str, int] = {}
            for t in doc:
                counter[t] = counter.get(t, 0) + 1
            self.tf.append(counter)
            for t in counter:
                df[t] = df.get(t, 0) + 1
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        # 文档向量建索引时算一次（49 块，CPU 上约 1–2 秒）
        self.vectors: list[list[float]] | None = None
        if embedder is not None:
            texts = [f"{c.sku_name} {c.title}\n{c.content}" for c in self.chunks]
            self.vectors = [_normalize(v) for v in embedder.embed_documents(texts)]

    @property
    def default_mode(self) -> str:
        return "hybrid" if self.vectors is not None else "bm25"

    def _candidates(self, tenant: str, product: str | None) -> list[int]:
        return [i for i, c in enumerate(self.chunks)
                if c.tenant == tenant and (not product or c.product == product)]

    def _bm25(self, query: str, cand: list[int]) -> list[tuple[int, float, list[str]]]:
        from .retrieval import tokenize

        q_tokens = list(dict.fromkeys(tokenize(query)))
        out = []
        for i in cand:
            counter = self.tf[i]
            score, matched = 0.0, []
            dl = self.doc_len[i] or 1
            for t in q_tokens:
                freq = counter.get(t, 0)
                if not freq:
                    continue
                denom = freq + self.k1 * (1 - self.b + self.b * dl / (self.avg_len or 1))
                score += self.idf.get(t, 0.0) * freq * (self.k1 + 1) / denom
                matched.append(t)
            if score > 0:  # 一个词都没重合的块不算召回
                out.append((i, score, matched))
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def _vector(self, query: str, cand: list[int]) -> list[tuple[int, float]]:
        q = _normalize(self.embedder.embed_query(query))
        out = [(i, sum(a * b for a, b in zip(q, self.vectors[i]))) for i in cand]
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def search(self, tenant: str, query: str, product: str | None = None, k: int = 3,
               mode: str | None = None) -> list[KBHit]:
        mode = mode or self.default_mode
        if mode in {"vector", "hybrid"} and self.vectors is None:
            raise ValueError(f"{mode} 检索需要向量模型，当前未加载")
        if not query.strip():
            return []
        cand = self._candidates(tenant, product)
        if not cand:
            return []
        bm = self._bm25(query, cand)
        bm_score = {i: (s, m) for i, s, m in bm}
        vec = self._vector(query, cand) if mode != "bm25" else []
        cos = dict(vec)

        if mode == "bm25":
            ranked = [(i, s) for i, s, _ in bm]
        elif mode == "vector":
            ranked = vec
        else:
            ranked = rrf_fuse([i for i, _, _ in bm], [i for i, _ in vec])

        hits = []
        for i, s in ranked[:k]:
            b, m = bm_score.get(i, (0.0, []))
            hits.append(KBHit(chunk=self.chunks[i], score=round(s, 4), matched=m,
                              bm25=round(b, 4), cosine=round(cos.get(i, 0.0), 4)))
        return hits
