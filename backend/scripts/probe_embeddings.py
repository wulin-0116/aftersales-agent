"""二次开发（K0）：探测中转是否支持向量（embeddings）接口。不打印 Key。

/models 列表里没有向量模型，不代表 /embeddings 不能调；逐个试常见模型名，各发一次很短的请求。

用法（在 backend 目录下）：uv run python scripts\\probe_embeddings.py
"""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BASE = os.environ["LLM_BASE_URL"].rstrip("/")
KEY = os.environ["LLM_API_KEY"]
CANDIDATES = [
    "text-embedding-3-small",
    "text-embedding-3-large",
    "text-embedding-ada-002",
    "bge-m3",
    "embedding-3",
]


def probe(model: str) -> str:
    body = json.dumps({"model": model, "input": ["鼠标怎么配对蓝牙"]}).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}/embeddings",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        vec = data["data"][0]["embedding"]
        return f"可用，维度 {len(vec)}"
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code} {e.read().decode('utf-8', 'ignore')[:120]}"
    except Exception as e:  # 网络错误、格式不对
        return f"{type(e).__name__}: {str(e)[:120]}"


if __name__ == "__main__":
    for m in CANDIDATES:
        print(f"{m:<24} {probe(m)}")
