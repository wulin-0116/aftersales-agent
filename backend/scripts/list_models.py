"""二次开发：列出当前 Key 在中转站可用的模型名。不打印 Key。

用法（在 backend 目录下）：uv run python scripts\\list_models.py
"""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

base = os.environ["LLM_BASE_URL"].rstrip("/")
req = urllib.request.Request(
    f"{base}/models",
    headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
)
try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ids = sorted(m.get("id", "") for m in data.get("data", []))
    print(f"共 {len(ids)} 个模型：")
    for i in ids:
        print(" ", i)
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}")
    print(e.read().decode("utf-8", "ignore")[:500])
except Exception as e:
    print(f"{type(e).__name__}: {e}")
