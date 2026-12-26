"""二次开发：中转接口连通性自测。只打印耗时和返回结构，不打印 Key。

用法（在 backend 目录下）：uv run python scripts\\ping_llm.py
"""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

base = os.environ["LLM_BASE_URL"].rstrip("/")
model = os.environ["LLM_MODEL"]
payload = {"model": model, "messages": [{"role": "user", "content": "只回复：ok"}], "temperature": 0}

req = urllib.request.Request(
    f"{base}/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
)
print(f"请求 {base}/chat/completions  模型 {model}")
t = time.time()
try:
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    print(f"耗时 {time.time() - t:.1f}s")
    print("返回模型:", data.get("model"))
    print("回复:", data["choices"][0]["message"]["content"])
    print("用量:", data.get("usage"))
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}  耗时 {time.time() - t:.1f}s")
    print(e.read().decode("utf-8", "ignore")[:500])
except Exception as e:  # 超时、DNS、代理等
    print(f"{type(e).__name__}  耗时 {time.time() - t:.1f}s  {e}")
