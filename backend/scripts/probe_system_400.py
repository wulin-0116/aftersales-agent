"""对比三种系统提示发送方式（system / developer / user）在当前中转上能否成功。

用法（backend 目录下）：uv run python scripts/probe_system_400.py
4 条消息 × 3 种方式 × 2 次 = 24 次分类请求（v3 提示词，不重试），不打印 Key。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm  # noqa: E402

# 前 3 条在 E008 第 2、3 次都失败过；最后 1 条三次都成功，作对照
MESSAGES = [
    ("SO20260002", "SO20260002 这鼠标我不打算留了"),
    ("SO20260002", "SO20260002 鼠标侧键按了没反应"),
    ("", "拆了包装还能七天无理由吗"),
    ("SO20260005", "SO20260005 键盘有几个键失灵了，要退货"),
]
TIMES = 2

model = llm.build_model()
if model.name == "mock":
    raise SystemExit("未配置 LLM_*，无法探测")
model.max_retries = 0
llm.log.setLevel("ERROR")

for mode in ("system", "developer", "user"):
    llm.SYSTEM_ROLE = mode
    print(f"\n[{mode}]")
    for order_no, text in MESSAGES:
        order = f"已提供（{order_no}）" if order_no else "未提供"
        messages = [
            {"role": "system", "content": llm.CLASSIFY_SYSTEM_V3},
            {"role": "user", "content": f"订单号：{order}\n客户消息：{text}"},
        ]
        marks = []
        for _ in range(TIMES):
            try:
                raw = model._chat(messages, temperature=0, node="probe")
                try:
                    obj = llm._parse_intent_json(raw)
                    marks.append(f"{obj.get('intent')},质量={obj.get('is_quality_issue')}")
                except ValueError:
                    marks.append("输出无法解析")
            except llm.LLMCallError as e:
                marks.append("系统消息400" if "System messages" in str(e) else str(e)[:60])
        print(f"  {text[:22]} → {' / '.join(marks)}")
