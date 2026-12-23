# agent_v1.py
# 2026-12-22 作用：Agent 第 1 站——单工具 function calling（工具调用）
#   模型只负责「决定调哪个工具、传什么参数」和「看结果说人话」；
#   真正执行工具（这里 = 访问毕设的宠物列表接口）的是我们自己写的 Python 函数。
# 流程 = 2 次调 DeepSeek：
#   第 1 趟：用户问题 + 工具说明书  → 模型回 tool_calls（不回答）
#   中间：  我们的代码执行 list_pets()
#   第 2 趟：把工具结果发回给模型  → 模型给出最终回答
# 绝不打印密钥

import json
import pathlib
import re
import time
import urllib.request

# ---------- 0. 读 DeepSeek 密钥（只读，不打印） ----------
KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
DEEPSEEK_KEY = re.search(r"sk-[A-Za-z0-9_\-]+",
                         KEY_FILE.read_text(encoding="utf-8", errors="replace")).group(0)
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"

# ---------- 1. 我的工具：一个真的干事儿的 Python 函数 ----------
def list_pets():
    """去毕设的 Tomcat 接口查宠物列表，返回精简后的数据（字符串）"""
    url = "http://localhost:8080/ssm73037u63/chongwulingyang/list"
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pets = data["data"]["list"]
    simple = [{
        "id": p.get("id"),
        "name": p.get("chongwumingcheng"),
        "category": p.get("chongwuleibie"),
        "gender": p.get("chongwuxingbie"),
        "status": p.get("zhuangtai"),
    } for p in pets]
    return json.dumps({"total": len(simple), "pets": simple}, ensure_ascii=False)

# ---------- 2. 工具箱说明书（告诉模型有哪些工具、怎么调） ----------
TOOLS = [{
    "type": "function",
    "function": {
        "name": "list_pets",
        "description": "查询平台上所有待领养/已领养宠物的列表，返回每只宠物的 id、名字、类别、性别、状态",
        "parameters": {
            "type": "object",
            "properties": {},      # 这个工具不需要参数
            "required": [],
        },
    },
}]

# 工具名 → 真正执行的 Python 函数
TOOL_FUNCS = {"list_pets": list_pets}

# ---------- 3. 调 DeepSeek 的通用函数 ----------
def chat(messages):
    body = {
        "model": "deepseek-chat",
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",   # 让模型自己决定调不调工具
        "temperature": 0,
    }
    req = urllib.request.Request(
        DEEPSEEK_URL,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + DEEPSEEK_KEY})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]

# ---------- 4. 跑一轮：问 → 调工具 → 再问 → 最终回答 ----------
question = "现在平台上一共有几只宠物？分别叫什么名字、是什么状态？"
messages = [
    {"role": "system", "content": "你是一个领养平台的客服助手。涉及平台数据时，必须调用工具查询，不要自己编。"},
    {"role": "user", "content": question},
]

print("【第 1 趟】把问题和工具说明书发给 DeepSeek ...")
msg = chat(messages)

if msg.get("tool_calls"):
    # 模型决定调工具 —— 回的是 tool_calls，不是给用户看的回答
    for call in msg["tool_calls"]:
        fn_name = call["function"]["name"]
        fn_args = call["function"]["arguments"]
        print(f"  模型决定：调用 {fn_name}，参数 {fn_args}（tool_call_id={call['id']}）")

    # 把模型的这条消息原样追加进对话历史（它带 tool_calls 说明）
    messages.append(msg)

    # 我们的代码真正去执行工具
    for call in msg["tool_calls"]:
        fn_name = call["function"]["name"]
        result = TOOL_FUNCS[fn_name]()          # ← 真正访问接口的是这里
        print(f"  我们执行 {fn_name}()，返回 {result[:120]}...")
        messages.append({
            "role": "tool",
            "tool_call_id": call["id"],
            "content": result,                  # 工具结果作为一条 tool 消息发回去
        })

    print("【第 2 趟】把工具结果发回 DeepSeek，要最终回答 ...")
    final = chat(messages)
    print("\n===== 最终回答 =====")
    print(final.get("content"))
else:
    # 模型觉得不用工具，直接回答了
    print("\n（模型没有调用工具，直接回答）")
    print(msg.get("content"))
