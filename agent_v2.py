# agent_v2.py
# 2026-12-22 作用：Agent 第 2 站——两个工具 + 带参数的工具（多工具选择 + 参数传递）
#   工具 1：list_pets()          查所有宠物（无参数）
#   工具 2：get_pet_detail(pet_id) 查某一只宠物的详情（有参数！）
#   模型根据问题内容自己选：问"有几只/叫什么"→ list_pets；问"宠物3怎么样"→ get_pet_detail
# 这次用 while 循环：只要模型还想要工具，就继续执行＋回传，直到模型给出最终回答
# 绝不打印密钥

import json
import pathlib
import re
import urllib.request

KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
DEEPSEEK_KEY = re.search(r"sk-[A-Za-z0-9_\-]+",
                         KEY_FILE.read_text(encoding="utf-8", errors="replace")).group(0)
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
BASE_API = "http://localhost:8080/ssm73037u63"

# ---------- 1. 两个工具函数 ----------
def list_pets():
    """查宠物列表（无参数）"""
    with urllib.request.urlopen(BASE_API + "/chongwulingyang/list", timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    simple = [{
        "id": p.get("id"),
        "name": p.get("chongwumingcheng"),
        "category": p.get("chongwuleibie"),
        "gender": p.get("chongwuxingbie"),
        "status": p.get("zhuangtai"),
    } for p in data["data"]["list"]]
    return json.dumps({"total": len(simple), "pets": simple}, ensure_ascii=False)

def get_pet_detail(pet_id):
    """查某一只宠物的详情（有参数 pet_id）"""
    with urllib.request.urlopen(f"{BASE_API}/chongwulingyang/detail/{pet_id}", timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    p = data.get("data") or {}
    if not p:
        return json.dumps({"error": f"没有找到编号为 {pet_id} 的宠物"}, ensure_ascii=False)
    simple = {
        "id": p.get("id"),
        "name": p.get("chongwumingcheng"),
        "category": p.get("chongwuleibie"),
        "gender": p.get("chongwuxingbie"),
        "age": p.get("nianling"),
        "health": p.get("shentizhuangkuang"),
        "detail": p.get("xiangqing"),
        "status": p.get("zhuangtai"),
        "created_at": p.get("addtime"),
    }
    return json.dumps(simple, ensure_ascii=False)

# ---------- 2. 工具箱说明书 ----------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_pets",
            "description": "查询平台上所有宠物的列表，返回每只宠物的 id、名字、类别、性别、状态。适合问“有几只”“都叫什么”这类问题。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_pet_detail",
            "description": "查询某一只宠物的详细信息（年龄、健康状况、详情、状态、登记时间）。当问题里提到具体宠物编号/名字时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "pet_id": {
                        "type": "integer",
                        "description": "宠物的编号 id（整数），例如 3",
                    }
                },
                "required": ["pet_id"],
            },
        },
    },
]

TOOL_FUNCS = {"list_pets": list_pets, "get_pet_detail": get_pet_detail}

def chat(messages):
    body = {
        "model": "deepseek-chat",
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0,
    }
    req = urllib.request.Request(
        DEEPSEEK_URL,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + DEEPSEEK_KEY})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]

def run(question, max_rounds=5):
    """一轮完整对话：模型想调工具就执行，直到它给出文字回答（最多 max_rounds 轮）"""
    print("=" * 60)
    print("问题：", question)
    messages = [
        {"role": "system", "content": "你是一个领养平台的客服助手。涉及平台数据时，必须调用工具查询，不要自己编。"},
        {"role": "user", "content": question},
    ]
    for round_no in range(1, max_rounds + 1):
        msg = chat(messages)
        if not msg.get("tool_calls"):
            print(f"【第 {round_no} 趟】模型直接回答：")
            print(msg.get("content"))
            return
        messages.append(msg)                     # 模型这条带 tool_calls 的消息原样放回历史
        for call in msg["tool_calls"]:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"] or "{}")   # 字符串 JSON → 字典
            print(f"【第 {round_no} 趟】模型要调 {name}，参数 {args}")
            result = TOOL_FUNCS[name](**args)    # 把参数字典解包传进 Python 函数
            print(f"    工具返回：{result[:110]}...")
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result,
            })
    print("（超过最大轮数，停下）")

# ---------- 3. 测试：一个问题该调哪个工具 + 参数怎么传 ----------
run("现在平台上一共有几只宠物？")
run("编号 3 的宠物今年多大？健康状况怎么样？它现在是什么状态？")
