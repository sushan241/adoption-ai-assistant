# agent_v3.py
# 2026-12-22 作用：Agent 第 3 站——把 RAG 规则问答也包成一个工具（三工具「领养智能助手」原型）
#   工具 1：list_pets()            查所有宠物（毕设接口，无参）
#   工具 2：get_pet_detail(pet_id) 查某只宠物详情（毕设接口，带参）
#   工具 3：search_rules(query)    查平台规则资料（RAG：hybrid α=0.5 检索前 3 块，带参）
#   模型自己判断：问数据→工具 1/2，问规则→工具 3，混合问题→连着调多个工具
# 绝不打印密钥

import json
import math
import pathlib
import re
import urllib.error
import urllib.request

KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
key_text = KEY_FILE.read_text(encoding="utf-8", errors="replace")
DEEPSEEK_KEY = re.search(r"sk-[A-Za-z0-9_\-]+", key_text).group(0)
lines = [l.strip() for l in key_text.splitlines()]
idx = [i for i, l in enumerate(lines) if l.lower().startswith("siliconflow")][0]
SF_KEY, SF_URL = lines[idx + 1], lines[idx + 2]
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
BASE_API = "http://localhost:8080/ssm73037u63"

# ================= 准备工作：加载 18 块规则资料并算好向量 =================
BASE = pathlib.Path(r"E:\develop\rag")
files = sorted(list((BASE / "docs").glob("*.txt")) + list((BASE / "extra_docs").glob("*.txt")),
               key=lambda p: p.name)
chunks = []
for f in files:
    for para in f.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if para:
            chunks.append((f.name, para))

def bigrams(s):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}

def bigram_score(q, t):
    qb, tb = bigrams(q), bigrams(t)
    return len(qb & tb) / len(qb) if qb and tb else 0.0

def embed(text):
    body = json.dumps({"model": "BAAI/bge-m3", "input": text}).encode("utf-8")
    req = urllib.request.Request(
        SF_URL + "/embeddings", data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + SF_KEY})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))["data"][0]["embedding"]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

chunk_vecs = [embed(t) for _, t in chunks]

# ================= 三个工具函数 =================
def list_pets():
    with urllib.request.urlopen(BASE_API + "/chongwulingyang/list", timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    simple = [{
        "id": p.get("id"), "name": p.get("chongwumingcheng"),
        "category": p.get("chongwuleibie"), "gender": p.get("chongwuxingbie"),
        "status": p.get("zhuangtai"),
    } for p in data["data"]["list"]]
    return json.dumps({"total": len(simple), "pets": simple}, ensure_ascii=False)

def get_pet_detail(pet_id):
    try:
        with urllib.request.urlopen(f"{BASE_API}/chongwulingyang/detail/{pet_id}", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # 毕设接口对不存在的 id 会返回 HTTP 500；这里把它翻译成人话
        if e.code in (404, 500):
            return json.dumps({"error": f"没有找到编号为 {pet_id} 的宠物（后端返回 HTTP {e.code}）"},
                              ensure_ascii=False)
        raise
    p = data.get("data") or {}
    if not p:
        return json.dumps({"error": f"没有找到编号为 {pet_id} 的宠物"}, ensure_ascii=False)
    simple = {
        "id": p.get("id"), "name": p.get("chongwumingcheng"),
        "category": p.get("chongwuleibie"), "gender": p.get("chongwuxingbie"),
        "age": p.get("nianling"), "health": p.get("shentizhuangkuang"),
        "detail": p.get("xiangqing"), "status": p.get("zhuangtai"),
        "created_at": p.get("addtime"),
    }
    return json.dumps(simple, ensure_ascii=False)

def search_rules(query):
    """RAG 检索：hybrid α=0.5（0.5 余弦 + 0.5 bigram），返回最相关的 3 块资料"""
    qv = embed(query)
    scored = []
    for (name, para), vec in zip(chunks, chunk_vecs):
        combo = 0.5 * cosine(qv, vec) + 0.5 * bigram_score(query, para)
        scored.append((combo, name, para))
    scored.sort(key=lambda x: x[0], reverse=True)
    out = []
    for i, (s, name, para) in enumerate(scored[:3], 1):
        out.append(f"[资料第{i}块，来自 {name}]\n{para}")
    return "\n\n".join(out)

# ================= 工具箱说明书 =================
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_pets",
            "description": "查询平台上所有宠物的列表，返回每只宠物的 id、名字、类别、性别、状态。适合“有几只”“都叫什么”这类问题。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_pet_detail",
            "description": "查询某一只宠物的详细信息（年龄、健康状况、详情、状态、登记时间）。问题里提到具体宠物编号时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "pet_id": {"type": "integer", "description": "宠物的编号 id（整数），例如 3"}
                },
                "required": ["pet_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_rules",
            "description": "查询平台的业务规则资料（领养申请、审核、防重复、动物喂养、物资捐赠、动物寻找、社区论坛、私聊收藏、系统管理等规则）。回答“能不能/怎么算/为什么”这类规则问题时必须使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要查询规则的问题，用一句完整的话描述，例如“被驳回的申请还能重新提交吗”"}
                },
                "required": ["query"],
            },
        },
    },
]

TOOL_FUNCS = {"list_pets": list_pets, "get_pet_detail": get_pet_detail, "search_rules": search_rules}

SYSTEM_PROMPT = """你是“流浪动物领养平台”的智能客服助手。
- 涉及平台数据（宠物列表、某只宠物的详情）时，必须调用对应工具查询，不要自己编。
- 涉及平台规则（领养、审核、驳回、防重复、喂养、捐赠、寻主、论坛、私聊、收藏等）时，必须调用 search_rules 查询资料；回答时在末尾注明“依据资料第几块”。
- 不要编造资料里没有的内容。"""

def chat(messages):
    body = {
        "model": "deepseek-chat", "messages": messages,
        "tools": TOOLS, "tool_choice": "auto", "temperature": 0,
    }
    req = urllib.request.Request(
        DEEPSEEK_URL,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + DEEPSEEK_KEY})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]

def safe_call_tool(name, raw_args):
    """执行一次工具调用；不管发生什么错，都变成一条 {"error": ...} 字符串返回，绝不崩溃"""
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError:
        return {}, json.dumps({"error": f"参数不是合法 JSON：{raw_args}"}, ensure_ascii=False)
    if name not in TOOL_FUNCS:
        return args, json.dumps({"error": f"不存在名为 {name} 的工具"}, ensure_ascii=False)
    try:
        return args, TOOL_FUNCS[name](**args)
    except Exception as e:
        return args, json.dumps({"error": f"工具 {name} 执行失败：{type(e).__name__}: {str(e)[:80]}"},
                                ensure_ascii=False)

def ask_agent(question, history=None, max_rounds=6):
    """核心入口：给一个问题，返回 {"answer": 最终回答, "steps": [调用过的工具和参数]}"""
    steps = []
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})
    for round_no in range(1, max_rounds + 1):
        msg = chat(messages)
        if not msg.get("tool_calls"):
            return {"answer": msg.get("content") or "", "steps": steps}
        messages.append(msg)
        for call in msg["tool_calls"]:
            name = call["function"]["name"]
            args, result = safe_call_tool(name, call["function"]["arguments"])
            steps.append({"round": round_no, "tool": name, "args": args})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return {"answer": "（超过最大轮数，停下）", "steps": steps}


def stream_chat(messages):
    """流式版 chat：DeepSeek 每来一片就 yield 一片（核心就多了 stream: True 和逐行读）"""
    body = {
        "model": "deepseek-chat", "messages": messages,
        "tools": TOOLS, "tool_choice": "auto", "temperature": 0,
        "stream": True,          # ★ 关键：要求流式，DeepSeek 才"到一点发一点"
    }
    req = urllib.request.Request(                                  # 构造 HTTP 请求
        DEEPSEEK_URL,                                              # 接口地址
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"), # 请求体转成字节
        headers={"Content-Type": "application/json",               # 请求体是 JSON
                 "Authorization": "Bearer " + DEEPSEEK_KEY})       # 带上 key
    with urllib.request.urlopen(req, timeout=60) as resp:          # 发请求
        for raw in resp:                                           # 一行一行地读（流式必须逐行）
            line = raw.decode("utf-8").strip()                     # 字节→字符串，去空白
            if not line.startswith("data: "):                      # 只要 data: 开头的行
                continue                                           # 空行等直接跳过
            payload = line[6:]                                     # 去掉 "data: "
            if payload == "[DONE]":                                # 结束标记
                break                                              # 停止读取
            yield json.loads(payload)                              # 把这一片 JSON 交给调用者

def ask_agent_stream(question, history=None, max_rounds=6):
    """流式版 ask_agent：边跑边 yield 三种事件
      {"type": "token", "text": "..."}                        模型说出的几个字
      {"type": "step", "round": 1, "tool": "...", "args": {}}  调用了某个工具
      {"type": "done", "answer": "完整回答", "steps": [...]}   全部结束
    """
    steps = []                                    # 记录调过哪些工具（和旧版一样）
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]   # 系统提示
    if history:                                   # 多轮：有历史就拼进来
        messages.extend(history)                  # extend = 把列表里的元素逐个追加
    messages.append({"role": "user", "content": question})      # 本次问题
    for round_no in range(1, max_rounds + 1):     # 最多跑几趟
        content = ""                              # 这一趟的文字（一片片拼）
        tool_calls = {}                           # 这一趟的工具调用：{序号: {"id","name","arguments"}}
        for chunk in stream_chat(messages):       # 逐片读取这一趟
            delta = chunk["choices"][0]["delta"]  # delta = 这一片新增的内容
            if delta.get("content"):              # 如果是文字
                content += delta["content"]       # 拼进完整文字
                yield {"type": "token", "text": delta["content"]}   # 立刻转发给前端
            for tc in delta.get("tool_calls") or []:   # 如果是工具调用碎片（可能多个）
                slot = tool_calls.setdefault(tc["index"], {"id": "", "name": "", "arguments": ""})
                # setdefault：该序号第一次出现就建空槽，之后都拿到同一个槽
                if tc.get("id"):                  # 第一片带 id
                    slot["id"] = tc["id"]         # 记下（调用和回传结果要靠它配对）
                fn = tc.get("function") or {}     # 碎片里的 function 部分
                if fn.get("name"):                # 工具名一般第一片就给全
                    slot["name"] += fn["name"]    # 拼上
                if fn.get("arguments"):           # 参数是分片给的
                    slot["arguments"] += fn["arguments"]   # 一片片拼成完整 JSON 字符串
        if not tool_calls:                        # 这一趟没有工具调用 → 是最终回答
            yield {"type": "done", "answer": content, "steps": steps}   # 发结束事件
            return                                # 函数结束
        calls = [tool_calls[i] for i in sorted(tool_calls)]   # 按序号排好，取出所有调用
        messages.append({                         # 把这趟"模型要调工具"记进对话（下一趟要带上）
            "role": "assistant", "content": None, # 模型没说话，只有工具调用
            "tool_calls": [{"id": c["id"], "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]}}
                           for c in calls],
        })
        for c in calls:                           # 逐个执行工具
            args, result = safe_call_tool(c["name"], c["arguments"])   # 复用原有的安全调用
            steps.append({"round": round_no, "tool": c["name"], "args": args})  # 记轨迹
            yield {"type": "step", "round": round_no, "tool": c["name"], "args": args}  # 通知前端
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
            # 把工具结果塞回对话
    yield {"type": "done", "answer": "（超过最大轮数，停下）", "steps": steps}  # 跑满轮数兜底

def run(question, max_rounds=6):
    """命令行演示版：把过程打印出来"""
    print("=" * 60)
    print("问题：", question)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    for round_no in range(1, max_rounds + 1):
        msg = chat(messages)
        if not msg.get("tool_calls"):
            print(f"【第 {round_no} 趟】最终回答：")
            print(msg.get("content"))
            return
        messages.append(msg)
        for call in msg["tool_calls"]:
            name = call["function"]["name"]
            args, result = safe_call_tool(name, call["function"]["arguments"])
            print(f"【第 {round_no} 趟】模型要调 {name}，参数 {args}")
            print(f"    工具返回：{result[:100].replace(chr(10), ' / ')}...")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    print("（超过最大轮数，停下）")

# ================= 测试（被 import 时不会执行） =================
if __name__ == "__main__":
    run("上次申请被驳回了，我还能重新申请吗？")          # 应该走 search_rules
    run("平台上一共有几只宠物？")                        # 应该走 list_pets
    run("编号 2 的宠物现在什么状态？另外如果它已经是已领养，别人还能再申请它吗？")  # 可能连调两个工具
