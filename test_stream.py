# test_stream.py
# 作用：单独验证 DeepSeek 的"流式返回"——字是一个一个到达的，还是一次性到达的
# 用法：E:/develop/python/python.exe E:/develop/rag/test_stream.py
# 绝不打印密钥

import json                  # json：Python 字典 ↔ JSON 字符串 互转
import pathlib               # pathlib：处理文件路径
import re                    # re：正则，用来从文本里找 key
import time                  # time：用来记录每个字到达的时刻
import urllib.request        # Python 自带发 HTTP 请求的工具

# ---- 1. 从 APIKey.txt 读出 DeepSeek 的 key（只读不用打印）----
KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")           # 指向 key 文件
key_text = KEY_FILE.read_text(encoding="utf-8", errors="replace")  # 读出整个文件内容
DEEPSEEK_KEY = re.search(r"sk-[A-Za-z0-9_\-]+", key_text).group(0) # 找到 sk- 开头那串，group(0)=完整匹配
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"         # DeepSeek 聊天接口地址

# ---- 2. 组装请求体：关键就是 "stream": True ----
body = {
    "model": "deepseek-chat",   # 用哪个模型
    "messages": [{"role": "user", "content": "用三句话介绍一下什么是 RAG"}],  # 问的问题
    "stream": True,             # ★ 关键：要求"流式"返回，字到一点回一点
}
req = urllib.request.Request(                                # 构造一个 HTTP 请求对象
    DEEPSEEK_URL,                                            # 发给哪个地址
    data=json.dumps(body).encode("utf-8"),                   # 请求体：字典 → JSON 字符串 → 字节
    headers={"Content-Type": "application/json",             # 告诉对方：请求体是 JSON
             "Authorization": "Bearer " + DEEPSEEK_KEY},     # 身份凭证：Bearer + key
)

# ---- 3. 一行一行读响应，打印每片字和它的到达时刻 ----
t0 = time.time()                                          # 记下开始时间（秒）
with urllib.request.urlopen(req, timeout=60) as resp:     # 发请求拿响应；with 结束时自动关连接
    for raw in resp:                                      # 流式响应可以一行一行地读！每行是 bytes
        line = raw.decode("utf-8").strip()                # 字节 → 字符串，去掉首尾空白
        if not line.startswith("data: "):                 # SSE 的行要么是空行，要么以 "data: " 开头
            continue                                      # 不是 data 行就跳过
        payload = line[6:]                                # 去掉开头 6 个字符 "data: "
        if payload == "[DONE]":                           # 最后一行是 [DONE]，表示说完了
            break                                         # 跳出循环
        chunk = json.loads(payload)                       # JSON 字符串 → 字典
        delta = chunk["choices"][0]["delta"]              # delta = 这次新到的一小片
        text = delta.get("content") or ""                 # 可能没有 content（开头的角色片/结束片），有才取
        if text:                                          # 有字才打印
            print(f"{time.time() - t0:5.2f}s  {text!r}")  # 打印：距开始几秒 + 这一片文字（repr 显示引号）
print("\n全部结束")
