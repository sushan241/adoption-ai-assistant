# test_stream_error_api.py
# 验证：改完的 /chat/stream 在"DeepSeek 流到一半断线"时，会不会发 error 事件 + 不存半截历史
# 跑法：E:/develop/python/python.exe E:/develop/rag/test_stream_error_api.py
import sys
import pathlib
import threading
import time
import socket
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).parent))   # 让 import 找到同目录的模块

import agent_v3            # 我们的 Agent 模块
import assistant_api       # 刚改过的 FastAPI 应用
import uvicorn


def fake_stream_chat(messages):
    """假的 stream_chat：吐 3 片文字后模拟 DeepSeek 断线（和上一个实验一样）"""
    yield {"choices": [{"delta": {"content": "已"}}]}       # 第 1 片
    yield {"choices": [{"delta": {"content": "领"}}]}       # 第 2 片
    yield {"choices": [{"delta": {"content": "养"}}]}       # 第 3 片
    raise ConnectionResetError("模拟：DeepSeek 连接中途断开")  # 第 4 步：断线


agent_v3.stream_chat = fake_stream_chat   # 临时替换真的 stream_chat（只在本进程生效）

server = uvicorn.Server(uvicorn.Config(assistant_api.app, host="127.0.0.1", port=8012, log_level="error"))
threading.Thread(target=server.run, daemon=True).start()   # 后台线程启动测试服务


def wait_port(port):
    for _ in range(50):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.1)
    return False


wait_port(8012)

# 发一个流式请求（和浏览器发的格式一样）
body = '{"question": "测试断线", "session_id": "err-test"}'.encode("utf-8")
req = urllib.request.Request(
    "http://127.0.0.1:8012/chat/stream",
    data=body,
    headers={"Content-Type": "application/json"},
)

events = []
print("=== 客户端收到的 SSE 事件 ===")
try:
    with urllib.request.urlopen(req, timeout=10) as resp:
        print("HTTP 状态：", resp.status)
        for raw in resp:                              # 一行行读，和浏览器 getReader 一个道理
            line = raw.decode("utf-8").strip()
            if line.startswith("data: "):
                ev = line[6:]
                events.append(ev)
                print("收到：", ev)
        print("流正常结束（没有异常，连接干净关闭）")
except Exception as e:
    print("！！客户端异常：", type(e).__name__, "|", e)

print()
print("事件总数：", len(events))
print("有 token 事件：", sum(1 for e in events if '"token"' in e))
print("有 error 事件：", any('"error"' in e for e in events))
print("有没有 done 事件：", any('"done"' in e for e in events))
print("err-test 有没有被存进历史：", "err-test" in assistant_api.SESSIONS)

server.should_exit = True
time.sleep(0.3)
print("验证结束")
