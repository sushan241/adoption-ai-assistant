# test_stream_error.py
# 实验：模拟 DeepSeek 流到一半断线，看我们的代码会发生什么
# 跑法：E:/develop/python/python.exe E:/develop/rag/test_stream_error.py
import sys
import pathlib
import threading
import time
import socket
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).parent))   # 让 import 能找到同目录的 agent_v3

# ============================================================
# 第 1 部分：直接跑 ask_agent_stream（不经过 HTTP）
# ============================================================
import agent_v3   # 导入我们的 Agent 模块


def fake_stream_chat(messages):
    """假的 stream_chat：先吐 3 片文字，然后抛异常（模拟 DeepSeek 断网）"""
    yield {"choices": [{"delta": {"content": "已"}}]}     # 第 1 片：已
    yield {"choices": [{"delta": {"content": "领"}}]}     # 第 2 片：领
    yield {"choices": [{"delta": {"content": "养"}}]}     # 第 3 片：养
    raise ConnectionResetError("模拟：DeepSeek 连接中途断开")  # 第 4 步：断线


real_stream_chat = agent_v3.stream_chat      # 先记下真的函数
agent_v3.stream_chat = fake_stream_chat      # 临时换成假的（只在本进程生效）

print("=== 第 1 部分：ask_agent_stream 遇到断线 ===")
got = []
try:
    for ev in agent_v3.ask_agent_stream("测试问题"):
        got.append(ev)
        print("收到事件：", ev)
except Exception as e:
    print("！！异常冒出来了：", type(e).__name__, "|", e)
print("一共收到事件数：", len(got))
print("有没有 done 事件：", any(e["type"] == "done" for e in got))

agent_v3.stream_chat = real_stream_chat      # 还原


# ============================================================
# 第 2 部分：经过真正的 HTTP（uvicorn + StreamingResponse），模拟浏览器那一侧看到什么
# ============================================================
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import uvicorn

mini_app = FastAPI()   # 一个迷你测试服务，只放一个会中途炸掉的流式接口


def broken_gen():
    """和 assistant_api 的 event_gen 结构一样：yield 两条，然后抛异常"""
    yield 'data: {"type":"token","text":"已"}\n\n'
    yield 'data: {"type":"token","text":"领"}\n\n'
    raise ConnectionResetError("模拟：DeepSeek 断线")   # 这里炸


@mini_app.post("/broken/stream")
def broken_stream():
    return StreamingResponse(broken_gen(), media_type="text/event-stream")


server = uvicorn.Server(uvicorn.Config(mini_app, host="127.0.0.1", port=8011, log_level="error"))
threading.Thread(target=server.run, daemon=True).start()   # 后台线程里启动服务


def wait_port(port):
    """等端口开始监听（最多等 5 秒）"""
    for _ in range(50):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.1)
    return False


wait_port(8011)
print()
print("=== 第 2 部分：经过 HTTP（模拟浏览器请求一个会中途炸的流）===")
req = urllib.request.Request(
    "http://127.0.0.1:8011/broken/stream",
    data=b"{}",
    headers={"Content-Type": "application/json"},
)
try:
    with urllib.request.urlopen(req, timeout=10) as resp:
        print("HTTP 状态：", resp.status, "| Transfer-Encoding：", resp.headers.get("Transfer-Encoding"))
        while True:
            line = resp.readline()                 # 一行行读，和浏览器 reader.read() 一个道理
            if not line:
                print("流结束了（readline 返回空）")
                break
            text = line.decode("utf-8").strip()
            if text:
                print("客户端收到：", text)
except Exception as e:
    print("！！客户端异常：", type(e).__name__, "|", e)

server.should_exit = True
time.sleep(0.3)
print()
print("实验结束")
