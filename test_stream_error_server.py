# test_stream_error_server.py
# 浏览器实测用：在 8012 端口起一个"假 DeepSeek 断线"的服务，打开 http://127.0.0.1:8012/ 就能看到前端怎么显示 error 事件
# 跑法（在 Git Bash 里）：/e/develop/python/python.exe E:/develop/rag/test_stream_error_server.py
# 测完在这个窗口按 Ctrl+C 关掉
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent))   # 让 import 找到同目录的模块

import agent_v3            # 我们的 Agent 模块
import assistant_api       # 改过的 FastAPI 应用
import uvicorn


def fake_stream_chat(messages):
    """假的 stream_chat：吐 3 片文字后模拟 DeepSeek 断线"""
    yield {"choices": [{"delta": {"content": "已"}}]}       # 第 1 片
    yield {"choices": [{"delta": {"content": "领"}}]}       # 第 2 片
    yield {"choices": [{"delta": {"content": "养"}}]}       # 第 3 片
    raise ConnectionResetError("模拟：DeepSeek 连接中途断开")  # 第 4 步：断线


agent_v3.stream_chat = fake_stream_chat   # 临时替换（只在本进程生效，不影响真的服务）

print("测试服务已启动：用浏览器打开 http://127.0.0.1:8012/ ，随便问一句，看报错气泡")
uvicorn.run(assistant_api.app, host="127.0.0.1", port=8012, log_level="error")
