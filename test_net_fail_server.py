# test_net_fail_server.py
# 浏览器实测用：在 8012 端口起一个"假后端"，专门模拟三种断网/断流情况
#   问题里带「断线」  → B：吐 3 个字后后端抛异常（模拟 uvicorn 中途挂掉）
#   问题里带「半截」  → C：吐 3 个字后流正常结束，但不发 done 事件（模拟被代理截断）
#   其他问题          → 正常发 token + done（对照组）
# 测完在这个窗口按 Ctrl+C 关掉服务，再在浏览器里随便问一句 → 就是 A（后端没开）
# 跑法（Git Bash）：/e/develop/python/python.exe E:/develop/rag/test_net_fail_server.py
import json                                                 # json：拼/读 JSON 字符串
import time                                                 # time：用来 sleep 制造"一片一片"的效果
import pathlib                                              # pathlib：找 chat.html 的路径
from fastapi import FastAPI                                 # FastAPI：Python 版的"写接口的框架"
from fastapi.responses import FileResponse, StreamingResponse  # FileResponse 回文件；StreamingResponse 边生成边发
from pydantic import BaseModel                              # BaseModel：定义请求体长什么样
import uvicorn                                              # uvicorn：真正监听端口的服务器程序

BASE = pathlib.Path(__file__).parent                        # 本文件所在目录（E:\develop\rag）
app = FastAPI()                                             # 建一个 FastAPI 应用


class Req(BaseModel):                                       # 请求体格式（只取 question 就行）
    question: str = ""                                      # 用户的问题
    session_id: str = "default"                             # 会话编号（这里用不到，但前端会传）


@app.get("/")                                               # 浏览器访问 http://127.0.0.1:8012/ 时
def index():
    return FileResponse(str(BASE / "static" / "chat.html"))  # 把真正的 chat.html 发给浏览器


def sse(event: dict) -> str:                                # 把一条事件包成 SSE 格式
    return "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"  # "data: " + JSON + 两个换行


@app.post("/chat/stream")                                   # 流式接口（和真后端路径一样）
def chat_stream(req: Req):
    def event_gen():                                        # 生成器：一条条 yield 事件
        if "断线" in req.question:                           # ---- B：模拟后端中途挂掉
            for word in ["已", "领", "养"]:                  # 先吐 3 个字
                yield sse({"type": "token", "text": word})  # 发一片 token
                time.sleep(0.3)                             # 停 0.3 秒，让用户看得清
            raise ConnectionResetError("模拟：后端进程中途被杀")  # 然后抛异常（不走 except，连接被硬掐断）
        if "半截" in req.question:                           # ---- C：模拟流被正常关掉但没发 done
            for word in ["已", "领", "养"]:                  # 吐 3 个字
                yield sse({"type": "token", "text": word})  # 发一片 token
                time.sleep(0.3)                             # 停一下
            return                                          # 直接正常结束 → 浏览器收到"流结束"，但没有 done
        # ---- 正常对照组
        answer = "这是测试服务器的正常回答"                     # 固定回答
        for ch in answer:                                   # 一个字一片
            yield sse({"type": "token", "text": ch})        # 发 token
            time.sleep(0.05)                                # 稍微慢一点
        yield sse({"type": "done", "answer": answer, "steps": []})  # 最后发 done
    return StreamingResponse(event_gen(), media_type="text/event-stream")  # 边生成边发


if __name__ == "__main__":                                  # 直接运行本文件时
    print("测试服务已启动：浏览器打开 http://127.0.0.1:8012/")
    print("问「断线」= B，问「半截」= C；测完按 Ctrl+C 关服务，再问一句 = A")
    uvicorn.run(app, host="127.0.0.1", port=8012, log_level="warning")  # 监听 8012
