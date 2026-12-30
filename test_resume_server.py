# test_resume_server.py
# 浏览器实测用：在 8012 端口起一个"假后端"，专门模拟"流到一半断掉 → 点重试 → 续传"
#   问题里带「半截」→ 第一次只发前 8 个 token 就悄悄结束（不发 done）
#                     → 点重试（同一 stream_id + last_event_id）从第 9 个接着发到 done
#   其他问题       → 正常从头发完 token + done
# 跑法：E:/develop/python/python.exe E:/develop/rag/test_resume_server.py
# 然后浏览器打开 http://127.0.0.1:8012/
import json                                                 # json：拼/读 JSON 字符串
import time                                                 # time：sleep 让字慢慢蹦
import pathlib                                              # pathlib：找 chat.html
from fastapi import FastAPI                                 # FastAPI：写接口的框架
from fastapi.responses import FileResponse, StreamingResponse  # 回文件 / 边生成边发
from pydantic import BaseModel                              # 请求体模型
import uvicorn                                              # 监听端口的服务器

BASE = pathlib.Path(__file__).parent                        # E:\develop\rag
import logging                                              # logging：把收到的请求写进日志文件，方便查
logging.basicConfig(filename=str(BASE / "mock_resume.log"), level=logging.INFO,  # 日志写到 mock_resume.log
                    format="%(asctime)s %(message)s", encoding="utf-8")            # 每行带时间
app = FastAPI()                                             # FastAPI 应用
STREAMS = {}                                                # 假后端的"缓冲区"：{stream_id: [事件...]}
counter = {"n": 0}                                          # 计数器：给新流起编号
ANSWER = "已领养。领养流程分申请、审核、回访三步，请耐心等待结果。"  # 固定回答
FIRST_CUT = 8                                               # 第一次连接只发前 8 个 token 就"断"


class Req(BaseModel):                                       # 请求体格式（和真后端一致）
    question: str = ""                                      # 问题
    session_id: str = "default"                             # 会话编号
    stream_id: str = ""                                     # 续传用：流编号
    last_event_id: int = -1                                 # 续传用：收到几号了


@app.get("/")                                               # 浏览器打开 http://127.0.0.1:8012/
def index():
    return FileResponse(str(BASE / "static" / "chat.html"))  # 发真的 chat.html


def sse(i, ev, stream_id):                                  # 把一条事件包成新格式的 SSE
    ev = dict(ev, stream_id=stream_id)                      # 给事件贴上流编号
    return "id: " + str(i) + "\n" + "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"


@app.post("/chat/stream")
def chat_stream(req: Req):
    logging.info(f"收到请求: question={req.question!r} stream_id={req.stream_id!r} last_event_id={req.last_event_id}")  # 记下这次请求带了什么
    if req.stream_id and req.stream_id in STREAMS:          # ---- 续传请求 ----
        stream_id = req.stream_id                           # 用旧流编号
        events = STREAMS[stream_id]                         # 拿旧缓冲区
        start = req.last_event_id + 1                       # 从断点+1 开始
        print(f"[续传] stream_id={stream_id} last_event_id={req.last_event_id} → 从 {start} 号开始发")
        end = len(events)                                   # 续传这次一直发到完
    else:                                                   # ---- 全新请求 ----
        counter["n"] += 1                                   # 计数 +1
        stream_id = "mock" + str(counter["n"])              # 流编号 mock1、mock2…
        events = [{"type": "token", "text": ch} for ch in ANSWER]  # 每个字一条 token 事件
        events.append({"type": "done", "answer": ANSWER, "steps": []})  # 最后加 done
        STREAMS[stream_id] = events                         # 存进缓冲区
        start = 0                                           # 从 0 号开始发
        end = FIRST_CUT if "半截" in req.question else len(events)  # 问"半截"就只发 8 条
        print(f"[新流] stream_id={stream_id} 先发 {end} 条" + ("（然后悄悄断掉）" if end < len(events) else ""))

    def event_gen():                                        # 生成器：一条条发
        for i in range(start, end):                         # 从 start 发到 end-1
            yield sse(i, events[i], stream_id)              # 发第 i 条（带 id 行和流编号）
            time.sleep(0.25)                                # 停 0.25 秒，让字慢慢蹦
    return StreamingResponse(event_gen(), media_type="text/event-stream")


if __name__ == "__main__":
    print("测试服务已启动：浏览器打开 http://127.0.0.1:8012/ ，问「半截」试续传")
    uvicorn.run(app, host="127.0.0.1", port=8012, log_level="warning")
