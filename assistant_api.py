
# assistant_api.py
# 2026-12-22 作用：工程化第 1 步——用 FastAPI 把 Agent（agent_v3）包成一个 HTTP 接口
#   启动：python -m uvicorn assistant_api:app --app-dir E:/develop/rag --host 127.0.0.1 --port 8000
#   调用：POST http://127.0.0.1:8000/chat   请求体 {"question": "你的问题", "session_id": "..."}
#   返回：{"answer": "最终回答", "steps": [{"round": 1, "tool": "search_rules", "args": {...}}]}
# 绝不打印密钥

import pathlib
import json
import logging                                       # 新增：Python 自带的日志模块
import time                                          # 新增：用来取当前时间
from fastapi.responses import FileResponse, StreamingResponse
from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent_v3 import ask_agent, ask_agent_stream     # agent_v3 里的 if __name__ == "__main__" 保证 import 时不跑测试

# docs_url=None：不用 FastAPI 默认的 /docs（它的 JS/CSS 从外网 CDN 加载，国内可能打不开导致白屏）
app = FastAPI(title="流浪动物领养智能助手", version="0.1", docs_url=None)

# 把 static 目录挂成 /static：浏览器可以从本机加载 swagger-ui 的 js/css
STATIC_DIR = pathlib.Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/docs", include_in_schema=False)
def custom_docs():
    """改成本机 static 里的 swagger-ui 文件，国内也能打开接口文档"""
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=app.title + " - 接口文档",
        swagger_js_url="/static/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui.css",
    )


SESSIONS = {}      # 服务端对话历史：{"会话编号": [{"role": "user", "content": "..."}, ...]}
MAX_HISTORY = 10   # 滑动窗口：每个会话最多保留最近 10 条消息（= 5 轮问答）


class ChatRequest(BaseModel):
    question: str                  # 请求体：{"question": "..."}
    session_id: str = "default"    # 会话编号：浏览器传来的标识；老请求不传就用 "default"


class ChatResponse(BaseModel):
    answer: str
    steps: list


@app.get("/health")
def health():
    """健康检查：浏览器/运维来看服务活没活着"""
    return {"status": "ok"}


def save_history(session_id, question, answer):
    """把这一轮问答存进服务端历史，只保留最近 MAX_HISTORY 条（滑动窗口）"""
    history = SESSIONS.get(session_id, [])                     # 取出这个会话的旧历史，没有就是 []
    history.append({"role": "user", "content": question})     # 追加这一轮的用户问题
    history.append({"role": "assistant", "content": answer})  # 追加这一轮的助手回答
    SESSIONS[session_id] = history[-MAX_HISTORY:]              # 切片取最后 10 条，存回字典


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """核心接口：取历史 → 让 Agent 跑 → 存历史 → 返回回答 + 调用轨迹"""
    history = SESSIONS.get(req.session_id, [])                     # 取这个会话之前的对话
    result = ask_agent(req.question, history)                      # 带上历史去问 Agent
    save_history(req.session_id, req.question, result["answer"])   # 存回服务端
    return result


@app.get("/", include_in_schema=False)
def chat_page():
    """浏览器打开 http://127.0.0.1:8000/ 时，返回 static/chat.html 这个网页"""
    return FileResponse(str(STATIC_DIR / "chat.html"))


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """流式接口：回答边生成边发出去（SSE 格式：每条消息是 data: {...} 加两个换行）"""
    def event_gen():
        history = SESSIONS.get(req.session_id, [])              # 取这个会话之前的对话
        answer = ""                                             # 等 done 事件来了再填完整回答
        finished = False                                        # 标记：完整回答是不是已经拿到了
        try:
            for ev in ask_agent_stream(req.question, history):  # 逐条事件产生
                if ev["type"] == "done":                        # 是结束事件
                    answer = ev["answer"]                       # 记下完整回答
                    finished = True                             # 标记：这一轮完整结束了
                yield "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
       
        except Exception as e:                                  # 中途出错了（比如 DeepSeek 断线）
            if isinstance(e, TimeoutError):                     # 第 1 个判断：超时（TimeoutError 是 OSError 的子类，必须先判）
                code = "timeout"                                # 错误码：超时
            elif isinstance(e, (ConnectionError, OSError)):     # 第 2 个判断：连接断了/网络类错误（urllib 的 URLError 也是 OSError）
                code = "upstream_disconnect"                    # 错误码：上游连接断开
            else:                                               # 其他没预料到的错误
                code = "internal"                               # 错误码：内部错误
            logging.error(json.dumps({
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),   # 时间：出错的时刻
                "level": "ERROR",                             # 级别：出错
                "code": code,                                 # 错误码：哪种错（timeout / upstream_disconnect / internal）
                "session_id": req.session_id,                 # 会话编号：是哪个用户在聊
                "message": str(e),                            # 具体错误内容（写的是错误信息，不是用户的问题，保护隐私）
            }, ensure_ascii=False))                           # ensure_ascii=False：中文原样输出，不变成 \uXXXX
            err = {"type": "error", "code": code, "message": "服务出错：" + str(e)}  # 造 error 事件，多了 code 字段

            yield "data: " + json.dumps(err, ensure_ascii=False) + "\n\n"          # 通过流发给前端
        if finished:                                            # 只有完整拿到回答，才存历史
            save_history(req.session_id, req.question, answer)  # 存回服务端历史
    return StreamingResponse(event_gen(), media_type="text/event-stream")
