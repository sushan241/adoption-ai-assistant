# assistant_api.py
# 2026-12-22 作用：工程化第 1 步——用 FastAPI 把 Agent（agent_v3）包成一个 HTTP 接口
#   启动：python -m uvicorn assistant_api:app --app-dir E:/develop/rag --host 127.0.0.1 --port 8000
#   调用：POST http://127.0.0.1:8000/chat   请求体 {"question": "你的问题"}
#   返回：{"answer": "最终回答", "steps": [{"round": 1, "tool": "search_rules", "args": {...}}]}
# 绝不打印密钥

import pathlib
import json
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


class ChatRequest(BaseModel):
    question: str                  # 请求体：{"question": "..."}
    history: list = []             # 可选：之前的对话 [{"role":"user","content":"..."}, ...]；不传就是空列表

class ChatResponse(BaseModel):
    answer: str
    steps: list


@app.get("/health")
def health():
    """健康检查：浏览器/运维来看服务活没活着"""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """核心接口：收问题 → 让 Agent 跑（可能调多个工具）→ 返回回答 + 调用轨迹"""
    return ask_agent(req.question, req.history)

@app.get("/", include_in_schema=False)
def chat_page():
    """浏览器打开 http://127.0.0.1:8000/ 时，返回 static/chat.html 这个网页"""
    return FileResponse(str(STATIC_DIR / "chat.html"))

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """流式接口：回答边生成边发出去（SSE 格式：每条消息是 data: {...} 加两个换行）"""
    def event_gen():
        # 这是一个"生成器"：循环 ask_agent_stream 吐出的事件，来一个包一个发一个
        for ev in ask_agent_stream(req.question, req.history):
            # json.dumps 把事件字典转成 JSON 字符串；\n\n 是 SSE 规定的"一条消息结束"
            yield "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
    # StreamingResponse = 边拿边发的响应；media_type 告诉浏览器这是 SSE 流
    return StreamingResponse(event_gen(), media_type="text/event-stream")

