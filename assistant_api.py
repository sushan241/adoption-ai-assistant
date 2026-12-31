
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
import threading                                     # 新增：后台线程——让生成不依赖客户端连接
import uuid                                          # 新增：给每条"流"起个编号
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
STREAMS = {}       # 新增：所有"流"的缓冲区 {"流编号": {"events": [...], "finished": False, "cond": Condition}}
STREAM_TTL = 300   # 新增：已结束的流在内存里保留多少秒（300 秒 = 5 分钟），过期就清理
MAX_STREAMS = 100  # 新增：STREAMS 最多保留多少条流，超过就淘汰最老的已结束流
class ChatRequest(BaseModel):
    question: str                  # 请求体：{"question": "..."}
    session_id: str = "default"    # 会话编号：浏览器传来的标识；老请求不传就用 "default"
    stream_id: str = ""            # 新增：续传时传上次的流编号；第一次发空字符串
    last_event_id: int = -1        # 新增：续传时传已经收到的最后一个事件编号；第一次发 -1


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


def _classify_error(e):
    """把异常分成三类，返回错误码"""
    if isinstance(e, TimeoutError):                         # 超时（TimeoutError 是 OSError 的子类，必须先判）
        return "timeout"                                    # 错误码：超时
    elif isinstance(e, (ConnectionError, OSError)):         # 连接断了/网络类错误（urllib 的 URLError 也是 OSError）
        return "upstream_disconnect"                        # 错误码：上游连接断开
    else:                                                   # 其他没预料到的错误
        return "internal"                                   # 错误码：内部错误


def _run_generation(stream_id, question, history, session_id):
    """在后台线程里把整轮回答生成完，事件一条一条追加进 STREAMS[stream_id]["events"]"""
    stream = STREAMS[stream_id]                             # 取出这条流的"缓冲区"
    answer = ""                                             # 完整回答（等 done 事件来了再填）
    finished = False                                        # 这一轮有没有正常拿到 done
    try:
        for ev in ask_agent_stream(question, history):      # 逐条事件产生（和以前一样）
            if ev["type"] == "done":                        # 是结束事件
                answer = ev["answer"]                       # 记下完整回答
                finished = True                             # 标记：正常拿到了
            with stream["cond"]:                            # 加锁：同一时间只让一个线程碰 events 列表
                stream["events"].append(ev)                 # 把事件放进缓冲区
                stream["cond"].notify_all()                 # 叫醒所有在等新事件的"读流者"
    except Exception as e:                                  # 生成中途出错了（比如 DeepSeek 断线）
        code = _classify_error(e)                           # 先分类得到错误码
        logging.error(json.dumps({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),     # 时间
            "level": "ERROR",                               # 级别
            "code": code,                                   # 错误码
            "session_id": session_id,                       # 会话编号
            "message": str(e),                              # 错误内容（不写用户问题，保护隐私）
        }, ensure_ascii=False))                             # 中文原样输出
        err = {"type": "error", "code": code, "message": "服务出错：" + str(e)}
        with stream["cond"]:                                # 加锁
            stream["events"].append(err)                    # 把 error 事件也放进缓冲区（续传的人也能看到）
            stream["cond"].notify_all()                     # 叫醒等待的人
    if finished:                                            # 只有完整拿到回答才存历史（只存一次：生成只跑一次）
        save_history(session_id, question, answer)          # 存回服务端历史
   
    with stream["cond"]:                                    # 加锁
        stream["finished_at"] = time.time()                 # 新增：记下结束时刻（1970 年起到现在的秒数，浮点数，方便相减）
        stream["finished"] = True                           # 标记：这条流生成结束了（成功或出错都算）
        stream["cond"].notify_all()                         # 叫醒等待的人：不会再有新事件了



def _cleanup_streams():
    """清理 STREAMS：先删「已结束且放了超过 TTL」的流；删完还超上限，再淘汰最老的已结束流"""
    now = time.time()                                       # 现在的时刻（epoch 秒）
    for sid in list(STREAMS.keys()):                        # 复制一份编号名单再遍历（边遍历边删字典才不报错）
        s = STREAMS[sid]                                    # 取出这条流
        if s["finished"] and now - s["finished_at"] > STREAM_TTL:  # 已结束 且 结束到现在超过 TTL 秒
            del STREAMS[sid]                                # 从字典里删掉（内存释放）
    if len(STREAMS) > MAX_STREAMS:                          # 清理过期后还是超过上限
        finished_ids = [sid for sid in STREAMS if STREAMS[sid]["finished"]]  # 只挑已结束的（没结束的不能删）
        finished_ids.sort(key=lambda sid: STREAMS[sid]["finished_at"])       # 按结束时间从旧到新排
        for sid in finished_ids:                            # 从最老的开始删
            if len(STREAMS) <= MAX_STREAMS:                 # 已经降到上限以内
                break                                       # 停手
            del STREAMS[sid]                                # 删掉这条

@app.post("/chat/stream")            
def chat_stream(req: ChatRequest):
    """流式接口：每条 SSE 消息带编号 id: N；断线重试带 stream_id + last_event_id 从断点接着发"""
    if req.stream_id and req.stream_id in STREAMS:          # 续传：带了流编号，而且这条流还在内存里
        stream_id = req.stream_id                           # 用旧流的编号
        stream = STREAMS[stream_id]                         # 拿到旧流的缓冲区
        start = req.last_event_id + 1                       # 从"已经收到的最后一个编号"的下一条开始发
    else:                                                   # 全新的一轮
        _cleanup_streams()                                  # 新增：每次新开流前，顺手清理一次（懒清理，不用额外定时器）
        stream_id = uuid.uuid4().hex[:8]                    # 随机生成 8 位流编号
        stream = {"events": [], "finished": False, "finished_at": None, "cond": threading.Condition()}  # 新缓冲区 + 锁 + 结束时间（还没结束先 None）
        STREAMS[stream_id] = stream                         # 存进全局字典，续传时才找得到
        history = SESSIONS.get(req.session_id, [])          # 取这个会话之前的对话（此刻拍个快照）
        t = threading.Thread(target=_run_generation,        # 新建后台线程，专门跑生成
                             args=(stream_id, req.question, history, req.session_id),
                             daemon=True)                   # daemon=True：随主进程一起结束
        t.start()                                           # 启动线程（不等它，立刻往下走）
        start = 0                                           # 新流从第 0 号开始发

    def event_gen():
        i = start                                           # 下一个要发的事件编号
        while True:                                         # 一直循环到流结束
            with stream["cond"]:                            # 加锁
                while i >= len(stream["events"]) and not stream["finished"]:
                    stream["cond"].wait(timeout=0.1)        # 还没生成到 i 号 → 等 0.1 秒再来看（生成线程会 notify）
            if i < len(stream["events"]):                   # 缓冲区里有第 i 号事件了
                ev = dict(stream["events"][i], stream_id=stream_id)  # 复制一份并贴上流编号
                yield "id: " + str(i) + "\n" + "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
                i += 1                                      # 下一条
            else:                                           # 没有第 i 号了（且流已结束）
                break                                       # 结束这条连接

    return StreamingResponse(event_gen(), media_type="text/event-stream")