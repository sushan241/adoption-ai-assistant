# test_resume.py
# 作用：验证 /chat/stream 的"断点续传"——收到 3 条就断开，等 2 秒，
#       再带 stream_id + last_event_id 重连，看能不能从第 4 条接着收完
# 跑法：E:/develop/python/python.exe E:/develop/rag/test_resume.py
# 前提：uvicorn 正在 8000 端口跑着
import json                  # json：Python 字典 ↔ JSON 字符串
import time                  # time：取时间戳 / 等几秒
import urllib.request        # urllib：Python 自带发 HTTP 请求

URL = "http://127.0.0.1:8000/chat/stream"                        # 我们的流式接口
session = "resume-test-" + str(int(time.time()))                 # 每次用新会话，免得历史串了


def post_stream(body, stop_after=None):
    """发一次流式请求；stop_after=N 表示收到 N 条事件后立刻断开（模拟断网）"""
    req = urllib.request.Request(                                # 构造请求
        URL,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),  # 请求体转 JSON 再转字节
        headers={"Content-Type": "application/json"},            # 声明是 JSON
    )
    events = []                                                  # 存 (编号, 事件) 的列表
    cur_id = None                                                # 最近一行 id: N 的编号
    resp = urllib.request.urlopen(req, timeout=60)               # 发请求，拿流式响应
    try:
        for raw in resp:                                         # 一行一行读
            line = raw.decode("utf-8").strip()                   # 字节→文字，去空白
            if line.startswith("id: "):                          # 编号行
                cur_id = int(line[4:])                           # 记下编号
            elif line.startswith("data: "):                      # 数据行
                ev = json.loads(line[6:])                        # JSON → 字典
                events.append((cur_id, ev))                      # 记下（编号, 事件）
                if stop_after and len(events) >= stop_after:     # 到数量了
                    break                                        # 模拟断线：不再读了
    finally:
        resp.close()                                             # 关连接
    return events


# ---- 第 1 段：正常开始，收到 3 条就"断线" ----
q = "请分点详细说明领养一只宠物需要满足哪些条件、流程是什么。"
part1 = post_stream({"question": q, "session_id": session}, stop_after=3)
print("=== 第 1 段（收到 3 条后主动断开）===")
for i, ev in part1:
    print("  id", i, "type", ev["type"], (ev.get("text") or "")[:20])

stream_id = part1[0][1]["stream_id"]                             # 从事件里拿到流编号
last_id = part1[-1][0]                                           # 收到的最后一个编号
print("stream_id =", stream_id, " last_event_id =", last_id)

# ---- 模拟"断开后过一会儿才重试" ----
time.sleep(2)                                                    # 等 2 秒：后台线程应该已经把回答生成完了
print("（等了 2 秒，重新连上）")

# ---- 第 2 段：带着 stream_id + last_event_id 续传 ----
part2 = post_stream({"question": q, "session_id": session,
                     "stream_id": stream_id, "last_event_id": last_id})
print("=== 第 2 段（续传）===")
for i, ev in part2:
    print("  id", i, "type", ev["type"], (ev.get("text") or "")[:20])

# ---- 检查结果 ----
all_events = part1 + part2
ids = [i for i, _ in all_events]
print()
print("编号连续且无重复：", ids == list(range(len(ids))))
print("第 2 段从断点+1 开始：", len(part2) > 0 and part2[0][0] == last_id + 1)
print("收到 done：", any(ev["type"] == "done" for _, ev in all_events))
done_ev = [ev for _, ev in all_events if ev["type"] == "done"]
if done_ev:
    answer = done_ev[0]["answer"]
    tokens = "".join(ev.get("text", "") for _, ev in all_events if ev["type"] == "token")
    print("token 拼起来 == done 的完整回答：", tokens == answer)
    print("完整回答长度：", len(answer))
