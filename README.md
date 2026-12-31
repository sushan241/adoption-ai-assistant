# 流浪动物领养智能助手（RAG + Agent）

一个基于「流浪动物线上救助平台」（SSM 毕设项目）的智能问答助手：**规则问题走 RAG 检索 + DeepSeek 回答，数据问题调平台的真实接口**，模型自己决定用哪个工具，回答附带资料出处。

## 它能做什么（示例）

| 你问 | 它做什么 | 回答节选 |
|---|---|---|
| 上次申请被驳回了，我还能重新申请吗？ | 调 `search_rules`（RAG） | 可以。已经被驳回的申请不算重复……依据资料第1块、第2块、第3块 |
| 平台上一共有几只宠物？ | 调 `list_pets`（毕设接口） | 共 7 只，编号 1–7，均为「已领养」 |
| 编号 1 的宠物现在什么状态？如果它已领养，别人还能再申请吗？ | **同时调** `get_pet_detail` + `search_rules` | 已领养；不能再申请（前台不显示按钮 + 后端拦截） |
| 编号 999 的宠物详情？ | `get_pet_detail` 报错 | 没有找到编号为 999 的宠物（后端返回 HTTP 500），可能这个编号不存在 |
| （Tomcat 关着）有几只宠物？ | 工具失败但**不崩溃** | 宠物列表查询工具暂时连接不上，请稍后再试 |

## 架构（一张图）

```
              浏览器 / 调用方
                   │  POST /chat 或 /chat/stream（SSE 流式；请求体带 session_id）
                   ▼
        ┌─────────────────────┐
        │  FastAPI (uvicorn)  │   assistant_api.py   :8000
        │  GET /health        │   自动文档 /docs（静态 swagger-ui，本机加载）
        │  POST /chat         │
        │  POST /chat/stream  │   SSE：每条 `id: N` + `data: ...`（token/step/done/error）
        │  SESSIONS 会话历史   │   {session_id: 最近 10 条消息}（滑动窗口，内存字典）
        │  STREAMS 流缓冲区    │   {stream_id: {events, finished, finished_at}}，后台线程生成；断线重试可续传；TTL 300s / 上限 100（懒清理）
        └─────────┬───────────┘
                  ▼
        ┌─────────────────────┐
        │  Agent 多步循环       │   agent_v3.py  ask_agent()
        │  （最多 6 轮）        │
        └─────────┬───────────┘
                  │ 第 1 趟：问题 + 3 个工具说明书
                  ▼
        ┌─────────────────────┐
        │   DeepSeek API      │   deepseek-chat · function calling
        └─────────┬───────────┘
                  │ 返回 tool_calls（调谁、什么参数）
                  ▼
        ┌───────────────────────────────┐
        │ safe_call_tool 执行工具         │
        │  ① list_pets()                 │──► GET /ssm73037u63/chongwulingyang/list
        │  ② get_pet_detail(pet_id)      │──► GET /ssm73037u63/chongwulingyang/detail/{id}
        │  ③ search_rules(query)         │──► 18 块规则资料 embedding（bge-m3）
        │                                │    hybrid α=0.5：0.5 余弦 + 0.5 bigram → top3
        └─────────┬─────────────────────┘
                  │ 工具结果（出错时是 {"error": "..."}）作为 role=tool 消息
                  ▼
        第 2 趟 → DeepSeek → 最终回答（+ 注明依据资料第几块）
                  │
                  ▼
        {"answer": "...", "steps": [{"round":1,"tool":"...","args":{...}}]}
```

## 目录

```
E:\develop\rag\
├─ assistant_api.py        FastAPI 接口（/health、/chat、/chat/stream、/docs）
├─ test_stream.py          单独验证 DeepSeek 流式返回（打印每片文字和时间戳）
├─ test_resume.py          验证断点续传：收 3 条就断开 → 带 stream_id + last_event_id 从断点收完
├─ test_resume_server.py   8012 模拟服务器：问「半截」→ 8 个字后悄悄断流 → 重试续传（浏览器实测用）
├─ test_cleanup.py         验证 STREAMS 清理：过期删 / 未过期留 / 未结束不删 / 超上限淘汰最老
├─ agent_v3.py             Agent 核心（3 个工具 + 多步循环 + safe_call_tool 错误处理）
├─ agent_v1.py / agent_v2.py  教学用：单工具 / 双工具版
├─ rag_v1.py / rag_v2.py   RAG 检索版（v1 纯余弦 / v2 hybrid α=0.5）
├─ docs\                   3 篇共 6 块规则资料（领养申请、审核、防重复）
├─ extra_docs\             6 篇共 12 块同领域干扰资料（喂养、捐赠、寻主、论坛、私聊收藏、系统管理）
├─ static\                 聊天网页 chat.html + 本机 swagger-ui 文件（给 /docs 用）
├─ eval_*.py, hybrid_demo.py, query_rewrite_demo.py, multi_query_demo.py
│                          评测与实验脚本（含各自 *_result.txt 结果）
├─ README.md               本文件
└─ （密钥不在仓内：E:\develop\APIKey\APIKey.txt 的 siliconflow 段 + deepseek）
```

## 技术栈

- Python 3.14（标准库 urllib + math 手写余弦；无 Agent 框架）
- DeepSeek `deepseek-chat`（OpenAI 兼容 chat/completions，function calling）
- SiliconFlow `BAAI/bge-m3`（文本 → 1024 维 embedding）
- FastAPI + uvicorn（Web 接口 + 自动文档）
- 数据来源：SSM 毕设平台（Tomcat :8080，MySQL :33061）

## 如何运行

1. **启动毕设后端**：MySQL(33061) + Tomcat(8080)，确认  
   `http://localhost:8080/ssm73037u63/chongwulingyang/list` 返回 200。
2. **准备密钥**：`E:\develop\APIKey\APIKey.txt` 中要有 DeepSeek 密钥和
   ```
   siliconflow:
   <你的密钥>
   https://api.siliconflow.cn/v1
   ```
3. **安装依赖**：`python -m pip install fastapi uvicorn`
4. **启动 API**（在 `E:\develop\rag`）：
   ```
   python -m uvicorn assistant_api:app --app-dir E:/develop/rag --host 127.0.0.1 --port 8000
   ```
5. 浏览器打开 **http://127.0.0.1:8000/docs** → `POST /chat` → Try it out →
   ```json
   {"question": "平台上一共有几只宠物？"}
   ```
   → Execute。

6. **网页聊天界面**：浏览器打开 **http://127.0.0.1:8000/**，输入问题或点快捷提问按钮即可对话（页面在 `static/chat.html`，回答**流式逐字显示**，下方显示调用了哪些工具）。
命令行直接测 Agent（不经过 API）：

```
python agent_v3.py
```

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | `{"status": "ok"}` |
| POST | `/chat` | 请求 `{"question": "...", "session_id": "..."}`（`session_id` 可选，不传按 `"default"`）；后端从 `SESSIONS` 取该会话历史、答完写回并只保留最近 10 条；响应 `{"answer": "...", "steps": [...]}` |
| POST | `/chat/stream` | 请求体同上，另有两个**可选**字段：`stream_id`、`last_event_id`（续传用；首次不传）。返回 SSE 流：每条消息 = `id: N` 一行 + `data: {...}` 一行 + 空行，事件 `type` 为 `token`（几个字）/ `step`（调用了工具）/ `done`（完整 answer + steps）/ `error`（`code` + `message`，流中途出错时发，轮次不写历史），每条事件都带 `stream_id`。**生成在后台线程进行**并写入内存缓冲区 `STREAMS`；断线后带 `stream_id` + `last_event_id` 重新 POST，会从编号 `last_event_id + 1` 开始接着发（已生成的直接补发，未生成的继续等） |
| GET | `/docs` | Swagger UI（js/css 从本机 `/static` 加载，不依赖外网 CDN） |
| GET | `/` | 网页聊天界面 `static/chat.html`（不在自动文档中显示） |

## 三个工具

| 工具 | 参数 | 实际动作 |
|---|---|---|
| `list_pets` | 无 | GET `/chongwulingyang/list`，返回 id/名字/类别/性别/状态 |
| `get_pet_detail` | `pet_id: integer` | GET `/chongwulingyang/detail/{id}`，返回年龄/健康/详情/状态/登记时间；404/500 翻译成“没有找到” |
| `search_rules` | `query: string` | 18 块规则资料 hybrid 检索：`0.5×余弦 + 0.5×bigram` → 取前 3 块原文 |

## 评测结果（自建评测集，18 块资料库）

| 检索方案 | 原话式 20 题 hit@3 | 大白话 20 题 hit@3 | 大白话 hit@1 |
|---|---|---|---|
| bigram 字面（v0） | 95% | 40% | 20% |
| embedding 余弦（v1） | 100% | 85% | 60% |
| hybrid α=0.5（v2，采用） | 100% | **95%** | 55% |
| 只用改写问句检索 | — | 80% | 45% |
| multi-query max | — | 90% | 45% |

> 注：小样本（20 题、18 块、干扰资料 12 块），调参（α=0.5）是在同一评测集上选的，存在过拟合风险；随机基线 hit@3 ≈ 3/18 ≈ 17%。

## 已知限制（诚实清单）

- **会话历史存在内存字典**：`SESSIONS` 是进程内字典——重启 uvicorn 全丢、多 worker 各存各的、永不清理（没有过期时间）；`session_id` 由前端生成存 `localStorage`（JS 可读，未用 HttpOnly Cookie）；滑动窗口按“消息条数 10 条”截而不是按 token；只存问答文本、不含工具调用记录（模型有时会凭历史猜而不调工具）。
- **无鉴权/无限流**：接口只监听 127.0.0.1，但没有用户认证和调用频率限制。
- **无重试/超时兜底**：embedding 接口偶发 HTTP 400 时本次请求会变成工具错误（不崩溃但不自动重试）。
- **每次启动重新 embed**：18 块资料每次启动都调 bge-m3；数据大时应缓存/入库。
- **流式已支持断点续传，但缓冲区在内存里**：`/chat/stream` 生成在后台线程跑、事件存 `STREAMS`（`{stream_id: {events, finished, finished_at}}`），每条 SSE 带 `id: N` 编号；前端记住 `currentStreamId` + `lastEventId`，断流（静默截断或 `reader.read()` 抛错）后点“重试”会带着它们重发，后端从 `last_event_id + 1` 接着发。**清理**：每条流结束（成功或出错）时记下 `finished_at`；每次新开流前顺手调用 `_cleanup_streams()`（懒清理）——①删掉“已结束且结束超过 `STREAM_TTL` = 300 秒”的流 ②还超过 `MAX_STREAMS` = 100 条时，按结束时间从老到新淘汰已结束的流（没结束的不删）。**局限**：`STREAMS` 是内存字典——重启 uvicorn 全丢、多 worker 各存各的；清理只在有人新开流时触发（很久没人问就不清）；已结束超过 5 分钟的流再续传会续不上、被当成新问题重跑；续传仅对“网络断”有意义，后端 `error` 事件表示这条流已结束，重试会开新流；重试会先删掉旧气泡，新气泡从已收到的前半截文字开始接着拼（showError()/ask() 多传一个 resumeText），done 到达时完整 answer 与拼出的一致、不再跳变；`id:` 是手写在请求体里模拟的（我们的前端用 `fetch` 而不是浏览器自带 `EventSource`，不会自动发 `Last-Event-ID` 请求头）。
- **流式仍无自动重连**：中途出错已能优雅处理——后端捕获异常发 `error` 事件（`code` 为 `timeout` / `upstream_disconnect` / `internal`）、不存半截历史、记一行 JSON 日志；前端在同一气泡显示红字并可点“重试”重发。前端也做了兜底：收到 `done` 或 `error` 才算本轮“有结局”，流被静默截断（没收到 `done`）会提示“连接中断，回答不完整”；`fetch` / `reader.read()` 抛错（后端没开、连接断开）也统一走 `showError()` 红字 + 重试按钮。工具轮等待期间前端还没有进度提示。
- **评测集小**：20 题、单资料库。
- **规则资料是手工整理**：与毕设代码一致，但代码改了资料不会自动更新。

## 后续可以做的

- 流式升级：工具轮进度事件；经 nginx 部署时关闭代理缓冲；`STREAMS`/`SESSIONS` 改存 Redis 带过期时间
- 多轮对话升级：`SESSIONS` 改存 Redis/数据库 + 过期清理；`session_id` 改后端 HttpOnly Cookie；滑动窗口改按 token 或旧对话摘要压缩 + 保留工具调用记录
- 接口超时 + 指数退避重试；embedding 结果缓存
- 用 BM25 替代手写 bigram；引入向量库（Chroma/FAISS）
- 扩充评测集到 50–100 题，划分调参集/测试集
- 把助手挂到毕设前端页面（聊天窗口）

## 版本记录

- 2026-12-23：首次提交（RAG 评测 + Agent 三工具 + FastAPI 服务）
- 2026-12-24：新增网页聊天界面 `static/chat.html`（`GET /`），支持输入框 + 快捷提问按钮，前端调用 `POST /chat` 并展示工具调用轨迹
- 2026-12-24：支持多轮对话记忆（前端保存 history，`/chat` 增加可选 `history` 字段，`ask_agent(question, history)` 把历史拼进 messages）
- 2026-12-25：支持流式输出 SSE（DeepSeek `stream: True`；`agent_v3.py` 新增 `stream_chat()` / `ask_agent_stream()` 拼接 tool_calls 分片；新增 `POST /chat/stream`；网页改为 `getReader()` 边收边画、逐字显示）
- 2026-12-26：对话历史挪到服务端（`SESSIONS` 按 `session_id` 存 + `MAX_HISTORY = 10` 滑动窗口 + `save_history()`；前端 `localStorage` 记住 `session_id`、不再上传 history；刷新页面后仍能接上“它”指谁）
- 2026-12-27：流式断线处理——`/chat/stream` 捕获异常发 `error` 事件（`code`: `timeout`/`upstream_disconnect`/`internal`）+ 失败轮不存历史 + 写一行 JSON 结构化日志；`chat.html` 识别 `error` 事件、在同气泡显示红字并可点“🔄 重试”重发（不重复用户气泡）
- 2026-12-28：前端断网兜底——抽出 `showError()` 统一画红字 + 重试按钮；新增 `ended` 标志（收到 `done` 或 `error` 才为真），流被静默截断（没收到 `done`）时提示“连接中断，回答不完整”；`catch` 分支（后端没开 / 中途断流）也改用 `showError()`，并补一条测试脚本 `test_net_fail_server.py`（模拟断线 / 半截两种情况）
- 2026-12-30：断点续传（`id:` 编号 + `stream_id`/`last_event_id`）——`/chat/stream` 生成挪到后台线程并写入 `STREAMS` 缓冲区，每条 SSE 变成 `id: N` + `data: {...}`；续传请求从 `last_event_id + 1` 接着发；`chat.html` 解析 `id:` 行记录 `lastEventId`/`currentStreamId`，断流重试时带回；新增 `test_resume.py`（Python 实测）+ `test_resume_server.py`（8012 模拟断流浏览器实测）
- 2026-12-31：`STREAMS` 过期清理与容量上限——流结束时记录 `finished_at`；新增 `_cleanup_streams()`（删已结束且超过 `STREAM_TTL` = 300 秒的流；超过 `MAX_STREAMS` = 100 条时按结束时间淘汰最老的已结束流），每次新开流前调用（懒清理）；新增 `test_cleanup.py` 验证 4 种情况
- 2026-12-31：续传保留前半截文字——`showError()`/`ask()` 新增 `resumeText` 参数，断流重试时把已收到的 `answer` 带进新气泡先画出来再接着拼后面 token（`answer` 声明挪到 `try` 外，`catch` 里也能取到）；8012 模拟后端浏览器实测通过