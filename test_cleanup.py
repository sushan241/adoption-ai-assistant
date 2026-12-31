# test_cleanup.py
# 2026-12-31 作用：不启动服务器，直接测 _cleanup_streams() 的过期清理和上限淘汰

import time             # 取时间用的标准库
import assistant_api    # 导入我们的后端模块（导入时就拿到了里面的 STREAMS 和 _cleanup_streams）


def make_fake(sid, finished, age):
    """造一条假流塞进 STREAMS：sid = 流编号，finished = 是否已结束，age = 结束于多少秒之前"""
    assistant_api.STREAMS[sid] = {
        "events": [],                                   # 假流不需要真实事件
        "finished": finished,                           # 是否已结束
        "finished_at": time.time() - age if finished else None,  # 已结束的：结束时刻 = 现在 - age 秒
        "cond": None,                                   # 清理函数用不到锁，给 None 就行
    }


# 准备：先清空 STREAMS，免得之前的数据干扰
assistant_api.STREAMS.clear()

# 测试 1：已结束且放了 301 秒（> 300）→ 应该被删
make_fake("old", True, 301)
assistant_api._cleanup_streams()                        # 调清理函数
print("测试1 过期流被删:", "old" not in assistant_api.STREAMS)

# 测试 2：已结束但只放了 100 秒（< 300）→ 应该保留
make_fake("fresh", True, 100)
assistant_api._cleanup_streams()
print("测试2 未过期保留:", "fresh" in assistant_api.STREAMS)

# 测试 3：还没结束的流（finished=False）→ 不管多久都不能删
make_fake("running", False, 999)
assistant_api._cleanup_streams()
print("测试3 未结束保留:", "running" in assistant_api.STREAMS)

# 测试 4：容量上限 —— 塞 105 条已结束的流（都在 TTL 内），清理后只应剩 100 条，且最老的 5 条被删
assistant_api.STREAMS.clear()
for i in range(105):                                    # i = 0..104
    make_fake(f"s{i}", True, 100 - i)                   # 倒过来造：i=0 最老（101 秒前结束），i=104 最新
assistant_api._cleanup_streams()
print("测试4 清理后条数:", len(assistant_api.STREAMS), "(应为 100)")
print("测试4 最老5条被删:", all(f"s{i}" not in assistant_api.STREAMS for i in range(5)))
print("测试4 最新一条还在:", "s104" in assistant_api.STREAMS)