# query_rewrite_demo.py
# 2026-12-22 作用：查询改写（query rewriting）演示
#   用户问得很口语/很含糊 → 先让 DeepSeek 把它补成一句完整、明确的问题，
#   再拿改写后的问题去做 embedding 检索（v1 同款余弦）
# 在 20 道大白话题上跑，和"不改写直接检索"（hit@3 85% / hit@1 60%）对比
# 绝不打印密钥

import json
import math
import pathlib
import re
import urllib.request

KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
key_text = KEY_FILE.read_text(encoding="utf-8", errors="replace")
DEEPSEEK_KEY = re.search(r"sk-[A-Za-z0-9_\-]+", key_text).group(0)
lines = [l.strip() for l in key_text.splitlines()]
idx = [i for i, l in enumerate(lines) if l.lower().startswith("siliconflow")][0]
SF_KEY, SF_URL = lines[idx + 1], lines[idx + 2]

BASE = pathlib.Path(r"E:\develop\rag")
files = sorted(list((BASE / "docs").glob("*.txt")) + list((BASE / "extra_docs").glob("*.txt")),
               key=lambda p: p.name)
chunks = []
for f in files:
    for para in f.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if para:
            chunks.append((f.name, para))

def embed(text):
    body = json.dumps({"model": "BAAI/bge-m3", "input": text}).encode("utf-8")
    req = urllib.request.Request(
        SF_URL + "/embeddings", data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + SF_KEY})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))["data"][0]["embedding"]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

chunk_vecs = [embed(t) for _, t in chunks]

# ---------- 查询改写：调 DeepSeek 把口语问题补完整 ----------
REWRITE_PROMPT = """下面是一个关于“流浪动物线上救助平台”的用户提问。它可能说得很口语、省略了话题。
请把它改写成一句完整、明确、保留原意的问题：补上必要的主题词和主语，但不要扩写成多个问题，也不要回答问题。
只输出改写后的那一句话。

用户提问：{q}"""

def rewrite(q):
    body = {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": REWRITE_PROMPT.format(q=q)}],
        "temperature": 0.1,
    }
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + DEEPSEEK_KEY})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()

# ---------- 20 道大白话题（同 eval_v2_colloquial.py）----------
GOLD = [
    {0}, {2}, {3}, {1}, {4}, {5}, {0, 4}, {0}, {3}, {5},
    {6}, {9}, {10}, {12}, {13}, {14}, {15}, {16}, {9}, {10},
]
COLLOQ_Q = [
    "刚点完确认键、工作人员还没来得及看的时候，这张单子默认记成什么情况？",
    "工作人员点了同意之后，电脑会自己多冒出一样什么东西？",
    "申请没被同意，小动物会重新变回哪种情况？",
    "一只动物已经被人定下来了，网页上那个点进去申请的入口还看得到吗？",
    "一个人对某只小动物已经有一张还在排队的单子，他还能再交一张吗？",
    "上回被拒掉之后，我还想对那只小动物再试一次，行不行？",
    "我刚递上去、还没人点头的那会儿，别的人还能不能把这只小动物领走？",
    "递单子和改标记这两件事，要是中途出毛病，会不会只办成一半？",
    "申请被拒的时候，程序是拿什么记号认出它对应哪只小动物的？",
    "上次没被同意，以后还能再提一次吗？",
    "来帮忙照顾的人，能不能自己在里面新开一条喂食登记？",
    "好心人点了捐东西那个入口之后，仓库里东西的件数会自己跟着变吗？",
    "家里毛孩子走丢了想贴个告示，那个表单里必须留一个能找到我的号码吗？",
    "在社区里新开一个最顶上的主题，那个用来挂靠的编号填几？",
    "在别人的发言下面再跟一句，那个挂靠编号该填谁的？",
    "跟别人说悄悄话的时候，是先把它记到本子里，还是先喊那个人来看？",
    "有人把一条东西存起来以后，后台靠哪两个栏目才认得出他存的是哪一条？",
    "有人在社区里捣乱，管事的从哪个菜单能看到大家对他的不满？",
    "把东西捐出去以后，库房登记的那份总数会自己变少吗？",
    "家里的猫狗跑丢了想贴个告示，填表的时候一定要留下能打通的号码吗？",
]

h3 = h1 = 0
rows = []
for n, (q, gold) in enumerate(zip(COLLOQ_Q, GOLD), 1):
    rq = rewrite(q)                       # 先改写
    rv = embed(rq)                        # 再用改写后的问题去检索
    scored = sorted(((cosine(rv, cv), i) for i, cv in enumerate(chunk_vecs)),
                    reverse=True)
    top3 = [i for _, i in scored[:3]]
    hit3 = bool(gold & set(top3))
    hit1 = scored[0][1] in gold
    h3 += hit3
    h1 += hit1
    rows.append(f"Q{n:02d} 原题: {q}")
    rows.append(f"    改写: {rq}")
    rows.append(f"    top3 {top3} 余 {[round(s, 3) for s, _ in scored[:3]]} gold {sorted(gold)} -> {'命中' if hit3 else '未命中'}")

rows.append("")
rows.append("===== 汇总（大白话 20 题，先改写再 embedding 检索）=====")
rows.append(f"改写后 hit@3: {h3}/20 = {h3 / 20:.0%}    hit@1: {h1}/20 = {h1 / 20:.0%}")
rows.append("（对照：不改写直接检索 hit@3 17/20=85%，hit@1 12/20=60%；混合检索 α=0.5 hit@3 19/20=95%）")

out = "\n".join(rows)
pathlib.Path(r"E:\develop\rag\rewrite_result.txt").write_text(out, encoding="utf-8")
print(out)
