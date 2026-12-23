# multi_query_demo.py
# 2026-12-22 作用：multi-query（多查询检索）演示
#   同一道题：原题和改写题各自去检索，再把两边结果合并，而不是只信改写版
#   试三种合并方式：取最高分 max / 取平均分 avg / 按排名融合 RRF
# 改写后的句子直接从 rewrite_result.txt 读（不重复调 DeepSeek）
# 绝不打印密钥

import json
import math
import pathlib
import re
import urllib.request

KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
lines = [l.strip() for l in KEY_FILE.read_text(encoding="utf-8", errors="replace").splitlines()]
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

# 读回上次的改写结果
text = (BASE / "rewrite_result.txt").read_text(encoding="utf-8")
rewrites = re.findall(r"^\s+改写: (.+)$", text, flags=re.M)
assert len(rewrites) == 20, len(rewrites)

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

METHODS = ("max", "avg", "rrf")
scores = {m: {"h3": 0, "h1": 0} for m in METHODS}
detail = []

for n, (q, rq, gold) in enumerate(zip(COLLOQ_Q, rewrites, GOLD), 1):
    qv, rv = embed(q), embed(rq)
    co = [cosine(qv, cv) for cv in chunk_vecs]   # 原题分数
    cr = [cosine(rv, cv) for cv in chunk_vecs]   # 改写题分数

    rank_o = sorted(range(len(chunks)), key=lambda i: co[i], reverse=True)
    rank_r = sorted(range(len(chunks)), key=lambda i: cr[i], reverse=True)
    pos_o = {i: k for k, i in enumerate(rank_o)}
    pos_r = {i: k for k, i in enumerate(rank_r)}

    fused = {
        "max": [max(a, b) for a, b in zip(co, cr)],
        "avg": [(a + b) / 2 for a, b in zip(co, cr)],
        "rrf": [1 / (60 + pos_o[i]) + 1 / (60 + pos_r[i]) for i in range(len(chunks))],
    }
    line = f"Q{n:02d} gold {sorted(gold)}"
    for m in METHODS:
        order = sorted(range(len(chunks)), key=lambda i: fused[m][i], reverse=True)
        top3 = order[:3]
        hit3 = bool(gold & set(top3))
        hit1 = order[0] in gold
        scores[m]["h3"] += hit3
        scores[m]["h1"] += hit1
        line += f" | {m} {top3} {'命' if hit3 else '未'}"
    detail.append(line)

out = ["===== multi-query（原题 + 改写题 合并检索），大白话 20 题 ====="]
out += detail
out.append("")
for m in METHODS:
    out.append(f"{m}: hit@3 {scores[m]['h3']}/20 = {scores[m]['h3'] / 20:.0%}   "
               f"hit@1 {scores[m]['h1']}/20 = {scores[m]['h1'] / 20:.0%}")
out.append("（对照：纯 v1 hit@3 85% / hit@1 60%；只改写 hit@3 80% / hit@1 45%；hybrid α=0.5 hit@3 95%）")

res = "\n".join(out)
(BASE / "multi_query_result.txt").write_text(res, encoding="utf-8")
print(res)
