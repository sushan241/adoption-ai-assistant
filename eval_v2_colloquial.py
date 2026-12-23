# eval_v2_colloquial.py
# 2026-12-22 作用：A2 评测——同一份 18 块资料库、同样 20 个考点，
#       但题目全部改成“大白话转述”（尽量不出现资料里的原词），看 v0/v1 谁掉分
# 对照基线（原 20 题）：v0 hit@3 19/20，v1 hit@3 20/20
# 绝不打印密钥

import json
import math
import pathlib
import re
import urllib.request

KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
key_text = KEY_FILE.read_text(encoding="utf-8", errors="replace")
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

def bigrams(s):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}

def bigram_score(q, t):
    qb, tb = bigrams(q), bigrams(t)
    return len(qb & tb) / len(qb) if qb and tb else 0.0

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

# 20 道“大白话转述”题（顺序和标准答案块与 eval_v2.py 一一对应）
QA = [
    ("刚点完确认键、工作人员还没来得及看的时候，这张单子默认记成什么情况？", {0}),
    ("工作人员点了同意之后，电脑会自己多冒出一样什么东西？", {2}),
    ("申请没被同意，小动物会重新变回哪种情况？", {3}),
    ("一只动物已经被人定下来了，网页上那个点进去申请的入口还看得到吗？", {1}),
    ("一个人对某只小动物已经有一张还在排队的单子，他还能再交一张吗？", {4}),
    ("上回被拒掉之后，我还想对那只小动物再试一次，行不行？", {5}),
    ("我刚递上去、还没人点头的那会儿，别的人还能不能把这只小动物领走？", {0, 4}),
    ("递单子和改标记这两件事，要是中途出毛病，会不会只办成一半？", {0}),
    ("申请被拒的时候，程序是拿什么记号认出它对应哪只小动物的？", {3}),
    ("上次没被同意，以后还能再提一次吗？", {5}),
    ("来帮忙照顾的人，能不能自己在里面新开一条喂食登记？", {6}),
    ("好心人点了捐东西那个入口之后，仓库里东西的件数会自己跟着变吗？", {9}),
    ("家里毛孩子走丢了想贴个告示，那个表单里必须留一个能找到我的号码吗？", {10}),
    ("在社区里新开一个最顶上的主题，那个用来挂靠的编号填几？", {12}),
    ("在别人的发言下面再跟一句，那个挂靠编号该填谁的？", {13}),
    ("跟别人说悄悄话的时候，是先把它记到本子里，还是先喊那个人来看？", {14}),
    ("有人把一条东西存起来以后，后台靠哪两个栏目才认得出他存的是哪一条？", {15}),
    ("有人在社区里捣乱，管事的从哪个菜单能看到大家对他的不满？", {16}),
    ("把东西捐出去以后，库房登记的那份总数会自己变少吗？", {9}),
    ("家里的猫狗跑丢了想贴个告示，填表的时候一定要留下能打通的号码吗？", {10}),
]

hits3 = {"v0": 0, "v1": 0}
hits1 = {"v0": 0, "v1": 0}
rows = []
for n, (q, gold) in enumerate(QA, 1):
    v0_scores = [bigram_score(q, t) for _, t in chunks]
    qv = embed(q)
    v1_scores = [cosine(qv, cv) for cv in chunk_vecs]
    o0 = sorted(range(len(chunks)), key=lambda i: v0_scores[i], reverse=True)
    o1 = sorted(range(len(chunks)), key=lambda i: v1_scores[i], reverse=True)
    t0, t1 = o0[:3], o1[:3]
    h0_3, h1_3 = bool(gold & set(t0)), bool(gold & set(t1))
    hits3["v0"] += h0_3; hits3["v1"] += h1_3
    hits1["v0"] += o0[0] in gold; hits1["v1"] += o1[0] in gold

    rows.append(f"Q{n:02d} {q}")
    rows.append(f"    标准答案块 {sorted(gold)}")
    rows.append(f"    v0 top3 {t0} 分 {[round(v0_scores[i], 2) for i in t0]} -> {'命中' if h0_3 else '未命中'}")
    rows.append(f"    v1 top3 {t1} 余 {[round(v1_scores[i], 3) for i in t1]} -> {'命中' if h1_3 else '未命中'}")

N = len(QA)
rows.append("")
rows.append("===== 汇总（全大白话版，资料库 18 块） =====")
for k, name in (("v0", "v0 bigram    "), ("v1", "v1 embedding ")):
    rows.append(f"{name} hit@3: {hits3[k]}/{N} = {hits3[k] / N:.0%}    hit@1: {hits1[k]}/{N} = {hits1[k] / N:.0%}")
rows.append("（对照：原话式 20 题 v0 hit@3 19/20=95%，v1 hit@3 20/20=100%，hit@1 都是 17/20=85%）")

out = "\n".join(rows)
pathlib.Path(r"E:\develop\rag\eval_v2_colloquial_result.txt").write_text(out, encoding="utf-8")
print(out)
