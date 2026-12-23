# eval_v2.py
# 2026-12-22 作用：更真实的评测（v2）——资料库从 6 块扩到 18 块（加了 12 块同领域干扰资料），
#       题目从 10 题扩到 20 题，同时报 hit@1 和 hit@3
# 资料顺序：先 docs/（1、2、3）再 extra_docs/（4~9），按文件名排序后按空行切块
# 绝不打印密钥

import json
import math
import pathlib
import re
import urllib.request

# ---------- 0. 读密钥 ----------
KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
key_text = KEY_FILE.read_text(encoding="utf-8", errors="replace")
lines = [l.strip() for l in key_text.splitlines()]
idx = [i for i, l in enumerate(lines) if l.lower().startswith("siliconflow")][0]
SF_KEY, SF_URL = lines[idx + 1], lines[idx + 2]

# ---------- 1. 读全部资料（原 3 篇 + 新 6 篇干扰资料） ----------
BASE = pathlib.Path(r"E:\develop\rag")
files = sorted(list((BASE / "docs").glob("*.txt")) + list((BASE / "extra_docs").glob("*.txt")),
               key=lambda p: p.name)
chunks = []
for f in files:
    for para in f.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if para:
            chunks.append((f.name, para))
print(f"资料库共 {len(chunks)} 块")
for i, (name, para) in enumerate(chunks):
    print(f"  块{i:2d} [{name}] {para[:20]}...")

# ---------- 2. 两种打分器 ----------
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

# ---------- 3. 评测集：20 题（1-10 是原来的，11-20 是新增的 8 题 + 2 题） ----------
# 标准答案 = 能回答这个问题的块编号集合（命中任意一个算对）
QA = [
    ("用户提交领养申请后，申请状态默认是什么？", {0}),
    ("审核通过时系统会自动生成什么？", {2}),
    ("审核驳回后宠物状态改回什么？", {3}),
    ("宠物已经是已领养时，前台还会显示领养申请按钮吗？", {1}),
    ("同一用户对同一只宠物已有待审核的申请，还能再申请吗？", {4}),
    ("被驳回的申请算重复申请吗？", {5}),
    ("申请交上去、管理员还没审核的那段时间，这只宠物还能不能再给别人？", {0, 4}),
    ("提交申请和宠物状态改成已领养，要是中间出岔子，会只成功一半吗？", {0}),
    ("审核没通过时，系统靠什么认出是哪只宠物？", {3}),
    ("上次没被同意，以后还能再提一次吗？", {5}),
    ("志愿者能新增动物喂养记录吗？", {6}),
    ("物资捐赠提交后，救助物资的库存数量会变吗？", {9}),
    ("发布寻主信息需要填写联系电话吗？", {10}),
    ("社区论坛发主帖时 parentid 是多少？", {12}),
    ("回复别人的论坛评论时，parentid 填什么？", {13}),
    ("私聊消息入库和 WebSocket 提醒，哪一个先发生？", {14}),
    ("收藏表靠哪两个字段找到被收藏的对象？", {15}),
    ("有人发了违规帖子，管理员在哪里能看到别人对他的投诉？", {16}),
    ("给救助站捐物资的页面点完提交，仓库里的数量会自动减掉吗？", {9}),
    ("毛孩子丢了想发个寻找启事，要不要留手机号？", {10}),
]

# ---------- 4. 逐题跑两种检索 ----------
def rank(scores):
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return order

hits3 = {"v0": 0, "v1": 0}
hits1 = {"v0": 0, "v1": 0}
rows = []
for n, (q, gold) in enumerate(QA, 1):
    v0_scores = [bigram_score(q, t) for _, t in chunks]
    qv = embed(q)
    v1_scores = [cosine(qv, cv) for cv in chunk_vecs]
    o0, o1 = rank(v0_scores), rank(v1_scores)

    t0, t1 = o0[:3], o1[:3]
    h0_3, h1_3 = bool(gold & set(t0)), bool(gold & set(t1))
    h0_1, h1_1 = o0[0] in gold, o1[0] in gold
    hits3["v0"] += h0_3; hits3["v1"] += h1_3
    hits1["v0"] += h0_1; hits1["v1"] += h1_1

    rows.append(f"Q{n:02d} {q}")
    rows.append(f"    标准答案块 {sorted(gold)}")
    rows.append(f"    v0 top3 {t0} 分 {[round(v0_scores[i], 2) for i in t0]} -> {'命中' if h0_3 else '未命中'}")
    rows.append(f"    v1 top3 {t1} 余 {[round(v1_scores[i], 3) for i in t1]} -> {'命中' if h1_3 else '未命中'}")

N = len(QA)
rows.append("")
rows.append("===== 汇总（资料库 18 块，随机乱排 hit@3 约 3/18 = 17%） =====")
for k, name in (("v0", "v0 bigram    "), ("v1", "v1 embedding ")):
    rows.append(f"{name} hit@3: {hits3[k]}/{N} = {hits3[k] / N:.0%}    hit@1: {hits1[k]}/{N} = {hits1[k] / N:.0%}")
rows.append("")
out = "\n".join(rows)
pathlib.Path(r"E:\develop\rag\eval_v2_result.txt").write_text(out, encoding="utf-8")
print(out)
