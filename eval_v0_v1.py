# eval_v0_v1.py
# 2026-12-22 作用：RAG 评测（第一次用数字说话）
# 做法：准备 10 个问题，每题事先标好"答案在第几块资料"（标准答案），
#       分别用 v0（bigram）和 v1（embedding 余弦）检索，
#       看答案块有没有进前 3 -> 命中；最后算命中率 hit@3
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

# ---------- 1. 读资料切块（顺序固定，第几块从 0 开始数） ----------
DOC_DIR = pathlib.Path(r"E:\develop\rag\docs")
chunks = []
for f in sorted(DOC_DIR.glob("*.txt")):
    for para in f.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if para:
            chunks.append((f.name, para))

# 给每块起个短名字，方便打印
short = ["申请提交/同事务", "已领养不显示按钮", "通过→自动回访单",
         "驳回→按chongwuid改回", "两道防线", "驳回不算重复"]
assert len(chunks) == 6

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

# ---------- 3. 评测集：10 个问题 + 标准答案（答案在哪几块） ----------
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
]

# ---------- 4. 逐题跑两种检索，判定前 3 块里有没有答案块 ----------
def top3_indices(scores):
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return order[:3], [scores[i] for i in order[:3]]

hits = {"v0": 0, "v1": 0}
rows = []
for n, (q, gold) in enumerate(QA, 1):
    v0_scores = [bigram_score(q, t) for _, t in chunks]
    qv = embed(q)
    v1_scores = [cosine(qv, cv) for cv in chunk_vecs]

    v0_top, v0_vals = top3_indices(v0_scores)
    v1_top, v1_vals = top3_indices(v1_scores)
    h0 = bool(gold & set(v0_top))
    h1 = bool(gold & set(v1_top))
    hits["v0"] += h0
    hits["v1"] += h1

    rows.append(f"Q{n}: {q}")
    rows.append(f"  标准答案块: {sorted(gold)} ({', '.join(short[i] for i in sorted(gold))})")
    rows.append(f"  v0 top3: {v0_top} 分数 {[round(x, 2) for x in v0_vals]} -> {'命中' if h0 else '未命中'}")
    rows.append(f"  v1 top3: {v1_top} 余弦 {[round(x, 3) for x in v1_vals]} -> {'命中' if h1 else '未命中'}")

total = len(QA)
rows.append("")
rows.append(f"===== 汇总（hit@3）=====")
rows.append(f"v0 bigram      : {hits['v0']}/{total} = {hits['v0'] / total:.0%}")
rows.append(f"v1 embedding   : {hits['v1']}/{total} = {hits['v1'] / total:.0%}")

out = "\n".join(rows)
pathlib.Path(r"E:\develop\rag\eval_result.txt").write_text(out, encoding="utf-8")
print(out)
