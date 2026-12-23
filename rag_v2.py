# rag_v2.py
# 2026-12-22 作用：RAG v2——把实验里胜出的「hybrid α=0.5」正式接进完整问答
#   综合分 = 0.5 × 余弦分 + 0.5 × bigram 分
#   资料库 = docs/（3 篇 6 块）+ extra_docs/（6 篇 12 块）= 18 块
#   流程：读资料切块 → hybrid 检索前 3 块 → 拼 prompt → DeepSeek 回答
# 绝不打印密钥

import json
import math
import pathlib
import re
import urllib.request

# ---------- 0. 读密钥（只读，不打印） ----------
KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
key_text = KEY_FILE.read_text(encoding="utf-8", errors="replace")
DEEPSEEK_KEY = re.search(r"sk-[A-Za-z0-9_\-]+", key_text).group(0)
lines = [l.strip() for l in key_text.splitlines()]
idx = [i for i, l in enumerate(lines) if l.lower().startswith("siliconflow")][0]
SF_KEY, SF_URL = lines[idx + 1], lines[idx + 2]

# ---------- 1. 读全部资料，按空行切块 ----------
BASE = pathlib.Path(r"E:\develop\rag")
files = sorted(list((BASE / "docs").glob("*.txt")) + list((BASE / "extra_docs").glob("*.txt")),
               key=lambda p: p.name)
chunks = []
for f in files:
    for para in f.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if para:
            chunks.append((f.name, para))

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

# ---------- 3. 混合检索：0.5 × 余弦 + 0.5 × bigram ----------
ALPHA = 0.5

def retrieve(question, k=3):
    q_vec = embed(question)
    scored = []
    for (name, para), vec in zip(chunks, chunk_vecs):
        cos = cosine(q_vec, vec)
        big = bigram_score(question, para)
        combo = ALPHA * cos + (1 - ALPHA) * big
        scored.append((combo, cos, big, name, para))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]

# ---------- 4. 拼 prompt + 问 DeepSeek（和 v0/v1 一样） ----------
def ask(prompt):
    body = {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + DEEPSEEK_KEY})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]

def answer(question):
    top3 = retrieve(question)
    context = ""
    for i, (combo, cos, big, name, para) in enumerate(top3, 1):
        context += f"[第{i}块，来自 {name}]\n{para}\n\n"
    prompt = f"""你是领养平台的客服。只根据下面的资料回答，不要编造。
回答的最后注明：依据第几块。

资料：
{context}
问题：{question}
"""
    return top3, ask(prompt)

# ---------- 5. 用两个问题实测 ----------
questions = [
    "用户账号1 刚提交领养申请、管理员还没审核时，宠物1 是什么状态？",   # v0 时代的老题
    "上次没被同意，以后还能再提一次吗？",                            # 大白话题（v0 全 0 分）
]

out_lines = []
for q in questions:
    top3, ans = answer(q)
    out_lines.append("=" * 60)
    out_lines.append("问题：" + q)
    out_lines.append("回答：" + ans)
    out_lines.append("命中的前 3 块（综合分 = 0.5×余弦 + 0.5×bigram）：")
    for i, (combo, cos, big, name, para) in enumerate(top3, 1):
        out_lines.append(f"  第{i}块 {name} 综合 {combo:.3f}（余弦 {cos:.3f} + bigram {big:.3f}）：{para[:40]}...")
    out_lines.append("")

out = "\n".join(out_lines)
pathlib.Path(r"E:\develop\rag\rag_v2_output.txt").write_text(out, encoding="utf-8")
print(out)
