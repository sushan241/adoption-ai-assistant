# compare_v0_v1.py
# 2026-12-22 作用：同一个“大白话”问题，分别用 v0（bigram 字面）和 v1（embedding 余弦）检索，
# 看两种方法各自把哪 3 块资料排进前 3，再分别问 DeepSeek，对比回答
# 绝不打印密钥

import json
import math
import pathlib
import re
import urllib.request

# ---------- 0. 读密钥 ----------
KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
key_text = KEY_FILE.read_text(encoding="utf-8", errors="replace")
DEEPSEEK_KEY = re.search(r"sk-[A-Za-z0-9_\-]+", key_text).group(0)
lines = [l.strip() for l in key_text.splitlines()]
idx = [i for i, l in enumerate(lines) if l.lower().startswith("siliconflow")][0]
SF_KEY, SF_URL = lines[idx + 1], lines[idx + 2]

# ---------- 1. 读资料切块（和 v0/v1 一样） ----------
DOC_DIR = pathlib.Path(r"E:\develop\rag\docs")
chunks = []
for f in sorted(DOC_DIR.glob("*.txt")):
    for para in f.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if para:
            chunks.append((f.name, para))

# ---------- 2. 两种打分器 ----------
def bigrams(s):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}

def bigram_score(q, t):                 # v0
    qb, tb = bigrams(q), bigrams(t)
    return len(qb & tb) / len(qb) if qb and tb else 0.0

def embed(text):                        # v1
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

# ---------- 3. 这次问一个“大白话”问题 ----------
question = "上次没被同意，以后还能再提一次吗？"

v0_scored = sorted(((bigram_score(question, t), (name, t)) for name, t in chunks),
                   key=lambda x: x[0], reverse=True)
q_vec = embed(question)
v1_scored = sorted(((cosine(q_vec, embed(t)), (name, t)) for name, t in chunks),
                   key=lambda x: x[0], reverse=True)
v0_top3, v1_top3 = v0_scored[:3], v1_scored[:3]

# ---------- 4. 问 DeepSeek ----------
def build_prompt(top3):
    context = ""
    for i, (s, (name, para)) in enumerate(top3, 1):
        context += f"[第{i}块，来自 {name}]\n{para}\n\n"
    return f"""你是领养平台的客服。只根据下面的资料回答，不要编造。
回答的最后注明：依据第几块。

资料：
{context}
问题：{question}
"""

def ask(prompt):
    body = {"model": "deepseek-chat",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2}
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + DEEPSEEK_KEY})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]

print("问题：", question)
print("问题里的二字词：", sorted(bigrams(question)))
print()
for tag, top3 in (("v0 bigram 字面", v0_top3), ("v1 embedding 余弦", v1_top3)):
    print(f"===== {tag} 前 3 块 =====")
    for i, (s, (name, para)) in enumerate(top3, 1):
        print(f"第{i}块 {name} 得分 {s:.3f}：{para[:40]}...")
    print("回答：", ask(build_prompt(top3)))
    print()
