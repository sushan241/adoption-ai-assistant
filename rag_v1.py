# rag_v1.py
# 2026-12-22 作用：RAG v0 的升级版——把检索打分从「bigram 字面重合」换成「embedding + 余弦」
# 不变的：读资料 → 切块 → 取前 3 块 → 拼 prompt → 问 DeepSeek
# 变的只有第 2 步「检索」的打分方式
# 绝不打印密钥

import json
import math
import pathlib
import re
import urllib.request

# ---------- 0. 读两把密钥（只读，不打印） ----------
KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
key_text = KEY_FILE.read_text(encoding="utf-8", errors="replace")
DEEPSEEK_KEY = re.search(r"sk-[A-Za-z0-9_\-]+", key_text).group(0)  # 和 v0 一样

lines = [l.strip() for l in key_text.splitlines()]
idx = [i for i, l in enumerate(lines) if l.lower().startswith("siliconflow")][0]
SF_KEY = lines[idx + 1]      # 硅基流动密钥
SF_URL = lines[idx + 2]      # 硅基流动接口地址

# ---------- 1. 读资料，切成小块（和 v0 完全一样） ----------
DOC_DIR = pathlib.Path(r"E:\develop\rag\docs")
chunks = []
for f in sorted(DOC_DIR.glob("*.txt")):
    for para in f.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if para:
            chunks.append((f.name, para))

# ---------- 2. 新检索：embedding + 余弦相似度 ----------
def embed(text):
    """调硅基流动 bge-m3，把一段文字变成 1024 个数字的向量"""
    body = json.dumps({"model": "BAAI/bge-m3", "input": text}).encode("utf-8")
    req = urllib.request.Request(
        SF_URL + "/embeddings", data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + SF_KEY},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["embedding"]

def cosine(a, b):
    """余弦相似度：点积 ÷ (a 的长度 × b 的长度)，结果越大越像"""
    dot = sum(x * y for x, y in zip(a, b))
    len_a = math.sqrt(sum(x * x for x in a))
    len_b = math.sqrt(sum(y * y for y in b))
    return dot / (len_a * len_b)

# 每块资料先各算一次向量，存起来（问问题的时候就不用重复算了）
chunk_vecs = [embed(text) for _, text in chunks]
print(f"已把 {len(chunks)} 块资料变成向量")

question = "用户账号1 刚提交领养申请、管理员还没审核时，宠物1 是什么状态？"
q_vec = embed(question)

# 给每块打分（余弦），从高到低排，取前 3
scored = [(cosine(q_vec, v), chunk) for v, chunk in zip(chunk_vecs, chunks)]
scored.sort(key=lambda x: x[0], reverse=True)
top3 = scored[:3]

# ---------- 3. 把检索到的块拼进 prompt（和 v0 一样） ----------
context = ""
for i, (s, (name, para)) in enumerate(top3, 1):
    context += f"[第{i}块，来自 {name}]\n{para}\n\n"

rag_prompt = f"""你是领养平台的客服。只根据下面的资料回答，不要编造。
回答的最后注明：依据第几块。

资料：
{context}
问题：{question}
"""

# ---------- 4. 调 DeepSeek（和 v0 一样） ----------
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
                 "Authorization": "Bearer " + DEEPSEEK_KEY},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]

# ---------- 5. 输出结果 ----------
out_lines = []
out_lines.append("===== 检索后（v1：embedding 余弦） =====")
out_lines.append(ask(rag_prompt))
out_lines.append("")
out_lines.append("===== v1 检索命中的块（按余弦从高到低） =====")
for i, (s, (name, para)) in enumerate(top3, 1):
    out_lines.append(f"第{i}块 {name} 余弦 {s:.3f}：{para[:50]}...")

out = "\n".join(out_lines)
pathlib.Path(r"E:\develop\rag\rag_v1_output.txt").write_text(out, encoding="utf-8")
print(out)
