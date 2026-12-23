# embed_demo.py
# 2026-12-22 作用：对比两种"像不像"的打分方法
#   老办法 bigram：按字面重合（rag_v0.py 用的）
#   新办法 embedding + 余弦：按意思（cosine_demo.py 的公式 + SiliconFlow 的 bge-m3）
# 绝不打印密钥

import json
import math
import re
import urllib.request

# ---------- 0. 读 siliconflow 密钥 ----------
KEY_FILE = r'E:\develop\APIKey\APIKey.txt'
lines = [l.strip() for l in open(KEY_FILE, encoding='utf-8').read().splitlines()]
idx = [i for i, l in enumerate(lines) if l.lower().startswith('siliconflow')][0]
API_KEY = lines[idx + 1]
BASE_URL = lines[idx + 2]

# ---------- 1. 老办法：bigram 字面重合比例（和 rag_v0.py 完全一样） ----------
def bigrams(s):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}

def bigram_score(q, t):
    q, t = bigrams(q), bigrams(t)
    if not q or not t:
        return 0.0
    return len(q & t) / len(q)

# ---------- 2. 新办法：调接口拿向量 + 余弦相似度（公式和 cosine_demo.py 一样） ----------
def embed(text):
    body = json.dumps({"model": "BAAI/bge-m3", "input": text}).encode('utf-8')
    req = urllib.request.Request(
        BASE_URL + '/embeddings', data=body, method='POST',
        headers={'Content-Type': 'application/json',
                 'Authorization': 'Bearer ' + API_KEY})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    return data['data'][0]['embedding']

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    len_a = math.sqrt(sum(x * x for x in a))
    len_b = math.sqrt(sum(y * y for y in b))
    return dot / (len_a * len_b)

# ---------- 3. 两句话，各打一个分 ----------
A = "我想领养一只猫"
B = "申请收养宠物"

va, vb = embed(A), embed(B)
cs = cosine(va, vb)

print("A:", A)
print("B:", B)
print("bigram 字面重合比例 :", round(bigram_score(A, B), 3))
print("embedding 余弦相似度:", round(cs, 3))
print("A 共同的两字词:", sorted(bigrams(A) & bigrams(B)))
print("A / B 各自的向量维度:", len(va), len(vb))
