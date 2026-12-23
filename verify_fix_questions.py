# verify_fix_questions.py
# 2026-12-22 作用：验证假设——v1 错的 Q1/Q2/Q8 是因为题目太含糊（没有主题词）
# 做法：每题各加回一个主题词（领养/宠物），其余不动，看余弦排序有没有回到答案块
# 绝不打印密钥

import json
import math
import pathlib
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

# (题号, 原题, 加了主题词的题, 标准答案块)
CASES = [
    (1, "刚点完确认键、工作人员还没来得及看的时候，这张单子默认记成什么情况？",
        "刚点完领养确认键、工作人员还没来得及看的时候，这张单子默认记成什么情况？", {0}),
    (2, "工作人员点了同意之后，电脑会自己多冒出一样什么东西？",
        "工作人员点了同意之后，领养那边会自己多冒出一样什么东西？", {2}),
    (8, "递单子和改标记这两件事，要是中途出毛病，会不会只办成一半？",
        "领养递单子和改宠物标记这两件事，要是中途出毛病，会不会只办成一半？", {0}),
]

for n, old_q, new_q, gold in CASES:
    for tag, q in (("改前", old_q), ("改后", new_q)):
        qv = embed(q)
        scored = sorted(((cosine(qv, cv), i) for i, cv in enumerate(chunk_vecs)), reverse=True)
        top3 = [i for _, i in scored[:3]]
        hit = bool(gold & set(top3))
        print(f"Q{n} {tag}: {q}")
        print(f"    top3 {top3} 余弦 {[round(s, 3) for s, _ in scored[:3]]} -> {'命中' if hit else '未命中'}")
    print()
