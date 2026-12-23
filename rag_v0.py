import json
import pathlib
import re
import urllib.request

# ---------- 0. 读密钥（只读取，不打印） ----------
KEY_FILE = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
KEY = re.search(r"sk-[A-Za-z0-9_\-]+",
                KEY_FILE.read_text(encoding="utf-8", errors="replace")).group(0)

# ---------- 1. 读资料，切成小块 ----------
DOC_DIR = pathlib.Path(r"E:\develop\rag\docs")
chunks = []                      # 每块 = (来自哪个文件, 这段文字)
for f in sorted(DOC_DIR.glob("*.txt")):
    for para in f.read_text(encoding="utf-8").split("\n\n"):
        para = para.strip()
        if para:                 # 空段落不要
            chunks.append((f.name, para))

# ---------- 2. 检索：给每个块和问题打分 ----------
def bigrams(s):
    """把一串字切成相邻两字一组：'领养申请' -> {'领养','养申','申请'}"""
    s = re.sub(r"\s+", "", s)    # 去掉空格和换行
    return {s[i:i + 2] for i in range(len(s) - 1)}

def score(question, text):
    """问题里的两字词，有多少也出现在这段文字里（0 到 1）"""
    q, t = bigrams(question), bigrams(text)
    if not q or not t:
        return 0.0
    return len(q & t) / len(q)

question = "用户账号1 刚提交领养申请、管理员还没审核时，宠物1 是什么状态？"

ranked = sorted(chunks, key=lambda c: score(question, c[1]), reverse=True)
top3 = ranked[:3]                # 只取最像的前 3 块

# ---------- 3. 把检索到的块拼进 prompt ----------
context = ""
for i, (name, para) in enumerate(top3, 1):
    context += f"[第{i}块，来自 {name}]\n{para}\n\n"

rag_prompt = f"""你是领养平台的客服。只根据下面的资料回答，不要编造。
回答的最后注明：依据第几块。

资料：
{context}
问题：{question}
"""

# ---------- 4. 调 DeepSeek ----------
def ask(prompt):
    body = {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,      # 越小越稳定，适合问答
    }
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + KEY},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]

# ---------- 5. 跑两版，对比 ----------
lines = []
lines.append("===== 不检索（直接问模型） =====")
lines.append(ask(question))
lines.append("")
lines.append("===== 检索后（把资料塞进 prompt） =====")
lines.append(ask(rag_prompt))
lines.append("")
lines.append("===== 检索命中的块 =====")
for i, (name, para) in enumerate(top3, 1):
    lines.append(f"第{i}块 {name} 得分 {score(question, para):.2f}：{para[:50]}...")

out = "\n".join(lines)
pathlib.Path(r"E:\develop\rag\rag_output.txt").write_text(out, encoding="utf-8")
print(out)
