import json, re, pathlib, urllib.request

# 1. 读密钥（不打印）
text = pathlib.Path(r"E:\develop\APIKey\APIKey.txt").read_text(encoding="utf-8", errors="replace")
m = re.search(r"sk-[A-Za-z0-9_\-]+", text)
key = m.group(0)

# 2. 发一个最小的 chat 请求
url = "https://api.deepseek.com/chat/completions"
body = {
    "model": "deepseek-chat",
    "messages": [{"role": "user", "content": "只回答四个字：连接成功"}],
    "max_tokens": 20,
}
req = urllib.request.Request(
    url,
    data=json.dumps(body).encode("utf-8"),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
)
with urllib.request.urlopen(req, timeout=60) as resp:
    data = json.loads(resp.read().decode("utf-8"))

print("HTTP 200")
print("模型:", data.get("model"))
print("回答:", data["choices"][0]["message"]["content"])
print("用量:", data.get("usage"))
