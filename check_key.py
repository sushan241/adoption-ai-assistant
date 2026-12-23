import re, pathlib
p = pathlib.Path(r"E:\develop\APIKey\APIKey.txt")
text = p.read_text(encoding="utf-8", errors="replace")
for i, line in enumerate(text.splitlines(), 1):
    s = line.strip()
    if not s:
        continue
    # 只显示标签和前 6 位 + 后 2 位，绝不显示完整密钥
    masked = re.sub(r'(sk-[A-Za-z0-9_\-]{6})[A-Za-z0-9_\-]+([A-Za-z0-9_\-]{2})', r'\1...\2', s)
    masked = re.sub(r'(?<=[:：= ])([A-Za-z0-9]{6})[A-Za-z0-9]{20,}([A-Za-z0-9]{2})', r'\1...\2', masked)
    print(f"line {i}: {masked[:80]}")
