import json, urllib.parse, urllib.request
base = "http://localhost:8080/ssm73037u63"
q = urllib.parse.urlencode({"username": "志愿者账号1", "password": "123456"})
url = f"{base}/zhiyuanzhe/login?{q}"
try:
    with urllib.request.urlopen(url, timeout=15) as r:
        print("HTTP", r.status)
        print(r.read().decode("utf-8")[:500])
except urllib.error.HTTPError as e:
    print("HTTP", e.code)
    print(e.read().decode("utf-8", errors="replace")[:500])
