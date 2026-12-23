# test_embed.py
# 2026-12-22 作用：测试 SiliconFlow 的 embedding（把一句话变成一串数字/向量）接口通不通
# 只打印向量长度和前几个数字，绝不打印密钥

import json
import urllib.request
import urllib.error

# 第 1 步：从 APIKey.txt 里找 siliconflow 这一段
KEY_FILE = r'E:\develop\APIKey\APIKey.txt'
lines = [l.strip() for l in open(KEY_FILE, encoding='utf-8').read().splitlines()]
idx = [i for i, l in enumerate(lines) if l.lower().startswith('siliconflow')][0]
API_KEY = lines[idx + 1]          # 密钥在 "siliconflow:" 的下一行
BASE_URL = lines[idx + 2]         # 接口地址在下下一行

# 第 2 步：准备请求体（JSON 格式的字符串）
# model 填硅基流动上的模型名，BAAI/bge-m3 是常用的中文 embedding 模型
body = json.dumps({
    "model": "BAAI/bge-m3",
    "input": "小猫"
}).encode('utf-8')

req = urllib.request.Request(
    BASE_URL + '/embeddings',
    data=body,
    method='POST',
    headers={
        'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + API_KEY
    }
)

# 第 3 步：发请求并看结果
try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        print('HTTP 状态码:', resp.status)
        data = json.loads(resp.read().decode('utf-8'))
        vec = data['data'][0]['embedding']
        print('向量长度（几个数字）:', len(vec))
        print('前 5 个数字:', [round(x, 4) for x in vec[:5]])
except urllib.error.HTTPError as e:
    print('HTTP 状态码:', e.code)
    print('返回内容:', e.read().decode('utf-8')[:300])
except Exception as e:
    print('出错:', type(e).__name__, e)
