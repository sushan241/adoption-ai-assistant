# hybrid_demo.py
# 2026-12-22 作用：混合检索（hybrid search）——把 bigram 字面分和 embedding 余弦分加权相加
#   综合分 = α × 余弦分 + (1 - α) × bigram 分   （两个分都在 0~1 之间，可以直接加权）
#   α = 0 就是纯 v0；α = 1 就是纯 v1；中间值两者兼得
# 在两套题（原话式 20 题 + 大白话 20 题）上各试 5 个 α，看 hit@1 / hit@3 怎么变
# 绝不打印密钥

import json
import math
import pathlib
import re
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

# 两套题：原话式 20 题 / 全大白话 20 题（标准答案块一一对应）
GOLD = [
    {0}, {2}, {3}, {1}, {4}, {5}, {0, 4}, {0}, {3}, {5},
    {6}, {9}, {10}, {12}, {13}, {14}, {15}, {16}, {9}, {10},
]
LITERAL_Q = [
    "用户提交领养申请后，申请状态默认是什么？",
    "审核通过时系统会自动生成什么？",
    "审核驳回后宠物状态改回什么？",
    "宠物已经是已领养时，前台还会显示领养申请按钮吗？",
    "同一用户对同一只宠物已有待审核的申请，还能再申请吗？",
    "被驳回的申请算重复申请吗？",
    "申请交上去、管理员还没审核的那段时间，这只宠物还能不能再给别人？",
    "提交申请和宠物状态改成已领养，要是中间出岔子，会只成功一半吗？",
    "审核没通过时，系统靠什么认出是哪只宠物？",
    "上次没被同意，以后还能再提一次吗？",
    "志愿者能新增动物喂养记录吗？",
    "物资捐赠提交后，救助物资的库存数量会变吗？",
    "发布寻主信息需要填写联系电话吗？",
    "社区论坛发主帖时 parentid 是多少？",
    "回复别人的论坛评论时，parentid 填什么？",
    "私聊消息入库和 WebSocket 提醒，哪一个先发生？",
    "收藏表靠哪两个字段找到被收藏的对象？",
    "有人发了违规帖子，管理员在哪里能看到别人对他的投诉？",
    "给救助站捐物资的页面点完提交，仓库里的数量会自动减掉吗？",
    "毛孩子丢了想发个寻找启事，要不要留手机号？",
]
COLLOQ_Q = [
    "刚点完确认键、工作人员还没来得及看的时候，这张单子默认记成什么情况？",
    "工作人员点了同意之后，电脑会自己多冒出一样什么东西？",
    "申请没被同意，小动物会重新变回哪种情况？",
    "一只动物已经被人定下来了，网页上那个点进去申请的入口还看得到吗？",
    "一个人对某只小动物已经有一张还在排队的单子，他还能再交一张吗？",
    "上回被拒掉之后，我还想对那只小动物再试一次，行不行？",
    "我刚递上去、还没人点头的那会儿，别的人还能不能把这只小动物领走？",
    "递单子和改标记这两件事，要是中途出毛病，会不会只办成一半？",
    "申请被拒的时候，程序是拿什么记号认出它对应哪只小动物的？",
    "上次没被同意，以后还能再提一次吗？",
    "来帮忙照顾的人，能不能自己在里面新开一条喂食登记？",
    "好心人点了捐东西那个入口之后，仓库里东西的件数会自己跟着变吗？",
    "家里毛孩子走丢了想贴个告示，那个表单里必须留一个能找到我的号码吗？",
    "在社区里新开一个最顶上的主题，那个用来挂靠的编号填几？",
    "在别人的发言下面再跟一句，那个挂靠编号该填谁的？",
    "跟别人说悄悄话的时候，是先把它记到本子里，还是先喊那个人来看？",
    "有人把一条东西存起来以后，后台靠哪两个栏目才认得出他存的是哪一条？",
    "有人在社区里捣乱，管事的从哪个菜单能看到大家对他的不满？",
    "把东西捐出去以后，库房登记的那份总数会自己变少吗？",
    "家里的猫狗跑丢了想贴个告示，填表的时候一定要留下能打通的号码吗？",
]

def precompute(qs):
    """每道题算好 [bigram 分向量, 余弦分向量]"""
    out = []
    for q in qs:
        b = [bigram_score(q, t) for _, t in chunks]
        qv = embed(q)
        c = [cosine(qv, cv) for cv in chunk_vecs]
        out.append((b, c))
    return out

PREP = {"原话式": (LITERAL_Q, precompute(LITERAL_Q)),
        "大白话": (COLLOQ_Q, precompute(COLLOQ_Q))}

rows = ["α = 余弦分的权重；综合分 = α×余弦 + (1-α)×bigram", ""]
for name in ("原话式", "大白话"):
    qs, prep = PREP[name]
    rows.append(f"===== {name} 20 题 =====")
    rows.append("   α    hit@3        hit@1")
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        h3 = h1 = 0
        for (b, c), gold in zip(prep, GOLD):
            combo = [alpha * cv + (1 - alpha) * bv for bv, cv in zip(b, c)]
            order = sorted(range(len(chunks)), key=lambda i: combo[i], reverse=True)
            top3 = order[:3]
            h3 += bool(gold & set(top3))
            h1 += order[0] in gold
        rows.append(f"  {alpha:.2f}   {h3}/20 = {h3 / 20:.0%}   {h1}/20 = {h1 / 20:.0%}")
    rows.append("")

out = "\n".join(rows)
pathlib.Path(r"E:\develop\rag\hybrid_result.txt").write_text(out, encoding="utf-8")
print(out)
