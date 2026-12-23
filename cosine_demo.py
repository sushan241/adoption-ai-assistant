# cosine_demo.py
# 2026-12-21 演示：什么是「余弦相似度」
# 作用：用几行纯 Python 计算两个「向量」有多像
# 说明：这里先用假向量（人手工编的数字）演示，以后换成真的 embedding 向量，公式不变

import math  # math 是 Python 自带数学工具箱，sqrt 就是开平方


def cosine(a, b):
    # a、b 是两个向量（就是一串数字，比如 [1, 0, 0]）
    # 第一步：对应位置相乘，再全部加起来 -> 叫「点积」
    dot = 0
    for i in range(len(a)):
        dot = dot + a[i] * b[i]

    # 第二步：分别算出 a、b 自己的「长度」（每个数平方后相加，再开平方）
    len_a = 0
    for x in a:
        len_a = len_a + x * x
    len_a = math.sqrt(len_a)

    len_b = 0
    for x in b:
        len_b = len_b + x * x
    len_b = math.sqrt(len_b)

    # 第三步：点积 ÷（两个长度相乘）= 余弦相似度
    # 结果范围 0~1：越接近 1 越像，越接近 0 越不像
    return dot / (len_a * len_b)


# 我们人为约定三个「维度」：第1位表示"是不是动物"，第2位"是不是宠物"，第3位"是不是交通工具"
xiaomao = [1, 1, 0]    # 小猫：是动物、是宠物、不是交通工具
xiaogou = [1, 0.9, 0]  # 小狗：也是动物、也是宠物（程度略低）
qiche = [0, 0, 1]      # 汽车：不是动物、不是宠物、是交通工具

print("小猫 和 小狗 的相似度 =", round(cosine(xiaomao, xiaogou), 3))
print("小猫 和 汽车 的相似度 =", round(cosine(xiaomao, qiche), 3))
