#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
peer-pressure-check —— 人生进度条 / 同龄人压力检测器
把"我是不是落后了"这句情绪，换算成全国公开统计数据里的真实分位。

数据锚点（全部公开可查，一个不编）：
────────────────────────────────────────────────────────────
[收入] 国家统计局《2025年居民收入和消费支出情况》(2026-01-19发布)
       全国居民人均可支配收入 43377 元/年；五等分组人均：
       低收入组 10150 / 中间偏下 22702 / 中间 35536 /
       中间偏上 55586 / 高收入组 103778
       口径：全体居民人均（含儿童、老人等无收入人口），
       用对数正态分布对五组均值做最小二乘拟合后求分位。
[存款] 央行口径：2025年末境内住户存款 167.04 万亿元，
       按 14.05 亿人计人均约 11.89 万；
       个人存款中位数约 5 万（中国家庭金融调查中心 2025-03，
       家庭存款中位数 8.7 万）。中位数+均值反解对数正态。
[婚姻] 《中国人口和就业统计年鉴2024》2023年抽样调查分年龄未婚率
       （锚点见下表，锚点之间线性插值）。
[寿命] 国家卫健委：2024年我国居民人均预期寿命 79.0 岁。
────────────────────────────────────────────────────────────
零依赖，纯标准库。改锚点数据直接改下面几张表。
"""

import argparse
import json
import math
import sys

# ── 数据表 ──────────────────────────────────────────────

# 2025 全国居民人均可支配收入（元/年）
INCOME_MEAN = 43377
INCOME_QUINTILE_MEANS = [10150, 22702, 35536, 55586, 103778]

# 存款（元）
SAVINGS_MEDIAN = 50_000    # 个人口径中位数（CHFS 2025-03）
SAVINGS_MEAN = 118_900     # 央行住户存款 / 总人口

# 分年龄未婚率 %（年鉴2024，2023年抽样；键=年龄）
UNMARRIED = {  # (总体, 男, 女)
    20: (97.37, 98.82, 95.65),
    25: (72.98, 80.80, 64.09),
    30: (29.97, 38.87, 20.16),
    35: (11.19, 15.71, 6.42),
    40: (5.42, 7.50, 3.22),
    45: (3.17, 4.74, 1.56),
    49: (2.35, 3.72, 0.95),
}

LIFE_EXPECTANCY = 79.0  # 2024，国家卫健委

# ── 统计工具（标准库实现）────────────────────────────────

def phi(z):
    """标准正态 CDF"""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def phi_inv(p):
    """标准正态分位数（二分法，够用）"""
    lo, hi = -8.0, 8.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def fit_income_sigma():
    """
    对数正态假设下，用五等分组均值做最小二乘拟合 σ。
    组均值理论值 = mean * [Φ(z2-σ)-Φ(z1-σ)] / 0.2
    """
    zs = [phi_inv(p) for p in (1e-9, 0.2, 0.4, 0.6, 0.8, 1 - 1e-9)]
    best_sigma, best_err = None, float("inf")
    s = 0.40
    while s <= 1.40:
        err = 0.0
        for k in range(5):
            pred = INCOME_MEAN * (phi(zs[k + 1] - s) - phi(zs[k] - s)) / 0.2
            err += ((pred - INCOME_QUINTILE_MEANS[k]) / INCOME_QUINTILE_MEANS[k]) ** 2
        if err < best_err:
            best_err, best_sigma = err, s
        s += 0.001
    return best_sigma


_SIGMA_INC = fit_income_sigma()
_MU_INC = math.log(INCOME_MEAN) - _SIGMA_INC ** 2 / 2

_SIGMA_SAV = math.sqrt(2 * math.log(SAVINGS_MEAN / SAVINGS_MEDIAN))
_MU_SAV = math.log(SAVINGS_MEDIAN)


def income_percentile(annual):
    if annual <= 0:
        return 0.0
    return phi((math.log(annual) - _MU_INC) / _SIGMA_INC) * 100


def income_at_percentile(p):
    return math.exp(_MU_INC + phi_inv(p / 100) * _SIGMA_INC)


def savings_percentile(x):
    if x <= 0:
        return 0.0
    return phi((math.log(x) - _MU_SAV) / _SIGMA_SAV) * 100


def unmarried_rate(age, gender=None):
    """锚点线性插值；<20 按 20 计，>49 按 49 计"""
    idx = {"男": 1, "女": 2}.get(gender, 0)
    ages = sorted(UNMARRIED)
    if age <= ages[0]:
        return UNMARRIED[ages[0]][idx]
    if age >= ages[-1]:
        return UNMARRIED[ages[-1]][idx]
    for a1, a2 in zip(ages, ages[1:]):
        if a1 <= age <= a2:
            r1, r2 = UNMARRIED[a1][idx], UNMARRIED[a2][idx]
            return r1 + (r2 - r1) * (age - a1) / (a2 - a1)
    return UNMARRIED[ages[-1]][idx]


# ── 输出 ────────────────────────────────────────────────

def bar(pct, width=20):
    n = round(pct / 100 * width)
    return "█" * n + "░" * (width - n)


def run(age, gender, salary, savings, married):
    r = {"age": age, "sources": {
        "income": "国家统计局2025年居民收入五等分组（全体居民人均口径，对数正态拟合）",
        "savings": "央行2025末住户存款167.04万亿(人均11.89万) + CHFS个人存款中位数约5万",
        "marriage": "《中国人口和就业统计年鉴2024》2023年抽样分年龄未婚率，锚点间线性插值",
        "life": "国家卫健委2024年人均预期寿命79.0岁",
    }}

    life_pct = min(age / LIFE_EXPECTANCY, 1.0) * 100
    r["life_progress_pct"] = round(life_pct, 1)

    lines = []
    lines.append("┌" + "─" * 46 + "┐")
    lines.append(f"│  人生进度条  {age}岁 / 预期寿命79.0岁")
    lines.append(f"│  {bar(life_pct, 30)} {life_pct:.1f}%")
    lines.append("├" + "─" * 46 + "┤")

    if salary is not None:
        annual = salary * 12
        p = income_percentile(annual)
        r["income_percentile"] = round(p, 1)
        top10 = income_at_percentile(90) / 12
        top5 = income_at_percentile(95) / 12
        r["income_top10_monthly"] = round(top10)
        r["income_top5_monthly"] = round(top5)
        lines.append(f"│  💰 月收入 {salary:,.0f} 元")
        lines.append(f"│  {bar(p)} 超过全国 {p:.1f}% 的人")
        lines.append(f"│     (全体居民口径·含不挣钱的人口)")
        lines.append(f"│     前10%门槛≈月均{top10:,.0f}元 前5%≈{top5:,.0f}元")

    if savings is not None:
        p = savings_percentile(savings)
        r["savings_percentile"] = round(p, 1)
        lines.append(f"│  🏦 存款 {savings:,.0f} 元")
        if savings <= 0:
            lines.append(f"│  {bar(0)} 月光，但你不孤独")
            lines.append(f"│     (个人存款中位数也只有约5万)")
        else:
            lines.append(f"│  {bar(p)} 超过全国 {p:.1f}% 的人")
            lines.append(f"│     (全国个人存款中位数≈5万,人均11.89万)")

    if married is not None:
        um = unmarried_rate(age, gender)
        r["unmarried_rate_same_age"] = round(um, 1)
        g = f"{gender}性" if gender else "人"
        if married:
            lines.append(f"│  💍 已婚 —— 同龄{g}中已婚占 {100-um:.1f}%")
        else:
            lines.append(f"│  💍 未婚 —— 全国{age}岁{g}里 {um:.1f}% 也未婚")
            if um > 50:
                lines.append(f"│     未婚才是你这个年龄的大多数")

    lines.append("├" + "─" * 46 + "┤")

    # 换条路模拟：每月多存钱，5年后存款分位
    if savings is not None:
        lines.append("│  🔮 换条路：从今天起每月多存一笔，5年后——")
        r["what_if"] = []
        for extra in (500, 1000, 2000):
            # 按年利率2%复利，月存
            months, rate = 60, 0.02 / 12
            fv = savings * (1 + rate) ** months + extra * (((1 + rate) ** months - 1) / rate)
            p2 = savings_percentile(fv)
            r["what_if"].append({"extra_monthly": extra, "fv_5y": round(fv),
                                 "percentile": round(p2, 1)})
            lines.append(f"│     每月{extra:>5}元 → {fv/10000:>6.1f}万 → 前{100-p2:.0f}%")

    lines.append("└" + "─" * 46 + "┘")
    lines.append("")
    lines.append("  祛魅三句话：")
    lines.append("  ① 平均数是被富人拉高的，比较请用中位数")
    lines.append("  ② 你朋友圈刷到的是别人挑出来晒的前10%")
    lines.append("  ③ 分位数只说明位置，不定义人生")

    r["card"] = "\n".join(lines)
    return r


def main():
    ap = argparse.ArgumentParser(description="人生进度条 / 同龄人压力检测器")
    ap.add_argument("--age", type=int, required=True, help="年龄")
    ap.add_argument("--gender", choices=["男", "女"], help="性别（婚姻对比用）")
    ap.add_argument("--salary", type=float, help="月收入（元）")
    ap.add_argument("--savings", type=float, help="存款（元）")
    ap.add_argument("--married", type=int, choices=[0, 1], help="是否已婚 0/1")
    ap.add_argument("--json", action="store_true", help="输出 JSON（给 agent 用）")
    a = ap.parse_args()

    if not (16 <= a.age <= 80):
        sys.exit("年龄请输入 16-80")

    r = run(a.age, a.gender, a.salary, a.savings, a.married)
    if a.json:
        card = r.pop("card")
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        print(r["card"])


if __name__ == "__main__":
    main()
