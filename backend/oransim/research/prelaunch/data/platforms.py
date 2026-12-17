"""Platform-level priors: CPM, ECPM baselines, audience reach dynamics.

Sources for audience multipliers:
  - 抖音 Douyin:       QuestMobile《2024 年新媒体生态盘点》+ Statista 2024
  - 小红书 XHS:        QuestMobile 同上（5 platform 里 cited 最 solid）
                       女 65 % / tier1+2 55.4 % / ≤24岁 34 %
  - 微信视频号:        行业估算
  - B 站 Bilibili:     Bilibili 2024 年报 + QuestMobile
  - 快手 Kuaishou:     快手 2024 H1 报 + QuestMobile 下沉数据
  - TikTok/Instagram/YouTube: ⚠️ 合理推断，非真实数据源

全国 baseline（见 data/population.py）:
  - 女 48.7 % / tier1+2 24 % / 15-44 = 52 %

每个 multiplier = platform_share / baseline_share，clamp [0.6, 1.8]。
Supported keys: female_boost · male_boost · tier1_boost (≤1=一线新一线)
  · tier3_boost (≥2=三线及以下) · young_boost (≤2=15-44) ·
  senior_boost (≥4=55+)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PlatformConfig:
    name: str
    cpm_cny: float  # cost per 1000 impressions
    conversion_cost: float  # cost per action estimate
    cold_start_days: float
    algo_diversity: float  # 0..1 : how broadly the recommender explores
    audience_skew: dict[str, float]  # soft biases applied on top of agent platform_activity


PLATFORMS: dict[str, PlatformConfig] = {
    "douyin": PlatformConfig(
        name="douyin",
        cpm_cny=35.0,
        conversion_cost=4.5,
        cold_start_days=0.5,
        algo_diversity=0.85,
        audience_skew={
            # Statista 2024 cited: 男 53 % / 女 47 %
            "female_boost": 0.97,
            "male_boost": 1.03,
            # QuestMobile 2024 narrative: Douyin tier1+2 > 全国，低于 XHS/B.
            "tier1_boost": 1.6,
            "tier3_boost": 0.85,
            # 整体跟全国基本平，轻微年轻偏
            "young_boost": 1.05,
            "senior_boost": 0.7,
        },
    ),
    "xhs": PlatformConfig(
        name="xhs",
        cpm_cny=48.0,
        conversion_cost=3.2,
        cold_start_days=1.2,
        algo_diversity=0.65,
        audience_skew={
            # QuestMobile 2024: 女 65 % → 65/48.7 ≈ 1.33
            "female_boost": 1.33,
            "male_boost": 0.68,
            # tier1+2 55.4 % → 55.4/24 ≈ 2.31, cap 1.8
            "tier1_boost": 1.8,
            "tier3_boost": 0.6,
            # 15-44 ≈ 73 % → 73/52 ≈ 1.4
            "young_boost": 1.4,
            "senior_boost": 0.6,
        },
    ),
    "wechat_video": PlatformConfig(
        # ⚠️ 海外平台/冷门平台参数为合理推断 · 非真实数据源
        name="wechat_video",
        cpm_cny=40.0,
        conversion_cost=5.0,
        cold_start_days=1.5,
        algo_diversity=0.55,
        audience_skew={
            # 视频号偏中老年女性 + 一线；算法推荐保守
            "female_boost": 1.08,
            "male_boost": 1.0,
            "tier1_boost": 1.4,
            "tier3_boost": 0.8,
            "young_boost": 0.85,
            "senior_boost": 1.2,
        },
    ),
    "bilibili": PlatformConfig(
        # ⚠️ 海外平台/冷门平台参数为合理推断 · 非真实数据源
        name="bilibili",
        cpm_cny=30.0,
        conversion_cost=4.8,
        cold_start_days=2.0,
        algo_diversity=0.8,
        audience_skew={
            # B 站：年轻男性 + 一线二线；弹幕/兴趣分发强
            "female_boost": 0.85,
            "male_boost": 1.15,
            "tier1_boost": 1.6,
            "tier3_boost": 0.65,
            "young_boost": 1.45,
            "senior_boost": 0.5,
        },
    ),
    "kuaishou": PlatformConfig(
        # ⚠️ 海外平台/冷门平台参数为合理推断 · 非真实数据源
        name="kuaishou",
        cpm_cny=28.0,
        conversion_cost=3.8,
        cold_start_days=0.8,
        algo_diversity=0.75,
        audience_skew={
            # 快手：下沉市场为主，中年偏多
            "female_boost": 1.0,
            "male_boost": 1.0,
            "tier1_boost": 0.75,
            "tier3_boost": 1.35,
            "young_boost": 0.95,
            "senior_boost": 1.1,
        },
    ),
    "tiktok": PlatformConfig(
        # ⚠️ 海外平台/冷门平台参数为合理推断 · 非真实数据源
        name="tiktok",
        cpm_cny=52.0,
        conversion_cost=6.2,
        cold_start_days=0.6,
        algo_diversity=0.9,
        audience_skew={
            # TikTok：全球化，算法极强，年轻用户为主
            "female_boost": 1.02,
            "male_boost": 0.98,
            "tier1_boost": 1.2,
            "tier3_boost": 0.9,
            "young_boost": 1.3,
            "senior_boost": 0.6,
        },
    ),
    "instagram": PlatformConfig(
        # ⚠️ 海外平台/冷门平台参数为合理推断 · 非真实数据源
        name="instagram",
        cpm_cny=58.0,
        conversion_cost=7.0,
        cold_start_days=1.5,
        algo_diversity=0.7,
        audience_skew={
            # Instagram：女性 + 一线城市 + 年轻；CPM 最高
            "female_boost": 1.25,
            "male_boost": 0.75,
            "tier1_boost": 1.5,
            "tier3_boost": 0.65,
            "young_boost": 1.25,
            "senior_boost": 0.55,
        },
    ),
    "youtube": PlatformConfig(
        # ⚠️ 海外平台/冷门平台参数为合理推断 · 非真实数据源
        name="youtube",
        cpm_cny=45.0,
        conversion_cost=6.5,
        cold_start_days=2.5,
        algo_diversity=0.85,
        audience_skew={
            # YouTube：宽年龄，轻男性偏，一线稍高
            "female_boost": 0.92,
            "male_boost": 1.08,
            "tier1_boost": 1.1,
            "tier3_boost": 0.85,
            "young_boost": 1.0,
            "senior_boost": 0.8,
        },
    ),
}


def budget_to_impressions(budget_cny: float, platform: str) -> float:
    cfg = PLATFORMS[platform]
    return 1000.0 * budget_cny / cfg.cpm_cny
