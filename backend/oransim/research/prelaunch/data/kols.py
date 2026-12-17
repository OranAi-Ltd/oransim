"""Mock KOL (influencer) library."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .creatives import _hash_emb


@dataclass
class KOL:
    id: str
    name: str
    platform: str  # "douyin" / "xhs" / ...
    fan_count: int
    interaction_rate: float
    price_cny: int
    niche: str  # "beauty" / "mom" / "tech" / "food" / ...
    emb: np.ndarray  # (64,) — audience interest fingerprint


# 与 kol_content_match._NICHE_ZH_MAP 对齐 · 14 个 niche
# 任何一个英文 key 在这里缺失，caption 嗅到该 niche 后 pick_kol_by_spec 就会因
# `or cand` 退回全池，让 soul_llm 看到错误的 kol_niche（盲盒 → 旅行 即此类错配）。
NICHES = [
    "beauty",
    "skincare",
    "mom",
    "tech",
    "food",
    "fashion",
    "fitness",
    "finance",
    "travel",
    "home",
    "chaowan",
    "pet",
    "auto",
    "healthcare",
    "education",
]
NICHE_BIAS_CAPTIONS = {
    "beauty": "美妆 口红 粉底 测评",
    "skincare": "护肤 面膜 精华 防晒",
    "mom": "母婴 育儿 妈妈 辅食",
    "tech": "数码 机械 评测 极客",
    "food": "美食 探店 做饭 家常",
    "fashion": "穿搭 vintage 设计师 小众",
    "fitness": "健身 减脂 跑步 瑜伽",
    "finance": "理财 基金 省钱 性价比",
    "travel": "旅行 vlog 攻略 风景",
    "home": "家居 收纳 装修 家具",
    "chaowan": "潮玩 盲盒 手办 泡泡玛特",
    "pet": "宠物 猫咪 狗狗 铲屎官",
    "auto": "汽车 试驾 新能源车 改装",
    "healthcare": "医疗 保健品 体检 口腔",
    "education": "教育 留学 考研 备考",
}


def generate_kol_library(n_per_platform: int = 50, seed: int = 7) -> list[KOL]:
    rng = np.random.default_rng(seed)
    kols = []
    for platform in ["douyin", "xhs"]:
        for i in range(n_per_platform):
            niche = rng.choice(NICHES)
            # fan count log-uniform from 10k to 10M
            fans = int(10 ** rng.uniform(4, 7))
            inter = float(np.clip(rng.normal(0.04, 0.02), 0.005, 0.15))
            # price ≈ fans * inter * market_rate
            price = int(fans * inter * rng.uniform(2, 8))
            emb = _hash_emb(NICHE_BIAS_CAPTIONS[niche], seed_offset=i)
            kols.append(
                KOL(
                    id=f"{platform}_{niche}_{i:03d}",
                    name=f"{niche}达人#{i:03d}",
                    platform=platform,
                    fan_count=fans,
                    interaction_rate=inter,
                    price_cny=price,
                    niche=niche,
                    emb=emb,
                )
            )
    return kols


def pick_kol_by_spec(kols: list[KOL], platform: str, niche: str = None, budget: int = None) -> KOL:
    cand = [k for k in kols if k.platform == platform]
    if niche:
        cand = [k for k in cand if k.niche == niche] or cand
    if budget:
        cand = [k for k in cand if k.price_cny <= budget] or cand
    if not cand:
        return kols[0]
    return max(cand, key=lambda k: k.interaction_rate * np.log(k.fan_count))
