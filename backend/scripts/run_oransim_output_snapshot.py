"""Generate the deterministic synthetic scenario scoring snapshot (Appendix F)."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from oransim.world_model.xhs_outcome import XHSOutcomeModel
from run_oransim_campaign_case_study import hash_embed

ROOT = Path(__file__).resolve().parents[2]

NICHES = [
    "美妆",
    "护肤",
    "母婴",
    "美食",
    "穿搭",
    "数码",
    "旅行",
    "健身",
    "家居",
    "理财",
    "潮玩",
    "宠物",
    "汽车",
    "医疗",
    "教育",
]
KPI_NAMES = ["exp", "read", "like", "coll", "comm"]
KOL_TIERS = [
    ("nano", 5_000, 30_000),
    ("mid", 80_000, 300_000),
    ("head", 800_000, 3_000_000),
]
BUDGET_BUCKETS_CNY = [
    ("low", 5_000, 15_000),
    ("mid", 30_000, 100_000),
    ("high", 200_000, 600_000),
]
DURATION_CHOICES_SEC = [10.0, 15.0, 30.0, 45.0]
POST_TYPES = ["video", "image"]
CAPTION_TEMPLATES = {
    "美妆": ["新色号试色 vlog", "口红测评 持妆 12h", "粉底液 显白测评"],
    "护肤": ["秋冬面膜分享", "防晒霜实测 紫外线", "敏感肌精华推荐"],
    "母婴": ["6 个月辅食打卡", "婴儿推车 出街实测", "妈妈包必备清单"],
    "美食": ["居家咖啡馆复刻", "周末早午餐摆盘", "10 分钟空气炸锅食谱"],
    "穿搭": ["秋冬通勤穿搭", "ootd 周末轻装", "vintage 牛仔搭配"],
    "数码": ["新机开箱评测", "降噪耳机横评", "笔记本 学生本推荐"],
    "旅行": ["大理 4 天 3 晚攻略", "京都赏枫路线", "周末 city walk 路线"],
    "健身": ["居家 HIIT 21 天", "瑜伽柔韧训练", "跑步配速进阶"],
    "家居": ["小户型收纳改造", "宿舍桌面好物", "厨房动线优化"],
    "理财": ["定投基金记账", "新手指数基金 入门", "信用卡羊毛攻略"],
    "潮玩": ["盲盒开箱抽中隐藏", "手办柜布置 vlog", "Jellycat 收藏分享"],
    "宠物": ["猫咪干粮测评", "幼犬训练 7 日记", "猫窝清洁日常"],
    "汽车": ["新能源车 提车 vlog", "试驾 800 公里实测", "改装方向盘体验"],
    "医疗": ["保健品挑选避坑", "口腔正畸记录", "睡眠监测 一周复盘"],
    "教育": ["考研背单词法", "留学文书修改记录", "公考申论入门"],
}


def draw_samples(
    n: int,
    seed: int,
    model: XHSOutcomeModel,
    base_post_time: datetime,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    text = []
    hand = []
    for i in range(n):
        niche = NICHES[int(rng.integers(0, len(NICHES)))]
        tier_name, tier_lo, tier_hi = KOL_TIERS[int(rng.integers(0, len(KOL_TIERS)))]
        budget_name, budget_lo, budget_hi = BUDGET_BUCKETS_CNY[
            int(rng.integers(0, len(BUDGET_BUCKETS_CNY)))
        ]
        author_fans = int(rng.integers(tier_lo, tier_hi + 1))
        budget_cny = int(rng.integers(budget_lo, budget_hi + 1))
        cap_pool = CAPTION_TEMPLATES[niche]
        caption = cap_pool[int(rng.integers(0, len(cap_pool)))]
        caption_variant = f"{caption} #{i:04d}"
        post_type = POST_TYPES[int(rng.integers(0, len(POST_TYPES)))]
        duration_sec = (
            float(DURATION_CHOICES_SEC[int(rng.integers(0, len(DURATION_CHOICES_SEC)))])
            if post_type == "video"
            else 0.0
        )
        img_count = int(rng.integers(1, 9)) if post_type == "image" else 0
        # Stable embedding seed per row → identical across runs with same outer seed
        emb_seed = int(rng.integers(0, 2**31 - 1))
        caption_emb = hash_embed(caption_variant, seed_offset=emb_seed)
        desc_emb = hash_embed("desc::" + caption_variant, seed_offset=emb_seed)
        # exposure regime: random vs platform_recommend (advertiser-side what-if)
        regime = "random" if rng.random() < 0.5 else "platform_recommend"
        note_age_days = float(rng.integers(0, 180))
        text.append(np.concatenate([caption_emb, desc_emb]))
        features = np.zeros(55, dtype=np.float32)
        features[:3] = [np.log1p(author_fans), duration_sec / 60, duration_sec > 0]
        features[3 + NICHES.index(niche)] = 1
        features[48:] = [
            np.sin(2 * np.pi * base_post_time.hour / 24),
            np.cos(2 * np.pi * base_post_time.hour / 24),
            np.sin(2 * np.pi * base_post_time.weekday() / 7),
            np.cos(2 * np.pi * base_post_time.weekday() / 7),
            img_count / 20,
            post_type != "video",
            note_age_days / 180,
        ]
        hand.append(features)
        rows.append(
            {
                "seed": int(seed),
                "row_index": i,
                "niche": niche,
                "caption": caption_variant,
                "post_type": post_type,
                "duration_sec": duration_sec,
                "img_count": img_count,
                "kol_tier": tier_name,
                "author_fans": author_fans,
                "budget_bucket": budget_name,
                "budget_cny": budget_cny,
                "exposure_regime": regime,
                "note_age_days": note_age_days,
                "world_model_version": model.metadata["version"],
            }
        )
    predicted = model.predict(model.prepare_features(np.asarray(text), np.asarray(hand)))
    for i, row in enumerate(rows):
        values = {name: float(predicted[name][i]) for name in KPI_NAMES if name != "exp"}
        values["exp"] = 8 * values["read"]
        for name, value in values.items():
            row[name] = value
            row[f"{name}_per_fan"] = value / row["author_fans"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/prelaunch/snapshot")
    args = parser.parse_args()
    model = XHSOutcomeModel(ROOT / "models/xhs_outcome/v3_1")
    rows = []
    for seed in (42, 137, 256):
        rows.extend(draw_samples(1000, seed, model, datetime(2026, 5, 5, 12)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "scenarios.jsonl").open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    frame = pd.DataFrame(rows)
    summary = frame[["read", "like", "coll", "comm"]].agg(["mean", "std"]).to_dict()
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
