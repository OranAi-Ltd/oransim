"""Features frozen before the random window, except prior exposure counts."""

import numpy as np
import pandas as pd
from scipy import sparse

INTERACTIONS = ["is_like", "is_comment", "is_forward", "is_follow"]
LOG_COLS = ["user_id", "video_id", "date", "time_ms", "is_click", "tab", "is_rand"] + INTERACTIONS


def past_counts(user, timestamp):
    """Count [t-24h,t); simultaneous events do not count each other."""
    result = np.zeros(len(user), dtype=np.int64)
    order = np.lexsort((timestamp, user))
    sorted_user, sorted_time = user[order], timestamp[order]
    edges = np.r_[0, np.flatnonzero(np.diff(sorted_user)) + 1, len(user)]
    for start, end in zip(edges[:-1], edges[1:], strict=False):
        t = sorted_time[start:end]
        result[order[start:end]] = np.searchsorted(t, t, side="left") - np.searchsorted(
            t, t - 86400000, side="left"
        )
    return result


def history_features(history, events, users, videos):
    """Count user-tag history and look up prior user-author exposure pairs."""
    tags = [sorted(set(str(v).split(","))) if pd.notna(v) else [] for v in videos.tag]
    tag_index = {tag: i for i, tag in enumerate(sorted({t for ts in tags for t in ts}))}
    vr, tc = [], []
    for i, ts in enumerate(tags):
        for tag in ts:
            vr.append(i)
            tc.append(tag_index[tag])
    vt = sparse.csr_matrix((np.ones(len(vr)), (vr, tc)), shape=(len(videos), len(tag_index)))
    ui = pd.Index(users.user_id)
    vi = pd.Index(videos.video_id)
    hu = ui.get_indexer(history.user_id)
    hv = vi.get_indexer(history.video_id)
    eu = ui.get_indexer(events.user_id)
    ev = vi.get_indexer(events.video_id)
    assert min(hu.min(), hv.min(), eu.min(), ev.min()) >= 0
    positive = history[INTERACTIONS].eq(1).any(axis=1).to_numpy()
    uv = sparse.csr_matrix(
        (np.ones(positive.sum()), (hu[positive], hv[positive])), shape=(len(users), len(videos))
    )
    ut = (uv @ vt).tocsr()
    un = np.sqrt(ut.multiply(ut).sum(axis=1)).A1
    vn = np.sqrt(vt.multiply(vt).sum(axis=1)).A1
    # Chunk to avoid materializing a million-row sparse user-tag matrix.
    cosine = np.zeros(len(events))
    for start in range(0, len(events), 100000):
        end = min(start + 100000, len(events))
        u = eu[start:end]
        v = ev[start:end]
        dot = ut[u].multiply(vt[v]).sum(axis=1).A1
        denom = un[u] * vn[v]
        cosine[start:end] = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
    authors = pd.to_numeric(videos.author_id, errors="coerce").fillna(-1).to_numpy()
    au = pd.Index(sorted(set(authors[authors >= 0])))
    ai = au.get_indexer(authors)
    base = len(au)
    seen = np.unique(hu[ai[hv] >= 0] * base + ai[hv[ai[hv] >= 0]])
    creator = (ai[ev] >= 0) & np.isin(eu * base + ai[ev], seen)
    return np.clip(cosine, 0, 1), creator.astype(float), un[eu] == 0, vn[ev] == 0, len(tag_index)


def load_features(raw, protocol):
    sources = protocol["inputs"]
    users = pd.read_csv(raw / sources["users"])
    videos = pd.read_csv(raw / sources["videos"])
    history = pd.read_csv(raw / sources["history"], usecols=LOG_COLS)
    events = pd.read_csv(raw / sources["random"], usecols=LOG_COLS)
    assert users.user_id.is_unique and videos.video_id.is_unique
    assert history.date.between(20220408, 20220421).all()
    assert events.date.between(20220422, 20220508).all() and events.is_rand.eq(1).all()
    assert history.time_ms.max() < events.time_ms.min()
    for frame in [history, events]:
        assert frame[["is_click"] + INTERACTIONS].isin([0, 1]).all().all()
        assert not frame.isna().any().any()
    cosine, creator, no_history, no_tags, n_tags = history_features(history, events, users, videos)
    joined_u = users.set_index("user_id").loc[events.user_id].reset_index(drop=True)
    joined_v = videos.set_index("video_id").loc[events.video_id].reset_index(drop=True)
    base = pd.DataFrame(
        {
            "content_match": (cosine + 1) / 2,
            "activity": joined_u.user_active_degree.map(protocol["features"]["activity_mapping"]),
            "creator_match": creator,
        }
    )
    assert base.activity.notna().all()
    for name, value in protocol["features"]["constants"].items():
        if name != "kappa":
            base[name] = value
    count = past_counts(events.user_id.to_numpy(), events.time_ms.to_numpy())
    extra = pd.DataFrame(index=events.index)
    for col in ["follow_user_num", "fans_user_num", "friend_user_num", "register_days"]:
        x = pd.to_numeric(joined_u[col], errors="coerce")
        extra["user_log_" + col] = np.log1p(x.where(x >= 0))
    for col in ["video_duration", "server_width", "server_height"]:
        x = pd.to_numeric(joined_v[col], errors="coerce")
        extra["video_log_" + col] = np.log1p(x.where(x >= 0))
    for col in protocol["features"]["M2_categorical"]:
        extra[col] = joined_v[col].fillna("UNKNOWN").astype(str)
    history["engage"] = (history.is_click.eq(1) & history[INTERACTIONS].eq(1).any(axis=1)).astype(
        int
    )
    for entity in ["user", "video"]:
        key = entity + "_id"
        stats = history.groupby(key).agg(
            exposures=("is_click", "size"), clicks=("is_click", "sum"), engages=("engage", "sum")
        )
        n = events[key].map(stats.exposures).fillna(0).to_numpy()
        extra[entity + "_history_log_exposures"] = np.log1p(n)
        for dest, source in [("click", "clicks"), ("engage", "engages")]:
            positives = events[key].map(stats[source]).fillna(0).to_numpy()
            extra[entity + "_history_" + dest + "_rate"] = (positives + 0.5) / (n + 1)
    click = events.is_click.to_numpy()
    any_engage = events[INTERACTIONS].eq(1).any(axis=1).to_numpy()
    joint = (click.astype(bool) & any_engage).astype(int)
    audit = {
        "history_rows": len(history),
        "history_users": int(history.user_id.nunique()),
        "history_dates": [int(history.date.min()), int(history.date.max())],
        "random_rows": len(events),
        "random_users": int(events.user_id.nunique()),
        "random_videos": int(events.video_id.nunique()),
        "random_dates": [int(events.date.min()), int(events.date.max())],
        "random_date_counts": {
            str(k): int(v) for k, v in events.date.value_counts().sort_index().items()
        },
        "random_tab_counts": {str(k): int(v) for k, v in events.tab.value_counts().items()},
        "click_positives": int(click.sum()),
        "any_engage_positives": int(any_engage.sum()),
        "engage_without_click": int((any_engage & (click == 0)).sum()),
        "joint_engage_positives": int(joint.sum()),
        "positive_history_rows": int(history[INTERACTIONS].eq(1).any(axis=1).sum()),
        "tag_vocabulary_size": n_tags,
        "cos_zero_rows": int((cosine == 0).sum()),
        "no_positive_tag_history_rows": int(no_history.sum()),
        "missing_video_tags_rows": int(no_tags.sum()),
        "historical_author_match_rows": int(creator.sum()),
        "activity_categories": {
            str(k): int(v) for k, v in joined_u.user_active_degree.value_counts().items()
        },
        "fatigue_count_max": int(count.max()),
        "extra_missing_counts": {
            c: int(extra[c].isna().sum()) for c in protocol["features"]["M2_numeric"]
        },
    }
    return events, base, extra, count, click, joint, cosine == 0, no_history, audit
