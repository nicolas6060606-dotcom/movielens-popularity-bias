"""Full-catalog evaluation and paired user-level uncertainty."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from src.data import GENRES, time_audit, utc
from src.recommender import KS, LIKE_THRESHOLD, PENALTIES, SEED, ItemModel

METHODS = ("Random", "Most Popular", "Item CF", "Popularity Rerank")
PAIR_METRICS = ("precision", "recall", "ndcg", "long_tail_share", "mean_log_popularity")


@dataclass
class Panel:
    truth: dict
    profiles: dict
    audit: dict


def make_panel(model, train, heldout, *, previous=None, threshold=LIKE_THRESHOLD):
    """The prior panel can update a user's profile after validation is finished."""
    warm_user = heldout.userId.isin(model.histories)
    warm_movie = heldout.movieId.isin(model.index)
    eligible = heldout[warm_user & warm_movie]
    relevant = eligible[eligible.rating >= threshold]
    prior = {} if previous is None else {
        int(user): dict(zip(rows.movieId, rows.rating))
        for user, rows in previous.groupby("userId", sort=True)
    }

    truth, profiles = {}, {}
    short_lists = 0
    for user, rows in relevant.groupby("userId", sort=True):
        history = model.histories[user] | prior.get(user, {})
        profile = model.profile(history)
        if len(profile.candidates) < max(KS):
            short_lists += 1
            continue
        positives = {model.index[movie] for movie in rows.movieId}
        if positives.intersection(profile.known):
            raise ValueError("Held-out target overlaps with a user profile")
        truth[user] = positives
        profiles[user] = profile

    audit = {
        "threshold": threshold, "raw_rows": len(heldout),
        "raw_users": int(heldout.userId.nunique()), "raw_movies": int(heldout.movieId.nunique()),
        "first_utc": utc(heldout.timestamp.min()), "last_utc": utc(heldout.timestamp.max()),
        "cold_user_rows_only": int((~warm_user & warm_movie).sum()),
        "cold_movie_rows_only": int((warm_user & ~warm_movie).sum()),
        "cold_both_rows": int((~warm_user & ~warm_movie).sum()),
        "cold_users": int(heldout.loc[~warm_user, "userId"].nunique()),
        "cold_movies": int(heldout.loc[~warm_movie, "movieId"].nunique()),
        "excluded_cold_relevant_rows": int((heldout.rating.ge(threshold) & ~(warm_user & warm_movie)).sum()),
        "warm_rows": len(eligible), "warm_users": int(eligible.userId.nunique()),
        "warm_movies": int(eligible.movieId.nunique()),
        "warm_below_threshold_rows": int(eligible.rating.lt(threshold).sum()),
        "warm_users_no_relevant": int(eligible.userId.nunique() - relevant.userId.nunique()),
        "training_users_no_warm_holdout_rows": len(model.histories) - eligible.userId.nunique(),
        "users_fewer_than_20_candidates": short_lists,
        "evaluated_users": len(truth), "evaluated_relevant_rows": sum(map(len, truth.values())),
        "catalog_movies": len(model.movie_ids), "training_users": len(model.histories),
        "train_rows": len(train), "train_first_utc": utc(train.timestamp.min()),
        "train_last_utc": utc(train.timestamp.max()),
        "min_candidates": min((len(p.candidates) for p in profiles.values()), default=0),
        "max_candidates": max((len(p.candidates) for p in profiles.values()), default=0),
        "popularity_fallback_users": sum(p.used_popularity_fallback for p in profiles.values()),
        "users_with_validation_profile_updates": sum(user in prior for user in profiles),
    } | time_audit(train, heldout)
    return Panel(truth, profiles, audit)


def accuracy(recommended, relevant, k):
    hits = np.array([item in relevant for item in recommended[:k]])
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ideal = discounts[:min(k, len(relevant))].sum()
    return {
        "precision": float(hits.sum() / k),
        "recall": float(hits.sum() / len(relevant)) if relevant else np.nan,
        "ndcg": float(hits @ discounts[:len(hits)] / ideal) if ideal else np.nan,
    }


def exposure_counts(lists, size):
    return np.bincount(np.concatenate(list(lists)), minlength=size)


def lorenz(counts):
    ordered = np.sort(np.asarray(counts, dtype=float))
    positions = np.linspace(0, 1, len(ordered) + 1)
    cumulative = np.insert(np.cumsum(ordered), 0, 0.0)
    if cumulative[-1] == 0:
        return positions, positions.copy()
    return positions, cumulative / cumulative[-1]


def gini(counts):
    x, y = lorenz(counts)
    return float(1 - 2 * np.trapezoid(y, x))


def genre_sets(movies, movie_ids):
    return [
        frozenset(text.split("|")) & GENRES
        for text in movies.set_index("movieId").loc[movie_ids, "genres"]
    ]


def genre_diversity(indices, genres):
    known = [genres[i] for i in indices if genres[i]]
    distances = [1 - len(a & b) / len(a | b) for a, b in combinations(known, 2)]
    return float(np.mean(distances)) if distances else np.nan


def rank_panel(model, panel, method, penalty=0):
    return {user: model.recommend(profile, method, k=max(KS), penalty=penalty, user_id=int(user))
            for user, profile in panel.profiles.items()}


def per_user_metrics(model, panel, lists, k, genres=None):
    rows = []
    for user, truth in panel.truth.items():
        ranked = lists[user][:k]
        rows.append(accuracy(ranked, truth, k) | {
            "userId": user, "long_tail_share": model.long_tail[ranked].mean(),
            "mean_log_popularity": model.popularity[ranked].mean(),
            "genre_diversity": genre_diversity(ranked, genres) if genres is not None else np.nan,
        })
    return pd.DataFrame(rows).set_index("userId")


def aggregate(model, lists, users, per_user, k):
    counts = exposure_counts((lists[user][:k] for user in users), len(model.movie_ids))
    total = int(counts.sum())
    return per_user.mean().to_dict() | {
        "users": len(users), "positions": total, "unique_movies": int(np.count_nonzero(counts)),
        "catalog_coverage": np.count_nonzero(counts) / len(counts),
        "avg_train_rating_count": float(counts @ model.counts / total),
        "exposure_gini": gini(counts), "genre_users": int(per_user.genre_diversity.count()),
    } | {
        f"head{percent}_share": counts[model.heads[percent]].sum() / total
        for percent in (1, 5, 10)
    }


def tune(model, validation, *, genres):
    """Sweep validation only. Maximize tail share subject to retaining 95% of CF NDCG."""
    rows = []
    for penalty in PENALTIES:
        lists = rank_panel(model, validation, "Popularity Rerank", penalty)
        users = per_user_metrics(model, validation, lists, 10, genres)
        rows.append(aggregate(model, lists, users.index, users, 10) | {"lambda": penalty})
    sweep = pd.DataFrame(rows)
    floor = 0.95 * sweep.loc[0, "ndcg"]
    sweep["ndcg_floor"] = floor
    sweep["within_tolerance"] = sweep.ndcg >= floor - 1e-12
    finalists = sweep[sweep.within_tolerance].sort_values(
        ["long_tail_share", "ndcg", "lambda"], ascending=[False, False, True])
    penalty = float(finalists.iloc[0]["lambda"])
    sweep["selected"] = sweep["lambda"].eq(penalty)
    return penalty, sweep


def evaluate(model, panel, penalty, *, genres, ks=KS):
    rows, per_user, rankings = [], {}, {}
    for method in METHODS:
        lists = rank_panel(model, panel, method, penalty)
        rankings[method] = lists
        for k in ks:
            metrics = per_user_metrics(model, panel, lists, k, genres)
            per_user[(method, k)] = metrics
            rows.append(aggregate(model, lists, metrics.index, metrics, k) | {
                "method": method, "k": k,
                "lambda": penalty if method == "Popularity Rerank" else 0.0,
            })
    return pd.DataFrame(rows), per_user, rankings


def paired_bootstrap(per_user, *, samples=3000):
    comparisons = [
        ("Item CF", "Most Popular"),
        ("Popularity Rerank", "Item CF"),
        ("Popularity Rerank", "Most Popular"),
    ]
    rows = []
    for left, right in comparisons:
        a = per_user[(left, 10)][list(PAIR_METRICS)]
        b = per_user[(right, 10)][list(PAIR_METRICS)]
        if not a.index.equals(b.index):
            raise ValueError("Paired bootstrap needs identical user IDs in the same order")
        diff = (a - b).to_numpy()
        rng = np.random.default_rng(SEED)
        indices = rng.integers(0, len(a), size=(samples, len(a)))
        draws = diff[indices].mean(axis=1)
        low, high = np.quantile(draws, [.025, .975], axis=0)
        for metric, estimate, lower, upper in zip(PAIR_METRICS, diff.mean(axis=0), low, high):
            rows.append({"method": left, "reference": right, "metric": metric,
                         "difference": estimate, "ci_low": lower, "ci_high": upper,
                         "users": len(a), "bootstrap_samples": samples})
    return pd.DataFrame(rows)


def preference_groups(model, per_user):
    history = pd.Series({user: model.history_popularity(ratings)
                         for user, ratings in model.histories.items()}, name="history_log_popularity")
    ordered = history.dropna().rename_axis("userId").reset_index().sort_values(
        ["history_log_popularity", "userId"])
    names = ("Lower popularity", "Middle popularity", "Higher popularity")
    groups = pd.Series(dict(zip(ordered.userId, np.repeat(
        names, [len(part) for part in np.array_split(np.arange(len(ordered)), 3)]))), name="group")
    rows = []
    for method in METHODS:
        users = per_user[(method, 10)].join(history).join(groups)
        users["popularity_gap"] = users.mean_log_popularity - users.history_log_popularity
        for name in names:
            group = users[users.group == name]
            columns = ["ndcg", "history_log_popularity", "mean_log_popularity",
                       "popularity_gap", "long_tail_share"]
            rows.append(group[columns].mean().to_dict() | {
                "method": method, "group": name, "users": len(group),
                "training_users_in_group": int(groups.eq(name).sum()),
                "test_users_without_training_likes": int(users.group.isna().sum()),
            })
    return pd.DataFrame(rows)


def fit_validation(train, validation, movies):
    model = ItemModel(train)
    genres = genre_sets(movies, model.movie_ids)
    panel = make_panel(model, train, validation)
    chosen, sweep = tune(model, panel, genres=genres)
    return model, genres, panel, chosen, sweep
