"""Post-hoc mechanism contrasts on the original retrospective test panel."""

import numpy as np
import pandas as pd

from src.diagnostics import exposure_mechanism
from src.evaluation import aggregate, per_user_metrics
from src.recommender import SEED, score_order

POSITIVE_RERANK = "Positive-CF Rerank"
SEEDED_RERANK = "Popularity Rerank (seeded ties)"
MIN_POSITIVE_CF = 1e-12
EXACT_TIE_STREAM = 1


def seeded_tie_rerank(model, profile, penalty, user_id, *, k=10):
    """Replace only the final movie-ID key with a fixed per-user permutation."""
    candidates = profile.candidates
    scores = model.rerank_scores(profile, penalty)[candidates]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, user_id, EXACT_TIE_STREAM]))
    priority = rng.permutation(len(candidates))
    order = np.lexsort((priority, -model.counts[candidates], -scores))
    return candidates[order[:k]]


def positive_cf_rerank(model, profile, penalty, *, k=10):
    """Rerank the positive raw-CF subset, then fill in penalty-free CF order."""
    candidates = profile.candidates
    raw = model.raw_cf_scores(profile.known, profile.weights)
    positive = candidates[raw[candidates] > MIN_POSITIVE_CF]
    ranked = score_order(positive, model.rerank_scores(profile, penalty),
                         model.counts, model.movie_ids)[:k]
    if len(ranked) == k:
        return ranked, 0

    baseline = model.recommend(profile, "Item CF", k=k)
    fill = baseline[~np.isin(baseline, ranked)][:k - len(ranked)]
    return np.concatenate([ranked, fill]), len(fill)


def mechanism_comparison(model, panel, original_rankings, penalty, *, k=10):
    """Hold the cohort, labels, candidates, and previously selected λ fixed."""
    by_method = {name: original_rankings[name] for name in ("Item CF", "Popularity Rerank")}
    by_method[SEEDED_RERANK] = {}
    by_method[POSITIVE_RERANK] = {}
    fills = []
    for user, profile in panel.profiles.items():
        by_method[SEEDED_RERANK][user] = seeded_tie_rerank(model, profile, penalty, user, k=k)
        ranked, fill = positive_cf_rerank(model, profile, penalty, k=k)
        by_method[POSITIVE_RERANK][user] = ranked
        fills.append(fill)

    rows = []
    for method, lists in by_method.items():
        users = per_user_metrics(model, panel, lists, k)
        totals = aggregate(model, lists, users.index, users, k)
        mechanism, _, _ = exposure_mechanism(model, panel, lists, k=k)
        rows.append({
            "method": method, "lambda": 0.0 if method == "Item CF" else penalty,
            **{key: totals[key] for key in (
                "users", "positions", "precision", "recall", "ndcg", "long_tail_share",
                "catalog_coverage", "exposure_gini", "head1_share", "avg_train_rating_count",
            )},
            **{key: mechanism[key] for key in (
                "unique_movies", "unique_tail_movies", "tail_positions",
                "tail_positions_top_five_tail_movies", "tail_positions_without_profile_link",
                "all_positions_without_profile_link", "all_positions_without_profile_link_share",
            )},
            "constraint_fallback_positions": sum(fills) if method == POSITIVE_RERANK else 0,
            "constraint_fallback_users": sum(n > 0 for n in fills) if method == POSITIVE_RERANK else 0,
        })
    return pd.DataFrame(rows)
