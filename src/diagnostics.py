"""Reproduce the independent review's timeline, cohort, and exposure checks."""

import numpy as np
import pandas as pd

from src.evaluation import exposure_counts, gini


def timeline_diagnostic(train, heldout, model, panel):
    """Count target-time mismatches in the retrospective catalog."""
    first_observed = heldout.movieId.map(train.groupby("movieId").timestamp.min())
    misplaced = first_observed.ge(heldout.timestamp)
    eligible_positive = (
        heldout.userId.isin(panel.truth)
        & heldout.movieId.isin(model.index)
        & heldout.rating.ge(panel.audit["threshold"])
    )
    affected = heldout[misplaced & eligible_positive]
    positive_count = sum(map(len, panel.truth.values()))
    assert eligible_positive.sum() == positive_count
    overlap = int(heldout.timestamp.le(train.timestamp.max()).sum())
    return {
        "test_rows": len(heldout),
        "at_or_before_last_training_row": overlap,
        "at_or_before_last_training_share": overlap / len(heldout),
        "test_rows_movie_first_train_at_or_after_target": int(misplaced.sum()),
        "eligible_positive_rows": positive_count,
        "eligible_positive_movie_first_train_at_or_after_target": len(affected),
        "eligible_positive_share_affected": len(affected) / positive_count,
        "eligible_users_with_affected_positive": int(affected.userId.nunique()),
    }


def global_cohort(model, heldout, validation, test, *, k=10):
    warm = heldout[heldout.userId.isin(model.histories)]
    warm_catalog = warm[warm.movieId.isin(model.index)]
    both = set(validation.truth) & set(test.truth)
    return {
        "test_rows": len(heldout),
        "test_window_users": int(heldout.userId.nunique()),
        "test_users_seen_in_train": int(warm.userId.nunique()),
        "test_users_with_warm_movie": int(warm_catalog.userId.nunique()),
        "warm_user_and_movie_rows": len(warm_catalog),
        "test_users_with_warm_relevant_movie": int(
            warm_catalog[warm_catalog.rating.ge(test.audit["threshold"])].userId.nunique()
        ),
        "users_with_fewer_than_20_candidates": test.audit["users_fewer_than_20_candidates"],
        "eligible_test_users": len(test.truth),
        "eligible_test_positives": sum(map(len, test.truth.values())),
        "eligible_validation_users": len(validation.truth),
        "overlapping_eligible_users": len(both),
        "eligible_test_share_of_test_window_users": len(test.truth) / heldout.userId.nunique(),
        "coverage_upper_bound_at_k": min(1, k * len(test.truth) / len(model.movie_ids)),
    }


def leave_one_out_ndcg(per_user):
    rows = []
    for method, reference in [("Item CF", "Most Popular"), ("Popularity Rerank", "Item CF")]:
        left, right = per_user[(method, 10)].ndcg.align(per_user[(reference, 10)].ndcg, join="inner")
        assert len(left) == len(per_user[(method, 10)]) == len(per_user[(reference, 10)]) > 1
        differences = left - right
        total = differences.sum()
        estimates = (total - differences) / (len(differences) - 1)
        effect = differences.mean()
        rows.append({
            "method": method, "reference": reference, "users": len(differences),
            "ndcg_difference": effect, "leave_one_out_min": estimates.min(),
            "leave_one_out_max": estimates.max(),
            "leave_one_out_sign_reversals": int(((estimates * effect) < 0).sum()),
        })
    return pd.DataFrame(rows)


def linked_to_profile(model, profile, indices):
    """An item has a signal if it links to any nonzero-weight profile movie."""
    active = profile.known[profile.weights != 0]
    return model.similarity[indices][:, active].getnnz(axis=1) > 0


def exposure_mechanism(model, panel, lists, *, k=10):
    counts = exposure_counts((items[:k] for items in lists.values()), len(model.movie_ids))
    tail = model.long_tail
    recommended_tail = np.flatnonzero(tail & (counts > 0))
    order = np.lexsort((model.movie_ids[recommended_tail], -counts[recommended_tail]))
    top_tail = recommended_tail[order[:5]]
    tail_positions = int(counts[tail].sum())
    missing_all, missing_tail = 0, 0
    for user, ranking in lists.items():
        ranked = ranking[:k]
        missing = ~linked_to_profile(model, panel.profiles[user], ranked)
        missing_all += int(missing.sum())
        missing_tail += int((missing & tail[ranked]).sum())

    exposed = counts > 0
    stats = {
        "positions": int(counts.sum()),
        "unique_movies": int(exposed.sum()),
        "unique_tail_movies": len(recommended_tail),
        "zero_exposure_movies": int((~exposed).sum()),
        "exposure_gini": gini(counts),
        "exposed_only_gini": gini(counts[exposed]),
        "tail_positions": tail_positions,
        "tail_positions_top_five_tail_movies": int(counts[top_tail].sum()),
        "tail_positions_without_profile_link": missing_tail,
        "all_positions_without_profile_link": missing_all,
        "all_positions_without_profile_link_share": missing_all / counts.sum(),
        "profile_fallback_users": sum(p.used_popularity_fallback for p in panel.profiles.values()),
    }
    return stats, top_tail, counts[top_tail]


def reviewed_exposure(model, panel, rankings, movies):
    totals, top_movies = [], []
    titles = movies.set_index("movieId").title
    for method in ("Item CF", "Popularity Rerank"):
        stats, indices, positions = exposure_mechanism(model, panel, rankings[method])
        totals.append({"method": method} | stats)
        for rank, (index, count) in enumerate(zip(indices, positions), start=1):
            movie_id = model.movie_ids[index]
            top_movies.append({
                "method": method, "tail_rank": rank, "movieId": movie_id,
                "title": titles.loc[movie_id], "training_ratings": model.counts[index],
                "positions": count,
            })
    return pd.DataFrame(totals), pd.DataFrame(top_movies)
