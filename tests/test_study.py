import numpy as np
import pandas as pd
import pytest

from download_data import ARCHIVE, SHA256, verify_archive
from src import evaluation
from src.data import load_data, split_by_user, split_global
from src.diagnostics import global_cohort, leave_one_out_ndcg, reviewed_exposure, timeline_diagnostic
from src.evaluation import accuracy, exposure_counts, gini, make_panel
from src.mechanism_experiment import positive_cf_rerank, seeded_tie_rerank
from src.recommender import PENALTIES, ItemModel, head_masks


@pytest.fixture(scope="module")
def actual_data():
    return load_data()


@pytest.fixture
def sample_model():
    # Items 1 and 2 are co-liked by three users. Item 3 is liked just once.
    rows = [(u, m, 5.0) for u in range(1, 4) for m in (1, 2)]
    rows += [(1, 3, 4.0), (2, 3, 2.0)]
    rows += [(4, m, 3.0) for m in range(4, 35)]
    return ItemModel(pd.DataFrame(rows, columns=["userId", "movieId", "rating"]))


def test_fixture_hash_and_data(actual_data, tmp_path):
    import hashlib

    payload = verify_archive(ARCHIVE)
    assert hashlib.sha256(payload).hexdigest() == SHA256
    damaged = tmp_path / "bad.zip"
    damaged.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    with pytest.raises(ValueError, match="Unexpected MovieLens archive"):
        verify_archive(damaged)
    ratings, movies, audit = actual_data
    assert (len(ratings), len(movies), ratings.userId.nunique()) == (100836, 9742, 610)
    assert (audit["ratings_removed"], audit["movies_removed"]) == (0, 0)


@pytest.mark.parametrize("split", [split_by_user, split_global], ids=["per-user", "global"])
def test_time_boundaries_and_disjoint_keys(actual_data, split):
    ratings, *_ = actual_data
    train, valid, test = split(ratings)
    assert len(train) + len(valid) + len(test) == len(ratings)
    combined = pd.concat([train, valid, test])
    assert not combined.duplicated(["userId", "movieId"]).any()
    if split is split_global:
        time_bounds = [(frame.timestamp.min(), frame.timestamp.max()) for frame in [train, valid, test]]
        assert time_bounds[0][1] < time_bounds[1][0]
        assert time_bounds[1][1] < time_bounds[2][0]
    else:
        assert (train.groupby("userId").timestamp.max() < valid.groupby("userId").timestamp.min()).all()
        assert (valid.groupby("userId").timestamp.max() < test.groupby("userId").timestamp.min()).all()


def test_candidate_pool_is_shared_full_unseen_catalog(sample_model):
    model = sample_model
    profile = model.profile({1: 5, 3: 2, 999: 5})
    expected = set(model.movie_ids) - {1, 3}
    for method in evaluation.METHODS:
        result = model.recommend(profile, method, k=len(model.movie_ids), penalty=.5, user_id=12)
        ids = model.movie_ids[result]
        assert len(ids) == len(set(ids))
        assert set(ids) == expected
    baseline = model.recommend(profile, "Item CF")
    assert np.array_equal(baseline, model.recommend(profile, "Popularity Rerank", penalty=0))
    a = model.recommend(profile, "Random", user_id=12)
    assert np.array_equal(a, model.recommend(profile, "Random", user_id=12))


def test_similarity_minimum_overlap_and_neutral_fallback(sample_model):
    model = sample_model
    one, two, three = [model.index[i] for i in (1, 2, 3)]
    assert model.similarity[one, one] == 0
    assert model.similarity[one, two] == pytest.approx(3 / 13)
    assert model.similarity[one, three] == 0
    profile = model.profile({1: 3.5})
    assert profile.used_popularity_fallback
    assert np.array_equal(model.recommend(profile, "Item CF"), model.recommend(profile, "Most Popular"))


def test_hand_calculated_accuracy():
    observed = accuracy([1, 9, 7], {1, 7, 10}, 3)
    assert observed["precision"] == pytest.approx(2 / 3)
    assert observed["recall"] == pytest.approx(2 / 3)
    assert observed["ndcg"] == pytest.approx((1 + 0.5) / (1 + 1 / np.log2(3) + 0.5))
    assert accuracy([1, 2, 3], {1}, 2)["ndcg"] == 1
    assert np.isnan(accuracy([1, 2, 3], set(), 3)["ndcg"])


def test_gini_and_zero_exposure():
    assert gini([5, 5, 5, 5]) == pytest.approx(0)
    assert gini([0, 0, 0, 8]) == pytest.approx(.75)
    counts = exposure_counts([[0, 1], [0, 2]], 5)
    assert counts.tolist() == [2, 1, 1, 0, 0]
    assert gini(counts) > gini(counts[counts > 0])


def test_head_boundaries_use_ceiling_and_sort_ties_by_movie_id():
    mask = head_masks(np.ones(21), np.arange(21)[::-1])
    assert np.where(mask[1])[0].tolist() == [20]
    assert np.where(mask[5])[0].tolist() == [19, 20]
    assert int(mask[20].sum()) == 5


def test_prior_ratings_update_test_history_but_not_training_catalog(sample_model):
    data = [(1, 1, 5., 1), (1, 2, 5., 1)]
    train = pd.DataFrame(data, columns=["userId", "movieId", "rating", "timestamp"])
    previous = pd.DataFrame([(1, 4, 4.5, 2), (1, 99, 4.5, 2)], columns=train.columns)
    holdout = pd.DataFrame([(1, 5, 4.0, 3), (1, 97, 5., 3), (88, 4, 5., 3)], columns=train.columns)
    panel = make_panel(sample_model, train, holdout, previous=previous)
    assert set(sample_model.movie_ids[panel.profiles[1].known]) == {1, 2, 3, 4}
    assert panel.truth == {1: {sample_model.index[5]}}
    assert panel.audit["cold_movie_rows_only"] == 1
    assert panel.audit["cold_user_rows_only"] == 1


def test_validation_selects_penalty_and_test_runs_only_that_penalty(sample_model, monkeypatch):
    model = sample_model
    profile = model.profile({1: 5})
    valid = evaluation.Panel({1: {model.index[2]}}, {1: profile}, {})
    final = evaluation.Panel({1: {model.index[25]}}, {1: profile}, {})
    calls = []
    original = evaluation.rank_panel

    def observe(model_arg, panel, method, penalty):
        calls.append((panel, method, penalty))
        return original(model_arg, panel, method, penalty)

    monkeypatch.setattr(evaluation, "rank_panel", observe)
    genres = [frozenset({"Drama"})] * len(model.movie_ids)
    chosen, grid = evaluation.tune(model, valid, genres=genres)
    assert tuple(penalty for _, _, penalty in calls) == PENALTIES
    assert all(panel is valid for panel, _, _ in calls)
    selected = grid.loc[grid.selected].iloc[0]
    assert selected["lambda"] == chosen and selected.within_tolerance
    assert selected.long_tail_share == grid[grid.within_tolerance].long_tail_share.max()

    calls.clear()
    evaluation.evaluate(model, final, chosen, genres=genres, ks=(10,))
    assert len(calls) == 4
    assert all(panel is final and penalty == chosen for panel, _, penalty in calls)


def test_independent_review_diagnostics(actual_data):
    ratings, movies, _ = actual_data
    for split in (split_by_user, split_global):
        train, valid, test = split(ratings)
        model, genres, validation, penalty, _ = evaluation.fit_validation(train, valid, movies)
        panel = make_panel(model, train, test, previous=valid)
        _, per_user, rankings = evaluation.evaluate(model, panel, penalty, genres=genres, ks=(10,))
        if split is split_by_user:
            timeline = timeline_diagnostic(train, test, model, panel)
            assert timeline["test_rows"] == 20191
            assert timeline["at_or_before_last_training_row"] == 20138
            assert timeline["test_rows_movie_first_train_at_or_after_target"] == 2879
            assert timeline["eligible_positive_movie_first_train_at_or_after_target"] == 1289
            assert timeline["eligible_users_with_affected_positive"] == 260
            exposure, top = reviewed_exposure(model, panel, rankings, movies)
            assert exposure.tail_positions.tolist() == [197, 965]
            assert exposure.unique_tail_movies.tolist() == [168, 65]
            assert exposure.unique_movies.tolist() == [770, 439]
            assert exposure.tail_positions_without_profile_link.tolist() == [0, 910]
            assert exposure.tail_positions_top_five_tail_movies.iloc[1] == 497
            assert (top[top.method.eq("Popularity Rerank")].training_ratings == 1).all()
        else:
            cohort = global_cohort(model, test, validation, panel)
            assert cohort["test_window_users"] == 74
            assert cohort["test_users_seen_in_train"] == 20
            assert cohort["test_users_with_warm_movie"] == 19
            assert cohort["eligible_test_users"] == 18
            assert cohort["eligible_validation_users"] == 21
            assert cohort["overlapping_eligible_users"] == 11
            cf = leave_one_out_ndcg(per_user).iloc[0]
            assert cf.leave_one_out_min == pytest.approx(-.004118, abs=5e-7)
            assert cf.leave_one_out_max == pytest.approx(.053149, abs=5e-7)
            assert cf.leave_one_out_sign_reversals == 1


def test_positive_constraint_prioritizes_signal_and_fills_in_cf_order(sample_model):
    model = sample_model
    profile = model.profile({1: 5.0, 3: 5.0})
    ranked, fills = positive_cf_rerank(model, profile, .50, k=5)
    assert model.movie_ids[ranked[0]] == 2
    assert fills == 4
    assert len(set(ranked)) == 5
    assert set(ranked).issubset(profile.candidates)
    baseline = model.recommend(profile, "Item CF", k=5)
    np.testing.assert_array_equal(ranked[1:], baseline[baseline != ranked[0]][:4])

    neutral = model.profile({1: 3.5})
    ranked, fills = positive_cf_rerank(model, neutral, .50, k=5)
    assert fills == 5
    np.testing.assert_array_equal(ranked, model.recommend(neutral, "Item CF", k=5))


def test_seeded_tiebreak_preserves_score_and_count_order(sample_model):
    model = sample_model
    profile = model.profile({1: 3.5})
    ranked = seeded_tie_rerank(model, profile, 1, 123, k=15)
    np.testing.assert_array_equal(ranked, seeded_tie_rerank(model, profile, 1, 123, k=15))
    fixed = model.recommend(profile, "Popularity Rerank", penalty=1, k=15)
    np.testing.assert_array_equal(ranked[:2], fixed[:2])
    np.testing.assert_array_equal(model.counts[ranked], model.counts[fixed])
    assert not np.array_equal(ranked[2:], fixed[2:])
    assert len(set(ranked)) == 15 and set(ranked).issubset(profile.candidates)
