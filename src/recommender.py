"""A shared, deterministic ranker for offline evaluation and the local app."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy import sparse

SEED = 20271127
LIKE_THRESHOLD = 4.0
MIN_CO_LIKES = 3
SHRINKAGE = 10.0
PENALTIES = (0.0, 0.025, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0)
KS = (5, 10, 20)


def score_order(indices, score, counts, movie_ids):
    """Rank descending by score, then count, then ascending by MovieLens ID."""
    return indices[np.lexsort((movie_ids[indices], -counts[indices], -score[indices]))]


def head_masks(counts, movie_ids):
    indices = np.arange(len(movie_ids))
    descending = score_order(indices, counts, counts, movie_ids)
    masks = {}
    for percent in (1, 5, 10, 20):
        masks[percent] = np.zeros(len(counts), dtype=bool)
        masks[percent][descending[:ceil(percent / 100 * len(counts))]] = True
    return masks


@dataclass
class Profile:
    candidates: np.ndarray
    known: np.ndarray
    weights: np.ndarray
    relevance: np.ndarray
    used_popularity_fallback: bool


class ItemModel:
    def __init__(self, train):
        self.movie_ids, self.counts = np.unique(train.movieId, return_counts=True)
        self.index = {int(movie_id): i for i, movie_id in enumerate(self.movie_ids)}
        self.indices = np.arange(len(self.movie_ids))
        log_counts = np.log(self.counts)
        self.popularity = log_counts / max(float(log_counts.max()), 1e-12)
        self.heads = head_masks(self.counts, self.movie_ids)
        self.long_tail = ~self.heads[20]
        self.histories = {
            int(user): dict(zip(rows.movieId, rows.rating))
            for user, rows in train.groupby("userId", sort=True)
        }
        self.similarity = self._fit_similarity(train)

    def _fit_similarity(self, train):
        liking = train[train.rating >= LIKE_THRESHOLD]
        users = np.searchsorted(np.array(sorted(self.histories)), liking.userId)
        items = np.searchsorted(self.movie_ids, liking.movieId)
        matrix = sparse.csr_matrix(
            (np.ones(len(liking)), (users, items)),
            shape=(len(self.histories), len(self.movie_ids)),
        )
        co = (matrix.T @ matrix).tocoo()
        norms = np.sqrt(np.asarray(matrix.sum(axis=0)).ravel())
        keep = (co.data >= MIN_CO_LIKES) & (co.row != co.col)
        row, col, overlap = co.row[keep], co.col[keep], co.data[keep]
        values = overlap / (norms[row] * norms[col])
        values *= overlap / (overlap + SHRINKAGE)
        return sparse.csr_matrix((values, (row, col)), shape=co.shape)

    def profile(self, ratings):
        entries = sorted((self.index[movie], float(value)) for movie, value in ratings.items()
                         if movie in self.index)
        known = np.array([index for index, _ in entries], dtype=int)
        weights = np.array([value - 3.5 for _, value in entries])
        eligible = np.ones(len(self.movie_ids), dtype=bool)
        eligible[known] = False
        candidates = self.indices[eligible]
        total = np.abs(weights).sum()
        if total > 0:
            weights /= total
        raw = self.raw_cf_scores(known, weights)

        relevance = np.zeros(len(self.movie_ids))
        if not len(candidates):
            return Profile(candidates, known, weights, relevance, True)
        values = raw[candidates]
        span = float(np.ptp(values))
        fallback = span <= 1e-12
        if fallback:
            relevance = self.popularity.copy()
        else:
            relevance[candidates] = (values - values.min()) / span
        return Profile(candidates, known, weights, relevance, fallback)

    def raw_cf_scores(self, known, weights):
        return np.asarray(self.similarity[known].T @ weights).ravel()

    def recommend(self, profile, method, *, k=10, penalty=0.0, user_id=0):
        candidates = profile.candidates
        if method == "Random":
            rng = np.random.default_rng(np.random.SeedSequence([SEED, user_id]))
            return rng.choice(candidates, size=min(k, len(candidates)), replace=False)
        if method == "Most Popular":
            score = self.counts
        elif method == "Item CF":
            score = profile.relevance
        elif method == "Popularity Rerank":
            score = self.rerank_scores(profile, penalty)
        else:
            raise ValueError(f"Unknown ranking method: {method}")
        return score_order(candidates, score, self.counts, self.movie_ids)[:k]

    def rerank_scores(self, profile, penalty):
        if not 0 <= penalty <= 1:
            raise ValueError("The penalty must be between 0 and 1")
        return profile.relevance - penalty * self.popularity

    def history_popularity(self, ratings):
        likes = [self.index[movie] for movie, rating in ratings.items()
                 if movie in self.index and rating >= LIKE_THRESHOLD]
        return float(self.popularity[likes].mean()) if likes else np.nan
