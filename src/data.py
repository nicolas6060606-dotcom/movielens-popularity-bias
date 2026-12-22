"""Data validation, exploratory summaries, and temporal split protocols."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from download_data import ARCHIVE, verify_archive

UNKNOWN_GENRE = "(no genres listed)"
GENRES = set(
    "Action|Adventure|Animation|Children|Comedy|Crime|Documentary|Drama|Fantasy|"
    "Film-Noir|Horror|Musical|Mystery|Romance|Sci-Fi|Thriller|War|Western".split("|")
)
FORMAT_LABEL = "IMAX"


def utc(timestamp):
    return pd.to_datetime(timestamp, unit="s", utc=True).isoformat()


def load_data(path=ARCHIVE):
    with ZipFile(BytesIO(verify_archive(path))) as archive:
        ratings = pd.read_csv(archive.open("ml-latest-small/ratings.csv"))
        movies = pd.read_csv(archive.open("ml-latest-small/movies.csv"))

    if list(ratings) != ["userId", "movieId", "rating", "timestamp"]:
        raise ValueError("Unexpected ratings columns")
    if list(movies) != ["movieId", "title", "genres"]:
        raise ValueError("Unexpected movie columns")

    tokens = movies.genres.str.split("|").explode()
    audit = {
        "raw_ratings": len(ratings),
        "raw_movies": len(movies),
        "raw_users": int(ratings.userId.nunique()),
        "missing_ratings_cells": int(ratings.isna().sum().sum()),
        "missing_movie_cells": int(movies.isna().sum().sum()),
        "duplicate_rating_rows": int(ratings.duplicated().sum()),
        "duplicate_user_movie_pairs": int(ratings.duplicated(["userId", "movieId"]).sum()),
        "duplicate_movie_ids": int(movies.movieId.duplicated().sum()),
        "duplicate_title_rows_beyond_first": int(movies.title.duplicated().sum()),
        "invalid_ids": int((ratings[["userId", "movieId"]] <= 0).sum().sum()
                           + (movies.movieId <= 0).sum()),
        "invalid_ratings": int((~ratings.rating.isin(np.arange(0.5, 5.1, 0.5))).sum()),
        "invalid_timestamps": int((~ratings.timestamp.between(1, 2_147_483_647)).sum()
                                  + ((ratings.timestamp % 1) != 0).sum()),
        "orphan_movie_ratings": int((~ratings.movieId.isin(movies.movieId)).sum()),
        "empty_titles": int(movies.title.str.strip().eq("").sum()),
        "invalid_genre_tokens": int((~tokens.isin(GENRES | {UNKNOWN_GENRE, FORMAT_LABEL})).sum()),
        "no_genres_listed": int(movies.genres.eq(UNKNOWN_GENRE).sum()),
        "children_label_uses": int(tokens.eq("Children").sum()),
        "imax_format_label_uses": int(tokens.eq(FORMAT_LABEL).sum()),
        "movies_without_ratings": int((~movies.movieId.isin(ratings.movieId)).sum()),
    }
    critical_prefixes = ("missing_", "invalid_", "orphan_", "empty_")
    duplicate_keys = {"duplicate_rating_rows", "duplicate_user_movie_pairs", "duplicate_movie_ids"}
    if any(value for key, value in audit.items()
           if key.startswith(critical_prefixes) or key in duplicate_keys):
        raise ValueError(f"Pinned data did not pass structural checks: {audit}")
    audit.update(
        clean_ratings=len(ratings), clean_movies=len(movies), clean_users=audit["raw_users"],
        ratings_removed=0, movies_removed=0, rating_min=float(ratings.rating.min()),
        rating_max=float(ratings.rating.max()), first_rating_utc=utc(ratings.timestamp.min()),
        last_rating_utc=utc(ratings.timestamp.max()),
    )
    return ratings, movies, audit


def split_by_user(ratings):
    """Split near 60/20/20 per user, keeping timestamp batches together."""
    parts = [[], [], []]
    for _, history in ratings.groupby("userId", sort=True):
        history = history.sort_values(["timestamp", "movieId"])
        ends = history.groupby("timestamp", sort=True).size().cumsum().to_numpy()[:-1]
        if len(ends) < 2:
            raise ValueError("Each user needs at least three distinct timestamps")
        # Nearest early cumulative count, with a legal later boundary left over.
        i = np.abs(ends[:-1] - 0.60 * len(history)).argmin()
        j = i + 1 + np.abs(ends[i + 1:] - 0.80 * len(history)).argmin()
        first, second = ends[i], ends[j]
        parts[0].append(history.iloc[:first])
        parts[1].append(history.iloc[first:second])
        parts[2].append(history.iloc[second:])
    return tuple(pd.concat(part, ignore_index=True) for part in parts)


def split_global(ratings):
    """Split near 80/10/10 before the order-statistic timestamps."""
    timestamps = np.sort(ratings.timestamp.to_numpy())
    first, second = timestamps[int(0.80 * len(timestamps))], timestamps[int(0.90 * len(timestamps))]
    time = ratings.timestamp
    return ratings[time < first], ratings[(time >= first) & (time < second)], ratings[time >= second]


def exploration(ratings, movies):
    users = ratings.groupby("userId").size().rename("ratings")
    by_movie = ratings.groupby("movieId").rating.agg(ratings="size", mean_rating="mean")
    by_movie = by_movie.reindex(movies.movieId)
    by_movie["ratings"] = by_movie.ratings.fillna(0).astype(int)
    distribution = pd.DataFrame({
        "ratings_per_user": users,
    }).describe(percentiles=[.25, .50, .75, .90, .99])
    distribution["ratings_per_catalog_movie"] = by_movie.ratings.describe(
        percentiles=[.25, .50, .75, .90, .99])
    distribution["mean_rating_per_rated_movie"] = by_movie.mean_rating.describe(
        percentiles=[.25, .50, .75, .90, .99])
    genre_counts = movies.genres.str.split("|").explode().value_counts().rename("movies")
    return users, by_movie, distribution, genre_counts


def time_audit(train, heldout):
    first_item = train.groupby("movieId").timestamp.min()
    first_user = train.groupby("userId").timestamp.min()
    warm_item = heldout.movieId.map(first_item)
    warm_user = heldout.userId.map(first_user)
    return {
        "before_or_at_latest_train_event": int(heldout.timestamp.le(train.timestamp.max()).sum()),
        "warm_catalog_item_seen_in_train_no_earlier_than_target":
            int((warm_item.notna() & warm_item.ge(heldout.timestamp)).sum()),
        "warm_user_events_with_profile_available": int((warm_user < heldout.timestamp).sum()),
    }
