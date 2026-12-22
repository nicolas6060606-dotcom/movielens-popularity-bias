"""Run locally with python -m streamlit run app.py --server.address 127.0.0.1."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from download_data import ARCHIVE
from src.data import load_data, split_by_user
from src.recommender import ItemModel

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "results" / "run_config.json"
POPULAR = "Most Popular"
CF = "Item CF"
RERANK = "Popularity Rerank"


@st.cache_resource(show_spinner="Building the item similarity model…")
def load_catalog():
    ratings, movies, _ = load_data()
    train, _, _ = split_by_user(ratings)
    model = ItemModel(train)
    catalog = movies.set_index("movieId").loc[model.movie_ids].copy()
    labels = catalog.title.copy()
    ambiguous = labels.duplicated(keep=False)
    labels.loc[ambiguous] += " [MovieLens " + labels.index.to_series().astype(str) + "]"
    return model, catalog, dict(zip(labels, catalog.index))


def selected_profile(model, labels):
    mode = st.sidebar.radio("Profile", ["My ratings", "Anonymous training profile"], key="mode")
    if mode == "Anonymous training profile":
        user = st.sidebar.selectbox("MovieLens user ID", sorted(model.histories), key="demo_user")
        st.sidebar.caption("The demo reads only that user's training-split ratings.")
        return model.histories[user]

    titles = st.sidebar.multiselect(
        "Search and select movies", sorted(labels, key=str.casefold),
        placeholder="Type part of a movie title", max_selections=15, key="titles",
    )
    stars = {}
    if titles:
        with st.sidebar.expander("Rate your selected movies", expanded=True):
            for title in titles:
                movie_id = labels[title]
                stars[movie_id] = st.slider(title, .5, 5., 4.5, .5, key=f"rating_{movie_id}")
    return stars


def show_list(model, catalog, indices, scores, title, caption):
    st.subheader(title)
    st.caption(caption)
    count = model.counts[indices]
    tail = model.long_tail[indices]
    left, right = st.columns(2)
    left.metric("Mean training count", f"{count.mean():.1f}")
    right.metric("Long-tail positions", f"{tail.mean():.0%}")
    ids = model.movie_ids[indices]
    info = catalog.loc[ids]
    rows = pd.DataFrame({
        "Rank": np.arange(1, len(indices) + 1),
        "Movie": info.title.to_numpy(),
        "Genres": info.genres.str.replace("|", ", ", regex=False).to_numpy(),
        "Training ratings": count,
        "Score": np.round(scores[indices], 4),
    })
    st.dataframe(
        rows, hide_index=True, width="stretch", key=title,
        column_config={
            "Rank": st.column_config.NumberColumn(width=44),
            "Movie": st.column_config.TextColumn(width=181),
            "Genres": st.column_config.TextColumn(width=118),
            "Training ratings": st.column_config.NumberColumn(
                "Ratings", width=66, help="Number of MovieLens training ratings"),
            "Score": st.column_config.NumberColumn(width=72),
        },
    )


def show_explanation(model, catalog, profile, ranked, penalty):
    st.subheader("Why did this movie rank here?")
    id_to_label = catalog.title.to_dict()
    options = {f"{id_to_label[model.movie_ids[i]]} · #{rank}": i
               for rank, i in enumerate(ranked, start=1)}
    label = st.selectbox("Choose a movie from your reranked list", list(options), key="why")
    picked = options[label]
    relevance = profile.relevance[picked]
    discount = penalty * model.popularity[picked]
    genre_labels = catalog.loc[model.movie_ids[picked], "genres"].replace("|", ", ")
    tier = "Long tail" if model.long_tail[picked] else "Top 20% by training count"
    st.caption(f"{genre_labels} · {model.counts[picked]} training ratings · {tier}")
    st.write(
        f"**Rerank score {relevance - discount:.4f}** = relevance {relevance:.4f}"
        f" − popularity deduction {discount:.4f}."
    )
    if profile.used_popularity_fallback:
        st.write("The model used normalized training popularity as the base score for this profile.")
        return

    similarities = model.similarity[profile.known, picked].toarray().ravel()
    contributions = similarities * profile.weights
    order = np.argsort(-np.abs(contributions), kind="stable")
    evidence = [i for i in order if abs(contributions[i]) > 1e-12][:2]
    if not evidence:
        st.write("This movie has no weighted co-like link to a movie in your profile.")
        return
    for i in evidence:
        known_title = id_to_label[model.movie_ids[profile.known[i]]]
        direction = "increased" if contributions[i] > 0 else "decreased"
        st.write(
            f"The profile rating for **{known_title}** {direction} the raw item-CF score"
            f" ({contributions[i]:+.4f} before scaling) through a training co-like link."
        )


st.set_page_config(page_title="Beyond Popularity", page_icon="🎬", layout="wide")
st.title("Beyond Popularity")
st.write("Compare what a movie recommender shows as you change its popularity penalty.")

if not ARCHIVE.exists():
    st.info("Download the verified MovieLens archive with `python download_data.py`, then reload this page.")
    st.stop()

try:
    model, catalog, labels = load_catalog()
except (ValueError, OSError) as error:
    st.error(f"MovieLens could not be loaded. Run `python download_data.py --force`. {error}")
    st.stop()

st.sidebar.header("Recommendation controls")
history = selected_profile(model, labels)
default_penalty = float(json.loads(CONFIG.read_text(encoding="utf-8"))["primary_lambda"]) if CONFIG.exists() else 0.
penalty = st.sidebar.slider(
    "Popularity penalty (λ)", 0.0, 1.0, default_penalty, .025, format="%.3f", key="penalty")
baseline = st.sidebar.radio("Compare with", [POPULAR, CF], horizontal=True, key="baseline")
st.sidebar.caption("At λ=0, the reranked list has the same order as Item CF.")

if not history:
    st.info("Choose a few movies in the sidebar and give them stars to see both rankings.")
    st.stop()

profile = model.profile(history)
base_rank = model.recommend(profile, baseline)
reranked = model.recommend(profile, RERANK, penalty=penalty)
base_scores = model.counts if baseline == POPULAR else profile.relevance
rerank_scores = model.rerank_scores(profile, penalty)

if profile.used_popularity_fallback:
    st.info("This profile provided no differentiating similarity signal. Training popularity is the base score.")
    if penalty == 1:
        st.caption(
            "At λ=1, the penalty cancels the popularity base and every rerank score is zero. "
            "Ties favor a higher training rating count, then a lower MovieLens ID, "
            "so the list follows Most Popular."
        )

overlap = len(set(base_rank) & set(reranked))
st.caption(f"{overlap} of 10 movies appear in both lists. Titles in your profile are excluded.")
left, right = st.columns(2)
with left:
    note = "Score is the training rating count." if baseline == POPULAR else "Score is the user's scaled relevance."
    show_list(model, catalog, base_rank, base_scores, baseline, note)
with right:
    show_list(model, catalog, reranked, rerank_scores, "Popularity rerank",
              f"Score is scaled relevance minus {penalty:g} × normalized log popularity.")

show_explanation(model, catalog, profile, reranked, penalty)
st.caption(
    "Popularity measures rating counts in the MovieLens training catalog. The long tail lies outside"
    " its top 20%. Your profile stays in this local app session. Offline study scores describe historical"
    " test profiles. The app has no measured new-user accuracy."
)
