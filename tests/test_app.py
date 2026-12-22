"""Exercise the real Streamlit script with simulated widget interactions."""

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data import load_data, split_by_user

APP = Path(__file__).resolve().parents[1] / "app.py"


def start():
    app = AppTest.from_file(str(APP), default_timeout=35).run()
    assert not app.exception
    return app


def test_empty_profile_and_reactive_reranking():
    app = start()
    assert not app.dataframe
    assert any("Choose a few movies" in item.value for item in app.info)
    picks = [s for s in app.multiselect(key="titles").options
             if s in {"Toy Story (1995)", "Matrix, The (1999)", "Pulp Fiction (1994)"}]
    assert len(picks) == 3
    app.multiselect(key="titles").set_value(picks).run()
    assert not app.exception
    app.slider(key="rating_1").set_value(5.0).run()
    assert not app.exception
    assert app.slider(key="rating_1").value == 5.0

    assert len(app.dataframe) == 2 and len(app.metric) == 4
    before = app.dataframe[1].value
    app.slider(key="penalty").set_value(1.0).run()
    assert not app.exception
    after = app.dataframe[1].value
    assert after["Movie"].tolist() != before["Movie"].tolist()
    assert {"Movie", "Genres", "Training ratings", "Score"}.issubset(after.columns)
    for table in app.dataframe:
        assert len(table.value) == 10
        assert table.value.Movie.is_unique
        assert set(picks).isdisjoint(table.value.Movie)
    app.selectbox(key="why").select_index(2).run()
    assert not app.exception
    assert any(f"Rerank score {after.iloc[2].Score:.4f}" in item.value for item in app.markdown)
    assert any("co-like link" in item.value for item in app.markdown)


def test_anonymous_profile_and_zero_penalty_parity():
    app = start()
    app.radio(key="mode").set_value("Anonymous training profile").run()
    assert not app.exception
    app.selectbox(key="demo_user").set_value(10).run()
    app.radio(key="baseline").set_value("Item CF").run()
    app.slider(key="penalty").set_value(0.0).run()
    assert not app.exception
    left, right = [table.value for table in app.dataframe]
    pd.testing.assert_frame_equal(left, right)
    ratings, movies, _ = load_data()
    train, _, _ = split_by_user(ratings)
    seen = movies[movies.movieId.isin(train.loc[train.userId.eq(10), "movieId"])].title
    assert set(seen).isdisjoint(right.Movie)
    assert np.isfinite(right.Score).all()


def test_neutral_rating_uses_popularity_fallback():
    app = start()
    app.multiselect(key="titles").select("Toy Story (1995)").run()
    app.slider(key="rating_1").set_value(3.5).run()
    assert not app.exception
    assert any("no differentiating similarity signal" in item.value for item in app.info)
    assert any("normalized training popularity" in item.value for item in app.markdown)
    app.slider(key="penalty").set_value(1.0).run()
    assert not app.exception
    assert any("every rerank score is zero" in caption.value for caption in app.caption)
    assert any("lower MovieLens ID" in caption.value for caption in app.caption)
    popular, reranked = [table.value for table in app.dataframe]
    pd.testing.assert_frame_equal(popular.drop(columns="Score"), reranked.drop(columns="Score"))
    assert (reranked.Score == 0).all()
