"""Streamlit demo. Runs on its own: the FastAPI service is not needed."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.content_based import ContentBasedRecommender
from src.hybrid import HybridRecommender
from src.model import MatrixFactorizationSGD

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Movie recommender", page_icon="🎬", layout="wide")


@st.cache_data
def load_data():
    return pd.read_parquet(ROOT / "data/ratings.parquet"), pd.read_parquet(ROOT / "data/movies.parquet")


@st.cache_resource
def load_recommender():
    ratings, movies = load_data()
    content = ContentBasedRecommender()
    content.fit(movies)
    mf = MatrixFactorizationSGD.load(str(ROOT / "src/mf_model.pkl"))
    return HybridRecommender(mf, content, ratings, movies_path=str(ROOT / "data/movies.parquet"))


ratings, movies = load_data()
rec = load_recommender()
titles = movies.sort_values("title").set_index("movie_id")["title"]

st.title("Movie recommender built from scratch")
st.caption("Matrix factorization in NumPy, blended with genre similarity. MovieLens 100K.")
known, new, similar, results = st.tabs(["Existing user", "New user", "Similar movies", "Results"])

with known:
    c1, c2 = st.columns(2)
    user = c1.number_input("User ID", 1, int(ratings["user_id"].max()), 196)
    k = c2.slider("How many", 5, 20, 10)
    history = ratings[ratings["user_id"] == user].merge(movies[["movie_id", "title"]], on="movie_id")
    left, right = st.columns([2, 3])
    left.subheader("Rated highest")
    left.dataframe(history.sort_values("rating", ascending=False)[["title", "rating"]].head(k), hide_index=True)
    right.subheader("Recommended")
    rows = []
    for r in rec.recommend(int(user), top_k=k, explain=True):
        e = r["explanation"]
        rows.append({
            "title": r["title"],
            "ratings model": e["collaborative_score"],
            "genre match": e["content_score"],
            "weight on ratings": e["collaborative_weight"],
            "shared genres": ", ".join(e.get("matching_genres", [])),
        })
    right.dataframe(pd.DataFrame(rows), hide_index=True)
    right.caption("Movies this user has already rated are left out.")

with new:
    st.write("Someone with no ratings yet. Pick a few movies they like.")
    liked = st.multiselect("Liked movies", titles.index, default=[50, 172], format_func=titles.get)
    if liked:
        recs = rec.content_model.recommend_for_new_user([int(m) for m in liked], 10 + len(liked))
        recs = [r for r in recs if r["movie_id"] not in liked][:10]
        st.dataframe(pd.DataFrame(recs)[["title"]], hide_index=True)
    else:
        st.info("Pick at least one movie.")

with similar:
    movie = st.selectbox("Movie", titles.index, format_func=titles.get)
    st.dataframe(pd.DataFrame(rec.content_model.get_similar_movies(int(movie), top_k=8)), hide_index=True)

with results:
    path = ROOT / "experiments/evaluation.json"
    if not path.exists():
        st.info("Run `python -m src.evaluate` to create the results.")
    else:
        report = json.loads(path.read_text())
        names = {
            "per_user": "Users with history: each user's newest 20% held out",
            "global_time": "Mostly new users: newest 20% of all ratings held out",
        }
        for key, label in names.items():
            split = report["splits"][key]
            st.subheader(label)
            st.caption(f"{split['n_test']:,} test ratings, {split['test_ratings_from_new_users_pct']:.0f}% from users not in training")
            st.dataframe(pd.DataFrame(split["rating"]).T.round(3))
        st.subheader("Top-10 lists")
        st.dataframe(pd.DataFrame(report["splits"]["per_user"]["ranking"]).T.round(3))
        st.caption("Popularity still wins on top-10 lists. The model is better at predicting ratings than at ranking.")
