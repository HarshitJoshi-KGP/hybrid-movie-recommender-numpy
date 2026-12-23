"""Guards against the leak this project once had: scoring a model on its training ratings."""
import pandas as pd

from src.evaluate import ndcg_at_k, per_user_split, precision_at_k, time_based_split
from src.model import MatrixFactorizationSGD


def ratings(n_users=6, n_items=10):
    return pd.DataFrame(
        [(u, m, 1 + (u + m) % 5, 100 * m + u) for u in range(n_users) for m in range(n_items)],
        columns=["user_id", "movie_id", "rating", "timestamp"],
    )


def test_splits_do_not_overlap_and_keep_every_row():
    df = ratings()
    for split in (per_user_split, time_based_split):
        train, test = split(df)
        assert not set(train.index) & set(test.index)
        assert len(train) + len(test) == len(df)


def test_test_ratings_are_newer():
    train, test = time_based_split(ratings())
    assert train["timestamp"].max() <= test["timestamp"].min()
    train, test = per_user_split(ratings())
    assert (train.groupby("user_id")["timestamp"].max() < test.groupby("user_id")["timestamp"].min()).all()


def test_new_user_gets_the_movies_usual_rating():
    df = pd.DataFrame({"user_id": [1, 2, 3, 1, 2, 3], "movie_id": [1, 1, 1, 2, 2, 2], "rating": [5, 5, 5, 1, 1, 1]})
    mf = MatrixFactorizationSGD(n_factors=2, n_epochs=50).fit(df)
    assert mf.predict(99, 1) > mf.global_bias > mf.predict(99, 2)


def test_recommendations_skip_rated_movies():
    from data.preprocess import load_data
    from src.content_based import ContentBasedRecommender
    from src.hybrid import HybridRecommender

    df, movies = load_data()
    df = df[df["user_id"] <= 30]
    content = ContentBasedRecommender()
    content.fit(movies)
    hybrid = HybridRecommender(MatrixFactorizationSGD(n_factors=5, n_epochs=1).fit(df), content, df)
    seen = set(df[df["user_id"] == 1]["movie_id"])
    assert not seen & {r["movie_id"] for r in hybrid.recommend(1, top_k=10)}


def test_ranking_metrics():
    assert precision_at_k([1, 2, 3], [1, 3], k=3) == 2 / 3
    assert ndcg_at_k([1, 2], [1, 2], k=2) == 1.0
    assert ndcg_at_k([9, 8], [1], k=2) == 0.0
