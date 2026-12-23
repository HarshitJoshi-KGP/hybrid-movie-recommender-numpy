"""Offline evaluation on ratings the model has never seen.

    python -m src.evaluate

The model is refitted here on the training part only. src/mf_model.pkl, which the
app serves, is trained on all ratings and must never be scored against them.

Two splits, because they answer different questions:

* per_user: each user's newest 20% of ratings are held out. Every user has history,
  so this measures personalisation.
* global_time: the newest 20% of all ratings are held out. Most test users are new,
  so this measures cold start.

Hyper-parameters are chosen on a validation part cut from the per_user training data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

GRID = [
    {"n_factors": 20, "reg": 0.02, "n_epochs": 15},  # the original setting
    {"n_factors": 20, "reg": 0.1, "n_epochs": 15},
    {"n_factors": 20, "reg": 0.1, "n_epochs": 30},
    {"n_factors": 50, "reg": 0.1, "n_epochs": 30},
]
OUT = Path("experiments/evaluation.json")


def time_based_split(ratings: pd.DataFrame, test_ratio: float = 0.2):
    """Oldest ratings train, newest ratings test."""
    ordered = ratings.sort_values("timestamp", kind="stable")
    cut = int(len(ordered) * (1 - test_ratio))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def per_user_split(ratings: pd.DataFrame, test_ratio: float = 0.2):
    """Hold out each user's newest ratings."""
    ordered = ratings.sort_values(["user_id", "timestamp"], kind="stable")
    position = ordered.groupby("user_id").cumcount()
    size = ordered.groupby("user_id")["movie_id"].transform("size")
    is_test = position >= np.floor(size * (1 - test_ratio))
    return ordered[~is_test].copy(), ordered[is_test].copy()


def rating_metrics(y_true, y_pred) -> dict:
    err = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return {"RMSE": float(np.sqrt(np.mean(err**2))), "MAE": float(np.mean(np.abs(err)))}


def precision_at_k(recommended, relevant, k=10) -> float:
    return len(set(recommended[:k]) & set(relevant)) / k


def ndcg_at_k(recommended, relevant, k=10) -> float:
    relevant = set(relevant)
    dcg = sum(1 / np.log2(i + 2) for i, m in enumerate(recommended[:k]) if m in relevant)
    ideal = sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def evaluate_ratings(train, test, mf, hybrid) -> dict:
    """Every baseline is computed from the training ratings only."""
    mean = train["rating"].mean()
    item_mean = test["movie_id"].map(train.groupby("movie_id")["rating"].mean()).fillna(mean)
    pairs = list(zip(test["user_id"], test["movie_id"]))
    y = test["rating"]
    return {
        "Global average": rating_metrics(y, np.full(len(test), mean)),
        "Item average": rating_metrics(y, item_mean),
        "Matrix factorization": rating_metrics(y, [mf.predict(u, m) for u, m in pairs]),
        "Hybrid (MF + content)": rating_metrics(y, [hybrid.predict_rating(u, m) for u, m in pairs]),
    }


def evaluate_ranking(train, test, hybrid, k=10, like=4) -> dict:
    """Top-k over movies the user has not rated in training. Relevant = rated >= like in test."""
    popular = train["movie_id"].value_counts().index.tolist()
    seen = train.groupby("user_id")["movie_id"].agg(set).to_dict()
    scores = {"Most popular": [], "Hybrid (MF + content)": []}
    for user, group in test[test["rating"] >= like].groupby("user_id"):
        if user not in seen:
            continue
        relevant = group["movie_id"].tolist()
        lists = {
            "Most popular": [m for m in popular if m not in seen[user]][:k],
            "Hybrid (MF + content)": [r["movie_id"] for r in hybrid.recommend(user, top_k=k)],
        }
        for name, recs in lists.items():
            scores[name].append((precision_at_k(recs, relevant, k), ndcg_at_k(recs, relevant, k)))
    return {
        name: {f"Precision@{k}": float(np.mean([p for p, _ in v])), f"NDCG@{k}": float(np.mean([n for _, n in v]))}
        for name, v in scores.items()
    }


def main():
    from data.preprocess import load_data
    from src.content_based import ContentBasedRecommender
    from src.hybrid import HybridRecommender
    from src.model import MatrixFactorizationSGD

    ratings, movies = load_data()
    content = ContentBasedRecommender()
    content.fit(movies)
    train, test = per_user_split(ratings)

    fit_part, val = per_user_split(train)
    tuning = []
    for params in GRID:
        mf = MatrixFactorizationSGD(lr=0.01, **params).fit(fit_part)
        preds = [mf.predict(u, m) for u, m in zip(val["user_id"], val["movie_id"])]
        tuning.append({**params, "val_RMSE": rating_metrics(val["rating"], preds)["RMSE"]})
        print(tuning[-1])
    best = min(tuning, key=lambda r: r["val_RMSE"])
    params = {k: v for k, v in best.items() if k != "val_RMSE"}

    report = {"chosen_params": params, "tuning": tuning, "splits": {}}
    for name, (tr, te) in {"per_user": (train, test), "global_time": time_based_split(ratings)}.items():
        mf = MatrixFactorizationSGD(lr=0.01, **params).fit(tr)
        hybrid = HybridRecommender(mf, content, tr)
        report["splits"][name] = {
            "n_train": len(tr),
            "n_test": len(te),
            "test_ratings_from_new_users_pct": float(100 * (~te["user_id"].isin(tr["user_id"])).mean()),
            "rating": evaluate_ratings(tr, te, mf, hybrid),
        }
        if name == "per_user":
            report["splits"][name]["ranking"] = evaluate_ranking(tr, te, hybrid)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
