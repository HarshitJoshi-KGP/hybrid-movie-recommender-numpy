# Hybrid Movie Recommender from Scratch

[![CI](https://github.com/HarshitJoshi-KGP/hybrid-movie-recommender-numpy/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshitJoshi-KGP/hybrid-movie-recommender-numpy/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://lb7ay6fzz87pnhyvi5jnmc.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Recommends movies by combining what similar users liked with what each movie is about. The core
model, matrix factorization trained with SGD, is written by hand in NumPy, with no recommender
library. Data: [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/).

![Dashboard](docs/dashboard.png)

## Results

The model is scored only on ratings it has never seen.

**Users with history.** Each user's newest 20% of ratings are held out (20,381 ratings).

| Model | RMSE | MAE |
|---|---|---|
| Global average | 1.208 | 1.004 |
| Item average | 1.074 | 0.859 |
| **Matrix factorization** | **0.971** | **0.770** |
| Hybrid (with genres) | 0.994 | 0.788 |

**Mostly new users.** The newest 20% of all ratings are held out, and 85% of them come from users
who are not in the training data.

| Model | RMSE | MAE |
|---|---|---|
| Global average | 1.119 | 0.948 |
| Item average | 1.037 | 0.831 |
| **Matrix factorization** | **1.019** | **0.819** |
| Hybrid (with genres) | 1.020 | 0.819 |

**Top-10 lists**, leaving out movies the user has already rated:

| Model | Precision@10 | NDCG@10 |
|---|---|---|
| **Most popular movies** | **0.079** | **0.099** |
| Hybrid | 0.043 | 0.047 |

What this shows:

* Matrix factorization cuts RMSE by 10% against the item average.
* Blending in genres makes rating predictions slightly worse. Its use is a user with no ratings at
  all, who gets recommendations from a few movies they say they like.
* Popularity wins on top-10 lists. The model is trained to predict ratings, not to rank.

> **Correction.** Earlier versions of this README reported RMSE 0.773. That model had been trained
> on the test ratings too. The evaluation now refits on the training part only, and
> `tests/test_evaluation.py` checks the splits.

## How it works

```
rating ≈ average + user bias + movie bias + user factors · movie factors
score  = w × rating model + (1 − w) × genre match      w grows with the number of ratings
```

* **Matrix factorization** (`src/model.py`): 50 factors with L2 regularisation, updated one rating at
  a time. A user or movie it has not seen falls back to whichever bias is known.
* **Genre match** (`src/content_based.py`): cosine similarity over 19 genre flags and release year.
* **Blend** (`src/hybrid.py`): trusts the rating model more as a user and movie gain ratings. Each
  recommendation can explain itself: both scores, the weight and the shared genres.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py                 # dashboard
uvicorn src.api:app                  # API, docs at http://127.0.0.1:8000/docs
```

| Endpoint | What it does |
|---|---|
| `POST /recommend/{user_id}` | Top-k for one user; `explain: true` adds reasons |
| `POST /recommend/batch` | Up to 200 users in one call |
| `GET /similar/{movie_id}` | Movies with similar genres and year |
| `GET /health` | Status |

Docker: `docker compose up --build` starts both.

To host the dashboard on Streamlit Community Cloud, set the main file to `app.py`. No secrets needed.

## Reproduce and test

```bash
python -m src.evaluate               # the tables above, about 4 minutes
python train.py                      # refit the served model on all ratings
pip install -r requirements-dev.txt
pytest
```

Settings are chosen on validation ratings cut from the training part. All numbers are in
[`experiments/evaluation.json`](experiments/evaluation.json).

## Limitations

* The ranking results call for a ranking loss such as BPR, which is not implemented.
* One dataset, one random seed and no confidence intervals.
* SGD runs one rating at a time in Python, so it would not scale far past 100K ratings.
* The API cache lives in one process.

## License

[MIT](LICENSE)
