"""
================================================================================
 recsys.py: data, SQL, model and evaluation layer for CineWatch
================================================================================
This module contains everything *except* the web interface, so the exact same,
tested code powers both the Streamlit app and the Jupyter notebook.

Data lifecycle (business logic, in the order an analyst would do it):
  1. Load the MovieLens "ml-latest-small" dataset (real viewer ratings).
  2. Load it into a relational SQLite database (primary / foreign keys).
  3. Extract analysis-ready tables with SQL (JOIN, GROUP BY, HAVING, subqueries).
  4. Clean the data and reshape it into a user-item matrix.
  5. Build an item-based collaborative filter (cosine similarity).
  6. Evaluate it offline against a popularity baseline.

Data credit: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens
Datasets: History and Context. ACM TiiS 5(4), Article 19.
https://doi.org/10.1145/2827872   (GroupLens Research, University of Minnesota)
This project is not endorsed by the University of Minnesota or GroupLens.
================================================================================
"""

import io
import os
import re
import sqlite3
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ML_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
CACHE_DIR = Path(tempfile.gettempdir()) / "cinewatch_movielens"

MIN_RATINGS = 20      # a movie needs at least this many ratings to enter the model
LIKE_THRESHOLD = 4.0  # a rating at or above this means "the viewer liked it"


class DataUnavailable(RuntimeError):
    """Raised when the MovieLens files can neither be found nor downloaded."""


# ==============================================================================
# SECTION 1: LOADING THE RAW DATA
# Business logic: real projects start by locating the source data. We look for a
# local copy first (fast, works offline) and otherwise download it once and cache
# it, so the app needs no data files committed to the repository.
# ==============================================================================

_NEEDED = ("ratings.csv", "movies.csv", "links.csv")


def _has_files(folder: Path) -> bool:
    return folder.is_dir() and all((folder / f).exists() for f in _NEEDED)


def _candidate_dirs():
    here = Path(__file__).resolve().parent
    env = os.environ.get("CINEWATCH_DATA_DIR")
    if env:
        yield Path(env)
    yield here / "data" / "ml-latest-small"
    yield here / "ml-latest-small"
    yield CACHE_DIR / "ml-latest-small"


def download_movielens(dest=None) -> Path:
    """Download and unzip ml-latest-small (about 1 MB) into a cache folder."""
    target = Path(dest or CACHE_DIR) / "ml-latest-small"
    target.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(ML_URL, headers={"User-Agent": "CineWatch-portfolio-app"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            for name in zf.namelist():
                base = os.path.basename(name)
                if base in _NEEDED:
                    (target / base).write_bytes(zf.read(name))
    except Exception as exc:  # network down, host blocked, bad zip...
        raise DataUnavailable(f"Could not download MovieLens from {ML_URL}: {exc}") from exc
    if not _has_files(target):
        raise DataUnavailable("The downloaded archive did not contain ratings/movies/links CSV files.")
    return target


def load_movielens():
    """Return the (ratings, movies, links) DataFrames, downloading if necessary."""
    for folder in _candidate_dirs():
        if _has_files(folder):
            break
    else:
        folder = download_movielens()
    return (pd.read_csv(folder / "ratings.csv"),
            pd.read_csv(folder / "movies.csv"),
            pd.read_csv(folder / "links.csv"))


# ==============================================================================
# SECTION 2: PREPARING MOVIE METADATA
# Business logic: raw titles look like "Shawshank Redemption, The (1994)". We
# split out the release year, restore natural word order and keep the full genre
# list, so the app can show clean titles and the SQL layer can analyse genres.
# ==============================================================================

_YEAR = re.compile(r"\s*\((\d{4})\)\s*$")
_ARTICLE = re.compile(r"^(.*?), (The|A|An)( \(.*\))?$")


def parse_title(raw: str):
    """'Shawshank Redemption, The (1994)' -> ('The Shawshank Redemption', 1994)"""
    m = _YEAR.search(raw)
    year = int(m.group(1)) if m else None
    title = _YEAR.sub("", raw).strip()
    a = _ARTICLE.match(title)
    if a:
        title = f"{a.group(2)} {a.group(1)}{a.group(3) or ''}"
    return title, year


def prepare_movies(movies: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    df = movies.merge(links[["movieId", "tmdbId"]], on="movieId", how="left")
    parsed = df["title"].apply(parse_title)
    out = pd.DataFrame({
        "movie_id": df["movieId"].astype(int),
        "title": [p[0] for p in parsed],
        "release_year": [p[1] for p in parsed],
        "genres": df["genres"].replace("(no genres listed)", ""),
        "tmdb_id": [int(x) if pd.notna(x) else None for x in df["tmdbId"]],
    })
    out["primary_genre"] = out["genres"].apply(lambda g: g.split("|")[0] if g else "Unknown")
    return out


# ==============================================================================
# SECTION 3: SQL DATABASE AND ANALYTICAL QUERIES
# Business logic: production data lives in a relational warehouse. SQLite gives
# us real DDL, joins and aggregation with zero setup. Heavy filtering (movies
# with enough ratings) is pushed into SQL, exactly as an analyst would at scale.
# ==============================================================================

SCHEMA_SQL = """
CREATE TABLE movies (
    movie_id       INTEGER PRIMARY KEY,
    title          TEXT NOT NULL,
    release_year   INTEGER,
    genres         TEXT,
    primary_genre  TEXT,
    tmdb_id        INTEGER
);
CREATE TABLE movie_genres (
    movie_id  INTEGER NOT NULL,
    genre     TEXT NOT NULL,
    PRIMARY KEY (movie_id, genre),
    FOREIGN KEY (movie_id) REFERENCES movies (movie_id)
);
CREATE TABLE user_ratings (
    rating_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL,
    movie_id   INTEGER NOT NULL,
    rating     REAL NOT NULL,
    timestamp  INTEGER NOT NULL,
    FOREIGN KEY (movie_id) REFERENCES movies (movie_id)
);
CREATE INDEX idx_ratings_movie ON user_ratings (movie_id);
CREATE INDEX idx_ratings_user  ON user_ratings (user_id);
""".strip()

# Query 1: movie performance. INNER JOIN + GROUP BY + HAVING
MOVIE_SUMMARY_SQL = """
SELECT m.movie_id, m.title, m.release_year, m.genres, m.primary_genre AS genre, m.tmdb_id,
       ROUND(AVG(r.rating), 2) AS avg_rating,
       COUNT(r.rating_id)      AS num_ratings
FROM movies m
INNER JOIN user_ratings r ON m.movie_id = r.movie_id
GROUP BY m.movie_id, m.title, m.release_year, m.genres, m.primary_genre, m.tmdb_id
HAVING COUNT(r.rating_id) >= :min_ratings
ORDER BY num_ratings DESC
""".strip()

# Query 2: the rating events that feed the model (subquery keeps only popular movies)
RATINGS_SQL = """
SELECT r.user_id, r.movie_id, r.rating, r.timestamp
FROM user_ratings r
WHERE r.movie_id IN (SELECT movie_id
                     FROM user_ratings
                     GROUP BY movie_id
                     HAVING COUNT(*) >= :min_ratings)
""".strip()

# Query 3: genre analytics through the many-to-many bridge table
GENRE_SQL = """
SELECT g.genre,
       COUNT(DISTINCT g.movie_id) AS movies,
       COUNT(r.rating_id)         AS total_ratings,
       ROUND(AVG(r.rating), 2)    AS avg_rating
FROM movie_genres g
INNER JOIN user_ratings r ON g.movie_id = r.movie_id
GROUP BY g.genre
ORDER BY total_ratings DESC
""".strip()

# Query 4: rating activity over time
YEAR_SQL = """
SELECT CAST(strftime('%Y', timestamp, 'unixepoch') AS INTEGER) AS year,
       COUNT(*)                AS ratings,
       ROUND(AVG(rating), 2)   AS avg_rating
FROM user_ratings
GROUP BY year
ORDER BY year
""".strip()

# Query 5: how viewers use the rating scale
DISTRIBUTION_SQL = """
SELECT rating, COUNT(*) AS ratings
FROM user_ratings
GROUP BY rating
ORDER BY rating
""".strip()


def build_database(ratings: pd.DataFrame, movies_df: pd.DataFrame) -> sqlite3.Connection:
    """Create the schema and load all three tables into an in-memory database."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.executescript(SCHEMA_SQL)
    movies_df[["movie_id", "title", "release_year", "genres", "primary_genre", "tmdb_id"]].to_sql(
        "movies", conn, if_exists="append", index=False)
    bridge = (movies_df.loc[movies_df["genres"] != "", ["movie_id", "genres"]]
              .assign(genre=lambda d: d["genres"].str.split("|"))
              .explode("genre")[["movie_id", "genre"]])
    bridge.to_sql("movie_genres", conn, if_exists="append", index=False)
    (ratings.rename(columns={"userId": "user_id", "movieId": "movie_id"})
     [["user_id", "movie_id", "rating", "timestamp"]]
     .to_sql("user_ratings", conn, if_exists="append", index=False))
    conn.commit()
    return conn


def run_query(conn, sql: str, **params) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params or None)


# ==============================================================================
# SECTION 4: CLEANING AND THE USER-ITEM MATRIX
# Business logic: validate data quality before modelling, then reshape tidy rating
# events into a viewers x movies grid the model can compare mathematically.
# ==============================================================================

def clean_ratings(raw: pd.DataFrame):
    """Drop nulls, keep each viewer's latest rating per movie, clip to 0.5-5.0.
    Returns the clean frame plus a log of rows removed at every step."""
    n0 = len(raw)
    df = raw.dropna(subset=["user_id", "movie_id", "rating"])
    n1 = len(df)
    df = (df.sort_values("timestamp")
            .drop_duplicates(subset=["user_id", "movie_id"], keep="last"))
    n2 = len(df)
    out_of_range = int(((df["rating"] < 0.5) | (df["rating"] > 5.0)).sum())
    df = df.assign(rating=df["rating"].clip(0.5, 5.0))
    stats = {"raw": n0, "nulls_removed": n0 - n1, "dupes_removed": n1 - n2,
             "clipped": out_of_range, "clean": len(df)}
    return df, stats


def build_matrix(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Viewers x movies matrix. 0 means 'not rated' (no signal), not 'disliked'."""
    return clean_df.pivot_table(index="user_id", columns="movie_id", values="rating", fill_value=0)


# ==============================================================================
# SECTION 5: ITEM-BASED COLLABORATIVE FILTERING
# Business logic: two movies are similar when the same viewers rate them alike.
#   * raw cosine        - compares rating vectors as they are
#   * adjusted cosine   - first subtracts each viewer's average rating, so a
#                         generous rater's "4" and a harsh rater's "4" are not
#                         treated the same (removes per-viewer rating bias)
#   * shrinkage         - down-weights similarities that rest on very few shared
#                         raters, which would otherwise look deceptively strong
# ==============================================================================

def item_similarity(matrix: pd.DataFrame, method: str = "adjusted", shrinkage: float = 0.0) -> pd.DataFrame:
    M = matrix.to_numpy(dtype=float)
    rated = M > 0
    if method == "adjusted":
        counts = rated.sum(axis=1, keepdims=True)
        means = np.divide(M.sum(axis=1, keepdims=True), counts,
                          out=np.zeros((M.shape[0], 1)), where=counts > 0)
        X = np.where(rated, M - means, 0.0)
    elif method == "raw":
        X = M
    else:
        raise ValueError("method must be 'adjusted' or 'raw'")
    S = cosine_similarity(X.T)
    if shrinkage > 0:
        common = rated.T.astype(float) @ rated.astype(float)
        S = S * common / (common + shrinkage)
    np.fill_diagonal(S, 1.0)
    return pd.DataFrame(S, index=matrix.columns, columns=matrix.columns)


def similar_movies(movie_id: int, sim_df: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Every other movie ranked by similarity to `movie_id`, joined to catalog info."""
    s = sim_df[movie_id].drop(index=movie_id)
    df = pd.DataFrame({"movie_id": s.index, "similarity": s.values})
    return (df.merge(catalog, on="movie_id")
              .sort_values("similarity", ascending=False)
              .reset_index(drop=True))


def add_evidence(recs: pd.DataFrame, movie_id: int, matrix: pd.DataFrame,
                 catalog: pd.DataFrame, like: float = LIKE_THRESHOLD) -> pd.DataFrame:
    """Attach the data behind each recommendation: how many viewers rated both
    movies, how many of them liked both, and which genres the two movies share."""
    recs = recs.copy()
    rated = matrix.gt(0)
    liked = matrix.ge(like)
    base_genres = set(g for g in catalog.loc[catalog["movie_id"] == movie_id, "genres"].iloc[0].split("|") if g)
    recs["common_raters"] = [int((rated[movie_id] & rated[m]).sum()) for m in recs["movie_id"]]
    recs["shared_fans"] = [int((liked[movie_id] & liked[m]).sum()) for m in recs["movie_id"]]
    recs["shared_genres"] = [sorted(base_genres & set(g for g in gs.split("|") if g)) for gs in recs["genres"]]
    recs.attrs["fans_of_pick"] = int(liked[movie_id].sum())
    return recs


# ==============================================================================
# SECTION 6: OFFLINE EVALUATION
# Business logic: "does it work?" must be answered with numbers. We hide 20% of
# all rating events, rebuild the model on the other 80%, and ask: of the movies a
# viewer later rated 4+ stars, how many appear in the model's top-10 for them?
# A "recommend whatever is most popular" baseline shows whether the model adds
# value beyond simply promoting hits.
# ==============================================================================

def evaluate(clean_df: pd.DataFrame, methods: dict, k: int = 10, like: float = LIKE_THRESHOLD,
             test_frac: float = 0.2, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    is_test = rng.random(len(clean_df)) < test_frac
    train, test = clean_df[~is_test], clean_df[is_test]

    train_m = build_matrix(train)
    users, items = train_m.index, train_m.columns
    T = (test.pivot_table(index="user_id", columns="movie_id", values="rating", fill_value=0)
             .reindex(index=users, columns=items, fill_value=0))
    relevant = (T.to_numpy() >= like)
    seen = train_m.to_numpy() > 0
    liked_train = (train_m.to_numpy() >= like).astype(float)

    def score_rows(scores: np.ndarray) -> dict:
        scores = np.where(seen, -np.inf, scores)
        top = np.argpartition(-scores, k, axis=1)[:, :k]
        rows = np.arange(scores.shape[0])[:, None]
        hits = relevant[rows, top].sum(axis=1)
        n_rel = relevant.sum(axis=1)
        ok = n_rel > 0
        return {"Precision@10": float((hits[ok] / k).mean()),
                "Recall@10": float((hits[ok] / n_rel[ok]).mean()),
                "Hit rate@10": float((hits[ok] > 0).mean()),
                "Viewers evaluated": int(ok.sum())}

    results = {}
    popularity = np.tile(seen.sum(axis=0).astype(float), (len(users), 1))
    results["Popularity baseline"] = score_rows(popularity)
    for name, (method, shrink) in methods.items():
        S = item_similarity(train_m, method, shrink).to_numpy().copy()
        np.fill_diagonal(S, 0.0)
        results[name] = score_rows(liked_train @ S)
    out = pd.DataFrame(results).T
    out["Viewers evaluated"] = out["Viewers evaluated"].astype(int)
    return out


def genre_overlap_report(catalog: pd.DataFrame, sim_df: pd.DataFrame, top_n: int = 5) -> dict:
    """Sanity check: how often does a top-N recommendation share at least one
    genre with the movie it was recommended for, versus picking at random?"""
    cat = catalog.set_index("movie_id").loc[sim_df.index]
    all_genres = sorted({g for gs in cat["genres"] for g in gs.split("|") if g})
    G = np.array([[g in gs.split("|") for g in all_genres] for gs in cat["genres"]], dtype=float)
    overlap = (G @ G.T) > 0
    n = len(cat)
    baseline = (overlap.sum() - overlap.diagonal().sum()) / (n * (n - 1))
    S = sim_df.to_numpy().copy()
    np.fill_diagonal(S, -np.inf)
    top = np.argsort(-S, axis=1)[:, :top_n]
    model = overlap[np.arange(n)[:, None], top].mean()
    return {"model": float(model), "random": float(baseline)}


# ==============================================================================
# SECTION 7: RECOMMENDING FOR A NEW VIEWER (the "taste profile")
# Business logic: item-based filtering does not need to know the viewer in
# advance. A brand-new visitor rates a handful of films, and every unseen film is
# scored by its summed similarity to the films they liked. This is the exact
# scoring rule used in the offline evaluation, so the results shown to a visitor
# are the ones that were tested.
# ==============================================================================

def recommend_for_profile(ratings: dict, sim_df: pd.DataFrame, catalog: pd.DataFrame,
                          like: float = LIKE_THRESHOLD, top_n: int = 10) -> pd.DataFrame:
    """ratings: {movie_id: stars}. Returns the top films the viewer has not rated,
    with `match` (average similarity to the films they liked) and `because`
    (the two liked films each recommendation is closest to)."""
    liked = [m for m, r in ratings.items() if r >= like and m in sim_df.index]
    if not liked:
        return pd.DataFrame()
    S = sim_df.loc[:, liked]
    scores = S.sum(axis=1).drop(index=[m for m in ratings if m in S.index])
    rows = []
    for m, score in scores.sort_values(ascending=False).head(top_n).items():
        near = S.loc[m].sort_values(ascending=False).head(2)
        rows.append({"movie_id": m, "match": float(score) / len(liked),
                     "because_ids": list(near.index), "because_sims": [float(x) for x in near.values]})
    return pd.DataFrame(rows).merge(catalog, on="movie_id", how="left")
