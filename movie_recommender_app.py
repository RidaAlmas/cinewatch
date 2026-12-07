"""
================================================================================
 CINEMATCH — SQL-Driven Movie Recommendation Studio  (cinema-themed edition)
================================================================================
Author  : Rida Almas
Purpose : Portfolio project showing an end-to-end analytics pipeline:
          SQL (SQLite) -> EDA & cleaning (Pandas) -> Item-based Collaborative
          Filtering (Cosine Similarity, scikit-learn) -> Streamlit web app.

Business narrative (for interviews):
  A streaming platform wants to lift engagement by surfacing titles similar to
  ones a viewer already loves. This app simulates the platform's data warehouse,
  runs the SQL an analyst would write, cleans and reshapes the data, trains a
  lightweight recommender, and serves it through a self-service UI so a business
  stakeholder can explore results (and the reasoning behind them) without code.

Run locally:
    pip install streamlit pandas numpy scikit-learn
    streamlit run movie_recommender_app.py

NOTE: All titles, ratings and "where to watch" availability are SIMULATED mock
data created for this demo. Posters are generated graphics, not real artwork.
================================================================================
"""

import base64
import html as _html
import random
import sqlite3
import textwrap
from datetime import datetime, timedelta
from functools import lru_cache

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="CineMatch | Movie Recommendations", page_icon="🎬", layout="wide")

LIKE_THRESHOLD = 3.5  # a rating at/above this counts as "the viewer liked it"

# ==============================================================================
# SECTION 0: STATIC REFERENCE DATA (movie metadata, genre palettes, platforms)
# Business logic: a real catalog table carries descriptive attributes next to the
# ratings facts. We keep them in SQL so the UI is driven by the database.
# ==============================================================================

# (movie_id, title, genre, release_year, runtime_min, certificate, tagline)
MOVIES = [
    (1,  "The Last Horizon",      "Sci-Fi",  2023, 128, "PG-13", "The edge of space is only the beginning."),
    (2,  "Galactic Drift",        "Sci-Fi",  2021, 115, "PG-13", "Lost in orbit. Found in each other."),
    (3,  "Neon Skyline",          "Sci-Fi",  2024, 109, "R",     "The city never sleeps. Neither do its secrets."),
    (4,  "Quiet Hours",           "Drama",   2022, 121, "PG-13", "Some silences say everything."),
    (5,  "The Long Goodbye",      "Drama",   2020, 134, "R",     "Saying goodbye can take a lifetime."),
    (6,  "Paper Streets",         "Drama",   2023, 112, "PG-13", "Every map leads somewhere unexpected."),
    (7,  "Laugh Track",           "Comedy",  2022,  98, "PG-13", "Life is a sitcom. Nobody told you."),
    (8,  "Weekend Plans",         "Comedy",  2021,  94, "PG-13", "Two days. Zero plans. Infinite chaos."),
    (9,  "The Office Party",      "Comedy",  2024, 101, "R",     "HR is not invited."),
    (10, "Midnight Chase",        "Action",  2023, 118, "PG-13", "Sixty minutes to cross the city."),
    (11, "Steel Protocol",        "Action",  2022, 126, "R",     "The mission has no rules."),
    (12, "Rogue Signal",          "Action",  2024, 113, "PG-13", "One signal. One chance."),
    (13, "Whispering Manor",      "Horror",  2021, 104, "R",     "The walls remember."),
    (14, "The Hollow",            "Horror",  2023,  99, "R",     "Something is waiting below."),
    (15, "Static at 3AM",         "Horror",  2022,  92, "PG-13", "Don't answer the broadcast."),
    (16, "Love in Autumn",        "Romance", 2020, 107, "PG",    "Some seasons are worth waiting for."),
    (17, "Letters We Never Sent", "Romance", 2023, 116, "PG-13", "Unsent words. Unfinished love."),
    (18, "Second Chances",        "Romance", 2024, 110, "PG",    "It is never too late to begin again."),
]

# Simulated streaming availability (one row per movie-platform pair)
STREAMING = {
    1: ["Netflix", "Prime Video"], 2: ["Prime Video"], 3: ["Netflix", "Max"],
    4: ["Max"], 5: ["Hulu", "Disney+"], 6: ["Netflix"], 7: ["Hulu"],
    8: ["Netflix", "Hulu"], 9: ["Max", "Prime Video"], 10: ["Netflix", "Prime Video"],
    11: ["Disney+"], 12: ["Prime Video", "Max"], 13: ["Hulu"], 14: ["Netflix", "Max"],
    15: ["Prime Video"], 16: ["Disney+", "Netflix"], 17: ["Max", "Hulu"],
    18: ["Prime Video", "Disney+"],
}

PLATFORM_STYLE = {  # platform -> (background, text colour) for the badge pills
    "Netflix": ("#E50914", "#ffffff"), "Prime Video": ("#00A8E1", "#ffffff"),
    "Disney+": ("#113CCF", "#ffffff"), "Hulu": ("#1CE783", "#0b0b10"),
    "Max": ("#5822B4", "#ffffff"),
}

GENRE_STYLE = {  # genre -> (gradient start, gradient end, accent, emoji)
    "Sci-Fi":  ("#0b3d5c", "#1a1a40", "#7dd3fc", "🚀"),
    "Drama":   ("#5b247a", "#1a0933", "#f0abfc", "🎭"),
    "Comedy":  ("#f12711", "#f5af19", "#fff3b0", "😂"),
    "Action":  ("#8e0e00", "#1f1c18", "#ffb347", "💥"),
    "Horror":  ("#1a1a1a", "#4b0f0f", "#ef4444", "👻"),
    "Romance": ("#c31432", "#240b36", "#ffb3c1", "💕"),
}

# ==============================================================================
# SECTION 1: SQL — SCHEMA, MOCK DATA, AND THE QUERIES AN ANALYST WOULD WRITE
# Business logic: production data lives in a relational warehouse. SQLite lets us
# demonstrate real DDL / DML / joins with zero external setup.
# ==============================================================================

MOVIE_SUMMARY_SQL = """
SELECT m.movie_id, m.title, m.genre, m.release_year, m.runtime_min, m.certificate, m.tagline,
       ROUND(AVG(r.rating), 2) AS avg_rating,
       COUNT(r.rating_id)      AS num_ratings
FROM movies m
INNER JOIN user_ratings r ON m.movie_id = r.movie_id
GROUP BY m.movie_id, m.title, m.genre, m.release_year, m.runtime_min, m.certificate, m.tagline
ORDER BY avg_rating DESC
""".strip()

RATINGS_SQL = """
SELECT r.user_id, m.title, r.rating
FROM user_ratings r
INNER JOIN movies m ON r.movie_id = m.movie_id
""".strip()

GENRE_SQL = """
SELECT m.genre,
       ROUND(AVG(r.rating), 2)      AS avg_rating,
       COUNT(r.rating_id)           AS total_ratings,
       COUNT(DISTINCT r.user_id)    AS unique_viewers
FROM movies m
INNER JOIN user_ratings r ON m.movie_id = r.movie_id
GROUP BY m.genre
ORDER BY avg_rating DESC
""".strip()

PLATFORM_SQL = """
SELECT movie_id, GROUP_CONCAT(platform, '|') AS platforms
FROM streaming_availability
GROUP BY movie_id
""".strip()

PLATFORM_STATS_SQL = """
SELECT s.platform,
       COUNT(*)                  AS titles,
       ROUND(AVG(a.avg_rating), 2) AS avg_rating
FROM streaming_availability s
INNER JOIN (SELECT movie_id, AVG(rating) AS avg_rating
            FROM user_ratings GROUP BY movie_id) a
        ON s.movie_id = a.movie_id
GROUP BY s.platform
ORDER BY titles DESC
""".strip()


def build_schema(conn: sqlite3.Connection) -> None:
    """Three tables: movies (dimension), user_ratings (fact, FK -> movies) and
    streaming_availability (one-to-many bridge, FK -> movies)."""
    cur = conn.cursor()
    cur.executescript("""
        DROP TABLE IF EXISTS streaming_availability;
        DROP TABLE IF EXISTS user_ratings;
        DROP TABLE IF EXISTS movies;

        CREATE TABLE movies (
            movie_id      INTEGER PRIMARY KEY,
            title         TEXT NOT NULL,
            genre         TEXT NOT NULL,
            release_year  INTEGER,
            runtime_min   INTEGER,
            certificate   TEXT,
            tagline       TEXT
        );
        CREATE TABLE user_ratings (
            rating_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            movie_id    INTEGER NOT NULL,
            rating      REAL NOT NULL,
            timestamp   TEXT NOT NULL,
            FOREIGN KEY (movie_id) REFERENCES movies (movie_id)
        );
        CREATE TABLE streaming_availability (
            movie_id    INTEGER NOT NULL,
            platform    TEXT NOT NULL,
            PRIMARY KEY (movie_id, platform),
            FOREIGN KEY (movie_id) REFERENCES movies (movie_id)
        );
    """)
    conn.commit()


def seed_mock_data(conn: sqlite3.Connection) -> None:
    """25 synthetic viewers. Each has 1-2 favourite genres they rate highly, so the
    model has genuine taste clusters to learn (pure noise would teach it nothing)."""
    cur = conn.cursor()
    cur.executemany("INSERT INTO movies VALUES (?, ?, ?, ?, ?, ?, ?)", MOVIES)
    cur.executemany(
        "INSERT INTO streaming_availability VALUES (?, ?)",
        [(mid, p) for mid, plats in STREAMING.items() for p in plats],
    )

    genres = sorted({m[2] for m in MOVIES})
    random.seed(42)  # reproducible demo
    base_time = datetime(2024, 1, 1)
    rows = []
    for user_id in range(1, 26):
        favourites = random.sample(genres, k=random.choice([1, 2]))
        for movie_id, _title, genre, *_ in random.sample(MOVIES, k=random.randint(6, 12)):
            if genre in favourites:
                rating = round(min(5.0, random.gauss(4.4, 0.5)), 1)
            else:
                rating = round(min(5.0, max(1.0, random.gauss(2.8, 1.0))), 1)
            rating = max(1.0, min(5.0, rating))
            ts = (base_time + timedelta(days=random.randint(0, 365))).isoformat()
            rows.append((user_id, movie_id, rating, ts))
    cur.executemany(
        "INSERT INTO user_ratings (user_id, movie_id, rating, timestamp) VALUES (?, ?, ?, ?)", rows
    )
    conn.commit()


# ==============================================================================
# SECTION 2: DATA CLEANING + MODEL
# Business logic: validate data quality before modelling, then build an
# item-based collaborative filter (movie-to-movie cosine similarity).
# ==============================================================================

def clean_ratings_data(raw_df: pd.DataFrame):
    """Drop nulls, drop duplicate (user, movie) events (keep latest), clip to 1-5.
    Returns the clean frame plus a log of rows removed at each step."""
    before = len(raw_df)
    df = raw_df.dropna(subset=["user_id", "title", "rating"])
    after_nulls = len(df)
    df = df.drop_duplicates(subset=["user_id", "title"], keep="last")
    after_dedup = len(df)
    df = df.assign(rating=df["rating"].clip(lower=1.0, upper=5.0))
    stats = {"raw": before, "nulls_removed": before - after_nulls,
             "dupes_removed": after_nulls - after_dedup, "clean": len(df)}
    return df, stats


def build_user_item_matrix(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot tidy events into users x movies. 0 = 'no signal' (not rated)."""
    return clean_df.pivot_table(index="user_id", columns="title", values="rating", fill_value=0)


def compute_item_similarity(matrix: pd.DataFrame) -> pd.DataFrame:
    """Transpose to movies x users, then cosine similarity between every movie pair.
    Cosine compares the *pattern* of ratings (angle), not volume, so it copes well
    with sparse data where some movies simply have more ratings than others."""
    items = matrix.T
    return pd.DataFrame(cosine_similarity(items), index=items.index, columns=items.index)


@st.cache_resource(show_spinner="Rolling the film reels...")
def load_pipeline():
    """Runs the whole data lifecycle once and caches it for the session."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    build_schema(conn)
    seed_mock_data(conn)

    summary = pd.read_sql_query(MOVIE_SUMMARY_SQL, conn)
    platforms = pd.read_sql_query(PLATFORM_SQL, conn)
    catalog = summary.merge(platforms, on="movie_id", how="left")
    catalog["platform_list"] = catalog["platforms"].fillna("").apply(
        lambda s: sorted(s.split("|")) if s else []
    )

    clean_df, clean_stats = clean_ratings_data(pd.read_sql_query(RATINGS_SQL, conn))
    matrix = build_user_item_matrix(clean_df)
    return {
        "catalog": catalog,
        "genre_df": pd.read_sql_query(GENRE_SQL, conn),
        "platform_df": pd.read_sql_query(PLATFORM_STATS_SQL, conn),
        "clean_df": clean_df,
        "clean_stats": clean_stats,
        "matrix": matrix,
        "similarity": compute_item_similarity(matrix),
    }


def recommend_movies(title, similarity_df, catalog, matrix, top_n=5,
                     platforms=None, min_rating=1.0, same_genre_only=False):
    """Top-N most similar movies, after optional business filters, enriched with a
    data-driven explanation input: how many viewers who liked the picked movie
    also liked the recommendation."""
    if title not in similarity_df.columns:
        return pd.DataFrame()
    sims = similarity_df[title].drop(index=title)
    df = pd.DataFrame({"title": sims.index, "similarity": sims.values}).merge(catalog, on="title")

    target_genre = catalog.loc[catalog["title"] == title, "genre"].iloc[0]
    if platforms:
        df = df[df["platform_list"].apply(lambda p: any(x in platforms for x in p))]
    df = df[df["avg_rating"] >= min_rating]
    if same_genre_only:
        df = df[df["genre"] == target_genre]

    df = df.sort_values("similarity", ascending=False).head(top_n).copy()
    liked = matrix.ge(LIKE_THRESHOLD)
    df["shared_fans"] = [
        int(np.logical_and(liked[title].values, liked[t].values).sum()) for t in df["title"]
    ]
    df["similarity"] = (df["similarity"] * 100).round(1)
    return df


# ==============================================================================
# SECTION 3: VISUAL HELPERS (posters, stars, badges) — all generated in code
# ==============================================================================

def H(s: str) -> str:
    """Collapse multi-line HTML into one line so Markdown never treats it as code."""
    return " ".join(line.strip() for line in s.strip().splitlines())


@lru_cache(maxsize=None)
def poster_uri(title: str, genre: str, year: int, rating: float) -> str:
    """Generates a movie-poster style SVG (gradient, genre emoji, title, year, rating)
    and returns it as a data URI. No image files or external calls needed."""
    c1, c2, accent, emoji = GENRE_STYLE[genre]
    lines = textwrap.wrap(title.upper(), 13)[:3]
    size = 24 if max(len(x) for x in lines) <= 11 else 20
    text = "".join(
        f'<text x="100" y="{182 + i * (size + 4)}" font-size="{size}" font-weight="800" '
        f'text-anchor="middle" fill="#fff" font-family="Impact,Arial Black,sans-serif" '
        f'letter-spacing="1">{_html.escape(x)}</text>' for i, x in enumerate(lines)
    )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="300" viewBox="0 0 200 300">'
        f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c1}"/>'
        f'<stop offset="1" stop-color="{c2}"/></linearGradient>'
        '<radialGradient id="r" cx="50%" cy="38%" r="55%"><stop offset="0" stop-color="#fff" stop-opacity=".35"/>'
        '<stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient></defs>'
        '<rect width="200" height="300" fill="url(#g)"/><rect width="200" height="300" fill="url(#r)"/>'
        f'<circle cx="165" cy="45" r="70" fill="{accent}" opacity=".13"/>'
        '<circle cx="25" cy="255" r="90" fill="#000" opacity=".18"/>'
        '<rect width="200" height="26" fill="#000" opacity=".4"/>'
        f'<text x="100" y="17" font-size="10" text-anchor="middle" fill="{accent}" '
        f'font-family="Arial,sans-serif" letter-spacing="4">{genre.upper()}</text>'
        f'<text x="100" y="130" font-size="66" text-anchor="middle">{emoji}</text>'
        f'{text}'
        '<rect y="268" width="200" height="32" fill="#000" opacity=".5"/>'
        f'<text x="12" y="289" font-size="13" fill="#fff" font-family="Arial,sans-serif">{year}</text>'
        f'<text x="188" y="289" font-size="14" font-weight="700" text-anchor="end" fill="#F5C518" '
        f'font-family="Arial,sans-serif">★ {rating:.1f}</text>'
        f'<rect x="3" y="3" width="194" height="294" fill="none" stroke="{accent}" stroke-opacity=".5" rx="6"/>'
        '</svg>'
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def stars_html(rating: float, votes: int) -> str:
    full = int(round(rating))
    return (f"<span class='stars'>{'★' * full}{'☆' * (5 - full)}</span> "
            f"<b>{rating:.2f}</b> <span class='muted'>({votes} votes)</span>")


def pills_html(platforms) -> str:
    return "".join(
        f"<span class='pill' style='background:{PLATFORM_STYLE[p][0]};color:{PLATFORM_STYLE[p][1]}'>{p}</span>"
        for p in platforms
    )


def poster_of(row) -> str:
    # Rows from catalog.set_index("title") carry the title in .name, not a column
    title = row["title"] if "title" in row.index else row.name
    return poster_uri(title, row["genre"], int(row["release_year"]), float(row["avg_rating"]))


# ==============================================================================
# SECTION 4: CINEMA THEME (CSS)
# ==============================================================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Poppins:wght@300;400;600;700&display=swap');
.stApp{background:radial-gradient(ellipse at top,#1d0a10 0%,#0b0b10 45%,#07070a 100%);color:#F2F2F2;font-family:'Poppins',sans-serif;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.5rem;max-width:1250px;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#14141c,#0c0c12);border-right:2px solid #3a0d14;}
[data-testid="stWidgetLabel"] p,label,.stMarkdown p{color:#E8E8EE;}
.marquee{border:3px solid #F5C518;border-radius:18px;padding:12px 18px;margin-bottom:18px;text-align:center;
 background:repeating-linear-gradient(90deg,rgba(0,0,0,.28) 0 14px,rgba(0,0,0,0) 14px 30px),
 linear-gradient(90deg,#5c0a12 0%,#9b1020 7%,#120a0d 28%,#120a0d 72%,#9b1020 93%,#5c0a12 100%);
 box-shadow:0 0 35px rgba(245,197,24,.28),inset 0 0 40px rgba(0,0,0,.6);}
.bulbs{display:flex;justify-content:center;gap:12px;flex-wrap:nowrap;overflow:hidden;}
.bulbs span{width:10px;height:10px;border-radius:50%;background:#ffd45e;box-shadow:0 0 10px #ffd45e;animation:blink 1.3s infinite alternate;}
@keyframes blink{from{opacity:.25}to{opacity:1}}
.now{color:#ff4d5a;letter-spacing:8px;font-weight:700;font-size:.85rem;margin-top:8px;}
.title{font-family:'Bebas Neue',Impact,sans-serif;font-size:4.6rem;line-height:1;letter-spacing:6px;
 background:linear-gradient(180deg,#fff3b0,#F5C518 55%,#b9820a);-webkit-background-clip:text;background-clip:text;color:transparent;
 filter:drop-shadow(0 0 14px rgba(245,197,24,.45));}
.sub{color:#d9c9a3;font-size:.95rem;margin:2px 0 10px;}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:6px 0 20px;}
.ticket{position:relative;background:linear-gradient(135deg,#f8ebc8,#e6c98a);color:#2a1a05;border-radius:12px;padding:12px 14px 10px;text-align:center;
 border-left:3px dashed #8a6a2a;border-right:3px dashed #8a6a2a;box-shadow:0 6px 18px rgba(0,0,0,.45);}
.ticket:before,.ticket:after{content:"";position:absolute;top:50%;width:18px;height:18px;border-radius:50%;background:#0b0b10;transform:translateY(-50%);}
.ticket:before{left:-11px}.ticket:after{right:-11px}
.t-top{font-size:.62rem;letter-spacing:4px;font-weight:700;color:#8a1c26;}
.t-num{font-family:'Bebas Neue',Impact,sans-serif;font-size:2.5rem;line-height:1.1;}
.t-lbl{font-size:.75rem;font-weight:600;}
.section{font-family:'Bebas Neue',Impact,sans-serif;font-size:1.9rem;letter-spacing:3px;color:#F5C518;margin:8px 0 6px;border-bottom:2px solid #3a0d14;padding-bottom:4px;}
.pick{display:flex;gap:22px;align-items:center;background:linear-gradient(135deg,#1a1018,#101018);border:1px solid #3a2a3a;border-radius:16px;padding:16px;margin:10px 0 6px;}
.pick img{width:150px;border-radius:10px;box-shadow:0 10px 28px rgba(0,0,0,.7);}
.pick h2{margin:0;font-family:'Bebas Neue',Impact,sans-serif;font-size:2.4rem;letter-spacing:2px;color:#fff;}
.tag{font-style:italic;color:#d9c9a3;margin:2px 0 8px;}
.chip{display:inline-block;border:1px solid #5a4a2a;color:#F5C518;border-radius:6px;padding:1px 8px;font-size:.72rem;margin-right:6px;}
.stars{color:#F5C518;letter-spacing:1px;font-size:1.05rem;}.muted{color:#9a9aa8;font-size:.8rem;}
.pill{display:inline-block;padding:3px 11px;border-radius:999px;font-size:.72rem;font-weight:700;margin:4px 6px 0 0;letter-spacing:.3px;}
.rec{display:flex;gap:18px;background:linear-gradient(135deg,#16161f,#0f0f16);border:1px solid #2d2d3d;border-left:5px solid #E50914;border-radius:14px;padding:14px;margin:14px 0;transition:transform .2s,box-shadow .2s;}
.rec:hover{transform:translateX(5px);box-shadow:0 8px 28px rgba(229,9,20,.25);}
.rec img{width:135px;height:202px;border-radius:8px;box-shadow:0 8px 22px rgba(0,0,0,.7);}
.rec .rk{font-family:'Bebas Neue',Impact,sans-serif;color:#F5C518;font-size:1.1rem;letter-spacing:2px;}
.rec h3{margin:0 0 2px;font-family:'Bebas Neue',Impact,sans-serif;font-size:1.9rem;letter-spacing:2px;color:#fff;}
.meter{background:#262634;border-radius:99px;height:10px;overflow:hidden;margin:6px 0 2px;max-width:420px;}
.meter div{height:100%;background:linear-gradient(90deg,#F5C518,#E50914);border-radius:99px;}
.why{margin-top:8px;padding:8px 12px;background:rgba(245,197,24,.07);border-left:3px solid #F5C518;border-radius:6px;font-size:.84rem;color:#e3dcc8;}
.wall{display:grid;grid-template-columns:repeat(auto-fill,minmax(155px,1fr));gap:18px;margin-top:10px;}
.card{background:#14141c;border:1px solid #2a2a38;border-radius:12px;overflow:hidden;transition:transform .2s,box-shadow .2s;padding-bottom:8px;}
.card:hover{transform:translateY(-6px);box-shadow:0 10px 26px rgba(245,197,24,.25);}
.card img{width:100%;display:block;}.card .in{padding:8px 10px 0;font-size:.82rem;}.card b{color:#fff;}
.steps{display:flex;gap:8px;flex-wrap:wrap;align-items:stretch;margin:8px 0 14px;}
.step{flex:1;min-width:150px;background:#14141c;border:1px solid #2d2d3d;border-top:3px solid #F5C518;border-radius:10px;padding:10px;font-size:.82rem;}
.step b{color:#F5C518;display:block;margin-bottom:4px;}
.stButton>button{width:100%;background:linear-gradient(180deg,#f01b2a,#a30612);color:#fff;border:1px solid #F5C518;border-radius:10px;font-weight:700;letter-spacing:1px;height:2.7rem;}
.stButton>button:hover{box-shadow:0 0 18px rgba(245,197,24,.55);border-color:#fff;color:#fff;}
button[data-baseweb="tab"]{font-weight:600;font-size:1rem;}
.foot{text-align:center;color:#8a8a98;font-size:.78rem;margin:30px 0 8px;border-top:1px solid #2a2a38;padding-top:12px;}
@media (max-width:700px){.rec,.pick{flex-direction:column;align-items:flex-start;}.kpis{grid-template-columns:repeat(2,1fr);}.title{font-size:3rem;}}
</style>
"""


def style_chart(chart: alt.Chart) -> alt.Chart:
    """Dark, transparent chart styling that works in any Streamlit theme."""
    return (chart.configure(background="transparent")
            .configure_axis(labelColor="#d0d0d8", titleColor="#d0d0d8", gridColor="#2a2a38", domainColor="#3a3a4a")
            .configure_legend(labelColor="#d0d0d8", titleColor="#d0d0d8")
            .configure_view(strokeWidth=0))


# ==============================================================================
# SECTION 5: STREAMLIT APP
# ==============================================================================

def main():
    st.markdown(CSS, unsafe_allow_html=True)
    data = load_pipeline()
    catalog, matrix, sim = data["catalog"], data["matrix"], data["similarity"]
    clean_df, cs = data["clean_df"], data["clean_stats"]
    by_title = catalog.set_index("title")

    # ---- Marquee hero -------------------------------------------------------
    bulbs = "".join(f"<span style='animation-delay:{(i % 6) * 0.2:.1f}s'></span>" for i in range(34))
    st.markdown(H(f"""
        <div class="marquee">
        <div class="bulbs">{bulbs}</div>
        <div class="now">★ NOW SHOWING ★</div>
        <div class="title">CINEMATCH</div>
        <div class="sub">Movie recommendations powered by SQL · Cosine Similarity · Collaborative Filtering</div>
        <div class="bulbs">{bulbs}</div>
        </div>"""), unsafe_allow_html=True)

    # ---- Ticket-stub KPIs ---------------------------------------------------
    kpis = [("Movies in catalog", catalog["title"].nunique()),
            ("Viewers", clean_df["user_id"].nunique()),
            ("Ratings analysed", f"{cs['clean']:,}"),
            ("Avg rating", f"{clean_df['rating'].mean():.2f} ★")]
    st.markdown(H("<div class='kpis'>" + "".join(
        f"<div class='ticket'><div class='t-top'>ADMIT ONE</div><div class='t-num'>{v}</div><div class='t-lbl'>{k}</div></div>"
        for k, v in kpis) + "</div>"), unsafe_allow_html=True)

    # ---- Sidebar: projection booth (filters) -------------------------------
    with st.sidebar:
        st.markdown("## 🎛️ Projection Booth")
        st.caption("Fine-tune what gets recommended.")
        all_platforms = sorted(PLATFORM_STYLE)
        chosen_platforms = st.multiselect("📺 Available on (simulated)", all_platforms,
                                          placeholder="All platforms")
        min_rating = st.slider("⭐ Minimum average rating", 1.0, 5.0, 1.0, 0.1)
        same_genre = st.checkbox("Same genre only", value=False)
        st.markdown("---")
        st.markdown("### 🧹 Data quality log")
        st.write(f"Raw rating rows: **{cs['raw']}**")
        st.write(f"Null rows removed: **{cs['nulls_removed']}**")
        st.write(f"Duplicate events removed: **{cs['dupes_removed']}**")
        st.write(f"Clean rows used: **{cs['clean']}**")

    tab_rec, tab_wall, tab_stats, tab_lab = st.tabs(
        ["🎟️ Get Recommendations", "🍿 Now Showing", "📊 Box Office Analytics", "🛠️ Behind the Scenes"])

    # ======================= TAB 1: RECOMMENDATIONS ==========================
    with tab_rec:
        st.markdown("<div class='section'>Pick a movie you loved</div>", unsafe_allow_html=True)
        c1, c2 = st.columns([3, 1])
        with c1:
            picked = st.selectbox("Select a movie you enjoyed:", sorted(matrix.columns),
                                  key="movie_pick", label_visibility="collapsed")
        with c2:
            if st.button("🎬 Roll the Film"):
                st.session_state["rolled"] = True

        if not st.session_state.get("rolled"):
            st.info("Choose a title and hit **Roll the Film** to see your personalised top 5.")
        else:
            p = by_title.loc[picked]
            st.markdown(H(f"""
                <div class="pick"><img src="{poster_of(p)}"/>
                <div><div class="muted">YOUR PICK</div><h2>{_html.escape(picked)}</h2>
                <div class="tag">“{_html.escape(p['tagline'])}”</div>
                <div><span class="chip">{p['genre']}</span><span class="chip">{p['certificate']}</span>
                <span class="chip">{p['release_year']}</span><span class="chip">{p['runtime_min']} min</span></div>
                <div style="margin-top:6px">{stars_html(p['avg_rating'], int(p['num_ratings']))}</div>
                <div>{pills_html(p['platform_list'])}</div></div></div>"""), unsafe_allow_html=True)

            recs = recommend_movies(picked, sim, catalog, matrix, 5, chosen_platforms or None,
                                    min_rating, same_genre)
            if recs.empty:
                st.warning("No titles match those filters. Loosen them in the Projection Booth (left sidebar).")
            else:
                target_fans = int(matrix[picked].ge(LIKE_THRESHOLD).sum())
                st.markdown(f"<div class='section'>Because you liked {_html.escape(picked)}…</div>",
                            unsafe_allow_html=True)
                for rank, (_, r) in enumerate(recs.iterrows(), start=1):
                    strength = ("Excellent" if r["similarity"] >= 70 else "Strong" if r["similarity"] >= 55 else "Good")
                    same = r["genre"] == p["genre"]
                    pk, rt = _html.escape(picked), _html.escape(r["title"])
                    if r["shared_fans"] > 0:
                        genre_note = ("Same genre, so taste and genre line up." if same else
                                      f"Cross-genre pick ({r['genre']}): rating patterns overlap more than genre labels suggest.")
                        why = (f"<b>{r['shared_fans']}</b> of the <b>{target_fans}</b> viewers who rated <i>{pk}</i> "
                               f"{LIKE_THRESHOLD}★ or higher also rated <i>{rt}</i> {LIKE_THRESHOLD}★ or higher. {genre_note}")
                    else:
                        why = (f"No viewer rated both titles {LIKE_THRESHOLD}★ or higher, so this is a weaker match based on "
                               f"rating-pattern overlap among people who rated both. "
                               f"{'Same genre.' if same else 'Cross-genre pick (' + r['genre'] + ').'}")
                    st.markdown(H(f"""
                        <div class="rec"><img src="{poster_of(r)}"/>
                        <div style="flex:1"><div class="rk">#{rank} · {strength.upper()} MATCH</div>
                        <h3>{_html.escape(r['title'])}</h3>
                        <div><span class="chip">{r['genre']}</span><span class="chip">{r['certificate']}</span>
                        <span class="chip">{r['release_year']}</span><span class="chip">{r['runtime_min']} min</span></div>
                        <div style="margin-top:6px">{stars_html(r['avg_rating'], int(r['num_ratings']))}</div>
                        <div class="meter"><div style="width:{min(r['similarity'], 100)}%"></div></div>
                        <div class="muted">Similarity score: <b style="color:#F5C518">{r['similarity']}%</b></div>
                        <div>{pills_html(r['platform_list'])}</div>
                        <div class="why"><b>Why this pick?</b> {why}</div></div></div>"""), unsafe_allow_html=True)
                st.caption("Streaming availability is simulated mock data for demonstration purposes.")

    # ======================= TAB 2: POSTER WALL ==============================
    with tab_wall:
        st.markdown("<div class='section'>The full catalog</div>", unsafe_allow_html=True)
        genres_sel = st.multiselect("Filter by genre", sorted(catalog["genre"].unique()),
                                    placeholder="All genres")
        wall = catalog[catalog["genre"].isin(genres_sel)] if genres_sel else catalog
        cards = "".join(
            f"<div class='card'><img src='{poster_of(r)}'/><div class='in'><b>{_html.escape(r['title'])}</b><br>"
            f"<span class='stars'>{'★' * int(round(r['avg_rating']))}</span> "
            f"<span class='muted'>{r['avg_rating']:.2f}</span><br>{pills_html(r['platform_list'])}</div></div>"
            for _, r in wall.sort_values("avg_rating", ascending=False).iterrows())
        st.markdown(H(f"<div class='wall'>{cards}</div>"), unsafe_allow_html=True)

    # ======================= TAB 3: ANALYTICS ================================
    with tab_stats:
        st.markdown("<div class='section'>Box office analytics (all driven by SQL)</div>", unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.markdown("**Average rating by genre**")
            g = alt.Chart(data["genre_df"]).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
                x=alt.X("genre:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("avg_rating:Q", scale=alt.Scale(domain=[0, 5]), title="Avg rating"),
                color=alt.Color("genre:N", legend=None, scale=alt.Scale(
                    domain=list(GENRE_STYLE), range=["#38bdf8", "#c084fc", "#facc15", "#fb923c", "#ef4444", "#f472b6"])),
                tooltip=["genre", "avg_rating", "total_ratings", "unique_viewers"]).properties(height=300)
            st.altair_chart(style_chart(g), theme=None)
        with right:
            st.markdown("**How do viewers rate? (distribution of all ratings)**")
            d = alt.Chart(clean_df).mark_bar(color="#F5C518", cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("rating:Q", bin=alt.Bin(step=0.5), title="Rating"),
                y=alt.Y("count():Q", title="Number of ratings")).properties(height=300)
            st.altair_chart(style_chart(d), theme=None)

        left, right = st.columns(2)
        with left:
            st.markdown("**Catalog size by platform (simulated)**")
            pf = alt.Chart(data["platform_df"]).mark_bar(cornerRadiusEnd=6).encode(
                y=alt.Y("platform:N", sort="-x", title=None), x=alt.X("titles:Q", title="Titles"),
                color=alt.Color("platform:N", legend=None, scale=alt.Scale(
                    domain=list(PLATFORM_STYLE), range=[v[0] for v in PLATFORM_STYLE.values()])),
                tooltip=["platform", "titles", "avg_rating"]).properties(height=280)
            st.altair_chart(style_chart(pf), theme=None)
        with right:
            st.markdown("**Leaderboard: top-rated titles**")
            st.dataframe(
                catalog[["title", "genre", "release_year", "avg_rating", "num_ratings"]].head(8),
                hide_index=True,
                column_config={
                    "avg_rating": st.column_config.ProgressColumn("Avg rating", min_value=0, max_value=5, format="%.2f"),
                    "release_year": st.column_config.NumberColumn("Year", format="%d"),
                    "num_ratings": "Votes"})

        st.markdown("**Movie-to-movie similarity heatmap (the model's output)**")
        long = (sim.rename_axis(index="movie_a", columns="movie_b").reset_index()
                .melt(id_vars="movie_a", value_name="similarity"))
        hm = alt.Chart(long).mark_rect().encode(
            x=alt.X("movie_b:N", title=None, axis=alt.Axis(labelAngle=-55)), y=alt.Y("movie_a:N", title=None),
            color=alt.Color("similarity:Q", scale=alt.Scale(scheme="goldred"), title="Similarity"),
            tooltip=["movie_a", "movie_b", alt.Tooltip("similarity:Q", format=".2f")]).properties(height=480)
        st.altair_chart(style_chart(hm), theme=None)

    # ======================= TAB 4: BEHIND THE SCENES ========================
    with tab_lab:
        st.markdown("<div class='section'>The data lifecycle, end to end</div>", unsafe_allow_html=True)
        st.markdown(H("""<div class='steps'>
            <div class='step'><b>1 · SQL warehouse</b>SQLite with 3 tables and primary/foreign keys: movies, user_ratings, streaming_availability.</div>
            <div class='step'><b>2 · SQL analytics</b>INNER JOINs, GROUP BY, GROUP_CONCAT and a subquery produce analysis-ready tables.</div>
            <div class='step'><b>3 · Cleaning & EDA</b>Drop nulls and duplicate events, clip ratings to 1-5, log everything removed.</div>
            <div class='step'><b>4 · User-item matrix</b>Pivot to users x movies; 0 means "not rated" (no signal).</div>
            <div class='step'><b>5 · Cosine similarity</b>Item-based collaborative filtering compares rating patterns between movies.</div>
            <div class='step'><b>6 · Streamlit UI</b>Real-time, filterable recommendations with a data-driven explanation.</div>
            </div>"""), unsafe_allow_html=True)

        with st.expander("🗄️ SQL: movie performance (INNER JOIN + GROUP BY)", expanded=True):
            st.code(MOVIE_SUMMARY_SQL, language="sql")
        with st.expander("🗄️ SQL: rating extract that feeds the model"):
            st.code(RATINGS_SQL, language="sql")
        with st.expander("🗄️ SQL: platform stats (JOIN with a subquery)"):
            st.code(PLATFORM_STATS_SQL, language="sql")
        with st.expander("🔬 User-item matrix (model input)"):
            st.dataframe(matrix)
        with st.expander("🧮 Item-item similarity matrix (model output)"):
            st.dataframe(sim.round(2))

    st.markdown("<div class='foot'>Portfolio project by Rida Almas · Python · SQLite · Pandas · scikit-learn · Streamlit<br>"
                "All movies, ratings and streaming availability are simulated; posters are generated graphics.</div>",
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
