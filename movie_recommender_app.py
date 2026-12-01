"""
================================================================================
 MOVIE RECOMMENDATION SYSTEM — SQL-Driven Collaborative Filtering Engine
================================================================================
Author  : [Your Name]
Purpose : Resume / portfolio project demonstrating an end-to-end analytics
          pipeline — from relational data modeling (SQL) through predictive
          modeling (Cosine Similarity / Collaborative Filtering) to a
          real-time, interactive front end (Streamlit).

Run locally with:
    pip install streamlit pandas numpy scikit-learn
    streamlit run movie_recommender_app.py
================================================================================
"""

import sqlite3
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

# ==============================================================================
# SECTION 1: SQL DATABASE SETUP
# ==============================================================================

@st.cache_resource
def get_connection():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    build_schema(conn)
    seed_mock_data(conn)
    return conn


def build_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS user_ratings")
    cur.execute("DROP TABLE IF EXISTS movies")

    cur.execute("""
        CREATE TABLE movies (
            movie_id    INTEGER PRIMARY KEY,
            title       TEXT NOT NULL,
            genre       TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE user_ratings (
            rating_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            movie_id    INTEGER NOT NULL,
            rating      REAL NOT NULL,
            timestamp   TEXT NOT NULL,
            FOREIGN KEY (movie_id) REFERENCES movies (movie_id)
        )
    """)
    conn.commit()


def seed_mock_data(conn: sqlite3.Connection) -> None:
    movies = [
        (1,  "The Last Horizon",       "Sci-Fi"),
        (2,  "Galactic Drift",         "Sci-Fi"),
        (3,  "Neon Skyline",           "Sci-Fi"),
        (4,  "Quiet Hours",            "Drama"),
        (5,  "The Long Goodbye",       "Drama"),
        (6,  "Paper Streets",          "Drama"),
        (7,  "Laugh Track",            "Comedy"),
        (8,  "Weekend Plans",          "Comedy"),
        (9,  "The Office Party",       "Comedy"),
        (10, "Midnight Chase",         "Action"),
        (11, "Steel Protocol",         "Action"),
        (12, "Rogue Signal",           "Action"),
        (13, "Whispering Manor",       "Horror"),
        (14, "The Hollow",             "Horror"),
        (15, "Static at 3AM",          "Horror"),
        (16, "Love in Autumn",         "Romance"),
        (17, "Letters We Never Sent",  "Romance"),
        (18, "Second Chances",         "Romance"),
    ]

    cur = conn.cursor()
    cur.executemany("INSERT INTO movies (movie_id, title, genre) VALUES (?, ?, ?)", movies)

    genres = sorted({g for _, _, g in movies})
    random.seed(42)

    ratings_rows = []
    base_time = datetime(2024, 1, 1)

    for user_id in range(1, 26):
        favorite_genres = random.sample(genres, k=random.choice([1, 2]))
        n_ratings = random.randint(6, 12)
        rated_movies = random.sample(movies, k=n_ratings)

        for i, (movie_id, title, genre) in enumerate(rated_movies):
            if genre in favorite_genres:
                rating = round(min(5.0, random.gauss(4.4, 0.5)), 1)
            else:
                rating = round(min(5.0, max(1.0, random.gauss(2.8, 1.0))), 1)

            rating = max(1.0, min(5.0, rating))
            ts = (base_time + timedelta(days=random.randint(0, 365))).isoformat()
            ratings_rows.append((user_id, movie_id, rating, ts))

    cur.executemany(
        "INSERT INTO user_ratings (user_id, movie_id, rating, timestamp) VALUES (?, ?, ?, ?)",
        ratings_rows
    )
    conn.commit()


# ==============================================================================
# SECTION 2: SQL DATA EXTRACTION & ANALYSIS
# ==============================================================================

def get_movie_summary(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT
            m.movie_id,
            m.title,
            m.genre,
            ROUND(AVG(r.rating), 2)  AS avg_rating,
            COUNT(r.rating_id)       AS num_ratings
        FROM movies m
        INNER JOIN user_ratings r ON m.movie_id = r.movie_id
        GROUP BY m.movie_id, m.title, m.genre
        ORDER BY avg_rating DESC
    """
    return pd.read_sql_query(query, conn)


def get_user_item_matrix_raw(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT
            r.user_id,
            m.title,
            r.rating
        FROM user_ratings r
        INNER JOIN movies m ON r.movie_id = m.movie_id
    """
    return pd.read_sql_query(query, conn)


# ==============================================================================
# SECTION 3: EXPLORATORY DATA ANALYSIS & CLEANING
# ==============================================================================

def clean_ratings_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    before = len(df)
    df = df.dropna(subset=["user_id", "title", "rating"])
    df = df.drop_duplicates(subset=["user_id", "title"], keep="last")
    df["rating"] = df["rating"].clip(lower=1.0, upper=5.0)
    after = len(df)

    st.session_state["eda_rows_removed"] = before - after
    return df


def build_user_item_matrix(clean_df: pd.DataFrame) -> pd.DataFrame:
    matrix = clean_df.pivot_table(index="user_id", columns="title", values="rating", fill_value=0)
    return matrix


# ==============================================================================
# SECTION 4: PREDICTIVE MODELING — ITEM-BASED COLLABORATIVE FILTERING
# ==============================================================================

@st.cache_data
def compute_item_similarity(user_item_matrix: pd.DataFrame) -> pd.DataFrame:
    item_user_matrix = user_item_matrix.T
    similarity_scores = cosine_similarity(item_user_matrix)

    similarity_df = pd.DataFrame(
        similarity_scores,
        index=item_user_matrix.index,
        columns=item_user_matrix.index
    )
    return similarity_df


def recommend_movies(movie_title: str, similarity_df: pd.DataFrame,
                      movie_summary_df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    if movie_title not in similarity_df.columns:
        return pd.DataFrame()

    sim_scores = similarity_df[movie_title].drop(index=movie_title)
    top_matches = sim_scores.sort_values(ascending=False).head(top_n)

    result = top_matches.reset_index()
    result.columns = ["title", "similarity_score"]
    result = result.merge(movie_summary_df[["title", "genre", "avg_rating", "num_ratings"]],
                           on="title", how="left")
    result["similarity_score"] = (result["similarity_score"] * 100).round(1)

    return result


# ==============================================================================
# SECTION 5: STREAMLIT REAL-TIME UI
# ==============================================================================

def main():
    st.set_page_config(page_title="Movie Recommendation Engine", page_icon="🎬", layout="wide")

    st.title("🎬 SQL-Driven Movie Recommendation System")
    st.caption(
        "End-to-end demo: SQLite data warehouse → SQL analytics queries → "
        "EDA & data cleaning → Cosine Similarity collaborative filtering → "
        "real-time Streamlit interface."
    )

    conn = get_connection()
    movie_summary_df = get_movie_summary(conn)
    raw_ratings_df = get_user_item_matrix_raw(conn)
    clean_df = clean_ratings_data(raw_ratings_df)
    user_item_matrix = build_user_item_matrix(clean_df)
    similarity_df = compute_item_similarity(user_item_matrix)

    with st.sidebar:
        st.header("📊 Data Pipeline Summary")
        st.metric("Movies in catalog", movie_summary_df["title"].nunique())
        st.metric("Unique users", clean_df["user_id"].nunique())
        st.metric("Total rating events (clean)", len(clean_df))
        st.metric("Duplicate/invalid rows removed", st.session_state.get("eda_rows_removed", 0))

        st.markdown("---")
        st.subheader("Ratings by Genre")
        genre_avg = movie_summary_df.groupby("genre")["avg_rating"].mean().round(2).sort_values(ascending=False)
        st.bar_chart(genre_avg)

    st.subheader("📋 Movie Performance Summary (SQL: INNER JOIN + GROUP BY)")
    st.dataframe(
        movie_summary_df.style.background_gradient(subset=["avg_rating"], cmap="YlGn"),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("🎯 Get Real-Time Recommendations")

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_movie = st.selectbox(
            "Select a movie you enjoyed:",
            options=sorted(user_item_matrix.columns.tolist())
        )
    with col2:
        st.write("")
        st.write("")
        run_button = st.button("🔍 Generate Recommendations", type="primary", use_container_width=True)

    if run_button:
        recommendations = recommend_movies(selected_movie, similarity_df, movie_summary_df, top_n=5)

        if recommendations.empty:
            st.warning("No recommendations found — try a different movie.")
        else:
            selected_genre = movie_summary_df.loc[
                movie_summary_df["title"] == selected_movie, "genre"
            ].values[0]

            st.success(f"Top 5 movies similar to **{selected_movie}** ({selected_genre}):")

            for _, row in recommendations.iterrows():
                genre_match = "✅ Same genre" if row["genre"] == selected_genre else f"🔀 Cross-genre ({row['genre']})"
                with st.container(border=True):
                    c1, c2, c3 = st.columns([3, 1, 1])
                    c1.markdown(f"**{row['title']}**  \n{genre_match}")
                    c2.metric("Similarity", f"{row['similarity_score']}%")
                    c3.metric("Avg Rating", f"{row['avg_rating']} ⭐ ({int(row['num_ratings'])} votes)")

            st.info(
                "**Why these recommendations?** The engine computes Cosine Similarity "
                "between movies based on the *pattern* of how users rated them — two "
                "movies are similar if the same users tend to rate them similarly "
                "high or low, regardless of genre labels. Genre overlap above is shown "
                "as supporting context, not the driver of the score, which is why "
                "you may see strong cross-genre matches when user tastes correlate."
            )

    with st.expander("🔬 View raw user-item matrix (model input)"):
        st.dataframe(user_item_matrix, use_container_width=True)

    with st.expander("🧮 View item-item similarity matrix (model output)"):
        st.dataframe(similarity_df.round(2), use_container_width=True)


if __name__ == "__main__":
    main()