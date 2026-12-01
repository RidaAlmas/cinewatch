# 🎬 Movie Recommendation System

An end-to-end movie recommendation engine built to demonstrate a full analytics pipeline — from relational data modeling in SQL through predictive modeling with collaborative filtering, delivered as a live, interactive web app.

🔗 **Live demo:** [movie-recommendation-system-rida.streamlit.app](https://movie-recommendation-system-rida.streamlit.app/)

### 📸 Live demo preview

<img width="955" height="388" alt="recommendation results" src="https://github.com/user-attachments/assets/07402246-f7d6-42be-979e-b2873e14d5ef" />

<img width="960" height="391" alt="the similarity matrix" src="https://github.com/user-attachments/assets/3abb87ed-a477-4292-8950-9ecad515c929" />

---

## 📌 Overview

This project simulates a real-world analytics workflow: data lives in a relational database, gets queried and cleaned by an analyst, and is then fed into a machine learning model that powers a business-facing tool. It was built to showcase skills relevant to **Data Analyst**, **Business Intelligence**, and **Analytics Consulting** roles.

Given a movie the user likes, the app recommends the top 5 most similar movies in real time — based purely on how users rated them, not genre or metadata.

---

## 🧱 Architecture & Pipeline

1. **SQL Database Layer** — Built with `sqlite3`, using two relational tables (`movies`, `user_ratings`) with a primary/foreign key relationship, mimicking a production fact/dimension schema.
2. **SQL Analytics Queries** — Uses `INNER JOIN` and `GROUP BY` to compute average ratings and vote counts per movie, and extracts a clean user-item rating dataset.
3. **Data Cleaning & EDA** — Removes null and duplicate rating events, validates rating ranges (1–5), and surfaces summary statistics (ratings by genre, total clean records).
4. **Predictive Modeling** — Builds a user-item matrix with Pandas, then computes an **item-based Cosine Similarity matrix** using scikit-learn to power collaborative filtering.
5. **Real-Time Interface** — A Streamlit app lets users pick a movie from a dropdown and instantly see the top 5 recommendations, with similarity scores and a plain-English explanation of why each one was chosen.

📓 See [`eda_notebook.ipynb`](eda_notebook.ipynb) for the step-by-step EDA, data cleaning, and model-building walkthrough.

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Database | SQLite (`sqlite3`) |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn (Cosine Similarity) |
| Interface | Streamlit |

---

## 🚀 Run it locally

```bash
# Clone the repo
git clone https://github.com/RidaAlmas/movie-recommendation-system.git
cd movie-recommendation-system

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run movie_recommender_app.py
```

The app will open automatically at `http://localhost:8501`.

---

## 📊 What the app shows

- **Movie Performance Summary** — a ranked table of average ratings and vote counts, generated via SQL `INNER JOIN` + `GROUP BY`
- **Ratings by Genre** — a quick visual breakdown of average rating per genre
- **Get Recommendations** — select any movie and click a button to see the top 5 similar titles, each with:
  - A similarity score (%)
  - Genre match context (same genre vs. cross-genre)
  - Average rating and vote count
- **Model internals (expandable)** — the raw user-item matrix and the full item-item similarity matrix, for a transparent look at how the model works

---

## 🧠 Key concept: how the recommendations work

Each movie is represented as a vector of how every user rated it. **Cosine similarity** measures the angle between two such vectors — two movies are considered similar if the *same users* tend to rate them similarly, regardless of genre. This is why the model sometimes surfaces interesting cross-genre matches that a simple genre-tag filter would miss.

---

## 🔮 Potential improvements

- Evaluate recommendation quality using a train/test split (hide a portion of ratings and measure if the model would have recommended them)
- Handle the "cold start" problem for new users/movies with no rating history
- Scale to larger datasets using matrix factorization (SVD/ALS) instead of a full similarity matrix
- Replace SQLite with a production database (PostgreSQL) for persistent, growing data

---

## 👤 Author

Built by Rida Almas as a portfolio project demonstrating SQL, Python, and applied machine learning.
