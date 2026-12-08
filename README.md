<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![Python][python-shield]][python-url]
[![Streamlit][streamlit-shield]][streamlit-url]
[![SQLite][sqlite-shield]][sqlite-url]
[![Pandas][pandas-shield]][pandas-url]
[![scikit-learn][sklearn-shield]][sklearn-url]
[![License: MIT][license-shield]][license-url]

<br />
<div align="center">
  <h1 align="center">🎬 CineWatch</h1>
  <h3 align="center">SQL-Driven Movie Recommendations on Real Viewer Ratings</h3>

  <p align="center">
    An end-to-end analytics project: 100,000+ real MovieLens ratings loaded into a SQL database, cleaned and
    explored, turned into an item-based collaborative filtering model that is <strong>evaluated against a
    popularity baseline</strong>, and served through a streaming-style Streamlit app: hero banner, scrolling rails,
    trailers and cast, a taste-profile builder, a watchlist, real posters, real "where to watch" data and a
    plain-English explanation of every recommendation.
    <br />
    <a href="#about-the-project"><strong>Explore the project »</strong></a>
    <br /><br />
    <a href="https://movie-recommendation-system-rida.streamlit.app"><strong>▶ View Live Demo</strong></a>
    ·
    <a href="https://github.com/RidaAlmas/movie-recommendation-system/issues/new?labels=bug">Report Bug</a>
    ·
    <a href="https://github.com/RidaAlmas/movie-recommendation-system/issues/new?labels=enhancement">Request Feature</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#problem-statement">Problem Statement</a></li>
        <li><a href="#objectives">Objectives</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li><a href="#dataset">Dataset</a></li>
    <li><a href="#architecture--pipeline">Architecture &amp; Pipeline</a></li>
    <li><a href="#model--methodology">Model &amp; Methodology</a></li>
    <li><a href="#what-the-app-shows">What the App Shows</a></li>
    <li><a href="#key-concepts">Key Concepts</a></li>
    <li><a href="#results--insights">Results &amp; Insights</a></li>
    <li><a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#run-it-locally">Run It Locally</a></li>
        <li><a href="#enable-real-posters-and-where-to-watch-tmdb">Enable Real Posters (TMDB)</a></li>
        <li><a href="#troubleshooting">Troubleshooting</a></li>
        <li><a href="#deploy-on-streamlit-community-cloud">Deploy on Streamlit Cloud</a></li>
      </ul>
    </li>
    <li><a href="#project-structure">Project Structure</a></li>
    <li><a href="#limitations">Limitations</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license--data-terms">License &amp; Data Terms</a></li>
    <li><a href="#author--contact">Author &amp; Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

---

## About The Project

![CineWatch app screenshot](images/hero.png)

**CineWatch** simulates how a streaming platform turns raw rating data into personalised recommendations. Real
viewer ratings are stored in a relational database, queried and cleaned the way an analyst would, fed into a
collaborative-filtering model, and **tested offline against a "just recommend the hits" baseline**. The result is
served through an interactive web app that a non-technical stakeholder can use, including a **"Why this pick?"**
explanation for every title built from the underlying data.

It was built as a portfolio project for **Data Analyst, Business Intelligence and Analytics Consulting** roles to
show the full data lifecycle in one place: **SQL → cleaning/EDA → modelling → evaluation → delivery**.

### Problem Statement

Streaming platforms host thousands of titles, and viewers abandon the app when they cannot quickly find something
they will enjoy. Genre filters are too blunt: they miss the non-obvious taste connections that real viewing behaviour
reveals. **How can a platform use historical ratings to recommend titles a viewer is likely to enjoy, prove the
recommendations beat the obvious alternative (promoting the most popular titles), and explain them in a way business
stakeholders can trust?**

### Objectives

- Model real rating data in a relational schema with primary and foreign keys.
- Extract analysis-ready datasets with SQL (`INNER JOIN`, `GROUP BY`, `HAVING`, subqueries, a many-to-many bridge table).
- Run data-quality checks and exploratory data analysis (EDA) before modelling.
- Build an **item-based collaborative filtering** recommender using **cosine similarity**.
- **Evaluate it honestly**: hold-out testing with precision, recall and hit rate against a popularity baseline.
- Deliver real-time top-5 recommendations in a streaming-style Streamlit app, enriched with real posters, trailers, cast and streaming availability.
- Handle a brand-new visitor: rate a few films and get personalised recommendations (a taste profile), with a watchlist to save the results.
- Document the work clearly enough to walk an interviewer through every step.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

[![Python][python-shield]][python-url]
[![SQLite][sqlite-shield]][sqlite-url]
[![Pandas][pandas-shield]][pandas-url]
[![NumPy][numpy-shield]][numpy-url]
[![scikit-learn][sklearn-shield]][sklearn-url]
[![Streamlit][streamlit-shield]][streamlit-url]
[![Altair][altair-shield]][altair-url]

| Layer | Tool | Purpose |
|---|---|---|
| Data | MovieLens `ml-latest-small` | Real viewer ratings (GroupLens Research) |
| Enrichment | TMDB API | Posters, backdrops, overviews, trailers, cast, real streaming availability |
| Database | SQLite (`sqlite3`) | Relational schema, joins and aggregation |
| Data processing | Pandas, NumPy | Cleaning, reshaping, user-item matrix |
| Machine learning | scikit-learn | Cosine similarity for collaborative filtering |
| Visualisation | Altair | Interactive analytics and similarity heatmap |
| Interface | Streamlit + custom CSS | Cinema-themed web app |
| Exploration | Jupyter Notebook | Step-by-step EDA and evaluation walkthrough |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Dataset

**[MovieLens `ml-latest-small`](https://grouplens.org/datasets/movielens/latest/)** from GroupLens Research
(University of Minnesota): real ratings from real viewers. The app downloads it automatically the first time it
runs (about 1 MB) and caches it, so no data files are stored in this repository.

| Item | Detail |
|---|---|
| Raw data | 100,836 ratings, 610 viewers, 9,742 movies (9,724 of them rated), ratings from 0.5 to 5.0 stars |
| Time span | Ratings submitted between 1996 and 2018 |
| Used by the model | Only the **1,297 films with 20 or more ratings** (67,898 ratings, 67.3% of the data) |
| Why filter? | A film rated by 3 people cannot be compared reliably with another film. The cut-off is applied in SQL with `HAVING`. |
| Viewer × film matrix | 610 × 1,297, **91.4% empty** (typical sparsity for rating data) |
| Metadata | Release year and genres parsed from the dataset; posters, overviews and streaming availability fetched live from TMDB |

**Schema (3 tables):**

```mermaid
erDiagram
    movies ||--o{ user_ratings : "rated in"
    movies ||--o{ movie_genres : "tagged with"
    movies {
        int movie_id PK
        text title
        int release_year
        text genres
        text primary_genre
        int tmdb_id
    }
    movie_genres {
        int movie_id PK,FK
        text genre PK
    }
    user_ratings {
        int rating_id PK
        int user_id
        int movie_id FK
        real rating
        int timestamp
    }
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Architecture &amp; Pipeline

```mermaid
flowchart LR
    A["MovieLens CSVs<br/>100,836 real ratings"] --> B[("SQLite database<br/>3 related tables")]
    B --> C["SQL queries<br/>JOIN, GROUP BY, HAVING,<br/>subquery"]
    C --> D["Cleaning and EDA<br/>Pandas"]
    D --> E["Viewer x film matrix<br/>610 x 1,297"]
    E --> F["Item-item cosine similarity<br/>with shrinkage"]
    F --> G["Offline evaluation<br/>vs popularity baseline"]
    F --> H["Top-5 recommendations<br/>plus evidence"]
    I["TMDB API<br/>posters, where to watch"] --> J["Streamlit app"]
    H --> J
```

| Step | What happens | Why it matters |
|---|---|---|
| **1. Load** | The MovieLens files are located locally or downloaded once and cached. | The repo stays small and the data stays under its original license terms. |
| **2. SQL warehouse** | Schema with primary/foreign keys and indexes; ratings, films and a film-genre bridge table are loaded. | Mirrors a production fact/dimension warehouse. |
| **3. SQL analytics** | `INNER JOIN` + `GROUP BY` + `HAVING` for film performance, a **subquery** to select the model's rating events, a bridge-table join for genres, `strftime` for ratings over time. | Pushes aggregation to the database engine, as an analyst would at scale. |
| **4. Cleaning and EDA** | Drops nulls, keeps each viewer's latest rating per film, clips to 0.5 to 5.0, logs every row changed. | Never model on data you have not validated. |
| **5. Matrix** | Pivots tidy events into viewers × films; `0` means "not rated". | Converts opinions into numbers a model can compare. |
| **6. Modelling** | Item-item cosine similarity with shrinkage. | Two films are similar if the same viewers rate them alike. |
| **7. Evaluation** | 80/20 hold-out test, precision/recall/hit rate against a popularity baseline, repeated over 5 random splits. | Proves the model works instead of assuming it does. |
| **8. Serving** | Streamlit UI (hero banner, rails, taste profile, watchlist), enriched live with TMDB posters, trailers, cast and where-to-watch data. | Delivers insight to a non-technical user in real time. |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Model &amp; Methodology

**Algorithm:** item-based collaborative filtering using cosine similarity (`sklearn.metrics.pairwise.cosine_similarity`).

1. Each film is a vector of how every viewer rated it (`0` where unrated).
2. Cosine similarity measures the **angle** between two film vectors:

$$\cos(\theta) = \frac{A \cdot B}{\lVert A \rVert \lVert B \rVert}$$

3. **Shrinkage** down-weights similarities that rest on few shared viewers, which look strong by chance:

$$\text{similarity}' = \text{similarity} \times \frac{n}{n + \lambda} \qquad (n = \text{viewers who rated both films},\ \lambda = 25)$$

4. For a chosen film, every other film is ranked by similarity and the top 5 are returned, after any sidebar filters.
5. **Evidence layer:** each recommendation reports how many viewers rated both films, how many of the viewers who gave
   the picked film 4★ or more also gave the recommendation 4★ or more, and which genres the two films share.

**Three similarity variants are built and compared** (switchable in the app's sidebar):

| Variant | Idea |
|---|---|
| **Raw cosine + shrinkage** (default) | Cosine on the ratings as given, with shrinkage |
| Raw cosine | Plain cosine, no shrinkage |
| Adjusted cosine | Subtracts each viewer's average rating first (removes generous/harsh rater bias) |

**How the model is evaluated:** 20% of all rating events are hidden at random and each model is rebuilt on the other
80%. For each viewer, films they have not already rated are scored by summed similarity to the films they liked (4★ or
more), and we check how many of the films they *later* rated 4★ or more appear in the top 10. A **popularity baseline**
(recommend the most-rated films to everyone) is scored the same way. The default was chosen by these results, not by assumption.

**Recommending for a brand-new viewer (taste profile):** a visitor rates a few films and every film they have not rated
is scored by its summed similarity to the films they rated 4★ or higher:

$$\text{score}(i) = \sum_{j \in \text{liked}} \text{similarity}(i, j)$$

This is the same scoring rule used in the offline evaluation, so what visitors see is what was tested. Each result
explains itself ("because you liked *X* and *Y*").

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## What the App Shows

![Recommendations](images/recommendations.png)

The interface follows a modern streaming-app layout: dark-first surfaces, one red action accent (gold kept for star
ratings), 2:3 poster cards, a full-width hero banner and horizontally scrolling rails.

| Tab | Contents |
|---|---|
| 🎟️ **Get Recommendations** | Search any of the 1,297 films, click **Roll the Film** (or **Surprise me** for a well-rated hidden gem). A **hero banner** shows your pick with its backdrop, tagline, overview, director, ratings, streaming logos and a **▶ Watch trailer** button, plus a **top-cast** row. Below are two rails: **"Because you liked ..."** (top 5, each with a match % badge and a *Why this pick?* evidence strip) and **"More to explore"**. |
| 🎯 **My Taste Profile** | Rate 3 to 12 films you have seen (or tap a one-click preset such as *Sci-Fi fan*) and get a **"Picked for you"** rail with "because you liked ..." explanations and a summary of your genre taste. |
| 🍿 **Now Showing** | Rails for *Most rated*, *Highest rated* and *Best of* any genre you choose. |
| 📊 **Box Office Analytics** | Genre volume and ratings, rating-scale usage, ratings per year, a leaderboard and a similarity heatmap, all from SQL. |
| 🧪 **Model Report Card** | The offline evaluation: model vs popularity baseline, a chart, and the honest caveats. |
| 🛠️ **Behind the Scenes** | The pipeline, the schema, the exact SQL queries, and the model's input and output matrices. |

**📌 My List.** Every rail has a **➕ Save to My List** box. The sidebar list can be edited and downloaded as a CSV.
It lives in your browser session, so it resets when you refresh the page.

### 🎯 Taste profile

![Taste profile](images/taste-profile.png)

### 🎛️ Filters and My List: the sidebar

Choose your streaming **region**, restrict to titles **streaming on** a chosen platform (Netflix, Prime Video, Disney+,
Hotstar, Hulu, Max and more), set a minimum rating or release year, require a shared genre, or switch the similarity
method. A live **data-quality log** shows rows removed at each cleaning step.

![Filters](images/filter.png)

### 🍿 Browse rails

![Catalog](images/catalog.png)

### 📊 Box office analytics

![Analytics](images/analytics.png)

### 🧪 Model report card

![Report card](images/report-card.png)

### 🛠️ Behind the scenes: SQL and pipeline

![Behind the scenes](images/behind-the-scenes.png)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Key Concepts

| Concept | In this project |
|---|---|
| **Collaborative filtering** | Recommends from the crowd's behaviour (ratings), not item content such as plot or cast. |
| **Item-based CF** | Compares films to films, using the viewers who rated them. |
| **Cosine similarity** | Angle between two rating vectors; 1 means an identical pattern, 0 means unrelated. |
| **Shrinkage** | Down-weights similarity scores that rest on only a few shared viewers. |
| **User-item matrix** | Rows are viewers, columns are films, cells are ratings (`0` = not rated). |
| **Sparsity** | Most viewers rate few films, so most cells are empty (91.4% here). |
| **SQL joins and aggregation** | `INNER JOIN`, `GROUP BY`, `HAVING`, subqueries and a bridge table build analysis-ready tables. |
| **Hold-out evaluation** | Hide part of the data, rebuild the model, check whether it predicts what was hidden. |
| **Precision@10 / Recall@10 / Hit rate@10** | Share of the top 10 that is relevant / share of relevant films found / share of viewers with at least one hit. |
| **Baseline** | A simple alternative (most popular films) the model must beat to justify its complexity. |
| **Popularity bias** | A tendency to over-recommend films that are already popular. |
| **Cold start** | A new film or viewer with no ratings cannot be matched yet. New *viewers* are handled by the taste profile; new *films* are not. |
| **Taste profile** | A visitor rates a few films and gets recommendations scored by similarity to the films they liked, without needing an account or history. |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Results &amp; Insights

Every figure below was produced by this project's own pipeline (`recsys.py`) and is reproduced live in the app's
**Model Report Card** tab and in the notebook. MovieLens is updated by GroupLens from time to time, so a fresh
download may differ slightly from the numbers here.

**Dataset health (films with 20+ ratings)**

| Metric | Value |
|---|---|
| Ratings analysed | 67,898 from 610 viewers across 1,297 films |
| Nulls / duplicates / out-of-range values | 0 / 0 / 0 (the checks still run; MovieLens is curated) |
| Matrix sparsity | **91.4%** empty |
| Average rating | 3.62 stars (median 4.0); 53.1% of ratings are 4★ or higher |
| Ratings per viewer | 5 to 1,112 (median 57) |
| Ratings per film | 20 to 329 (median 39) |

**EDA findings (full dataset, via SQL)**

- **Drama** is the most-rated genre (41,928 ratings), then Comedy (39,053) and Action (30,635).
- The highest-rated genres (200+ ratings) are **Film-Noir** (3.92), **War** (3.81) and **Documentary** (3.80); the lowest are **Horror** (3.26), Comedy (3.38) and Children (3.41).
- **4.0 stars is the most common rating** (26.6% of all ratings); viewers rarely give low scores.
- Rating activity peaked in **2000** (10,061 ratings).
- Most-rated films: *Forrest Gump* (329), *The Shawshank Redemption* (317), *Pulp Fiction* (307). Highest rated with 50+ ratings: *The Shawshank Redemption* (4.43), *The Godfather* (4.29), *Fight Club* (4.27).

**Model evaluation: hold-out test on 584 viewers (seed 42)**

| Model | Precision@10 | Recall@10 | Hit rate@10 |
|---|---|---|---|
| Popularity baseline | 11.8% | 11.2% | 57.5% |
| **Raw cosine + shrinkage (default)** | **18.7%** | **20.1%** | **72.9%** |
| Raw cosine | 18.0% | 20.1% | 71.7% |
| Adjusted cosine (mean-centred) | 11.8% | 11.7% | 59.2% |

- The default model finds at least one film the viewer later rated 4★+ in its top 10 for **72.9% of viewers versus 57.5% for popularity (+15.4 points)**, and roughly **doubles recall** (20.1% vs 11.2%).
- **Robust across 5 random splits:** mean hit rate 72.3% (range 71.6% to 73.9%) vs 57.1% for popularity; the default beat the baseline in every split.
- **A textbook fix that did not help:** mean-centring ratings (adjusted cosine) scored close to the popularity baseline (mean 60.0%). Shrinkage, not mean-centring, gave the improvement. This is why the default is what it is.
- **Genre sanity check:** 85.2% of top-5 recommendations share at least one genre with the picked film, versus 54.8% by chance, even though the model never sees genre labels.

**Example recommendations**

| If you liked | You get (similarity) |
|---|---|
| *The Matrix* | *Fight Club* (63%), *Star Wars: Episode V* (61%), *Saving Private Ryan* (59%), *Star Wars: Episode IV* (58%), *Star Wars: Episode VI* (57%) |
| *Pulp Fiction* | *The Silence of the Lambs* (63%), *The Shawshank Redemption* (63%), *Forrest Gump* (62%), *Se7en* (61%), *The Usual Suspects* (58%) |
| *The Dark Knight* | *Inception* (59%), *Iron Man* (51%), *Batman Begins* (51%), *The Lord of the Rings: The Return of the King* (50%), *The Dark Knight Rises* (49%) |

**Honest caveat:** results are weaker for family films. *Toy Story* is matched mostly to blockbusters (*Jurassic Park*, *Forrest Gump*, *Star Wars*) rather than other animation. That is popularity bias at work (see below).

**Example taste profiles (the one-click presets)**

| Profile (5 films rated 4★ to 5★) | Top 5 for you (match %) |
|---|---|
| 🚀 Sci-Fi fan | *Star Wars: Episode V* (57%), *Star Wars: Episode VI* (52%), *The Terminator* (50%), *Raiders of the Lost Ark* (49%), *Aliens* (48%) |
| 🎭 Drama fan | *Pulp Fiction* (51%), *Forrest Gump* (49%), *The Silence of the Lambs* (48%), *Fight Club* (47%), *The Matrix* (46%) |
| 😂 Comedy fan | *The Princess Bride* (42%), *Star Wars: Episode V* (41%), *Back to the Future* (41%), *Star Wars: Episode IV* (40%), *Ghostbusters* (40%) |

The Sci-Fi results are strong (4 of 5 are Sci-Fi). The Comedy profile shows the model's limit: only 3 of 5 recommendations
are comedies and blockbusters creep in, which is the popularity bias described below.

> **Takeaway:** the recommender clearly beats the obvious baseline and its recommendations are explainable, but with only
> 610 viewers it is a transparent, well-tested baseline rather than a production-grade system.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Getting Started

### Prerequisites

- **Python 3.9 or newer** (developed and tested on Python 3.12)
- **pip** (comes with Python)
- **Git** (optional, only needed to clone)
- An internet connection the first time you run it (to download MovieLens, about 1 MB)

```bash
python --version
pip --version
```

### Run It Locally

Follow these steps in order.

1. **Clone the repository** (or download the ZIP from GitHub and unzip it)

   ```bash
   git clone https://github.com/RidaAlmas/movie-recommendation-system.git
   cd movie-recommendation-system
   ```

2. **(Recommended) Create a virtual environment**

   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install the dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the app**

   ```bash
   streamlit run movie_recommender_app.py
   ```

5. **Open your browser** at <http://localhost:8501> (it usually opens automatically). The first start takes
   10 to 20 seconds while MovieLens downloads and the model trains; after that it is instant. Search for a film
   and click **Roll the Film**.

6. **(Optional) Explore the notebook**

   ```bash
   pip install jupyter matplotlib
   jupyter notebook eda_notebook.ipynb
   ```

> **Works without a TMDB key.** Without one, the app uses generated posters and hides streaming availability, trailers and cast.
> Everything else (SQL, model, evaluation, analytics) is identical. See the next section to turn on real posters.

> **Offline use:** download `ml-latest-small.zip` from [GroupLens](https://grouplens.org/datasets/movielens/latest/),
> unzip it, and place the folder at `data/ml-latest-small/`. The app uses it instead of downloading.

### Enable Real Posters and Where-to-Watch (TMDB)

1. Create a free account at [themoviedb.org](https://www.themoviedb.org) and verify your email.
2. Go to **Settings → API**, choose the **Developer** (personal, non-commercial) option, fill in the short form and copy your **API Key**.
3. Locally, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key:

   ```toml
   TMDB_API_KEY = "paste-your-tmdb-api-key-here"
   ```

   `secrets.toml` is listed in `.gitignore` so it is **never uploaded to GitHub**.
4. Restart the app. The sidebar should show **"TMDB connected"**.
5. Download the official TMDB logo from the [TMDB attribution page](https://www.themoviedb.org/about/logos-attribution)
   and save it as `assets/tmdb-logo.svg` (TMDB's terms ask apps to show it; the attribution text appears either way).

Never commit your API key. If you ever do, delete it in your TMDB account settings and create a new one.

### Troubleshooting

| Problem | Fix |
|---|---|
| `'streamlit' is not recognized` (Windows) | Run it as a module: `python -m streamlit run movie_recommender_app.py` |
| `No module named streamlit` (or another package) | You may have several Pythons installed. Check with `py -0`, then `py -3.12 -m pip install -r requirements.txt` and `py -3.12 -m streamlit run movie_recommender_app.py` |
| `No module named recsys` | Run the command from the project folder, where `recsys.py` lives next to the app. |
| `File does not exist: movie_recommender_app.py` | You are in the wrong folder. `cd` into the project folder first. |
| "The MovieLens dataset could not be loaded" | No internet, or a firewall blocked the download. Use the offline option above. |
| Sidebar says "TMDB rejected the API key" | The key is wrong or has stray spaces/quotes. Re-copy it into `secrets.toml`. |
| Sidebar says "TMDB is unreachable" | Temporary network issue. The app keeps working with generated posters and retries after a minute. |
| The trailer will not play inside the app | Some owners block embedding. Use the **▶ Watch trailer** button, which opens it on YouTube. |
| My List disappeared | It is stored per browser session and resets on refresh. Download the CSV first. |
| Streamlit asks for an email on first launch | Press **Enter** to skip. |
| Port 8501 already in use | `streamlit run movie_recommender_app.py --server.port 8502` |

### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (public). Confirm `.streamlit/secrets.toml` is **not** in the repo.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose this repository, branch `main`, main file `movie_recommender_app.py`.
4. Open **Advanced settings → Secrets** and paste: `TMDB_API_KEY = "your-key"`
5. Click **Deploy**. Streamlit installs `requirements.txt` and gives you a public URL.
6. Every future `git push` to `main` redeploys automatically. If the build fails on the newest Python, choose Python 3.12 in the app settings.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Project Structure

```text
movie-recommendation-system/
├── .streamlit/
│   ├── config.toml              # Dark cinema theme
│   └── secrets.toml.example     # Template for your TMDB key (copy to secrets.toml, never commit)
├── assets/
│   └── tmdb-logo.svg            # Official TMDB logo (you add this; see assets/README.txt)
├── images/                      # Screenshots used in this README
├── movie_recommender_app.py     # Streamlit interface: tabs, filters, TMDB integration, theme
├── recsys.py                    # Data loading, SQL, cleaning, model and evaluation (no Streamlit)
├── eda_notebook.ipynb           # Step-by-step EDA, modelling and evaluation walkthrough
├── requirements.txt             # Python dependencies
├── .gitignore                   # Keeps secrets and caches out of Git
├── LICENSE                      # MIT License (code)
└── README.md                    # You are here
```

**Why two Python files?** `recsys.py` holds all the data and modelling logic with no web dependencies, so the exact
same tested code powers both the app and the notebook. `movie_recommender_app.py` is only the interface.

| `recsys.py` section | Responsibility |
|---|---|
| Loading | Find or download MovieLens, with clean error handling |
| Metadata | Parse titles and years, build genre lists |
| SQL | Schema, bulk load and all analytical queries |
| Cleaning | `clean_ratings`, `build_matrix` |
| Model | `item_similarity` (raw/adjusted cosine, shrinkage), `similar_movies`, `add_evidence` |
| Evaluation | `evaluate` (hold-out vs popularity baseline), `genre_overlap_report` |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Limitations

- **Popularity bias:** 34.1% of all recommendations come from the 100 most-rated films, which are only 7.7% of the catalog. Blockbusters are over-represented.
- **Cold start:** films with fewer than 20 ratings (87% of rated films) and brand-new films cannot be matched; this app covers 1,297 films.
- **Catalog coverage:** across all 1,297 films, 71.9% ever appear in a top-5 list.
- **Small dataset:** 610 viewers, and MovieLens describes this file as a development dataset, not one for reporting formal research results.
- **Item-item only:** it answers "what is similar to this film?", not "what should this particular viewer watch next?".
- **Live dependency:** posters and streaming availability depend on TMDB being reachable; availability varies by region and changes over time.
- **Taste profile needs a liked film:** at least one film rated 4★ or higher, otherwise there is nothing to match against.
- **Session-only list:** My List is not saved between visits (no accounts or database persistence).
- **In-memory database:** the SQLite database is rebuilt on every server start.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Roadmap

- [x] Real data: MovieLens ratings loaded into a relational SQLite schema
- [x] SQL analytics (JOIN, GROUP BY, HAVING, subquery, bridge table, date functions)
- [x] Data cleaning and EDA with a visible data-quality log
- [x] Item-based collaborative filtering with cosine similarity and shrinkage
- [x] Offline evaluation against a popularity baseline, repeated across random splits
- [x] Real posters and "where to watch" through the TMDB API, with graceful fallback
- [x] Streaming-style Streamlit app: hero banner, rails, filters, analytics and a model report card
- [x] Trailers and cast from TMDB
- [x] Taste profile for brand-new viewers, plus a downloadable watchlist and Surprise me
- [x] Jupyter notebook walkthrough sharing the app's tested code
- [ ] Popularity-debiased re-ranking to surface more of the long tail
- [ ] Matrix factorisation (SVD/ALS) compared against item-item on the same evaluation
- [ ] Hybrid model blending genre/content features to solve cold start
- [ ] Scale up to a larger MovieLens file with approximate nearest neighbours
- [ ] Automated tests and a CI workflow
- [ ] Persistent PostgreSQL database

See the [open issues](https://github.com/RidaAlmas/movie-recommendation-system/issues) for proposed features and known issues.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Contributing

Suggestions are welcome. If you have an idea that would make this better:

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a pull request

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## License &amp; Data Terms

- **Code:** distributed under the MIT License. See [`LICENSE`](LICENSE).
- **MovieLens data:** used under the [GroupLens license terms](https://grouplens.org/datasets/movielens/): for non-commercial
  use, with citation, and without implying endorsement by the University of Minnesota or GroupLens. This is a
  non-commercial portfolio project. The data is downloaded at runtime and is not stored in this repository.
- **TMDB:** movie metadata, posters and streaming availability come from the TMDB API. *This product uses the TMDB API but is not endorsed or certified by TMDB.* Streaming availability data is provided by JustWatch via TMDB.
- Film posters and metadata belong to their respective owners.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Author &amp; Contact

**Rida Almas**

- GitHub: [@RidaAlmas](https://github.com/RidaAlmas)
- LinkedIn: [YOUR LINKEDIN URL](https://www.linkedin.com/in/YOUR-LINKEDIN-HANDLE)
- Email: your.email@example.com

Project link: <https://github.com/RidaAlmas/movie-recommendation-system>
Live demo: <https://movie-recommendation-system-rida.streamlit.app>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Acknowledgments

- **MovieLens:** F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. [https://doi.org/10.1145/2827872](https://doi.org/10.1145/2827872)
- [GroupLens Research](https://grouplens.org) at the University of Minnesota for the dataset
- [TMDB](https://www.themoviedb.org) for movie metadata, posters and streaming availability (via JustWatch)
- [Best-README-Template](https://github.com/othneildrew/Best-README-Template) for the README structure
- [Streamlit](https://streamlit.io), [scikit-learn](https://scikit-learn.org) and [Altair](https://altair-viz.github.io)
- [Shields.io](https://shields.io) for the badges

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS -->
[python-shield]: https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[streamlit-shield]: https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white
[streamlit-url]: https://streamlit.io/
[sqlite-shield]: https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white
[sqlite-url]: https://www.sqlite.org/
[pandas-shield]: https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white
[pandas-url]: https://pandas.pydata.org/
[numpy-shield]: https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white
[numpy-url]: https://numpy.org/
[sklearn-shield]: https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white
[sklearn-url]: https://scikit-learn.org/
[altair-shield]: https://img.shields.io/badge/Altair-1F77B4?style=for-the-badge
[altair-url]: https://altair-viz.github.io/
[license-shield]: https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge
[license-url]: https://github.com/RidaAlmas/movie-recommendation-system/blob/main/LICENSE
