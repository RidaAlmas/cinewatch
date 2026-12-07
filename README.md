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
  <h1 align="center">🎬 CineMatch</h1>
  <h3 align="center">SQL-Driven Movie Recommendation System</h3>

  <p align="center">
    An end-to-end analytics project: a SQL data warehouse, data cleaning and EDA, item-based collaborative
    filtering with cosine similarity, and a cinema-themed Streamlit web app that explains every recommendation.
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
        <li><a href="#troubleshooting">Troubleshooting</a></li>
        <li><a href="#deploy-on-streamlit-community-cloud">Deploy on Streamlit Cloud</a></li>
      </ul>
    </li>
    <li><a href="#project-structure">Project Structure</a></li>
    <li><a href="#limitations">Limitations</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#author--contact">Author &amp; Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

---

## About The Project

![CineMatch app screenshot](images/hero.png)

**CineMatch** simulates how a streaming platform turns raw rating data into personalised recommendations.
Data is stored in a relational database, queried and cleaned the way an analyst would, fed into a
collaborative-filtering model, and served through an interactive web app that a non-technical stakeholder
can use, including a plain-English **"why was this recommended?"** explanation for every title.

It was built as a portfolio project for **Data Analyst, Business Intelligence and Analytics Consulting**
roles, to show the full data lifecycle in a single project: **SQL → cleaning/EDA → modelling → delivery**.

> **Note:** all movies, ratings and "where to watch" availability are **simulated mock data**.
> Posters are graphics generated in code, not real artwork.

### Problem Statement

Streaming platforms host thousands of titles, and viewers abandon the app when they can't quickly find
something they will enjoy. Genre filters alone are too blunt: they miss the non-obvious taste connections
that real viewing behaviour reveals. **How can a platform use historical rating data to recommend titles a
viewer is likely to enjoy, and explain those recommendations in a way business stakeholders can trust?**

### Objectives

- Design a relational schema (primary/foreign keys) and populate it with realistic mock data.
- Extract analysis-ready datasets with SQL (`INNER JOIN`, `GROUP BY`, `GROUP_CONCAT`, subqueries).
- Perform data-quality checks and exploratory data analysis (EDA) before modelling.
- Build an **item-based collaborative filtering** recommender using **cosine similarity**.
- Deliver real-time top-5 recommendations through a Streamlit app with filters and a data-driven explanation.
- Document the work clearly enough to walk an interviewer through every step of the pipeline.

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
| Database | SQLite (`sqlite3`) | Relational schema, joins and aggregation |
| Data processing | Pandas, NumPy | Cleaning, reshaping, user-item matrix |
| Machine learning | scikit-learn | Cosine similarity for collaborative filtering |
| Visualisation | Altair, Streamlit charts | Interactive analytics and heatmap |
| Interface | Streamlit + custom CSS | Cinema-themed web app |
| Exploration | Jupyter Notebook | Step-by-step EDA walkthrough |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Dataset

The dataset is **synthetic**, generated reproducibly in code (`random.seed(42)`) and stored in an in-memory SQLite database.

| Item | Detail |
|---|---|
| Movies | 18 fictional titles across 6 genres (Sci-Fi, Drama, Comedy, Action, Horror, Romance) |
| Viewers | 25 synthetic users |
| Ratings | 211 rating events (scale 1.0 to 5.0), 6 to 12 per viewer |
| Streaming availability | 5 platforms (simulated): Netflix, Prime Video, Disney+, Hulu, Max |
| Taste structure | Each viewer has 1 to 2 "favourite genres" they rate higher, so the model has real patterns to learn |

**Schema (3 tables):**

```mermaid
erDiagram
    movies ||--o{ user_ratings : "rated in"
    movies ||--o{ streaming_availability : "available on"
    movies {
        int movie_id PK
        text title
        text genre
        int release_year
        int runtime_min
        text certificate
        text tagline
    }
    user_ratings {
        int rating_id PK
        int user_id
        int movie_id FK
        real rating
        text timestamp
    }
    streaming_availability {
        int movie_id PK,FK
        text platform PK
    }
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Architecture &amp; Pipeline

```mermaid
flowchart LR
    A[("SQLite database<br/>3 related tables")] --> B["SQL queries<br/>JOIN, GROUP BY, subquery"]
    B --> C["Cleaning and EDA<br/>Pandas"]
    C --> D["User-item matrix<br/>25 users x 18 movies"]
    D --> E["Item-item cosine similarity<br/>scikit-learn"]
    E --> F["Top-5 recommendations<br/>plus explanation"]
    F --> G["Streamlit web app"]
```

| Step | What happens | Why it matters |
|---|---|---|
| **1. SQL database** | Schema with primary/foreign keys is created and seeded with mock data. | Mirrors a production fact/dimension warehouse. |
| **2. SQL extraction** | `INNER JOIN` + `GROUP BY` computes average rating and vote count per movie; a second query extracts raw rating events; a subquery join summarises platforms. | Pushes aggregation to the database engine, as an analyst would at scale. |
| **3. Cleaning and EDA** | Drops nulls and duplicate (user, movie) events, clips ratings to 1 to 5, logs rows removed, then inspects ratings by genre and rating distribution. | Never model on data you haven't validated. |
| **4. Matrix building** | Pivots tidy events into a users x movies matrix; unrated cells are `0` ("no signal"). | Converts opinions into numbers a model can compare. |
| **5. Modelling** | Transposes to movies x users and computes pairwise cosine similarity. | Two movies are similar if the same viewers rate them alike. |
| **6. Serving** | Ranks the most similar titles, applies optional filters, and explains each match with data. | Delivers insight to a non-technical user in real time. |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Model &amp; Methodology

**Algorithm:** Item-based collaborative filtering with cosine similarity (`sklearn.metrics.pairwise.cosine_similarity`).

1. Each movie is represented as a vector of how every viewer rated it.
2. Cosine similarity measures the **angle** between two movie vectors:

$$\cos(\theta) = \frac{A \cdot B}{\lVert A \rVert \lVert B \rVert}$$

3. For a chosen movie, all other movies are ranked by similarity and the top 5 are returned.
4. **Explanation layer:** for each recommendation the app reports how many viewers who rated the picked movie
   3.5★ or higher also rated the recommended movie 3.5★ or higher. If nobody did, it says so and labels the
   match as weaker.

**Why item-based?** Movie-to-movie relationships are more stable over time than individual user tastes and
are easier to explain ("viewers who liked X also liked Y").

**Why cosine instead of Euclidean distance?** Cosine compares the *pattern* of ratings rather than their
volume, so it copes better with sparse data where some titles simply have more ratings than others.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## What the App Shows

### 🎟️ Personalised recommendations

![Recommendations](images/recommendations.png)

| Tab | Contents |
|---|---|
| 🎟️ **Get Recommendations** | Pick a movie, click **Roll the Film**, and see your pick as a poster plus 5 recommendation cards with similarity bar, star rating, genre/certificate/runtime, streaming badges and a "Why this pick?" explanation. |
| 🍿 **Now Showing** | Poster wall of the whole catalog, filterable by genre. |
| 📊 **Box Office Analytics** | Average rating by genre, rating distribution, catalog size by platform, top-rated leaderboard and a movie-to-movie similarity heatmap. |
| 🛠️ **Behind the Scenes** | Pipeline overview, the exact SQL queries, the user-item matrix and the similarity matrix. |

### 🎛️ Filters: the "Projection Booth"

Filter recommendations by streaming platform, minimum average rating and same-genre-only. A live
**data-quality log** shows how many rows were removed at each cleaning step.

![Filters](images/filter.png)

### 🍿 Poster wall

Every title in the catalog as a generated poster with star rating and streaming badges, filterable by genre.

![Catalog](images/catalog.png)

### 📊 Box office analytics

Charts built from SQL results: ratings by genre, rating distribution, catalog size by platform, a leaderboard,
and the movie-to-movie similarity heatmap that is the model's output.

![Analytics](images/analytics.png)

### 🛠️ Behind the scenes: SQL and pipeline

The exact SQL queries, the six pipeline steps and the model's input and output matrices, all visible in the app.

![Behind the scenes](images/behind-the-scenes.png)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Key Concepts

| Concept | In this project |
|---|---|
| **Collaborative filtering** | Recommends using the crowd's behaviour (ratings), not item content such as plot or cast. |
| **Item-based CF** | Compares movies to movies, using the viewers who rated them. |
| **Cosine similarity** | Angle between two rating vectors; 1 means identical pattern, 0 means no relationship. |
| **User-item matrix** | Rows are viewers, columns are movies, cells are ratings (`0` = not rated). |
| **Sparsity** | Most viewers rate only a few titles, so most cells are empty (53.1% here). |
| **SQL joins and aggregation** | `INNER JOIN`, `GROUP BY`, `GROUP_CONCAT` and subqueries build analysis-ready tables. |
| **Data cleaning** | Null handling, de-duplication and range validation before modelling. |
| **EDA** | Genre averages, rating distribution and vote counts to understand data before trusting a model. |
| **Cold start** | A new movie or viewer with no ratings cannot be matched yet (not handled; see roadmap). |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Results &amp; Insights

All figures below come from running this project's own pipeline.

**Dataset health**

| Metric | Value |
|---|---|
| Rating events analysed | 211 (0 nulls and 0 duplicates found; the checks still run) |
| User-item matrix | 25 x 18 = 450 cells, 46.9% filled, **53.1% sparse** |
| Overall average rating | 3.29 / 5 (median 3.3) |
| Ratings of 3.5★ or higher | 45.5% |
| Ratings per viewer / per movie | 6 to 12 (avg 8.4) / 7 to 15 (avg 11.7) |

**EDA findings**

- **Sci-Fi and Action** are the highest-rated genres (3.57 average); **Horror** is the lowest (3.04).
- Top-rated title: **Rogue Signal** (3.91, 12 votes). Lowest: **Paper Streets** (2.77, 12 votes).
- Among the simulated platforms, **Max** has the highest average rating (3.44), though differences are small.

**Model behaviour**

- Top-1 similarity scores range from **54.0% to 69.3%** (average 62.8%); across all top-5 lists the average is 55.8%.
  Scores are compressed into a narrow band, which is typical for small, sparse data.
- Example: *Letters We Never Sent* → *Second Chances* (62.2%, same genre), *Paper Streets* (55.1%), *Love in Autumn* (54.0%).
- **Honest check on quality:** 20.0% of all top-5 recommendations are same-genre, against 11.8% expected by
  random chance. The model finds real signal, but it is modest.
- A quick experiment with **mean-centred (adjusted) cosine similarity** raised the same-genre share to 27.8%,
  suggesting a clear path to improvement (not yet implemented in the app; see roadmap).

> **Takeaway:** the pipeline works end to end and produces explainable recommendations, but with only 25
> synthetic viewers the model is a transparent baseline, not a production-grade recommender.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Getting Started

### Prerequisites

- **Python 3.9 or newer** (developed and tested on Python 3.12)
- **pip** (comes with Python)
- **Git** (optional, only needed to clone)

Check your versions:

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

5. **Open your browser** at <http://localhost:8501> (it usually opens automatically). Pick a movie and click
   **Roll the Film**.

6. **(Optional) Explore the notebook** for the step-by-step EDA walkthrough

   ```bash
   pip install jupyter matplotlib
   jupyter notebook eda_notebook.ipynb
   ```

> The app needs **no internet connection** and **no external data**: the database is created in memory every time it starts.

### Troubleshooting

| Problem | Fix |
|---|---|
| `'streamlit' is not recognized` (Windows) | Run it as a module instead: `python -m streamlit run movie_recommender_app.py` |
| `No module named streamlit` | You have more than one Python installed. Check with `py -0`, then run `py -3.12 -m pip install -r requirements.txt` and `py -3.12 -m streamlit run movie_recommender_app.py` |
| `File does not exist: movie_recommender_app.py` | You are in the wrong folder. Use `cd` to move into the project folder first. |
| Streamlit asks for an email on first launch | Press **Enter** to skip. |
| Port 8501 already in use | `streamlit run movie_recommender_app.py --server.port 8502` |
| Notebook charts fail with `No module named matplotlib` | `pip install matplotlib` |

### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose this repository, branch `main`, and main file `movie_recommender_app.py`.
4. Click **Deploy**. Streamlit installs the packages from `requirements.txt` and gives you a public URL.
5. Every future `git push` to `main` redeploys automatically.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Project Structure

```text
movie-recommendation-system/
├── .streamlit/
│   └── config.toml            # Dark cinema theme for the app
├── images/                    # Screenshots used in this README
│   ├── hero.png
│   ├── recommendations.png
│   ├── filter.png
│   ├── catalog.png
│   ├── analytics.png
│   └── behind-the-scenes.png
├── movie_recommender_app.py   # Full pipeline: SQL, cleaning, model and Streamlit UI
├── eda_notebook.ipynb         # Step-by-step EDA and modelling walkthrough
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT License
└── README.md                  # You are here
```

**Inside `movie_recommender_app.py`:**

| Section | Responsibility |
|---|---|
| Static reference data | Movie metadata, genre palettes, platform styles |
| SQL | Schema, mock data seeding and all analytical queries |
| Cleaning and model | `clean_ratings_data`, `build_user_item_matrix`, `compute_item_similarity`, `recommend_movies` |
| Visual helpers | Poster generator, rating stars, platform badges |
| Theme | Cinema-style CSS |
| Streamlit app | Tabs, filters, charts and recommendation cards |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Limitations

- **Synthetic data:** ratings are simulated, so findings describe the pipeline, not real viewer behaviour.
- **Small scale:** 25 viewers and 18 movies; similarity scores are compressed (about 50% to 70%).
- **No formal accuracy metric yet:** no train/test split, precision@k or RMSE.
- **Cold start:** new titles or viewers with no ratings cannot be recommended or matched.
- **Zero-filled matrix:** unrated cells are treated as `0`, which can blur the signal (mean-centring helps).
- **In-memory database:** data is regenerated on every start and nothing is persisted.
- **Simulated availability and artwork:** streaming badges and posters are illustrative only.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Roadmap

- [x] SQL schema with primary and foreign keys
- [x] SQL analytics queries (JOIN, GROUP BY, GROUP_CONCAT, subquery)
- [x] Data cleaning and EDA
- [x] Item-based collaborative filtering with cosine similarity
- [x] Streamlit app with filters and explanations
- [x] Cinema-themed UI, generated posters and analytics dashboard
- [x] Jupyter notebook walkthrough
- [ ] Adjusted (mean-centred) cosine similarity
- [ ] Offline evaluation: train/test split with precision@k and recall@k
- [ ] Cold-start fallback (popularity or genre-based recommendations)
- [ ] Matrix factorisation (SVD/ALS) for larger datasets
- [ ] Real movie metadata and posters via the TMDB API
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

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.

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

- [Best-README-Template](https://github.com/othneildrew/Best-README-Template) for the README structure
- [Streamlit](https://streamlit.io) for turning Python scripts into web apps
- [scikit-learn](https://scikit-learn.org) for the similarity computation
- [Shields.io](https://shields.io) for the badges
- [Choose a License](https://choosealicense.com)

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
