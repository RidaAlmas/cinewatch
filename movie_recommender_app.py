"""
================================================================================
 CINEWATCH: SQL-driven movie recommendations on real MovieLens ratings
================================================================================
Author  : Rida Almas
Purpose : Portfolio project showing the full analytics lifecycle:
          SQL (SQLite) -> cleaning & EDA (Pandas) -> item-based collaborative
          filtering (cosine similarity, scikit-learn) -> offline evaluation ->
          a streaming-style Streamlit app (hero banner, rails, trailers, cast,
          taste profile, watchlist) with real posters and "where to watch".

Business narrative (for interviews):
  A streaming platform wants to lift engagement by surfacing titles similar to
  ones a viewer already loves. This app loads 100k+ real viewer ratings into a
  SQL database, builds and *evaluates* a recommender against a popularity
  baseline, and serves it through a self-service UI that explains every match.

Files:
  recsys.py                : data, SQL, model and evaluation code (no Streamlit)
  movie_recommender_app.py : this file, the web interface

Run locally:
    pip install -r requirements.txt
    streamlit run movie_recommender_app.py

Optional: add a free TMDB API key (see README) for real posters, trailers, cast
and streaming availability. Without a key the app still works and uses
generated posters.

Credits: ratings from MovieLens (GroupLens Research, University of Minnesota),
Harper & Konstan 2015, https://doi.org/10.1145/2827872. Movie metadata, posters,
trailers and streaming availability from TMDB (streaming data from JustWatch).
This product uses the TMDB API but is not endorsed or certified by TMDB.
================================================================================
"""

import base64
import html as _html
import os
import random
import re
import textwrap
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

import recsys as R

st.set_page_config(page_title="CineWatch | Movie Recommendations", page_icon="🎬", layout="wide")

ASSETS = Path(__file__).resolve().parent / "assets"

METHODS = {  # display name -> (similarity method, shrinkage)
    "Raw cosine + shrinkage (recommended)": ("raw", 25),
    "Raw cosine": ("raw", 0),
    "Adjusted cosine (mean-centred)": ("adjusted", 0),
}
DEFAULT_METHOD = "Raw cosine + shrinkage (recommended)"

REGIONS = {"IN": "India", "US": "United States", "GB": "United Kingdom", "CA": "Canada",
           "AU": "Australia", "DE": "Germany", "FR": "France", "BR": "Brazil", "JP": "Japan"}
PLATFORM_KEYWORDS = ["Netflix", "Prime Video", "Disney", "Hotstar", "Hulu", "Max", "Apple TV", "Zee5", "SonyLIV"]

# One-click taste profiles for the "My Taste Profile" tab: (exact title, stars)
PRESETS = {
    "🚀 Sci-Fi fan": [("The Matrix", 5), ("Star Wars: Episode IV - A New Hope", 5), ("Blade Runner", 4.5),
                      ("Terminator 2: Judgment Day", 4.5), ("Alien", 4.5)],
    "😂 Comedy fan": [("Groundhog Day", 5), ("Monty Python and the Holy Grail", 5), ("The Big Lebowski", 4.5),
                      ("Airplane!", 4.5), ("Ferris Bueller's Day Off", 4.5)],
    "🎭 Drama fan": [("The Shawshank Redemption", 5), ("Schindler's List", 5), ("Good Will Hunting", 4.5),
                     ("American Beauty", 4.5), ("Fargo", 4)],
}

# genre -> (gradient start, gradient end, accent, emoji): used for generated fallback posters and hero
GENRE_STYLE = {
    "Action": ("#8e0e00", "#1f1c18", "#ffb347", "💥"), "Adventure": ("#0f766e", "#134e4a", "#99f6e4", "🧭"),
    "Animation": ("#7c3aed", "#2563eb", "#fde68a", "🎨"), "Children": ("#f59e0b", "#ec4899", "#ffffff", "🧸"),
    "Comedy": ("#f12711", "#f5af19", "#fff3b0", "😂"), "Crime": ("#27272a", "#7f1d1d", "#fca5a5", "🕵️"),
    "Documentary": ("#334155", "#0f172a", "#93c5fd", "🎥"), "Drama": ("#5b247a", "#1a0933", "#f0abfc", "🎭"),
    "Fantasy": ("#6d28d9", "#0f172a", "#c4b5fd", "🐉"), "Film-Noir": ("#111827", "#374151", "#d1d5db", "🎩"),
    "Horror": ("#1a1a1a", "#4b0f0f", "#ef4444", "👻"), "IMAX": ("#1e3a8a", "#0f172a", "#93c5fd", "🎞️"),
    "Musical": ("#be185d", "#4c1d95", "#fbcfe8", "🎵"), "Mystery": ("#1e293b", "#4c1d95", "#c4b5fd", "🔍"),
    "Romance": ("#c31432", "#240b36", "#ffb3c1", "💕"), "Sci-Fi": ("#0b3d5c", "#1a1a40", "#7dd3fc", "🚀"),
    "Thriller": ("#1f2937", "#7f1d1d", "#fecaca", "⚡"), "War": ("#365314", "#1c1917", "#bef264", "🎖️"),
    "Western": ("#92400e", "#451a03", "#fcd34d", "🤠"), "Unknown": ("#334155", "#0f172a", "#cbd5e1", "🎬"),
}

# ==============================================================================
# SECTION 1: THE DATA PIPELINE (cached once per server session)
# Business logic: run the whole lifecycle once: load -> SQL -> clean -> matrix ->
# model -> evaluate. Every tab then reads from these cached results.
# ==============================================================================


@st.cache_resource(show_spinner="Loading 100,000+ real ratings into SQL and training the model...")
def load_pipeline():
    ratings, movies, links = R.load_movielens()
    movies_df = R.prepare_movies(movies, links)
    conn = R.build_database(ratings, movies_df)

    catalog = R.run_query(conn, R.MOVIE_SUMMARY_SQL, min_ratings=R.MIN_RATINGS)
    catalog["release_year"] = catalog["release_year"].astype("Int64")
    catalog["label"] = [f"{t} ({y})" if pd.notna(y) else t for t, y in zip(catalog["title"], catalog["release_year"])]
    raw = R.run_query(conn, R.RATINGS_SQL, min_ratings=R.MIN_RATINGS)
    clean, stats = R.clean_ratings(raw)
    matrix = R.build_matrix(clean)
    catalog = catalog[catalog["movie_id"].isin(matrix.columns)].reset_index(drop=True)

    sims = {name: R.item_similarity(matrix, m, s) for name, (m, s) in METHODS.items()}
    cuts, overlap = {}, {}
    for name, sim in sims.items():
        S = sim.to_numpy().copy()
        np.fill_diagonal(S, -np.inf)
        top5 = -np.sort(-S, axis=1)[:, :5]
        cuts[name] = (float(np.quantile(top5, 0.5)), float(np.quantile(top5, 0.9)))
        overlap[name] = R.genre_overlap_report(catalog, sim, 5)

    total_rows = int(conn.execute("SELECT COUNT(*) FROM user_ratings").fetchone()[0])
    total_movies = int(conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0])
    return {
        "conn_stats": {"total_ratings": total_rows, "total_movies": total_movies},
        "catalog": catalog, "clean": clean, "clean_stats": stats, "matrix": matrix, "sims": sims,
        "cuts": cuts, "overlap": overlap,
        "eval": R.evaluate(clean, METHODS),
        "genre_df": R.run_query(conn, R.GENRE_SQL),
        "year_df": R.run_query(conn, R.YEAR_SQL),
        "dist_df": R.run_query(conn, R.DISTRIBUTION_SQL),
    }


# ==============================================================================
# SECTION 2: TMDB (posters, backdrops, trailers, cast, "where to watch")
# Business logic: enrich each movie with live metadata through ONE REST call per
# film (details + watch providers + videos + credits). The integration is
# defensive: with no key, a bad key or no network, the app quietly falls back to
# generated posters instead of breaking.
# ==============================================================================

TMDB_API = "https://api.themoviedb.org/3"
TMDB_IMG = "https://image.tmdb.org/t/p/"


def get_tmdb_key() -> str:
    key = None
    try:
        key = st.secrets.get("TMDB_API_KEY")
    except Exception:  # no secrets file configured
        pass
    return str(key or os.environ.get("TMDB_API_KEY") or "").strip()


@st.cache_resource
def tmdb_store():
    """Process-wide cache of successful lookups, plus the connection status."""
    return {"data": {}, "state": "unknown"}


def _provider_list(items):
    seen, out = set(), []
    for p in items or []:
        name = p.get("provider_name")
        if name and name not in seen:
            seen.add(name)
            logo = p.get("logo_path")
            out.append({"name": name, "logo": f"{TMDB_IMG}w92{logo}" if logo else None})
    return out


def _parse_tmdb(payload: dict) -> dict:
    poster, backdrop = payload.get("poster_path"), payload.get("backdrop_path")
    providers = {}
    for cc, p in ((payload.get("watch/providers") or {}).get("results") or {}).items():
        providers[cc] = {"link": p.get("link"),
                         "stream": _provider_list((p.get("flatrate") or []) + (p.get("free") or []) + (p.get("ads") or [])),
                         "rent": _provider_list((p.get("rent") or []) + (p.get("buy") or []))}
    # best YouTube trailer: official trailer > any trailer > any YouTube clip
    clips = [v for v in ((payload.get("videos") or {}).get("results") or []) if v.get("site") == "YouTube" and v.get("key")]
    trailers = [v for v in clips if v.get("type") == "Trailer"]
    best = next((v for v in trailers if v.get("official")), None) or (trailers[0] if trailers else None) or (clips[0] if clips else None)
    credits = payload.get("credits") or {}
    cast = [{"name": c["name"], "character": c.get("character") or "",
             "photo": f"{TMDB_IMG}w185{c['profile_path']}" if c.get("profile_path") else None}
            for c in (credits.get("cast") or [])[:8] if c.get("name")]
    director = next((c["name"] for c in (credits.get("crew") or []) if c.get("job") == "Director" and c.get("name")), None)
    return {"poster": f"{TMDB_IMG}w342{poster}" if poster else None,
            "backdrop": f"{TMDB_IMG}w1280{backdrop}" if backdrop else None,
            "overview": payload.get("overview") or "", "tagline": payload.get("tagline") or "",
            "runtime": payload.get("runtime") or None, "rating": payload.get("vote_average"),
            "votes": payload.get("vote_count") or 0, "providers": providers,
            "trailer": f"https://www.youtube.com/watch?v={best['key']}" if best else None,
            "cast": cast, "director": director}


def _fetch_one(tmdb_id: int, key: str):
    """One movie lookup. Returns (state, info). Never raises."""
    headers, params = {}, {"append_to_response": "watch/providers,videos,credits"}
    if key.startswith("eyJ"):          # v4 read-access token
        headers["Authorization"] = f"Bearer {key}"
    else:                              # v3 API key
        params["api_key"] = key
    for attempt in range(2):
        try:
            r = requests.get(f"{TMDB_API}/movie/{int(tmdb_id)}", params=params, headers=headers, timeout=8)
            if r.status_code == 200:
                return "ok", _parse_tmdb(r.json())
            if r.status_code in (401, 403):
                return "invalid_key", None
            if r.status_code == 404:
                return "not_found", None
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(0.6 * (attempt + 1))
                continue
            return "error", None
        except (requests.RequestException, ValueError):
            continue
    return "error", None


def fetch_many(tmdb_ids, key: str) -> dict:
    """Fetch several movies in parallel. Only successes are cached, so a network
    hiccup never gets stuck in the cache. Returns {tmdb_id: info or {}}."""
    ids = [int(i) for i in dict.fromkeys(tmdb_ids) if pd.notna(i)]
    if not key or not ids:
        return {}
    store = tmdb_store()
    todo = [i for i in ids if i not in store["data"]]
    # Circuit breaker: after a fully failed batch, skip TMDB for 60 s so a
    # down API never makes every click slow.
    if todo and store["state"] != "invalid_key" and time.time() >= store.get("retry_after", 0):
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda i: (i, *_fetch_one(i, key)), todo))
        if not any(state in ("ok", "not_found") for _, state, _ in results):
            store["retry_after"] = time.time() + 60
        for i, state, info in results:
            if state in ("ok", "not_found"):
                store["data"][i] = info or {}
                store["state"] = "ok"
            elif state == "invalid_key":
                store["state"] = "invalid_key"
            elif store["state"] != "ok":
                store["state"] = "error"
    return {i: store["data"].get(i, {}) for i in ids}


# ==============================================================================
# SECTION 3: VISUAL HELPERS (posters, hero banner, rails, cast)
# ==============================================================================


def H(s: str) -> str:
    """Collapse multi-line HTML into one line so Markdown never treats it as code."""
    return " ".join(line.strip() for line in s.strip().splitlines())


esc = _html.escape


def yr(v) -> str:
    return str(int(v)) if pd.notna(v) else "n/a"


@lru_cache(maxsize=None)
def poster_uri(title: str, genre: str, year: str, rating: float) -> str:
    """Generated poster (gradient + genre emoji + title) used when no TMDB poster exists."""
    c1, c2, accent, emoji = GENRE_STYLE.get(genre, GENRE_STYLE["Unknown"])
    lines = textwrap.wrap(title.upper(), 13)[:3] or ["UNTITLED"]
    size = 24 if max(len(x) for x in lines) <= 11 else 19
    text = "".join(
        f'<text x="100" y="{182 + i * (size + 4)}" font-size="{size}" font-weight="800" text-anchor="middle" '
        f'fill="#fff" font-family="Impact,Arial Black,sans-serif" letter-spacing="1">{esc(x)}</text>'
        for i, x in enumerate(lines))
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="300" viewBox="0 0 200 300">'
        f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{c1}"/>'
        f'<stop offset="1" stop-color="{c2}"/></linearGradient>'
        '<radialGradient id="r" cx="50%" cy="38%" r="55%"><stop offset="0" stop-color="#fff" stop-opacity=".35"/>'
        '<stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient></defs>'
        '<rect width="200" height="300" fill="url(#g)"/><rect width="200" height="300" fill="url(#r)"/>'
        f'<circle cx="165" cy="45" r="70" fill="{accent}" opacity=".13"/><circle cx="25" cy="255" r="90" fill="#000" opacity=".18"/>'
        '<rect width="200" height="26" fill="#000" opacity=".4"/>'
        f'<text x="100" y="17" font-size="10" text-anchor="middle" fill="{accent}" font-family="Arial,sans-serif" '
        f'letter-spacing="4">{esc(genre.upper())}</text>'
        f'<text x="100" y="130" font-size="66" text-anchor="middle">{emoji}</text>{text}'
        '<rect y="268" width="200" height="32" fill="#000" opacity=".5"/>'
        f'<text x="12" y="289" font-size="13" fill="#fff" font-family="Arial,sans-serif">{esc(year)}</text>'
        f'<text x="188" y="289" font-size="14" font-weight="700" text-anchor="end" fill="#F5C518" '
        f'font-family="Arial,sans-serif">★ {rating:.1f}</text>'
        f'<rect x="3" y="3" width="194" height="294" fill="none" stroke="{accent}" stroke-opacity=".5" rx="6"/></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def poster_src(row, info: dict) -> str:
    return (info or {}).get("poster") or poster_uri(row["title"], row["genre"], yr(row["release_year"]),
                                                    float(row["avg_rating"]))


def stars_html(avg: float, n: int) -> str:
    full = int(round(avg))
    return (f"<span class='stars'>{'★' * full}{'☆' * (5 - full)}</span> <b>{avg:.2f}</b> "
            f"<span class='muted'>MovieLens · {n:,} ratings</span>")


def chips_html(row, info: dict) -> str:
    chips = [f"<span class='chip'>{esc(g)}</span>" for g in [g for g in row["genres"].split("|") if g][:3]]
    chips.append(f"<span class='chip'>{yr(row['release_year'])}</span>")
    if (info or {}).get("runtime"):
        chips.append(f"<span class='chip'>{info['runtime']} min</span>")
    if (info or {}).get("rating") and info.get("votes", 0) > 0:
        chips.append(f"<span class='chip'>TMDB {info['rating']:.1f}/10</span>")
    return "".join(chips)


def prov_item(p: dict) -> str:
    if p.get("logo"):
        return f"<img class='plogo' src='{esc(p['logo'])}' title='{esc(p['name'])}' alt='{esc(p['name'])}'/>"
    return f"<span class='pill'>{esc(p['name'])}</span>"


def providers_html(info: dict, region: str, tmdb_on: bool, compact: bool = False) -> str:
    """Where-to-watch row using real provider logos from TMDB (JustWatch data)."""
    if not tmdb_on:
        return ""
    if not info:
        return "" if compact else "<div class='provrow'>Streaming info unavailable</div>"
    p = (info.get("providers") or {}).get(region)
    if not p or not (p["stream"] or p["rent"]):
        return "" if compact else f"<div class='provrow'>Not streaming in {esc(REGIONS.get(region, region))} right now</div>"
    if compact:
        return "<div>" + "".join(prov_item(x) for x in (p["stream"] or p["rent"])[:3]) + "</div>"
    if p["stream"]:
        body = "Stream: " + "".join(prov_item(x) for x in p["stream"][:6])
    else:
        body = "Rent / buy: " + ", ".join(esc(x["name"]) for x in p["rent"][:4])
    link = (f" <a class='wlink' href='{esc(p['link'])}' target='_blank' rel='noopener'>Where to watch ↗</a>"
            if p.get("link") else "")
    return f"<div class='provrow'>{body}{link}</div>"


def logo_html() -> str:
    f = ASSETS / "tmdb-logo.svg"
    if f.exists():
        b64 = base64.b64encode(f.read_bytes()).decode()
        return f"<img src='data:image/svg+xml;base64,{b64}' alt='TMDB' style='height:14px;vertical-align:middle;margin-right:8px'/>"
    return "<b style='color:#01b4e4;margin-right:8px'>TMDB</b>"


def hero_html(p, info: dict, region: str, tmdb_on: bool) -> str:
    """Full-width streaming-style banner: backdrop, poster, title, facts, trailer button."""
    info = info or {}
    c1, c2, _accent, _emoji = GENRE_STYLE.get(p["genre"], GENRE_STYLE["Unknown"])
    backdrop = info.get("backdrop")
    bg = f"<img class='hero-bg' src='{esc(backdrop)}' alt=''/>" if backdrop else ""
    style = "" if backdrop else f" style='background:linear-gradient(120deg,{c2},{c1})'"
    tag = f"<div class='tag'>“{esc(info['tagline'])}”</div>" if info.get("tagline") else ""
    ovw = f"<div class='ovw'>{esc(info['overview'])}</div>" if info.get("overview") else ""
    director = (f"<div class='muted'>Directed by <b style='color:#fff'>{esc(info['director'])}</b></div>"
                if info.get("director") else "")
    btn = (f"<a class='btn' href='{esc(info['trailer'])}' target='_blank' rel='noopener'>▶ Watch trailer</a>"
           if info.get("trailer") else "")
    return H(f"""
        <div class="hero"{style}>{bg}<div class="hero-shade"></div>
        <div class="hero-in"><img class="poster" src="{esc(poster_src(p, info))}" alt="poster"/>
        <div style="flex:1;min-width:0"><div class="eyebrow">YOUR PICK</div>
        <div class="hero-title">{esc(p['title'])}</div>{tag}
        <div>{chips_html(p, info)}</div>{ovw}{director}
        <div style="margin-top:6px">{stars_html(p['avg_rating'], int(p['num_ratings']))}</div>
        {providers_html(info, region, tmdb_on)}{btn}</div></div></div>""")


def cast_html(info: dict) -> str:
    cast = (info or {}).get("cast") or []
    if not cast:
        return ""
    parts = []
    for c in cast[:8]:
        img = (f"<img src='{esc(c['photo'])}' alt='{esc(c['name'])}' loading='lazy'/>" if c.get("photo")
               else f"<div class='ph'>{esc(c['name'][:1])}</div>")
        parts.append(f"<div class='cast'>{img}<b>{esc(c['name'])}</b><span>{esc(c['character'][:30])}</span></div>")
    return H(f"<div class='castrow'>{''.join(parts)}</div>")


def rail_card(r, info: dict, region: str, tmdb_on: bool, badge=None, why=None, focus=None) -> str:
    """One poster card for a horizontal rail."""
    info = info or {}
    badge_html = f"<div class='badge'>{esc(badge)}</div>" if badge else ""
    trailer = info.get("trailer")
    tl = f"<a class='tl' href='{esc(trailer)}' target='_blank' rel='noopener'>▶ Trailer</a>" if trailer else ""
    gl = [g for g in r["genres"].split("|") if g]
    if focus in gl:                      # when browsing a genre, always show that genre first
        gl = [focus] + [g for g in gl if g != focus]
    genres = ", ".join(gl[:3]) or "n/a"
    why_html = f"<div class='rwhy'>{why}</div>" if why else ""
    return (f"<div class='rcard'><div class='pw'><img class='poster' src='{esc(poster_src(r, info))}' loading='lazy' alt='poster'/>"
            f"{badge_html}</div><div class='rt'>{esc(r['title'])}</div>"
            f"<div class='rm'>{yr(r['release_year'])} · {esc(genres)}</div>"
            f"<div class='rm'><span class='stars'>★</span> <b>{r['avg_rating']:.2f}</b> "
            f"<span class='muted'>({int(r['num_ratings'])})</span></div>"
            f"{providers_html(info, region, tmdb_on, compact=True)}{why_html}{tl}</div>")


# ==============================================================================
# SECTION 4: STREAMING-STYLE THEME (CSS)
# Design notes: dark-first surfaces, ONE action accent (cinema red), gold kept for
# star ratings and the marquee flourish, bold display font for titles, 2:3 poster
# cards, a full-width hero banner and horizontally scrolling rails.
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
.section{font-family:'Bebas Neue',Impact,sans-serif;font-size:1.8rem;letter-spacing:3px;color:#fff;margin:14px 0 8px;border-left:5px solid #E50914;padding-left:12px;}
.rail-h{font-family:'Bebas Neue',Impact,sans-serif;font-size:1.55rem;letter-spacing:2px;color:#fff;margin:20px 0 2px;border-left:5px solid #E50914;padding-left:12px;}
.rail-h span{font-family:'Poppins',sans-serif;font-size:.8rem;letter-spacing:0;color:#9a9aa8;margin-left:12px;}
.hero{position:relative;border-radius:18px;overflow:hidden;min-height:340px;border:1px solid #2d2d3d;margin:10px 0 8px;background:#0f0f16;box-shadow:0 12px 40px rgba(0,0,0,.6);}
.hero-bg{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center 25%;}
.hero-shade{position:absolute;inset:0;background:linear-gradient(90deg,rgba(8,8,12,.97) 0%,rgba(8,8,12,.84) 40%,rgba(8,8,12,.25) 100%),linear-gradient(0deg,rgba(8,8,12,.85) 0%,rgba(8,8,12,0) 45%);}
.hero-in{position:relative;display:flex;gap:26px;padding:26px;align-items:flex-end;min-height:340px;}
.hero .poster{width:170px;aspect-ratio:2/3;object-fit:cover;border-radius:10px;box-shadow:0 10px 30px rgba(0,0,0,.8);flex:0 0 auto;}
.eyebrow{color:#E50914;font-weight:700;letter-spacing:4px;font-size:.75rem;}
.hero-title{font-family:'Bebas Neue',Impact,sans-serif;font-size:3.4rem;line-height:1;letter-spacing:2px;color:#fff;margin:2px 0 4px;}
.tag{font-style:italic;color:#d9c9a3;margin:2px 0 6px;}
.ovw{font-size:.88rem;color:#e0e0e8;margin:8px 0;max-width:720px;display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden;}
.btn{display:inline-block;background:#E50914;color:#fff !important;font-weight:700;padding:8px 20px;border-radius:8px;text-decoration:none !important;margin:10px 10px 0 0;letter-spacing:.5px;}
.btn:hover{background:#ff1f2c;}
.chip{display:inline-block;border:1px solid #4a4a5a;color:#d8d8e0;border-radius:6px;padding:1px 8px;font-size:.72rem;margin:2px 6px 2px 0;background:rgba(255,255,255,.04);}
.stars{color:#F5C518;letter-spacing:1px;font-size:1.05rem;}.muted{color:#9a9aa8;font-size:.8rem;}
.pill{display:inline-block;padding:3px 11px;border-radius:999px;font-size:.72rem;font-weight:700;margin:4px 6px 0 0;background:#2a2a38;color:#fff;}
.provrow{margin-top:6px;font-size:.78rem;color:#c9c9d6;}
.plogo{height:26px;width:26px;border-radius:7px;margin:4px 6px 0 0;vertical-align:middle;box-shadow:0 1px 5px rgba(0,0,0,.7);}
.wlink{color:#ff6b74;font-size:.78rem;text-decoration:none;margin-left:6px;}
.castrow{display:flex;gap:16px;overflow-x:auto;padding:6px 2px 10px;scrollbar-color:#3a3a4a transparent;}
.cast{flex:0 0 88px;text-align:center;font-size:.72rem;}
.cast img,.cast .ph{width:72px;height:72px;border-radius:50%;object-fit:cover;background:#2a2a38;display:flex;align-items:center;justify-content:center;margin:0 auto 4px;font-weight:700;font-size:1.4rem;color:#fff;border:2px solid #3a3a4a;}
.cast b{display:block;color:#fff;line-height:1.15;}.cast span{color:#9a9aa8;display:block;line-height:1.15;}
.rail{display:flex;gap:14px;overflow-x:auto;padding:8px 2px 14px;scroll-snap-type:x proximity;scrollbar-color:#3a3a4a transparent;}
.rail::-webkit-scrollbar{height:8px}.rail::-webkit-scrollbar-thumb{background:#3a3a4a;border-radius:8px;}
.rcard{flex:0 0 190px;scroll-snap-align:start;transition:transform .2s;}
.rcard:hover{transform:translateY(-6px) scale(1.02);}
.rcard .pw{position:relative;}
.rcard img.poster{width:100%;aspect-ratio:2/3;object-fit:cover;border-radius:10px;display:block;box-shadow:0 8px 22px rgba(0,0,0,.7);}
.badge{position:absolute;top:8px;left:8px;background:#E50914;color:#fff;font-weight:700;font-size:.72rem;padding:2px 9px;border-radius:6px;box-shadow:0 2px 8px rgba(0,0,0,.6);}
.rt{color:#fff;font-weight:600;font-size:.88rem;line-height:1.2;margin-top:8px;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;}
.rm{color:#9a9aa8;font-size:.74rem;margin-top:2px;}
.rwhy{margin-top:6px;padding:6px 8px;background:rgba(229,9,20,.08);border-left:3px solid #E50914;border-radius:5px;font-size:.7rem;color:#e3dcd8;line-height:1.35;}
.tl{color:#ff6b74 !important;font-size:.74rem;text-decoration:none !important;display:inline-block;margin-top:4px;}
.steps{display:flex;gap:8px;flex-wrap:wrap;align-items:stretch;margin:8px 0 14px;}
.step{flex:1;min-width:150px;background:#14141c;border:1px solid #2d2d3d;border-top:3px solid #E50914;border-radius:10px;padding:10px;font-size:.82rem;}
.step b{color:#fff;display:block;margin-bottom:4px;}
.stButton>button{width:100%;background:linear-gradient(180deg,#f01b2a,#a30612);color:#fff;border:1px solid #E50914;border-radius:10px;font-weight:700;letter-spacing:1px;height:2.7rem;}
.stButton>button:hover{box-shadow:0 0 18px rgba(229,9,20,.55);border-color:#fff;color:#fff;}
.stButton>button:disabled{background:#2a2a38;border-color:#3a3a4a;color:#9a9aa8;}
button[data-baseweb="tab"]{font-weight:600;font-size:1rem;}
.credits{text-align:center;color:#8a8a98;font-size:.76rem;margin:30px 0 8px;border-top:1px solid #2a2a38;padding-top:12px;line-height:1.7;}
.credits a{color:#b9a56a;}
@media (max-width:700px){.hero-in{flex-direction:column;align-items:flex-start;}.hero .poster{width:120px;}.hero-title{font-size:2.4rem;}
 .kpis{grid-template-columns:repeat(2,1fr);}.title{font-size:3rem;}.rcard{flex-basis:150px;}}
</style>
"""


def style_chart(chart: alt.Chart) -> alt.Chart:
    return (chart.configure(background="transparent")
            .configure_axis(labelColor="#d0d0d8", titleColor="#d0d0d8", gridColor="#2a2a38", domainColor="#3a3a4a")
            .configure_legend(labelColor="#d0d0d8", titleColor="#d0d0d8")
            .configure_view(strokeWidth=0))


# ==============================================================================
# SECTION 5: STATE HELPERS (My List, Surprise me, taste-profile presets)
# Streamlit callbacks run BEFORE the next re-run, so widget state can be set
# safely from them.
# ==============================================================================


def add_ids_to_list(ids):
    wl = st.session_state.setdefault("watchlist", [])
    for m in ids:
        if m not in wl:
            wl.append(m)


def add_one(movie_id):
    add_ids_to_list([movie_id])


def add_from_widget(key):
    add_ids_to_list(st.session_state.get(key, []))
    st.session_state[key] = []


def remove_from_list():
    gone = set(st.session_state.get("wl_remove", []))
    st.session_state["watchlist"] = [m for m in st.session_state.get("watchlist", []) if m not in gone]
    st.session_state["wl_remove"] = []


def clear_list():
    st.session_state["watchlist"] = []


def surprise_me(gem_ids):
    st.session_state["movie_pick"] = random.choice(gem_ids)
    st.session_state["rolled"] = True


def apply_preset(items):
    st.session_state["tp_films"] = [m for m, _ in items]
    for m, stars in items:
        st.session_state[f"tp_r_{m}"] = float(stars)


def filt(df: pd.DataFrame, col: str, fn) -> pd.DataFrame:
    """Row filter that is safe on empty frames (an empty object-dtype mask would
    otherwise be treated by pandas as a column selection)."""
    mask = np.fromiter((bool(fn(v)) for v in df[col]), dtype=bool, count=len(df))
    return df.loc[mask]


def platform_match(provider_names, wanted) -> bool:
    return any(re.search(rf"\b{re.escape(w.lower())}\b", n.lower()) for n in provider_names for w in wanted)


# ==============================================================================
# SECTION 6: THE APP
# ==============================================================================


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        data = load_pipeline()
    except R.DataUnavailable as exc:
        st.error("The MovieLens dataset could not be loaded.")
        st.write(str(exc))
        st.info("Fix: download **ml-latest-small.zip** from https://grouplens.org/datasets/movielens/latest/ , unzip it, "
                "and place the folder at `data/ml-latest-small/` next to this script, then restart the app.")
        st.stop()

    catalog, matrix, clean, cs = data["catalog"], data["matrix"], data["clean"], data["clean_stats"]
    by_id = catalog.set_index("movie_id")
    labels = by_id["label"].to_dict()
    key = get_tmdb_key()
    tmdb_on = bool(key)
    st.session_state.setdefault("watchlist", [])

    # ---- Marquee hero -------------------------------------------------------
    bulbs = "".join(f"<span style='animation-delay:{(i % 6) * 0.2:.1f}s'></span>" for i in range(34))
    st.markdown(H(f"""
        <div class="marquee"><div class="bulbs">{bulbs}</div><div class="now">★ NOW SHOWING ★</div>
        <div class="title">CINEWATCH</div>
        <div class="sub">Recommendations from real viewer ratings · SQL · Cosine Similarity · Collaborative Filtering</div>
        <div class="bulbs">{bulbs}</div></div>"""), unsafe_allow_html=True)

    kpis = [("Movies in the model", f"{matrix.shape[1]:,}"), ("Real viewers", f"{matrix.shape[0]:,}"),
            ("Ratings analysed", f"{cs['clean']:,}"), ("Avg rating", f"{clean['rating'].mean():.2f} ★")]
    st.markdown(H("<div class='kpis'>" + "".join(
        f"<div class='ticket'><div class='t-top'>ADMIT ONE</div><div class='t-num'>{v}</div><div class='t-lbl'>{k}</div></div>"
        for k, v in kpis) + "</div>"), unsafe_allow_html=True)

    # ---- Sidebar: My List + projection booth --------------------------------
    with st.sidebar:
        wl = st.session_state["watchlist"]
        with st.expander(f"📌 My List ({len(wl)})", expanded=bool(wl)):
            if not wl:
                st.caption("Nothing saved yet. Use the ➕ Save to My List boxes under any row of films.")
            else:
                for m in wl:
                    st.write(f"• {labels[m]}")
                st.multiselect("Remove from list", wl, format_func=lambda m: labels[m], key="wl_remove",
                               on_change=remove_from_list, placeholder="Choose films to remove")
                export = pd.DataFrame([{"title": by_id.loc[m, "title"], "year": yr(by_id.loc[m, "release_year"]),
                                        "genres": by_id.loc[m, "genres"].replace("|", ", "),
                                        "movielens_avg_rating": by_id.loc[m, "avg_rating"],
                                        "movielens_ratings": int(by_id.loc[m, "num_ratings"])} for m in wl])
                st.download_button("⬇️ Download as CSV", export.to_csv(index=False).encode("utf-8"),
                                   file_name="my_cinewatch_list.csv", mime="text/csv", key="wl_download")
                st.button("Clear list", key="wl_clear", on_click=clear_list)

        st.markdown("## 🎛️ Projection Booth")
        st.caption("Fine-tune what gets recommended.")
        region = st.selectbox("🌍 Streaming region", list(REGIONS), format_func=lambda c: f"{REGIONS[c]} ({c})")
        wanted = st.multiselect("📺 Only show titles streaming on", PLATFORM_KEYWORDS, disabled=not tmdb_on,
                                placeholder="Any platform" if tmdb_on else "Needs a TMDB key")
        min_avg = st.slider("⭐ Minimum average rating", 0.5, 5.0, 0.5, 0.1)
        years = catalog["release_year"].dropna().astype(int)
        min_year = st.slider("📅 Released in or after", int(years.min()), int(years.max()), int(years.min()))
        same_genre = st.checkbox("Must share at least one genre", value=False)
        method = st.radio("🧠 Similarity method", list(METHODS), index=0)
        st.markdown("---")
        status_slot = st.empty()   # filled at the end, after TMDB has been called
        st.markdown("### 🧹 Data quality log")
        st.write(f"Rating rows extracted: **{cs['raw']:,}**")
        st.write(f"Null rows removed: **{cs['nulls_removed']}**")
        st.write(f"Duplicate events removed: **{cs['dupes_removed']}**")
        st.write(f"Out-of-range ratings clipped: **{cs['clipped']}**")
        st.write(f"Clean rows used: **{cs['clean']:,}**")

    sim = data["sims"][method]

    def show_rail(rail_key, title, sub, df, infos, badge_fn=None, why_fn=None, focus=None):
        """A titled, horizontally scrolling row of poster cards plus a save-to-list box."""
        if df.empty:
            return
        st.markdown(f"<div class='rail-h'>{esc(title)}<span>{esc(sub)}</span></div>", unsafe_allow_html=True)
        cards = "".join(rail_card(r, infos.get(int(r["tmdb_id"]), {}) if pd.notna(r["tmdb_id"]) else {}, region, tmdb_on,
                                  badge_fn(r) if badge_fn else None, why_fn(r) if why_fn else None, focus)
                        for _, r in df.iterrows())
        st.markdown(H(f"<div class='rail'>{cards}</div>"), unsafe_allow_html=True)
        st.multiselect("➕ Save to My List", df["movie_id"].tolist(), format_func=lambda m: labels[m],
                       key=f"add_{rail_key}", on_change=add_from_widget, args=(f"add_{rail_key}",),
                       placeholder="Choose films to save")

    def tmdb_ids(*frames):
        out = []
        for f in frames:
            out += [int(t) for t in f["tmdb_id"].dropna().tolist()]
        return out

    tab_rec, tab_taste, tab_wall, tab_stats, tab_card, tab_lab = st.tabs(
        ["🎟️ Get Recommendations", "🎯 My Taste Profile", "🍿 Now Showing", "📊 Box Office Analytics",
         "🧪 Model Report Card", "🛠️ Behind the Scenes"])

    # ======================= TAB 1: RECOMMENDATIONS ==========================
    with tab_rec:
        st.markdown("<div class='section'>Pick a movie you loved</div>", unsafe_allow_html=True)
        ids = catalog["movie_id"].tolist()
        default_id = next((m for m in ids if by_id.loc[m, "title"] == "The Matrix"), ids[0])
        st.session_state.setdefault("movie_pick", default_id)
        gem_ids = catalog.iloc[300:].query("avg_rating >= 3.6")["movie_id"].tolist() or ids
        c1, c2, c3 = st.columns([4, 1.3, 1.5])
        with c1:
            picked = st.selectbox("Select a movie you enjoyed:", ids, key="movie_pick",
                                  format_func=lambda m: labels[m], label_visibility="collapsed")
        with c2:
            if st.button("🎬 Roll the Film"):
                st.session_state["rolled"] = True
        with c3:
            st.button("🎲 Surprise me", on_click=surprise_me, args=(gem_ids,), key="surprise")

        if not st.session_state.get("rolled"):
            st.info("Search for any of the films in the list, then hit **Roll the Film**, or press **Surprise me** for a "
                    "well-rated hidden gem.")
        else:
            p = by_id.loc[picked]
            base_genres = set(g for g in p["genres"].split("|") if g)
            fans = int(matrix[picked].ge(R.LIKE_THRESHOLD).sum())

            cands = R.similar_movies(picked, sim, catalog)
            cands = cands[(cands["avg_rating"] >= min_avg) & (cands["release_year"].fillna(0).astype(int) >= min_year)]
            if same_genre:
                cands = filt(cands, "genres", lambda g: base_genres & set(g.split("|")))
            pool = cands.head(40 if (wanted and tmdb_on) else 15)

            infos = {}
            if tmdb_on:
                with st.spinner("Fetching posters, trailers and streaming info..."):
                    own = [int(p["tmdb_id"])] if pd.notna(p["tmdb_id"]) else []
                    infos = fetch_many(own + tmdb_ids(pool), key)

            def info_of(tid):
                return infos.get(int(tid), {}) if pd.notna(tid) else {}

            if wanted and tmdb_on:
                pool = filt(pool, "tmdb_id", lambda t: platform_match(
                    [x["name"] for x in info_of(t).get("providers", {}).get(region, {}).get("stream", [])], wanted))

            pi = info_of(p["tmdb_id"])
            st.markdown(hero_html(p, pi, region, tmdb_on), unsafe_allow_html=True)
            a1, a2, a3 = st.columns([1.2, 2.2, 3])
            with a1:
                in_list = picked in st.session_state["watchlist"]
                st.button("✓ In My List" if in_list else "➕ Add to My List", key="hero_add", disabled=in_list,
                          on_click=add_one, args=(picked,))
            with a2:
                if pi.get("trailer"):
                    with st.expander("▶ Play the trailer here"):
                        st.video(pi["trailer"])
            cast = cast_html(pi)
            if cast:
                st.markdown("<div class='rail-h'>Top cast</div>", unsafe_allow_html=True)
                st.markdown(cast, unsafe_allow_html=True)

            if pool.empty:
                st.warning("No titles match those filters. Loosen them in the Projection Booth (left sidebar).")
            else:
                recs = R.add_evidence(pool.head(15), picked, matrix, catalog)

                def why(r):
                    g = f"Shares {', '.join(r['shared_genres'][:2])}" if r["shared_genres"] else "No shared genre"
                    return (f"<b>{r['common_raters']}</b> viewers rated both · <b>{r['shared_fans']}</b> of the <b>{fans}</b> "
                            f"fans of {esc(p['title'])} loved this too · {esc(g)}")

                show_rail("rec_top", f"Because you liked {p['title']}", "top 5 matches, with the evidence",
                          recs.head(5), infos, badge_fn=lambda r: f"{r['similarity'] * 100:.0f}% match", why_fn=why)
                show_rail("rec_more", "More to explore", "the next best matches",
                          recs.iloc[5:15], infos, badge_fn=lambda r: f"{r['similarity'] * 100:.0f}% match")
                st.caption("Ratings are from real MovieLens viewers. The match score is the cosine similarity between the two "
                           "films' rating patterns, shrunk when few viewers rated both.")

    # ======================= TAB 2: TASTE PROFILE ============================
    with tab_taste:
        st.markdown("<div class='section'>Build your taste profile</div>", unsafe_allow_html=True)
        st.caption("Rate a few films you have seen and CineWatch recommends films you have not. It scores every film by its "
                   "similarity to the films you rated 4★ or higher, the same rule that was tested in the Model Report Card.")
        title_to_id = {t: m for m, t in by_id["title"].items()}
        preset_cols = st.columns(len(PRESETS) + 1)
        for col, (name, items) in zip(preset_cols, PRESETS.items()):
            found = [(title_to_id[t], s) for t, s in items if t in title_to_id]
            with col:
                st.button(name, key=f"preset_{name}", on_click=apply_preset, args=(found,), disabled=not found)
        with preset_cols[-1]:
            st.button("Clear", key="preset_clear", on_click=apply_preset, args=([],))
        st.session_state.setdefault("tp_films", [])
        chosen = st.multiselect("Films you have seen (pick 3 to 12)", catalog["movie_id"].tolist(), key="tp_films",
                                format_func=lambda m: labels[m], max_selections=12, placeholder="Search and add films")
        profile = {}
        if chosen:
            cols = st.columns(3)
            for i, m in enumerate(chosen):
                st.session_state.setdefault(f"tp_r_{m}", 4.0)
                with cols[i % 3]:
                    profile[m] = st.slider(labels[m], 0.5, 5.0, step=0.5, key=f"tp_r_{m}")

        if len(chosen) < 3:
            st.info("Pick at least 3 films (or tap a preset above) and rate them.")
        else:
            prof = R.recommend_for_profile(profile, sim, catalog, top_n=12)
            liked = [m for m, s in profile.items() if s >= R.LIKE_THRESHOLD]
            if prof.empty:
                st.warning("Rate at least one film 4★ or higher so there is something to match against.")
            else:
                gcount = Counter(g for m in liked for g in by_id.loc[m, "genres"].split("|") if g)
                chips = "".join(f"<span class='chip'>{esc(g)} ×{n}</span>" for g, n in gcount.most_common(6))
                st.markdown(H(f"<div class='muted'>Your taste in genres (from the {len(liked)} films you liked)</div>"
                              f"<div>{chips}</div>"), unsafe_allow_html=True)
                pinfos = fetch_many(tmdb_ids(prof), key) if tmdb_on else {}

                def pwhy(r):
                    names = [f"{esc(by_id.loc[i, 'title'])} ({s * 100:.0f}%)" for i, s in zip(r["because_ids"], r["because_sims"])]
                    return "Because you liked " + " and ".join(names)

                show_rail("taste", "Picked for you", "ranked by similarity to the films you loved", prof, pinfos,
                          badge_fn=lambda r: f"{r['match'] * 100:.0f}% match", why_fn=pwhy)

    # ======================= TAB 3: NOW SHOWING ==============================
    with tab_wall:
        st.markdown("<div class='section'>Browse the catalog</div>", unsafe_allow_html=True)
        genre_opts = ["All genres"] + sorted({g for gs in catalog["genres"] for g in gs.split("|") if g})
        gsel = st.selectbox("Browse a genre", genre_opts, key="browse_genre")
        base = catalog if gsel == "All genres" else filt(catalog, "genres", lambda g: gsel in g.split("|"))
        where = "" if gsel == "All genres" else f" in {gsel}"
        # catalog is already ordered by number of ratings (most rated first)
        most = base.head(12)
        thr = 50 if (base["num_ratings"] >= 50).sum() >= 6 else R.MIN_RATINGS   # small genres: relax the cut-off
        high = base[base["num_ratings"] >= thr].sort_values(["avg_rating", "num_ratings"], ascending=False).head(12)
        gems = base[(base.index >= 300) & (base["avg_rating"] >= 3.6)].sort_values(
            ["avg_rating", "num_ratings"], ascending=False).head(12)
        winfos = fetch_many(tmdb_ids(most, high, gems), key) if tmdb_on else {}
        st.caption(f"{len(base):,} films" + ("" if gsel == "All genres" else f" in {gsel}") + " in the model. Each row below follows the genre you pick.")
        focus = None if gsel == "All genres" else gsel
        show_rail("wall_most", f"Most rated{where}", "what viewers watch the most", most, winfos, focus=focus)
        show_rail("wall_high", f"Highest rated{where}", f"{thr}+ ratings, best average score", high, winfos, focus=focus)
        show_rail("wall_gems", f"Hidden gems{where}", "well rated, but not widely watched", gems, winfos, focus=focus)
        if most.empty:
            st.info("No films match that genre.")

    # ======================= TAB 4: ANALYTICS ================================
    with tab_stats:
        st.markdown("<div class='section'>Box office analytics (all driven by SQL)</div>", unsafe_allow_html=True)
        st.caption(f"The genre, rating-scale and yearly charts use the **full dataset** ({data['conn_stats']['total_ratings']:,} ratings, "
                   f"{data['conn_stats']['total_movies']:,} movies). The recommendation model and the leaderboard use only the "
                   f"**{len(catalog):,} films with {R.MIN_RATINGS}+ ratings**, so every similarity score rests on enough viewers.")
        gdf = data["genre_df"]
        left, right = st.columns(2)
        with left:
            st.markdown("**Most-rated genres (total ratings)**")
            g1 = alt.Chart(gdf).mark_bar(color="#E50914", cornerRadiusEnd=5).encode(
                y=alt.Y("genre:N", sort="-x", title=None), x=alt.X("total_ratings:Q", title="Ratings"),
                tooltip=["genre", "movies", "total_ratings", "avg_rating"]).properties(height=420)
            st.altair_chart(style_chart(g1), theme=None)
        with right:
            st.markdown("**Average rating by genre**")
            g2 = alt.Chart(gdf[gdf["total_ratings"] >= 200]).mark_bar(color="#F5C518", cornerRadiusEnd=5).encode(
                y=alt.Y("genre:N", sort="-x", title=None),
                x=alt.X("avg_rating:Q", scale=alt.Scale(domain=[0, 5]), title="Average rating"),
                tooltip=["genre", "movies", "total_ratings", "avg_rating"]).properties(height=420)
            st.altair_chart(style_chart(g2), theme=None)

        left, right = st.columns(2)
        with left:
            st.markdown("**How viewers use the rating scale**")
            d = alt.Chart(data["dist_df"]).mark_bar(color="#E50914", cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("rating:O", title="Rating"), y=alt.Y("ratings:Q", title="Number of ratings"),
                tooltip=["rating", "ratings"]).properties(height=280)
            st.altair_chart(style_chart(d), theme=None)
        with right:
            st.markdown("**Ratings submitted per year**")
            yv = alt.Chart(data["year_df"]).mark_area(color="#E50914", opacity=0.6, line={"color": "#F5C518"}).encode(
                x=alt.X("year:O", title="Year", axis=alt.Axis(labelAngle=-45, labelOverlap=True)),
                y=alt.Y("ratings:Q", title="Ratings"), tooltip=["year", "ratings", "avg_rating"]).properties(height=280)
            st.altair_chart(style_chart(yv), theme=None)

        st.markdown("**Leaderboard: highest-rated films (50+ ratings)**")
        top = catalog[catalog["num_ratings"] >= 50].sort_values(["avg_rating", "num_ratings"], ascending=False).head(10)
        st.dataframe(top[["title", "release_year", "genre", "avg_rating", "num_ratings"]], hide_index=True,
                     column_config={"title": "Title", "release_year": st.column_config.NumberColumn("Year", format="%d"),
                                    "genre": "Genre",
                                    "avg_rating": st.column_config.ProgressColumn("Avg rating", min_value=0, max_value=5, format="%.2f"),
                                    "num_ratings": "Ratings"})

        st.markdown("**Movie-to-movie similarity: the 25 most-rated films (the model's output)**")
        top25 = catalog["movie_id"].head(25).tolist()
        sub = sim.loc[top25, top25].rename(index=labels, columns=labels)
        long = sub.rename_axis(index="movie_a", columns="movie_b").reset_index().melt(id_vars="movie_a", value_name="similarity")
        hm = alt.Chart(long).mark_rect().encode(
            x=alt.X("movie_b:N", title=None, axis=alt.Axis(labelAngle=-55)), y=alt.Y("movie_a:N", title=None),
            color=alt.Color("similarity:Q", scale=alt.Scale(scheme="goldred"), title="Similarity"),
            tooltip=["movie_a", "movie_b", alt.Tooltip("similarity:Q", format=".2f")]).properties(height=560)
        st.altair_chart(style_chart(hm), theme=None)

    # ======================= TAB 5: MODEL REPORT CARD ========================
    with tab_card:
        st.markdown("<div class='section'>Does the model actually work?</div>", unsafe_allow_html=True)
        ev = data["eval"]
        pop = ev.loc["Popularity baseline"]
        best_name = ev.drop(index="Popularity baseline")["Hit rate@10"].idxmax()
        best = ev.loc[best_name]
        density = float((matrix.to_numpy() > 0).mean())
        ov = data["overlap"][method]
        st.markdown(H(f"""
            <div class='kpis'>
            <div class='ticket'><div class='t-top'>HIT RATE @10</div><div class='t-num'>{best['Hit rate@10'] * 100:.1f}%</div><div class='t-lbl'>{esc(best_name.split(' (')[0])}</div></div>
            <div class='ticket'><div class='t-top'>VS POPULARITY</div><div class='t-num'>{(best['Hit rate@10'] - pop['Hit rate@10']) * 100:+.1f} pts</div><div class='t-lbl'>hit rate gain</div></div>
            <div class='ticket'><div class='t-top'>MATRIX SPARSITY</div><div class='t-num'>{(1 - density) * 100:.1f}%</div><div class='t-lbl'>cells with no rating</div></div>
            <div class='ticket'><div class='t-top'>GENRE SANITY</div><div class='t-num'>{ov['model'] * 100:.0f}%</div><div class='t-lbl'>top-5 share a genre (random {ov['random'] * 100:.0f}%)</div></div>
            </div>"""), unsafe_allow_html=True)
        st.markdown(
            f"**How it was tested.** 20% of all rating events were hidden at random, each model was rebuilt on the remaining 80%, "
            f"and for every viewer we asked: of the films they later rated **4★ or higher**, how many appear in the model's top 10 "
            f"(films they had not already rated)? A *popularity baseline* that simply recommends the most-rated films shows whether the "
            f"model adds value beyond promoting hits. **{best_name}** finds at least one liked film for "
            f"**{best['Hit rate@10'] * 100:.1f}%** of viewers, versus **{pop['Hit rate@10'] * 100:.1f}%** for popularity.")
        show = ev.copy()
        for c in ["Precision@10", "Recall@10", "Hit rate@10"]:
            show[c] = (show[c] * 100).map("{:.1f}%".format)
        st.dataframe(show)
        melt = ev.reset_index(names="model").melt(id_vars=["model", "Viewers evaluated"],
                                                  value_vars=["Precision@10", "Recall@10", "Hit rate@10"], var_name="metric")
        bars = alt.Chart(melt).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("metric:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="model:N",
            y=alt.Y("value:Q", title="Score", axis=alt.Axis(format="%")),
            color=alt.Color("model:N", title="Model", scale=alt.Scale(range=["#8a8a98", "#E50914", "#F5C518", "#5aa9ff"])),
            tooltip=["model", "metric", alt.Tooltip("value:Q", format=".1%")]).properties(height=340)
        st.altair_chart(style_chart(bars), theme=None)
        adj = ev.loc["Adjusted cosine (mean-centred)", "Hit rate@10"]
        if adj < best["Hit rate@10"]:
            st.caption("Note: mean-centring each viewer's ratings (adjusted cosine) is a textbook improvement, but it did **not** help "
                       "here. It is a good reminder to test an idea against data rather than assume it works.")
        st.markdown("**Known limits.** Item-item similarity tends to favour popular films (popularity bias), brand-new films with no "
                    "ratings cannot be matched (cold start), and the small dataset (about 600 viewers) caps how much signal exists. "
                    "These are listed as next steps in the README.")

    # ======================= TAB 6: BEHIND THE SCENES ========================
    with tab_lab:
        st.markdown("<div class='section'>The data lifecycle, end to end</div>", unsafe_allow_html=True)
        st.markdown(H(f"""<div class='steps'>
            <div class='step'><b>1 · Load</b>MovieLens: {data['conn_stats']['total_ratings']:,} real ratings, {data['conn_stats']['total_movies']:,} movies, downloaded once and cached.</div>
            <div class='step'><b>2 · SQL warehouse</b>SQLite with 3 related tables, primary and foreign keys, and indexes.</div>
            <div class='step'><b>3 · SQL analytics</b>INNER JOIN, GROUP BY, HAVING, a subquery and a many-to-many genre bridge.</div>
            <div class='step'><b>4 · Clean</b>Drop nulls, keep each viewer's latest rating per film, clip to 0.5-5, log every change.</div>
            <div class='step'><b>5 · Model</b>Viewers x films matrix, then item-item cosine similarity with shrinkage.</div>
            <div class='step'><b>6 · Evaluate</b>80/20 hold-out test against a popularity baseline.</div>
            <div class='step'><b>7 · Serve</b>Streamlit UI: hero banner, rails, taste profile, enriched live with TMDB.</div></div>"""),
            unsafe_allow_html=True)
        with st.expander("🗄️ Database schema (3 tables)", expanded=False):
            st.code(R.SCHEMA_SQL, language="sql")
        with st.expander("🗄️ SQL: movie performance (INNER JOIN + GROUP BY + HAVING)", expanded=True):
            st.code(R.MOVIE_SUMMARY_SQL.replace(":min_ratings", str(R.MIN_RATINGS)), language="sql")
        with st.expander("🗄️ SQL: rating events that feed the model (subquery)"):
            st.code(R.RATINGS_SQL.replace(":min_ratings", str(R.MIN_RATINGS)), language="sql")
        with st.expander("🗄️ SQL: genre analytics (many-to-many bridge table)"):
            st.code(R.GENRE_SQL, language="sql")
        with st.expander("🗄️ SQL: ratings over time"):
            st.code(R.YEAR_SQL, language="sql")
        with st.expander("🔬 Viewer x movie matrix (model input, first 25 viewers x 12 films)"):
            st.dataframe(matrix.iloc[:25, :12].rename(columns=labels))
        with st.expander("🧮 Movie x movie similarity matrix (model output, 12 most-rated films)"):
            first = catalog["movie_id"].head(12).tolist()
            st.dataframe(sim.loc[first, first].rename(index=labels, columns=labels).round(2))

    # ---- TMDB status (after all lookups, so it reflects this run) -----------
    state = tmdb_store()["state"]
    with status_slot.container():
        if not tmdb_on:
            st.info("🎞️ No TMDB key found: using generated posters. See the README to add one.")
        elif state == "invalid_key":
            st.error("🎞️ TMDB rejected the API key. Check the secret value.")
        elif state == "error":
            st.warning("🎞️ TMDB is unreachable right now: showing generated posters.")
        elif state == "ok":
            st.success("🎞️ TMDB connected: real posters, trailers and availability.")
        else:
            st.caption("🎞️ TMDB key found. Pick a film to load posters.")

    # ---- Credits (required attributions) -----------------------------------
    st.markdown(H(f"""
        <div class='credits'>
        Portfolio project by Rida Almas · Python · SQLite · Pandas · scikit-learn · Streamlit<br>
        Ratings: <a href='https://grouplens.org/datasets/movielens/' target='_blank' rel='noopener'>MovieLens</a> (GroupLens Research, University of Minnesota).
        F. M. Harper and J. A. Konstan, 2015. <i>The MovieLens Datasets: History and Context.</i> ACM TiiS 5(4).
        Not endorsed by the University of Minnesota.<br>
        {logo_html()} This product uses the TMDB API but is not endorsed or certified by TMDB.
        Streaming availability data provided by JustWatch via TMDB.</div>"""), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
