# CineMatch – Movie Recommendation System

> A content-based movie recommendation project built in Python and presented through a Jupyter Notebook dashboard.

## Project contents

This README contains the notebook's code cells in execution order. Run the cells from top to bottom in Jupyter Notebook.

## Requirements

```bash
pip install pandas numpy scikit-learn matplotlib ipywidgets
```

## Dataset setup

Place the TMDB 5000 dataset files in a folder named `dataset` beside this README/notebook:

- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`


Optional MovieLens evaluation files (`ratings.csv` and `links.csv`) can also be placed in the same `dataset` folder.

## Notebook code


### Cell 1


```python
print("rakesh")
```


### Cell 2 – 1. Install dependencies (run once if needed)


```python
# 1. Install dependencies (run once if needed)
%pip install -q pandas numpy scikit-learn matplotlib
```


### Cell 3 – Correct CSV paths


```python
from pathlib import Path
import numpy as np
import pandas as pd
import json
import ast

from IPython.display import display, HTML
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path.cwd()

DATASET_DIR = BASE_DIR / "dataset"
DATASET_DIR.mkdir(exist_ok=True)

# Correct CSV paths
MOVIES_CSV = DATASET_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV = DATASET_DIR / "tmdb_5000_credits.csv"

# User data files
FAVORITES_FILE = BASE_DIR / "favorites.json"
REVIEWS_FILE = BASE_DIR / "reviews.json"
HISTORY_FILE = BASE_DIR / "recommendation_history.json"

TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

print("Movies CSV:", MOVIES_CSV)
print("Credits CSV:", CREDITS_CSV)

print("Movies file exists:", MOVIES_CSV.is_file())
print("Credits file exists:", CREDITS_CSV.is_file())
```


### Cell 4


```python
movies_test = pd.read_csv(MOVIES_CSV)
credits_test = pd.read_csv(CREDITS_CSV)

print("Movies Dataset Shape:", movies_test.shape)
print("Credits Dataset Shape:", credits_test.shape)

display(movies_test.head(3))
```


### Cell 5 – 3. Load and preprocess TMDB data


```python

# 3. Load and preprocess TMDB data

import re
import ast
import pandas as pd
from pathlib import Path


def parse_json_column(value):
    try:
        if pd.isna(value):
            return []

        parsed = ast.literal_eval(value) if isinstance(value, str) else value

        return parsed if isinstance(parsed, list) else []

    except (ValueError, SyntaxError, TypeError):
        return []


def extract_names(value, limit=None):
    items = parse_json_column(value)

    names = [
        x.get("name", "")
        for x in items
        if isinstance(x, dict) and x.get("name")
    ]

    return names[:limit] if limit else names


def extract_director(value):
    for person in parse_json_column(value):
        if isinstance(person, dict) and person.get("job") == "Director":
            name = person.get("name")
            return [name] if name else []

    return []


def normalize_tokens(items):
    return [
        re.sub(r"\s+", "", str(x).lower())
        for x in items if x
    ]


def load_and_preprocess():

    # Use paths defined in Cell 2
    global MOVIES_CSV, CREDITS_CSV

    # Verify dataset files
    for file in [MOVIES_CSV, CREDITS_CSV]:

        if not file.exists():
            raise FileNotFoundError(f"File not found: {file}")

        if not file.is_file():
            raise ValueError(f"Not a valid file: {file}")

    # Load CSV files
    movies_data = pd.read_csv(MOVIES_CSV)
    credits_data = pd.read_csv(CREDITS_CSV)

    print("Movies dataset:", movies_data.shape)
    print("Credits dataset:", credits_data.shape)

    # Merge datasets
    data = movies_data.merge(
        credits_data,
        on="title",
        how="inner",
        suffixes=("", "_credits")
    )

    # Fill missing values
    data["overview"] = data["overview"].fillna("")

    # Extract genres
    data["genres_list"] = (
        data["genres"]
        .apply(extract_names)
        .apply(normalize_tokens)
    )

    # Extract keywords
    data["keywords_list"] = (
        data["keywords"]
        .apply(extract_names)
        .apply(normalize_tokens)
    )

    # Extract top 3 cast members
    data["cast_list"] = (
        data["cast"]
        .apply(lambda x: extract_names(x, 3))
        .apply(normalize_tokens)
    )

    # Extract director
    data["director_list"] = (
        data["crew"]
        .apply(extract_director)
        .apply(normalize_tokens)
    )

    # Clean overview
    overview_clean = (
        data["overview"]
        .astype(str)
        .str.lower()
        .str.replace(r"[^a-z0-9\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Create movie tags
    data["tags"] = (
        overview_clean + " " +
        data["genres_list"].apply(lambda x: " ".join(x)) + " " +
        data["keywords_list"].apply(lambda x: " ".join(x)) + " " +
        data["cast_list"].apply(lambda x: " ".join(x)) + " " +
        data["director_list"].apply(lambda x: " ".join(x))
    ).str.strip()

    # Remove duplicates
    data = data.dropna(subset=["id", "title"])
    data = data.drop_duplicates(subset=["id"]).copy()

    data = data[
        data["tags"].str.len() > 0
    ].reset_index(drop=True)

    # Convert data types
    data["id"] = data["id"].astype(int)

    data["vote_average"] = pd.to_numeric(
        data["vote_average"],
        errors="coerce"
    ).fillna(0)

    data["release_date"] = data["release_date"].fillna("")

    # TMDB movies CSV does not contain poster_path,
    # so create an empty column if it is missing.
    if "poster_path" not in data.columns:
        data["poster_path"] = ""

    data["poster_path"] = data["poster_path"].fillna("")

    # Final columns
    keep = [
        "id",
        "title",
        "overview",
        "genres_list",
        "cast_list",
        "director_list",
        "release_date",
        "vote_average",
        "poster_path",
        "tags"
    ]

    return data[keep]


# Run preprocessing
movies = load_and_preprocess()

print(f"\nSuccessfully loaded {len(movies):,} movies.")

display(
    movies[
        ["id", "title", "release_date", "vote_average"]
    ].head(10)
)
```


### Cell 6 – 4. Build Movie Recommendation Engine


```python

# 4. Build Movie Recommendation Engine

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd


# Check whether preprocessing is completed
if "movies" not in globals() or movies.empty:
    raise ValueError("Run Cell 3 first. Movies dataset is not available.")


# TF-IDF Vectorization
tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_matrix = tfidf.fit_transform(
    movies["tags"].fillna("")
)

print("TF-IDF Matrix Shape:", tfidf_matrix.shape)


# Calculate Cosine Similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

print("Cosine Similarity Matrix Shape:", cosine_sim.shape)


# Create movie title index
movies = movies.reset_index(drop=True)

movies["title"] = movies["title"].fillna("")

indices = pd.Series(
    movies.index,
    index=movies["title"].str.lower()
).drop_duplicates()


# Recommendation Function
def recommend_movies(movie_title, top_n=10):

    movie_title = str(movie_title).strip().lower()

    if movie_title not in indices:
        print(f"Movie '{movie_title}' not found in dataset.")
        return pd.DataFrame()

    idx = indices[movie_title]

    # Get similarity scores
    similarity_scores = list(
        enumerate(cosine_sim[idx])
    )

    # Sort by similarity score
    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Remove the selected movie itself
    similarity_scores = [
        item for item in similarity_scores
        if item[0] != idx
    ]

    # Select top recommendations
    top_movies = similarity_scores[:top_n]

    movie_indices = [
        item[0] for item in top_movies
    ]

    result = movies.iloc[movie_indices][
        [
            "id",
            "title",
            "genres_list",
            "release_date",
            "vote_average"
        ]
    ].copy()

    result["similarity_score"] = [
        round(float(item[1]) * 100, 2)
        for item in top_movies
    ]

    result = result.reset_index(drop=True)

    return result


print("\nMovie Recommendation Engine Ready!")
```


### Cell 7 – 5. Utility functions: search, details and recommendations


```python

# 5. Utility functions: search, details and recommendations

from datetime import datetime, timezone
import numpy as np
import pandas as pd
from IPython.display import display, HTML


# Create movie ID mapping
id_to_index = {
    int(movie_id): idx
    for idx, movie_id in enumerate(movies["id"])
}

# Create title mapping
title_to_indices = {}

for idx, title in enumerate(movies["title"]):
    key = str(title).strip().lower()
    title_to_indices.setdefault(key, []).append(idx)


# Use the similarity matrix created in Cell 4
# Supports either variable name
if "cosine_sim" in globals():
    similarity_matrix = cosine_sim
elif "similarity_matrix" not in globals():
    raise NameError("Run Cell 4 first to create cosine_sim.")


def movie_to_dict(row):
    release = str(row["release_date"]) if pd.notna(row["release_date"]) else ""
    year = release[:4] if len(release) >= 4 else "N/A"
    poster = str(row["poster_path"]) if pd.notna(row["poster_path"]) else ""

    return {
        "id": int(row["id"]),
        "title": str(row["title"]),
        "overview": str(row["overview"]),
        "genres": list(row["genres_list"]),
        "cast": list(row["cast_list"]),
        "director": list(row["director_list"]),
        "release_date": release,
        "year": year,
        "rating": float(row["vote_average"]),
        "poster_url": TMDB_IMAGE_BASE + poster if poster and poster != "nan" else None
    }


def search_movies(query, limit=20):
    query = str(query).strip()

    if not query:
        return pd.DataFrame(columns=movies.columns)

    result = movies[
        movies["title"].str.contains(
            query, case=False, na=False, regex=False
        )
    ]

    return result.head(limit)[
        ["id", "title", "release_date", "vote_average", "poster_path"]
    ]


def show_movie_details(movie_id):
    idx = id_to_index.get(int(movie_id))

    if idx is None:
        print("Movie ID not found.")
        return None

    movie = movie_to_dict(movies.iloc[idx])

    print(f"🎬 {movie['title']} ({movie['year']})")
    print("Rating:", movie["rating"])
    print("Genres:", ", ".join(movie["genres"]) or "N/A")
    print("Director:", ", ".join(movie["director"]) or "N/A")
    print("Cast:", ", ".join(movie["cast"]) or "N/A")
    print("\nOverview:", movie["overview"] or "No overview available.")

    if movie["poster_url"]:
        display(HTML(
            f'<img src="{movie["poster_url"]}" width="180">'
        ))

    return movie


def recommend_movies(movie_id, top_n=10, save_history=True):
    idx = id_to_index.get(int(movie_id))

    if idx is None:
        print("Movie ID not found.")
        return pd.DataFrame()

    scores = similarity_matrix[idx]

    ranked_indices = np.argsort(scores)[::-1]
    ranked_indices = [
        i for i in ranked_indices if i != idx
    ][:top_n]

    result = movies.iloc[ranked_indices].copy()

    result["similarity_score"] = [
        float(scores[i]) for i in ranked_indices
    ]

    result["similarity_score"] = result["similarity_score"].round(4)

    # Save recommendation history
    if save_history:
        selected = movies.iloc[idx]

        history = load_json(HISTORY_FILE)

        history.append({
            "selected_movie_id": int(movie_id),
            "selected_movie_title": str(selected["title"]),
            "recommended_movie_ids": [
                int(x) for x in result["id"].tolist()
            ],
            "created_at": datetime.now(timezone.utc).isoformat()
        })

        save_json(HISTORY_FILE, history)

    return result[
        [
            "id",
            "title",
            "release_date",
            "vote_average",
            "poster_path",
            "similarity_score"
        ]
    ]


def recommend_by_title(title, top_n=10):
    matches = title_to_indices.get(
        str(title).strip().lower(), []
    )

    if not matches:
        print("Movie not found. Try search_movies('movie name').")
        return pd.DataFrame()

    movie_id = int(movies.iloc[matches[0]]["id"])

    return recommend_movies(movie_id, top_n)


print("Movie utility functions created successfully!")
print("Total movie ID mappings:", len(id_to_index))
```


### Cell 8 – 6. Persistent favorites, ratings, reviews and recommendation history


```python

# 6. Persistent favorites, ratings, reviews and recommendation history

# These are stored locally as JSON files beside the notebook.

def load_json(path):
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return []

    return []


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# Add favorite
def add_favorite(movie_id):

    idx = id_to_index.get(int(movie_id))

    if idx is None:
        print("Movie ID not found.")
        return

    favorites = load_json(FAVORITES_FILE)

    if any(int(x["movie_id"]) == int(movie_id) for x in favorites):
        print("Already in favorites.")
        return

    row = movies.iloc[idx]

    favorites.append({
        "movie_id": int(movie_id),
        "title": str(row["title"]),
        "created_at": datetime.now(timezone.utc).isoformat()
    })

    save_json(FAVORITES_FILE, favorites)

    print("Added to favorites:", row["title"])


# Remove favorite
def remove_favorite(movie_id):

    favorites = load_json(FAVORITES_FILE)

    updated = [
        x for x in favorites
        if int(x["movie_id"]) != int(movie_id)
    ]

    save_json(FAVORITES_FILE, updated)

    print("Favorite removed if it existed.")


# Show favorites
def show_favorites():

    favorites = load_json(FAVORITES_FILE)

    if not favorites:
        print("No favorite movies saved yet.")
        return

    display(pd.DataFrame(favorites))


# Add review
def add_review(movie_id, rating, review_text):

    idx = id_to_index.get(int(movie_id))

    if idx is None:
        print("Movie ID not found.")
        return

    if not 1 <= float(rating) <= 5:
        raise ValueError("Rating must be between 1 and 5.")

    if not str(review_text).strip():
        raise ValueError("Review text cannot be empty.")

    row = movies.iloc[idx]

    reviews = load_json(REVIEWS_FILE)

    reviews.append({
        "movie_id": int(movie_id),
        "movie_title": str(row["title"]),
        "rating": float(rating),
        "review_text": str(review_text).strip(),
        "created_at": datetime.now(timezone.utc).isoformat()
    })

    save_json(REVIEWS_FILE, reviews)

    print("Review saved.")


# Show reviews
def show_reviews(movie_id):

    reviews = [
        x for x in load_json(REVIEWS_FILE)
        if int(x["movie_id"]) == int(movie_id)
    ]

    if not reviews:
        print("No reviews for this movie yet.")
        return

    df = pd.DataFrame(reviews)

    print("Average user rating:", round(df["rating"].mean(), 2), "/ 5")

    display(
        df[["rating", "review_text", "created_at"]]
    )


# Show recommendation history
def show_recommendation_history():

    history = load_json(HISTORY_FILE)

    if not history:
        print("No recommendation history yet.")
        return

    display(pd.DataFrame(history))


print("Favorites, reviews and history functions created successfully!")
```


### Cell 9 – A. Search movies


```python

# A. Search movies
display(search_movies("Avatar", limit=10))

# B. Movie details
show_movie_details(19995)

# C. Recommend similar movies
display(recommend_movies(19995, top_n=10))

# D. Favorites
add_favorite(19995)
show_favorites()

# E. Ratings and reviews
add_review(19995, 5, "Enjoyed the visuals and story.")
show_reviews(19995)

# F. Recommendation history
show_recommendation_history()
```


### Cell 10 – 9. Calculate Precision@K and Recall@K using MovieLens ratings


```python

# 9. Calculate Precision@K and Recall@K using MovieLens ratings

def evaluate_with_movielens(
    k=10,
    relevant_threshold=4.0,
    test_fraction=0.2,
    random_state=42
):

    ratings_path = DATASET_DIR / "ratings.csv"
    links_path = DATASET_DIR / "links.csv"

    # Check MovieLens files
    if not ratings_path.is_file() or not links_path.is_file():
        print("Evaluation not calculated.")
        print("Missing files: ratings.csv and/or links.csv")
        print("Place both files inside:", DATASET_DIR)
        return None

    ratings = pd.read_csv(ratings_path)
    links = pd.read_csv(links_path)

    # Validate columns
    required_ratings = {"userId", "movieId", "rating"}
    required_links = {"movieId", "tmdbId"}

    if not required_ratings.issubset(ratings.columns):
        print("Unexpected ratings.csv columns.")
        return None

    if not required_links.issubset(links.columns):
        print("Unexpected links.csv columns.")
        return None

    # Map MovieLens movie IDs to TMDB IDs
    ratings = ratings.merge(
        links[["movieId", "tmdbId"]],
        on="movieId",
        how="inner"
    )

    ratings["tmdbId"] = pd.to_numeric(
        ratings["tmdbId"],
        errors="coerce"
    )

    ratings = ratings.dropna(subset=["tmdbId"])
    ratings["tmdbId"] = ratings["tmdbId"].astype(int)

    # Keep only movies available in our TMDB dataset
    ratings = ratings[
        ratings["tmdbId"].isin(id_to_index)
    ]

    if ratings.empty:
        print("No MovieLens movies mapped to the TMDB dataset.")
        return None

    rng = np.random.default_rng(random_state)

    precisions = []
    recalls = []

    evaluated_users = 0

    # Evaluate each user
    for user_id, group in ratings.groupby("userId"):

        if len(group) < 5:
            continue

        indices = np.arange(len(group))
        rng.shuffle(indices)

        split = max(
            1,
            int(len(group) * (1 - test_fraction))
        )

        train_group = group.iloc[indices[:split]]
        test_group = group.iloc[indices[split:]]

        relevant_test = set(
            test_group.loc[
                test_group["rating"] >= relevant_threshold,
                "tmdbId"
            ].astype(int)
        )

        if not relevant_test:
            continue

        # Highest-rated training movie as seed
        seed_row = train_group.sort_values(
            "rating",
            ascending=False
        ).iloc[0]

        seed_id = int(seed_row["tmdbId"])

        recs = recommend_movies(
            seed_id,
            top_n=k + len(train_group),
            save_history=False
        )

        # Remove movies already seen in training
        seen_ids = set(
            train_group["tmdbId"].astype(int)
        )

        recommended_ids = [
            int(movie_id)
            for movie_id in recs["id"].tolist()
            if int(movie_id) not in seen_ids
        ][:k]

        recommended_set = set(recommended_ids)

        hits = len(
            recommended_set.intersection(relevant_test)
        )

        precision = hits / k
        recall = hits / len(relevant_test)

        precisions.append(precision)
        recalls.append(recall)

        evaluated_users += 1

    if evaluated_users == 0:
        print("No eligible users could be evaluated.")
        return None

    # Final evaluation results
    results = {
        "evaluated_users": evaluated_users,
        "K": k,
        "relevance_threshold": relevant_threshold,
        "Precision@K": round(float(np.mean(precisions)), 4),
        "Recall@K": round(float(np.mean(recalls)), 4)
    }

    print("Actual held-out evaluation results:")
    display(pd.DataFrame([results]))

    return results


print("MovieLens evaluation function created successfully!")

# Run after adding ratings.csv and links.csv:
# evaluation_results = evaluate_with_movielens(k=10)
```


### Cell 11


```python
%pip install ipywidgets
```


### Cell 12 – 10. CineMatch AI - Professional Jupyter Web Dashboard


```python

# 10. CineMatch AI - Professional Jupyter Web Dashboard

import json
from IPython.display import display, HTML, Javascript

# Prepare movie data for frontend
dashboard_movies = []

for _, row in movies.iterrows():
    movie = movie_to_dict(row)
    dashboard_movies.append(movie)

dashboard_data = {
    "movies": dashboard_movies,
    "favorites": load_json(FAVORITES_FILE),
    "reviews": load_json(REVIEWS_FILE),
    "history": load_json(HISTORY_FILE)
}

# Store data in notebook frontend
data_json = json.dumps(dashboard_data).replace("</", "<\\/")

display(HTML("""
<div id="cinematch-app">
<style>
#cinematch-app {
    background: #0b0d15;
    color: #f5f5f7;
    padding: 24px;
    border-radius: 18px;
    font-family: Arial, sans-serif;
    min-height: 750px;
}
#cinematch-app * { box-sizing: border-box; }
#cinematch-app .topbar {
    display:flex;
    justify-content:space-between;
    align-items:center;
    gap:15px;
    flex-wrap:wrap;
    margin-bottom:25px;
}
#cinematch-app .brand {
    font-size:26px;
    font-weight:800;
    color:#fff;
}
#cinematch-app .brand span { color:#a78bfa; }
#cinematch-app .search {
    background:#191d2a;
    border:1px solid #33384b;
    padding:12px 16px;
    border-radius:10px;
    color:white;
    width:min(400px,100%);
    outline:none;
}
#cinematch-app .layout {
    display:grid;
    grid-template-columns:190px minmax(0,1fr);
    gap:25px;
}
#cinematch-app .sidebar {
    background:#131724;
    border-radius:14px;
    padding:18px;
    height:fit-content;
}
#cinematch-app .nav {
    display:block;
    width:100%;
    text-align:left;
    background:transparent;
    color:#aeb5c8;
    border:0;
    padding:13px 10px;
    border-radius:9px;
    cursor:pointer;
    font-size:14px;
    margin:4px 0;
}
#cinematch-app .nav.active,
#cinematch-app .nav:hover {
    background:#30264d;
    color:white;
}
#cinematch-app .hero {
    background:linear-gradient(110deg,#29204e,#172a48);
    padding:30px;
    border-radius:16px;
    margin-bottom:25px;
}
#cinematch-app .hero h1 {
    font-size:30px;
    margin:0 0 10px;
}
#cinematch-app .muted { color:#a8afc2; }
#cinematch-app .section-title {
    font-size:21px;
    font-weight:700;
    margin:25px 0 16px;
}
#cinematch-app .grid {
    display:grid;
    grid-template-columns:repeat(auto-fill,minmax(155px,1fr));
    gap:17px;
}
#cinematch-app .movie {
    background:#171b28;
    border:1px solid #292e3f;
    border-radius:12px;
    overflow:hidden;
    cursor:pointer;
    transition:transform .2s,border .2s;
}
#cinematch-app .movie:hover {
    transform:translateY(-5px);
    border-color:#9b87f5;
}
#cinematch-app .poster {
    width:100%;
    aspect-ratio:2/3;
    object-fit:cover;
    background:#252b3a;
    display:flex;
    align-items:center;
    justify-content:center;
    color:#aab2c5;
}
#cinematch-app .movie-info { padding:11px; }
#cinematch-app .movie-info h3 {
    font-size:14px;
    margin:0 0 8px;
    color:white;
}
#cinematch-app .movie-info p {
    font-size:12px;
    color:#aab2c5;
    margin:0;
}
#cinematch-app .action {
    background:#7658dc;
    color:white;
    border:0;
    padding:11px 16px;
    border-radius:9px;
    cursor:pointer;
    margin:5px 5px 5px 0;
}
#cinematch-app .action:hover { background:#9278ee; }
#cinematch-app .secondary {
    background:#252b3a;
}
#cinematch-app .panel {
    background:#151a27;
    border:1px solid #292e3f;
    border-radius:14px;
    padding:20px;
    margin:15px 0;
}
#cinematch-app .detail-layout {
    display:grid;
    grid-template-columns:180px minmax(0,1fr);
    gap:20px;
}
#cinematch-app .detail-poster {
    width:100%;
    border-radius:12px;
}
#cinematch-app .review-input {
    width:100%;
    background:#101522;
    border:1px solid #34394d;
    color:white;
    padding:12px;
    border-radius:8px;
    margin:8px 0;
}
#cinematch-app .hidden { display:none; }
#cinematch-app .empty {
    color:#aab2c5;
    padding:25px;
    background:#151a27;
    border-radius:12px;
}
@media(max-width:650px) {
    #cinematch-app .layout { grid-template-columns:1fr; }
    #cinematch-app .sidebar {
        display:flex;
        overflow-x:auto;
        gap:5px;
    }
    #cinematch-app .nav { min-width:100px; }
    #cinematch-app .detail-layout {
        grid-template-columns:1fr;
    }
    #cinematch-app .detail-poster { max-width:170px; }
}
</style>

<div class="topbar">
    <div class="brand">🎬 CineMatch<span> AI</span></div>
    <input id="cm-search" class="search"
           placeholder="Search movies, genres, actors...">
</div>

<div class="layout">
    <aside class="sidebar">
        <button class="nav active" data-page="home">⌂ Home</button>
        <button class="nav" data-page="explore">▦ Explore Movies</button>
        <button class="nav" data-page="favorites">♡ My Favorites</button>
        <button class="nav" data-page="reviews">★ Reviews</button>
        <button class="nav" data-page="history">◷ History</button>
    </aside>

    <main>
        <section id="cm-home">
            <div class="hero">
                <div class="muted">YOUR PERSONAL MOVIE DISCOVERY PLATFORM</div>
                <h1>Find your next favourite movie.</h1>
                <p class="muted">
                    Discover movies selected by content-based AI recommendations.
                </p>
                <button class="action" onclick="cmPage('explore')">
                    Explore Movies →
                </button>
            </div>
            <div class="section-title">Popular Movies</div>
            <div id="cm-popular" class="grid"></div>
        </section>

        <section id="cm-explore" class="hidden">
            <div class="section-title">Explore Movies</div>
            <div id="cm-results" class="grid"></div>
        </section>

        <section id="cm-details" class="hidden">
            <div id="cm-detail-content"></div>
        </section>

        <section id="cm-recommendations" class="hidden">
            <div class="section-title">Recommended For You</div>
            <div id="cm-recommendations-grid" class="grid"></div>
        </section>

        <section id="cm-favorites" class="hidden">
            <div class="section-title">♡ My Watchlist</div>
            <div id="cm-favorite-grid" class="grid"></div>
        </section>

        <section id="cm-reviews" class="hidden">
            <div class="section-title">My Reviews</div>
            <div id="cm-review-list"></div>
        </section>

        <section id="cm-history" class="hidden">
            <div class="section-title">Recommendation History</div>
            <div id="cm-history-list"></div>
        </section>
    </main>
</div>
</div>
"""))

display(Javascript("""
(function(){
const root = document.getElementById('cinematch-app');
if (!root) return;

const data = """ + data_json + """;

let currentMovie = null;
let favorites = [...data.favorites];
let reviews = [...data.reviews];
let history = [...data.history];

const $ = id => root.querySelector('#cm-' + id);

function safe(value) {
    return String(value ?? '').replace(/[&<>"']/g, c => ({
        '&':'&amp;', '<':'&lt;', '>':'&gt;',
        '"':'&quot;', "'":'&#39;'
    }[c]));
}

function movieCard(m) {
    const poster = m.poster_url
        ? `<img class="poster" src="${safe(m.poster_url)}"
             onerror="this.outerHTML='<div class=poster>🎬</div>'">`
        : `<div class="poster">🎬</div>`;

    return `
    <article class="movie" data-movie="${m.id}">
        ${poster}
        <div class="movie-info">
            <h3>${safe(m.title)}</h3>
            <p>⭐ ${m.rating} · ${safe(m.year)}</p>
        </div>
    </article>`;
}

function renderGrid(element, list) {
    if (!list.length) {
        element.innerHTML = '<div class="empty">No movies found.</div>';
        return;
    }
    element.innerHTML = list.map(movieCard).join('');
}

function showPage(page) {
    root.querySelectorAll('main > section').forEach(s => {
        s.classList.add('hidden');
    });

    const section = $(''+page);
    if (section) section.classList.remove('hidden');

    root.querySelectorAll('.nav').forEach(b => {
        b.classList.toggle('active', b.dataset.page === page);
    });
}

window.cmPage = function(page) {
    showPage(page);
};

function openDetails(id) {
    const m = data.movies.find(x => x.id === Number(id));
    if (!m) return;

    currentMovie = m;

    const poster = m.poster_url
        ? `<img class="detail-poster" src="${safe(m.poster_url)}">`
        : `<div class="poster">🎬</div>`;

    $('detail-content').innerHTML = `
        <div class="panel detail-layout">
            <div>${poster}</div>
            <div>
                <h1>${safe(m.title)} (${safe(m.year)})</h1>
                <p class="muted">⭐ ${m.rating} / 10</p>
                <p class="muted">${safe((m.genres || []).join(', '))}</p>
                <p>${safe(m.overview)}</p>
                <p><b>Director:</b> ${safe((m.director || []).join(', ') || 'N/A')}</p>
                <p><b>Cast:</b> ${safe((m.cast || []).join(', ') || 'N/A')}</p>
                <button class="action" data-action="recommend">✨ Find Similar</button>
                <button class="action secondary" data-action="favorite">♡ Add Favorite</button>
            </div>
        </div>
        <div class="panel">
            <h3>Write a Review</h3>
            <select id="cm-rating" class="review-input">
                <option value="5">★★★★★ - Excellent</option>
                <option value="4">★★★★ - Very Good</option>
                <option value="3">★★★ - Good</option>
                <option value="2">★★ - Average</option>
                <option value="1">★ - Poor</option>
            </select>
            <textarea id="cm-review-text" class="review-input"
                placeholder="Share your thoughts..." rows="3"></textarea>
            <button class="action" data-action="submit-review">
                Submit Review
            </button>
        </div>
        <div class="section-title">Community Reviews</div>
        <div id="cm-movie-reviews"></div>
    `;

    renderReviewsForMovie(m.id);
    showPage('details');
}

function renderReviewsForMovie(id) {
    const target = $('movie-reviews');
    if (!target) return;

    const list = reviews.filter(r => Number(r.movie_id) === Number(id));

    target.innerHTML = list.length ? list.map(r => `
        <div class="panel">
            <b>⭐ ${r.rating}/5</b>
            <p>${safe(r.review_text)}</p>
            <small class="muted">${safe(r.created_at)}</small>
        </div>
    `).join('') : '<div class="empty">No reviews yet. Be the first!</div>';
}

function renderFavorites() {
    const list = favorites.map(f =>
        data.movies.find(m => m.id === Number(f.movie_id))
    ).filter(Boolean);

    renderGrid($('favorite-grid'), list);
}

function renderReviews() {
    const target = $('review-list');

    target.innerHTML = reviews.length ? reviews.map(r => `
        <div class="panel">
            <b>${safe(r.movie_title)}</b>
            <p>⭐ ${r.rating}/5</p>
            <p>${safe(r.review_text)}</p>
        </div>
    `).join('') : '<div class="empty">No reviews submitted yet.</div>';
}

function renderHistory() {
    $('history-list').innerHTML = history.length
        ? history.slice().reverse().map(h => `
            <div class="panel">
                <b>${safe(h.selected_movie_title)}</b>
                <p class="muted">${h.recommended_movie_ids.length} recommendations</p>
                <small>${safe(h.created_at)}</small>
            </div>
        `).join('')
        : '<div class="empty">No recommendation history yet.</div>';
}

function saveNotebookData() {
    // Browser interactions are temporary until synchronized with Python.
    window.cineMatchData = {favorites, reviews, history};
}

function addFavorite() {
    if (!currentMovie) return;

    if (favorites.some(f => Number(f.movie_id) === currentMovie.id)) {
        alert('Already in favorites!');
        return;
    }

    favorites.push({
        movie_id: currentMovie.id,
        title: currentMovie.title,
        created_at: new Date().toISOString()
    });

    saveNotebookData();
    alert('Added to favorites!');
}

function recommend() {
    if (!currentMovie) return;

    const selected = data.movies.findIndex(m => m.id === currentMovie.id);
    const terms = new Set([
        ...(currentMovie.genres || []),
        ...(currentMovie.cast || []),
        ...(currentMovie.director || [])
    ]);

    const results = data.movies
        .filter(m => m.id !== currentMovie.id)
        .map(m => {
            const other = new Set([
                ...(m.genres || []),
                ...(m.cast || []),
                ...(m.director || [])
            ]);

            let common = 0;
            terms.forEach(t => { if (other.has(t)) common++; });

            const score = terms.size ? common / terms.size : 0;
            return {...m, similarity_score: score};
        })
        .sort((a,b) => b.similarity_score - a.similarity_score)
        .slice(0,10);

    renderGrid($('recommendations-grid'), results);

    history.push({
        selected_movie_id: currentMovie.id,
        selected_movie_title: currentMovie.title,
        recommended_movie_ids: results.map(m => m.id),
        created_at: new Date().toISOString()
    });

    saveNotebookData();
    renderHistory();
    showPage('recommendations');
}

function submitReview() {
    if (!currentMovie) return;

    const text = $('review-text').value.trim();
    const rating = Number($('rating').value);

    if (!text) {
        alert('Please write a review first.');
        return;
    }

    reviews.push({
        movie_id: currentMovie.id,
        movie_title: currentMovie.title,
        rating,
        review_text: text,
        created_at: new Date().toISOString()
    });

    $('review-text').value = '';
    saveNotebookData();
    renderReviewsForMovie(currentMovie.id);
    renderReviews();
    alert('Review submitted!');
}

root.addEventListener('click', event => {
    const nav = event.target.closest('.nav');
    if (nav) {
        const page = nav.dataset.page;
        showPage(page);

        if (page === 'favorites') renderFavorites();
        if (page === 'reviews') renderReviews();
        if (page === 'history') renderHistory();
        if (page === 'explore') renderGrid($('results'), data.movies);
        return;
    }

    const card = event.target.closest('[data-movie]');
    if (card) {
        openDetails(card.dataset.movie);
        return;
    }

    const action = event.target.closest('[data-action]')?.dataset.action;

    if (action === 'favorite') addFavorite();
    if (action === 'recommend') recommend();
    if (action === 'submit-review') submitReview();
});

$('search').addEventListener('input', event => {
    const query = event.target.value.toLowerCase().trim();

    const results = data.movies.filter(m =>
        m.title.toLowerCase().includes(query)
    ).slice(0,60);

    renderGrid($('results'), results);
    showPage('explore');
});

renderGrid($('popular'), data.movies.slice(0,18));
renderHistory();

})();
"""))
```


## Run the project

1. Install the dependencies listed above.

2. Download the TMDB 5000 dataset and place the two CSV files in `dataset/`.

3. Open the `.ipynb` file in Jupyter Notebook.

4. Execute all cells in order. The notebook creates local JSON files for favorites, reviews, and recommendation history when those features are used.
