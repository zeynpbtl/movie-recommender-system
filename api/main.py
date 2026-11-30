from __future__ import annotations

import __main__

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from src.collaborative_filtering import CollaborativeRecommender
from src.content_based import ContentBasedRecommender
from src.data_prep import (
    MODELS_DIR,
    PROCESSED_DIR,
    compute_bayesian_popularity,
    load_processed,
    load_onboarding,
)
from src.hybrid import HybridRecommender

# joblib kayıtlı modelleri "__main__.SınıfAdı" olarak arar, o yüzden tanıtıyoruz
__main__.CollaborativeRecommender = CollaborativeRecommender
__main__.ContentBasedRecommender = ContentBasedRecommender

# Ana hibrit model: Hibrit B (SVD, içerik, popülerlik)
HYBRID_WEIGHTS = (0.3, 0.1, 0.6)

# --- Açılışta BİR KEZ yükle, her istekte yeniden yükleme ---
movies, train, val, test, popular, mappings = load_processed()
all_ratings = pd.read_csv(PROCESSED_DIR / "ratings_clean.csv")  # bildiğimiz tüm geçmiş
popular_all = compute_bayesian_popularity(all_ratings, movies)

content_model = joblib.load(MODELS_DIR / "content_based_model.joblib")
collab_model = joblib.load(MODELS_DIR / "collaborative_model.joblib")
hybrid = HybridRecommender(
    collab_model, content_model, popular_all, all_ratings, weights=HYBRID_WEIGHTS
)
movies_by_id = movies.set_index("movieId")

app = FastAPI(title="Film Öneri Sistemi")


def describe(movie_ids):
    """movieId listesini {movieId, title, genres} sözlüklerine çevirir."""
    out = []
    for mid in movie_ids:
        row = movies_by_id.loc[mid]
        out.append({"movieId": int(mid), "title": row["title"], "genres": row["genres"]})
    return out


@app.get("/search")
def search(q: str = Query(..., min_length=1), limit: int = Query(20, ge=1, le=100)):
    """Film adında q geçenleri döndürür."""
    found = movies[movies["title"].str.contains(q, case=False, regex=False, na=False)]
    return describe(found["movieId"].head(limit))


@app.get("/similar")
def similar(movie_id: int, k: int = Query(10, ge=1, le=50)):
    """İçerik olarak benzer filmler ve benzerlik skorları."""
    result = content_model.get_similar_movies(movie_id, k)
    if not result:
        raise HTTPException(status_code=404, detail="Film bulunamadı")
    return result


@app.get("/recommend")
def recommend(
    user_id: int | None = None,
    movie_ids: str | None = None,
    k: int = Query(10, ge=1, le=50),
):
    """user_id verilirse hibrit öneri, movie_ids verilirse (örn. 1,260,296) içerik tabanlı öneri."""
    if user_id is not None:
        pairs = hybrid.recommend_with_scores(user_id, k)
        items = describe([m for m, _ in pairs])
        for item, (_, score) in zip(items, pairs):
            item["score"] = round(score, 4)
        return {
            "yontem": "popüler (soğuk başlangıç)" if user_id not in hybrid.history else "hibrit",
            "oneriler": items,
        }

    if movie_ids:
        try:
            selected = {int(x): 5.0 for x in movie_ids.split(",")}
        except ValueError:
            raise HTTPException(status_code=400, detail="movie_ids sayılardan oluşmalı: 1,260,296")
        return {
            "yontem": "içerik tabanlı (seçilen filmler)",
            "oneriler": content_model.recommend_for_new_user(selected, k),
        }

    raise HTTPException(status_code=400, detail="user_id veya movie_ids verin")
@app.get("/onboarding")
def onboarding():
    """Yeni kullanıcıya gösterilecek, tanınan filmler."""
    return describe(load_onboarding()["movieId"].astype(int))