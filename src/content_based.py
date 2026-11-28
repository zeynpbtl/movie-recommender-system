from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
    
from src.data_prep import (
    MODELS_DIR,
    PROCESSED_DIR,
    build_seen_dict,
    filter_seen,
    load_processed,
    precision_recall_ndcg_at_k,
)


class ContentBasedRecommender:
    """
    Ağırlıklı çok-alanlı TF-IDF + Kosinüs Benzerliği tabanlı içerik öneri modeli.
    Kişi 3'ün API uçları (/similar, /recommend) ve hibrit skor birleştirme ile uyumludur.
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
    ):
        self.weights = weights or {
            "clean_genres": 0.55,
            "clean_tags": 0.30,
            "decade_token": 0.15,
            "tmdb_text": 0.40,  # Opsiyonel TMDB özeti varsa devreye girer
        }
        self.vectorizers: dict[str, TfidfVectorizer] = {}
        self.sim_matrix: np.ndarray | None = None
        self.movies_df: pd.DataFrame | None = None
        self.popular_df: pd.DataFrame | None = None
        self.movie_id_to_row: dict[int, int] = {}
        self.row_to_movie_id: dict[int, int] = {}

    def fit(self, movies_df: pd.DataFrame, popular_df: pd.DataFrame) -> "ContentBasedRecommender":
        self.movies_df = movies_df.reset_index(drop=True).copy()
        self.popular_df = popular_df.copy()

        # Opsiyonel TMDB özet/yönetmen/oyuncu dosyası varsa otomatik birleştir
        tmdb_path = PROCESSED_DIR / "tmdb_metadata.csv"
        if tmdb_path.exists():
            tmdb_df = pd.read_csv(tmdb_path)[["movieId", "tmdb_text"]]
            self.movies_df = self.movies_df.merge(tmdb_df, on="movieId", how="left")
            self.movies_df["tmdb_text"] = self.movies_df["tmdb_text"].fillna("")
            active_cols = ["clean_genres", "clean_tags", "decade_token", "tmdb_text"]
        else:
            active_cols = ["clean_genres", "clean_tags", "decade_token"]

        self.movie_id_to_row = {
            int(mid): idx for idx, mid in enumerate(self.movies_df["movieId"])
        }
        self.row_to_movie_id = {idx: mid for mid, idx in self.movie_id_to_row.items()}

        weighted_blocks = []
        for col in active_cols:
            w = self.weights.get(col, 0.0)
            if w <= 0:
                continue

            vec = TfidfVectorizer(
                token_pattern=r"(?u)\b\w+\b",
                min_df=2 if col != "decade_token" else 1,
                stop_words="english" if col == "tmdb_text" else None,
            )
            tfidf_mat = vec.fit_transform(self.movies_df[col].fillna(""))
            self.vectorizers[col] = vec
            # L2-normalize TF-IDF bloklarını sqrt(w) ile ölçeklemek kosinüs benzerliğinde
            # doğrudan ağırlıklı toplamı verir
            weighted_blocks.append(tfidf_mat * np.sqrt(w))

        combined_matrix = hstack(weighted_blocks).tocsr()
        combined_matrix = normalize(combined_matrix, norm="l2", axis=1)

        # 9742 x 9742 float32 benzerlik matrisi (~380 MB, milisaniyede sorgu)
        self.sim_matrix = cosine_similarity(combined_matrix, dense_output=True).astype(np.float32)
        return self

    def get_similar_movies(self, movie_id: int, k: int = 10) -> list[dict]:
        """API /similar?movie_id=..&k=.. ucu için en benzer K filmi döndürür."""
        if movie_id not in self.movie_id_to_row:
            return []

        row_idx = self.movie_id_to_row[movie_id]
        sims = self.sim_matrix[row_idx]

        # Kendisini hariç tutarak en yüksek skorlu K filmi seç
        top_rows = np.argsort(sims)[::-1]
        results = []
        for r in top_rows:
            if r == row_idx:
                continue
            mid = self.row_to_movie_id[int(r)]
            row_data = self.movies_df.iloc[int(r)]
            results.append(
                {
                    "movieId": mid,
                    "title": row_data["title"],
                    "genres": row_data["genres"],
                    "score": round(float(sims[r]), 4),
                }
            )
            if len(results) == k:
                break
        return results

    def score_all_movies_from_history(
        self, user_history: pd.DataFrame, min_like_rating: float = 4.0
    ) -> np.ndarray:
        """
        Kullanıcının geçmiş puanlarından tüm katalog için [0, 1] aralığında
        içerik uygunluk skoru üretir (Hibrit model bu vektörü doğrudan kullanabilir).
        """
        n_movies = len(self.movies_df)
        if user_history.empty:
            return np.zeros(n_movies, dtype=np.float32)

        liked = user_history[user_history["rating"] >= min_like_rating]
        if liked.empty:
            # Hiç >=4.0 oyu yoksa kullanıcının kendi ortalamasının üstündekileri al
            liked = user_history[user_history["rating"] >= user_history["rating"].mean()]

        valid_rows = []
        weights = []
        for _, row in liked.iterrows():
            mid = int(row["movieId"])
            if mid in self.movie_id_to_row:
                valid_rows.append(self.movie_id_to_row[mid])
                # 5.0 verilen filme 4.0 verilenden daha yüksek profil ağırlığı ver
                weights.append(float(row["rating"]) - 2.0)

        if not valid_rows:
            return np.zeros(n_movies, dtype=np.float32)

        w_arr = np.array(weights, dtype=np.float32)
        w_arr = np.maximum(w_arr, 0.1)
        user_sim_scores = np.average(self.sim_matrix[valid_rows], axis=0, weights=w_arr)

        max_val = float(user_sim_scores.max())
        if max_val > 0:
            user_sim_scores = user_sim_scores / max_val
        return user_sim_scores.astype(np.float32)

    def recommend(
        self,
        user_id: int,
        train_df: pd.DataFrame,
        k: int = 10,
        seen_movies: set[int] | None = None,
    ) -> list[int]:
        """
        Ortak imza: recommend(user_id, k) -> İzlenmemiş en iyi K movieId listesi.
        Soğuk başlangıç kullanıcısıysa Bayesian popüler filmlere düşer.
        """
        user_hist = train_df[train_df["userId"] == user_id]
        seen = seen_movies if seen_movies is not None else set(user_hist["movieId"].astype(int))

        if user_hist.empty:
            fallback_ids = self.popular_df["movieId"].astype(int).tolist()
            return filter_seen(fallback_ids, seen, k)

        scores = self.score_all_movies_from_history(user_hist)
        if float(scores.max()) == 0.0:
            fallback_ids = self.popular_df["movieId"].astype(int).tolist()
            return filter_seen(fallback_ids, seen, k)

        ranked_rows = np.argsort(scores)[::-1]
        ranked_movie_ids = [self.row_to_movie_id[int(r)] for r in ranked_rows]
        return filter_seen(ranked_movie_ids, seen, k)

    def recommend_for_new_user(self, selected_ratings: dict[int, float], k: int = 10) -> list[dict]:
        """
        Arayüz onboarding ekranı için: Yeni kullanıcının seçtiği 3-5 filme göre
        içerik tabanlı öneri listesi döndürür.
        """
        if not selected_ratings:
            top_pop = self.popular_df.head(k)
            return top_pop[["movieId", "title", "genres", "weighted_rating"]].to_dict("records")

        pseudo_hist = pd.DataFrame(
            [{"movieId": int(m), "rating": float(r)} for m, r in selected_ratings.items()]
        )
        seen = set(int(m) for m in selected_ratings.keys())
        scores = self.score_all_movies_from_history(pseudo_hist, min_like_rating=3.5)

        ranked_rows = np.argsort(scores)[::-1]
        ranked_ids = [self.row_to_movie_id[int(r)] for r in ranked_rows]
        rec_ids = filter_seen(ranked_ids, seen, k)

        results = []
        for mid in rec_ids:
            r_idx = self.movie_id_to_row[mid]
            row_data = self.movies_df.iloc[r_idx]
            results.append(
                {
                    "movieId": mid,
                    "title": row_data["title"],
                    "genres": row_data["genres"],
                    "score": round(float(scores[r_idx]), 4),
                }
            )
        return results

    def save(self, path: Path = MODELS_DIR / "content_based_model.joblib") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path = MODELS_DIR / "content_based_model.joblib") -> "ContentBasedRecommender":
        return joblib.load(path)


def evaluate_and_save():
    movies, train, val, test, popular, _ = load_processed()

    model = ContentBasedRecommender().fit(movies, popular)
    model.save()
    print("Model kaydedildi: models/content_based_model.joblib")

    # 1. Örnek /similar testi: Toy Story (movieId=1)
    print("\nÖrnek Benzerlik (/similar -> Toy Story (1995)):")
    for item in model.get_similar_movies(movie_id=1, k=5):
        print(f"  - {item['title']} | Tür: {item['genres']} | Skor: {item['score']}")

    # 2. Validation seti üzerinde Top-10 sıralama metrikleri (sadece train'de görülenler filtrelenir)
    seen_val = build_seen_dict(train)
    val_users = val[val["rating"] >= 4.0]["userId"].unique()
    val_recs = {
        int(uid): model.recommend(int(uid), train, k=10, seen_movies=seen_val.get(int(uid), set()))
        for uid in val_users
    }
    val_metrics = precision_recall_ndcg_at_k(val_recs, val, k=10)
    print("\nValidation Sonuçları (Content-Based):", val_metrics)


if __name__ == "__main__":
    evaluate_and_save()