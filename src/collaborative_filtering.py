from __future__ import annotations

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from surprise import KNNBasic, SVD

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep import (
    MODELS_DIR,
    build_seen_dict,
    build_user_item_matrix,
    evaluate_rating_predictions,
    filter_seen,
    load_processed,
    precision_recall_ndcg_at_k,
    to_surprise_testset,
    to_surprise_trainset,
)

REPORTS_DIR = ROOT / "reports"


class CollaborativeRecommender:
    def __init__(self, algo=None, model_name: str = "SVD", params: dict | None = None):
        self.model_name = model_name
        self.params = params or {}
        self.algo = algo if algo is not None else SVD(n_factors=50, reg_all=0.05, random_state=42)
        self.movies_df: pd.DataFrame | None = None
        self.popular_df: pd.DataFrame | None = None
        self.movie_ids: list[int] = []
        self.movie_id_to_row: dict[int, int] = {}
        self.known_users: set[int] = set()

    def fit(self, train_df: pd.DataFrame, movies_df: pd.DataFrame, popular_df: pd.DataFrame):
        self.movies_df = movies_df.reset_index(drop=True).copy()
        self.popular_df = popular_df.copy()
        self.movie_ids = self.movies_df["movieId"].astype(int).tolist()
        self.movie_id_to_row = {mid: idx for idx, mid in enumerate(self.movie_ids)}
        self.known_users = set(train_df["userId"].astype(int).unique())
        trainset = to_surprise_trainset(train_df)
        self.algo.fit(trainset)
        return self

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        est = float(self.algo.predict(int(user_id), int(movie_id)).est)
        return float(np.clip(est, 0.5, 5.0))

    def evaluate_ratings(self, eval_df: pd.DataFrame) -> dict:
        testset = to_surprise_testset(eval_df)
        predictions = self.algo.test(testset)
        y_true = [pred.r_ui for pred in predictions]
        y_pred = [pred.est for pred in predictions]
        return evaluate_rating_predictions(y_true, y_pred)

    def score_all_movies(self, user_id: int) -> np.ndarray:
        n_movies = len(self.movie_ids)
        uid = int(user_id)
        if uid not in self.known_users:
            return np.zeros(n_movies, dtype=np.float32)
        preds = np.array([self.algo.predict(uid, mid).est for mid in self.movie_ids], dtype=np.float32)
        preds = np.clip(preds, 0.5, 5.0)
        return ((preds - 0.5) / 4.5).astype(np.float32)

    def _get_trainset_seen(self, user_id: int) -> set[int]:
        trainset = getattr(self.algo, "trainset", None)
        if trainset is None:
            return set()
        try:
            inner_uid = trainset.to_inner_uid(int(user_id))
            return {int(trainset.to_raw_iid(i)) for (i, _) in trainset.ur[inner_uid]}
        except ValueError:
            return set()

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        seen_movies: set[int] | None = None,
        train_df: pd.DataFrame | None = None,
    ) -> list[int]:
        uid = int(user_id)
        if seen_movies is not None:
            seen = seen_movies
        elif train_df is not None:
            seen = set(train_df[train_df["userId"] == uid]["movieId"].astype(int))
        else:
            seen = self._get_trainset_seen(uid)

        if uid not in self.known_users:
            fallback_ids = self.popular_df["movieId"].astype(int).tolist()
            return filter_seen(fallback_ids, seen, k)

        scores = self.score_all_movies(uid)
        ranked_rows = np.argsort(scores)[::-1]
        ranked_movie_ids = [self.movie_ids[int(r)] for r in ranked_rows]
        return filter_seen(ranked_movie_ids, seen, k)

    def save(self, path: Path = MODELS_DIR / "collaborative_model.joblib") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path = MODELS_DIR / "collaborative_model.joblib") -> "CollaborativeRecommender":
        return joblib.load(path)


def _evaluate_ranking(model: CollaborativeRecommender, eval_df: pd.DataFrame, seen_dict: dict[int, set], k: int = 10) -> dict:
    eval_users = eval_df[eval_df["rating"] >= 4.0]["userId"].unique()
    recs = {int(uid): model.recommend(int(uid), k=k, seen_movies=seen_dict.get(int(uid), set())) for uid in eval_users}
    return precision_recall_ndcg_at_k(recs, eval_df, k=k)


def run_experiments_and_save() -> None:
    movies, train, val, test, popular, mappings = load_processed()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    user_item_matrix = build_user_item_matrix(train, mappings)
    n_users, n_movies = user_item_matrix.shape
    sparsity = 1.0 - (user_item_matrix.nnz / (n_users * n_movies))
    print("=== 1. KULLANICI–FİLM PUAN MATRİSİ (TRAIN) ===")
    print(f"Boyut: {n_users} kullanıcı x {n_movies} film | Dolu hücre: {user_item_matrix.nnz} | Seyreklik: %{sparsity * 100:.2f}")

    candidates = []
    for k in [10, 20, 40, 60]:
        candidates.append(("Item-based kNN", f"k={k}, sim=cosine", {"k": k, "user_based": False},
                           lambda k=k: KNNBasic(k=k, sim_options={"name": "cosine", "user_based": False}, verbose=False)))
    for k in [20, 40]:
        candidates.append(("User-based kNN", f"k={k}, sim=cosine", {"k": k, "user_based": True},
                           lambda k=k: KNNBasic(k=k, sim_options={"name": "cosine", "user_based": True}, verbose=False)))
    for n_factors in [20, 50, 100]:
        for reg_all in [0.02, 0.05, 0.1]:
            candidates.append(("SVD", f"n_factors={n_factors}, reg_all={reg_all}", {"n_factors": n_factors, "reg_all": reg_all},
                               lambda nf=n_factors, reg=reg_all: SVD(n_factors=nf, reg_all=reg, random_state=42)))

    val_rows = []
    best_by_family = {}
    for model_name, param_str, param_dict, builder in candidates:
        rec = CollaborativeRecommender(algo=builder(), model_name=model_name, params=param_dict).fit(train, movies, popular)
        metrics = rec.evaluate_ratings(val)
        val_rows.append({"Model": model_name, "Parametre": param_str, "Val_RMSE": metrics["RMSE"], "Val_MAE": metrics["MAE"]})
        if model_name not in best_by_family or metrics["RMSE"] < best_by_family[model_name][0]:
            best_by_family[model_name] = (metrics["RMSE"], param_str, param_dict, builder)

    val_df = pd.DataFrame(val_rows).sort_values("Val_RMSE").reset_index(drop=True)
    val_df.to_csv(REPORTS_DIR / "cf_val_experiments.csv", index=False)
    print("\n=== 2. VALIDATION PARAMETRE DENEMELERİ (Düşük RMSE/MAE daha iyi) ===")
    print(val_df.to_string(index=False))

    train_val = pd.concat([train, val], ignore_index=True)
    seen_test = build_seen_dict(train, val)
    test_rows = []
    best_overall_model = None
    best_overall_rmse = float("inf")

    for family in ["Item-based kNN", "User-based kNN", "SVD"]:
        _, param_str, param_dict, builder = best_by_family[family]
        final_model = CollaborativeRecommender(algo=builder(), model_name=family, params=param_dict).fit(train_val, movies, popular)
        rating_metrics = final_model.evaluate_ratings(test)
        ranking_metrics = _evaluate_ranking(final_model, test, seen_test, k=10)
        test_rows.append({
            "Model": family,
            "En_Iyi_Parametre": param_str,
            "Test_RMSE": rating_metrics["RMSE"],
            "Test_MAE": rating_metrics["MAE"],
            "Precision@10": ranking_metrics["Precision@10"],
            "Recall@10": ranking_metrics["Recall@10"],
            "NDCG@10": ranking_metrics["NDCG@10"],
        })
        if rating_metrics["RMSE"] < best_overall_rmse:
            best_overall_rmse = rating_metrics["RMSE"]
            best_overall_model = final_model

    test_df = pd.DataFrame(test_rows).sort_values("Test_RMSE").reset_index(drop=True)
    test_df.to_csv(REPORTS_DIR / "cf_test_results.csv", index=False)
    print("\n=== 3. FINAL TEST SONUÇLARI (Train + Val -> Test) ===")
    print(test_df.to_string(index=False))

    best_overall_model.save(MODELS_DIR / "collaborative_model.joblib")
    print(f"\nEn iyi model ({best_overall_model.model_name}) kaydedildi: models/collaborative_model.joblib")

    sample_uid = int(train_val["userId"].iloc[0])
    sample_recs = best_overall_model.recommend(sample_uid, k=5, seen_movies=seen_test.get(sample_uid, set()))
    title_map = dict(zip(movies["movieId"].astype(int), movies["title"]))
    print(f"\nÖrnek Top-5 Öneri (userId={sample_uid}):")
    for rank, mid in enumerate(sample_recs, start=1):
        pred = best_overall_model.predict_rating(sample_uid, mid)
        print(f"  {rank}. {title_map.get(mid, mid)} (Tahmin: {pred:.2f})")


if __name__ == "__main__":
    run_experiments_and_save()
