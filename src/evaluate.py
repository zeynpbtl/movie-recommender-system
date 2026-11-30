from __future__ import annotations
from src.hybrid import HybridRecommender

import time

import joblib
import pandas as pd

# Aşağıdaki iki import "kullanılmıyor" gibi görünür ama SİLME:
# joblib modelleri yüklerken bu sınıfların görünür olması gerekiyor.
from src.collaborative_filtering import CollaborativeRecommender  # noqa: F401
from src.content_based import ContentBasedRecommender  # noqa: F401
from src.adapters import CollaborativeAdapter, ContentAdapter, PopularityAdapter
from src.data_prep import (
    MODELS_DIR,
    ROOT,
    compute_bayesian_popularity,
    load_processed,
    precision_recall_ndcg_at_k,
)

K = 10


def evaluate_model(adapter, test_df, k=K):
    """Bir modeli test setinde ölçer, Precision/Recall/NDCG sözlüğü döndürür."""
    users = test_df[test_df["rating"] >= 4.0]["userId"].unique()
    recs = {int(u): adapter.recommend(int(u), k) for u in users}
    metrics = precision_recall_ndcg_at_k(recs, test_df, k=k)
    # Tüm kullanıcılara toplamda kaç farklı film önerildi?
    metrics["Farklı_film"] = len({m for r in recs.values() for m in r})
    return metrics


def main():
    movies, train, val, test, popular, mappings = load_processed()
    history = pd.concat([train, val], ignore_index=True)   # train + val

    # Popülerlik: kıyas modeli de train+val'i görsün
    popular_all = compute_bayesian_popularity(history, movies)

    content_model = joblib.load(MODELS_DIR / "content_based_model.joblib")
    collab_model = joblib.load(MODELS_DIR / "collaborative_model.joblib")

    adapters = {
        "Popülerlik (kıyas)": PopularityAdapter(popular_all, history),
        "İçerik tabanlı": ContentAdapter(content_model, history),
        "İşbirlikçi (SVD)": CollaborativeAdapter(collab_model, history),
        "Hibrit A (0/0.2/0.8)": HybridRecommender(
            collab_model, content_model, popular_all, history,
            weights=(0.0, 0.2, 0.8)),
        "Hibrit B (0.3/0.1/0.6)": HybridRecommender(
            collab_model, content_model, popular_all, history,
            weights=(0.3, 0.1, 0.6)),
    }

    rows = []
    for name, adapter in adapters.items():
        start = time.time()
        metrics = evaluate_model(adapter, test)
        print(f"{name} bitti ({time.time() - start:.0f} sn)")
        rows.append({"Model": name, **metrics})

    table = pd.DataFrame(rows)
    print("\n=== TEST SONUÇLARI (K=10) ===")
    print(table.to_string(index=False))

    out = ROOT / "reports" / "model_comparison.csv"
    table.to_csv(out, index=False)
    print(f"\nKaydedildi: {out}")


if __name__ == "__main__":
    main()