from __future__ import annotations

import joblib
import pandas as pd
from surprise import SVD

# SİLME: joblib'in modelleri yükleyebilmesi için gerekli
from src.collaborative_filtering import CollaborativeRecommender
from src.content_based import ContentBasedRecommender  # noqa: F401
from src.data_prep import MODELS_DIR, ROOT, load_processed, precision_recall_ndcg_at_k
from src.hybrid import HybridRecommender

K = 10


def main():
    movies, train, val, test, popular, mappings = load_processed()

    # SVD'yi SADECE train ile eğit (val'i görmesin)
    collab = CollaborativeRecommender(
        algo=SVD(n_factors=20, reg_all=0.05, random_state=42), model_name="SVD"
    ).fit(train, movies, popular)
    content = joblib.load(MODELS_DIR / "content_based_model.joblib")

    hybrid = HybridRecommender(collab, content, popular, history_df=train)
    users = val[val["rating"] >= 4.0]["userId"].unique()

    grid = [(a / 10, b / 10, (10 - a - b) / 10) for a in range(11) for b in range(11 - a)]
    rows = []
    for w in grid:
        hybrid.weights = w
        recs = {int(u): hybrid.recommend(int(u), K) for u in users}
        m = precision_recall_ndcg_at_k(recs, val, k=K)
        rows.append({"w_svd": w[0], "w_icerik": w[1], "w_populerlik": w[2],
                     "Precision@10": m["Precision@10"], "Recall@10": m["Recall@10"],
                     "NDCG@10": m["NDCG@10"]})

    table = pd.DataFrame(rows).sort_values("NDCG@10", ascending=False).reset_index(drop=True)
    table.to_csv(ROOT / "reports" / "hybrid_weight_search.csv", index=False)
    print("En iyi 8 ağırlık (validation, NDCG@10'a göre):")
    print(table.head(8).to_string(index=False))
    print("\nTek model satırları:")
    print(table[table[["w_svd", "w_icerik", "w_populerlik"]].max(axis=1) == 1.0].to_string(index=False))


if __name__ == "__main__":
    main()