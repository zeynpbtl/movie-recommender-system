from __future__ import annotations

import numpy as np

from src.data_prep import build_seen_dict, filter_seen


class HybridRecommender:
    """SVD + içerik + popülerlik skorlarını ağırlıklı toplar."""

    def __init__(self, collab_model, content_model, popular_df, history_df,
                 weights=(1 / 3, 1 / 3, 1 / 3)):
        self.collab = collab_model
        self.content = content_model
        self.movie_ids = collab_model.movie_ids
        self.weights = weights

        # İki modelin film sırası aynı olmalı, yoksa skorlar karışır
        if list(content_model.movies_df["movieId"]) != list(self.movie_ids):
            raise ValueError("İki modelin film sırası farklı!")

        self.history = {u: g for u, g in history_df.groupby("userId")}
        self.empty = history_df.iloc[0:0]
        self.seen = build_seen_dict(history_df)
        self.popular_ids = popular_df["movieId"].astype(int).tolist()

        # Popülerlik skoru: weighted_rating'i 0-1'e ölçekle (min-max)
        wr = popular_df.set_index("movieId")["weighted_rating"].reindex(self.movie_ids)
        self.pop_scores = ((wr - wr.min()) / (wr.max() - wr.min())).fillna(0).to_numpy(dtype=np.float32)

        self._cache = {}   # kullanıcı başına skorları bir kez hesapla

    def _components(self, user_id):
        if user_id not in self._cache:
            collab = self.collab.score_all_movies(user_id)
            content = self.content.score_all_movies_from_history(
                self.history.get(user_id, self.empty)
            )
            self._cache[user_id] = (collab, content)
        return self._cache[user_id]

    def recommend(self, user_id, k=10):
        seen = self.seen.get(user_id, set())
        if user_id not in self.history:               # soğuk başlangıç
            return filter_seen(self.popular_ids, seen, k)

        collab, content = self._components(user_id)
        w1, w2, w3 = self.weights
        scores = w1 * collab + w2 * content + w3 * self.pop_scores
        ranked = np.argsort(scores)[::-1]
        ranked_ids = [self.movie_ids[int(i)] for i in ranked]
        return filter_seen(ranked_ids, seen, k)
    
    def recommend_with_scores(self, user_id, k=10):
        """(movieId, skor) çiftleri döndürür. API için."""
        seen = self.seen.get(user_id, set())
        row = {m: i for i, m in enumerate(self.movie_ids)}

        if user_id not in self.history:               # soğuk başlangıç
            ids = filter_seen(self.popular_ids, seen, k)
            return [(m, float(self.pop_scores[row[m]])) for m in ids if m in row]

        collab, content = self._components(user_id)
        w1, w2, w3 = self.weights
        scores = w1 * collab + w2 * content + w3 * self.pop_scores
        out = []
        for i in np.argsort(scores)[::-1]:
            movie_id = self.movie_ids[int(i)]
            if movie_id in seen:
                continue
            out.append((movie_id, float(scores[int(i)])))
            if len(out) == k:
                break
        return out