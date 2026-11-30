from __future__ import annotations

from src.data_prep import build_seen_dict

from src.data_prep import build_seen_dict, filter_seen

class ContentAdapter:

    """İçerik modelini recommend(user_id, k) arkasina saklar."""

    def __init__(self, model, history_df):
        self.model = model
        self.history_df = history_df
        self.seen = build_seen_dict(history_df)
    
    def recommend(self, user_id, k=10):
        seen = self.seen.get(user_id, set())

        return self.model.recommend(
            user_id, 
            train_df = self.history_df, 
            k=k, 
            seen_movies = seen)

class CollaborativeAdapter:
    
    """ isbirlikci modeli ayni arayuzle sunar"""

    def __init__(self, model, history_df):
        self.model = model
        self.seen = build_seen_dict(history_df)

    def recommend(self, user_id, k=10):
        seen = self.seen.get(user_id, set())
        return self.model.recommend(user_id, k=k, seen_movies=seen)
    
class PopularityAdapter:
    """Herkese izlemediği en popüler filmleri önerir (kıyas modeli)."""

    def __init__(self, popular_df, history_df):
        self.popular_ids = popular_df["movieId"].astype(int).tolist()
        self.seen = build_seen_dict(history_df)

    def recommend(self, user_id, k=10):
        seen = self.seen.get(user_id, set())
        return filter_seen(self.popular_ids, seen, k)
