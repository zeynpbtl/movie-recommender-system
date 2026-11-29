from __future__ import annotations

from src.data_prep import build_seen_dict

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
    

