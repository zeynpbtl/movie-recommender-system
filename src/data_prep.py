
"""
Film Öneri Sistemi - Ortak veri hazırlama, yardımcı ve değerlendirme modülü (Kişi 1).
 
Konum: <proje_kökü>/src/data_prep.py
Çalıştırma: python src/data_prep.py   (herhangi bir klasörden)
 
Üretilen dosyalar (data/processed):
    movies_clean.csv     movieId, title, genres, year, decade_token, clean_genres, clean_tags
    ratings_clean.csv    userId, movieId, rating, timestamp
    train_ratings.csv / val_ratings.csv / test_ratings.csv   (kullanıcı başına kronolojik)
    popular_movies.csv   Bayesian weighted rating'e göre sıralı (cold start)
    onboarding_movies.csv  Her türden tanınan (çok oylanmış) filmler (arayüz başlangıç ekranı)
    id_mappings.json
 
Ortak sözleşme (tüm modeller için):
    1. Öneri listelerinden kullanıcının train (+val) filmleri çıkarılır -> filter_seen()
    2. Metrikler aynı kullanıcı kümesi üzerinde hesaplanır; önerisi olmayan kullanıcı 0 sayılır.
    3. "Relevant" = test setinde rating >= 4.0
    4. Rating tahminleri 0.5-5.0 aralığına kırpılır.
"""
from __future__ import annotations
 
import json
from pathlib import Path
 
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error
 
# Proje kök dizinini sabitler (hangi klasörden çalıştırılırsa çalıştırılsın kırılmaz)
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
 
TEXT_COLS = ["clean_genres", "clean_tags", "decade_token"]
RELEVANCE_THRESHOLD = 4.0
 
 
# ----------------------------------------------------------------------------
# 1. Train / Val / Test ayrımı
# ----------------------------------------------------------------------------
def temporal_train_val_test_split(
    ratings: pd.DataFrame, val_ratio: float = 0.1, test_ratio: float = 0.1
):
    """
    Her kullanıcının oylarını zamana göre sıralar ve kronolojik olarak
    Train (%80) / Val (%10) / Test (%10) böler. Çok az oyu olan kullanıcılar
    (<3) tamamen train'e gider. Vektörize çalışır (döngü yok).
    """
    r = ratings.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)
    g = r.groupby("userId", sort=False)
    pos = g.cumcount().to_numpy()
    n = g["rating"].transform("size").to_numpy()
 
    n_test = np.maximum(1, np.round(n * test_ratio)).astype(int)
    n_val = np.maximum(1, np.round(n * val_ratio)).astype(int)
    small = n < 3
 
    train_end = np.where(small, n, n - n_val - n_test)
    val_end = np.where(small, n, n - n_test)
 
    train = r[pos < train_end].reset_index(drop=True)
    val = r[(pos >= train_end) & (pos < val_end)].reset_index(drop=True)
    test = r[pos >= val_end].reset_index(drop=True)
    return train, val, test
 
 
def check_split(train, val, test, ratings) -> None:
    """Ayrımın doğruluğunu kanıtlar (rapora koyulabilir)."""
    assert len(train) + len(val) + len(test) == len(ratings), "Satır sayıları tutmuyor"
 
    def key(d):
        return set(zip(d["userId"], d["movieId"]))
 
    assert not (key(train) & key(val)), "Train-Val çakışması"
    assert not (key(train) & key(test)), "Train-Test çakışması"
    assert not (key(val) & key(test)), "Val-Test çakışması"
 
    def chronological(a, b, name):
        j = pd.concat(
            [a.groupby("userId")["timestamp"].max(), b.groupby("userId")["timestamp"].min()],
            axis=1, keys=["a_max", "b_min"],
        ).dropna()
        assert (j["a_max"] <= j["b_min"]).all(), f"{name} kronolojik değil"
 
    chronological(train, val, "Train->Val")
    chronological(val, test, "Val->Test")
 
    print("Split kontrolü: OK")
    print(f"  Val'de train'de olmayan film oranı : {(~val.movieId.isin(train.movieId)).mean():.4f}")
    print(f"  Test'te train'de olmayan film oranı: {(~test.movieId.isin(train.movieId)).mean():.4f}")
    print(f"  Test'te train'de olmayan kullanıcı : {(~test.userId.isin(train.userId)).mean():.4f}")
 
 
# ----------------------------------------------------------------------------
# 2. Film içerik özellikleri
# ----------------------------------------------------------------------------
def remove_held_out_tags(tags: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """
    Kullanıcı bir filmi etiketlediyse izlemiştir. Val/test'teki (user, movie)
    çiftlerine ait etiketleri çıkararak içerik özelliklerine sızıntıyı önler.
    """
    held = pd.concat([val_df, test_df])[["userId", "movieId"]]
    held_idx = pd.MultiIndex.from_frame(held)
    tag_idx = pd.MultiIndex.from_frame(tags[["userId", "movieId"]])
    return tags[~tag_idx.isin(held_idx)].copy()
 
 
def clean_movies_and_tags(movies: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    """
    - Yıl (başlık sonundan) ve onyıl tokenı
    - Türler: tire kaldırılır (Film-Noir -> filmnoir, Sci-Fi -> scifi), küçük harf
    - Etiketler: noktalama temizlenir, çok kelimeli etiketler tek token olur
      ("dark comedy" -> "dark_comedy")
    """
    df = movies.copy()
 
    df["year"] = pd.to_numeric(
        df["title"].str.extract(r"\((\d{4})\)\s*$")[0], errors="coerce"
    ).astype("Int64")
    df["decade_token"] = df["year"].apply(
        lambda y: f"decade_{(int(y) // 10) * 10}s" if pd.notna(y) else ""
    )
 
    df["clean_genres"] = (
        df["genres"]
        .replace("(no genres listed)", "")
        .str.replace("-", "", regex=False)
        .str.replace("|", " ", regex=False)
        .str.lower()
        .str.strip()
    )
 
    t = tags.dropna(subset=["tag"]).copy()
    t["tag"] = (
        t["tag"].astype(str).str.lower()
        .str.replace(r"[^\w\s]", "", regex=True)   # sci-fi -> scifi (türlerle tutarlı)
        .str.strip()
        .str.replace(r"\s+", "_", regex=True)       # dark comedy -> dark_comedy
    )
    t = t[t["tag"] != ""]
 
    movie_tags = (
        t.groupby("movieId")["tag"]
        .apply(lambda x: " ".join(x.unique()))
        .reset_index()
        .rename(columns={"tag": "clean_tags"})
    )
 
    df = df.merge(movie_tags, on="movieId", how="left")
    df["clean_tags"] = df["clean_tags"].fillna("")
    return df
 
 
# ----------------------------------------------------------------------------
# 3. Cold start: popülerlik ve onboarding listeleri
# ----------------------------------------------------------------------------
def compute_bayesian_popularity(
    train_ratings: pd.DataFrame, movies_df: pd.DataFrame, quantile_m: float = 0.80
) -> pd.DataFrame:
    """Sadece train üzerinden IMDb tarzı ağırlıklı puan: WR = v/(v+m)*R + m/(v+m)*C"""
    stats = (
        train_ratings.groupby("movieId")["rating"]
        .agg(vote_count="count", vote_average="mean")
        .reset_index()
    )
    C = train_ratings["rating"].mean()
    m = stats["vote_count"].quantile(quantile_m)
 
    v = stats["vote_count"]
    stats["weighted_rating"] = (v / (v + m)) * stats["vote_average"] + (m / (v + m)) * C
 
    return (
        movies_df[["movieId", "title", "genres", "year"]]
        .merge(stats, on="movieId", how="inner")
        .sort_values("weighted_rating", ascending=False)
        .reset_index(drop=True)
    )
 
 
def build_onboarding_list(popular_df: pd.DataFrame, per_genre: int = 3, min_votes: int = 20) -> pd.DataFrame:
    """
    Arayüzde 'başlamak için film seç' ekranı: her türden kullanıcının TANIYACAĞI
    (en çok oylanan) filmler. Weighted rating değil vote_count ile sıralanır.
    """
    d = popular_df[popular_df["vote_count"] >= min_votes].copy()
    d["genre"] = d["genres"].str.split("|")
    d = d.explode("genre")
    d = d[d["genre"] != "(no genres listed)"]
    top = (
        d.sort_values("vote_count", ascending=False)
        .groupby("genre", sort=True)
        .head(per_genre)
    )
    out = (
        top.drop_duplicates("movieId")
        .drop(columns="genre")
        .sort_values("vote_count", ascending=False)
        .reset_index(drop=True)
    )
    return out
 
 
# ----------------------------------------------------------------------------
# 4. ID eşleme ve matris yardımcıları
# ----------------------------------------------------------------------------
def create_id_mappings(ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    """Kişi 2 (matris) ve Kişi 3 (API) için tutarlı indeks eşlemeleri."""
    users = sorted(ratings["userId"].unique().tolist())
    mov = sorted(movies["movieId"].unique().tolist())
    return {
        "user2idx": {int(u): i for i, u in enumerate(users)},
        "idx2user": {i: int(u) for i, u in enumerate(users)},
        "movie2idx": {int(m): i for i, m in enumerate(mov)},
        "idx2movie": {i: int(m) for i, m in enumerate(mov)},
    }
 
 
def save_mappings(mappings: dict, path: Path) -> None:
    # JSON anahtarları string olmak zorunda; yüklerken int'e geri çevrilir.
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: {str(a): b for a, b in v.items()} for k, v in mappings.items()}, f)
 
 
def load_mappings(path: Path) -> dict:
    """Anahtarlar tekrar int olarak döner: mappings['movie2idx'][318] -> indeks"""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: {int(a): int(b) for a, b in v.items()} for k, v in raw.items()}
 
 
def build_user_item_matrix(ratings_df: pd.DataFrame, mappings: dict) -> csr_matrix:
    """Kullanıcı-film sparse matrisi (satır: user_idx, sütun: movie_idx)."""
    rows = ratings_df["userId"].map(mappings["user2idx"]).to_numpy()
    cols = ratings_df["movieId"].map(mappings["movie2idx"]).to_numpy()
    vals = ratings_df["rating"].astype(np.float32).to_numpy()
    shape = (len(mappings["user2idx"]), len(mappings["movie2idx"]))
    return csr_matrix((vals, (rows, cols)), shape=shape)
 
 
def ratings_dict_to_vector(user_ratings: dict[int, float], mappings: dict) -> csr_matrix:
    """
    YENİ KULLANICI yolu (demo/API): {movieId: rating} -> 1 x n_movies sparse vektör.
    Bilinmeyen movieId'ler atlanır.
    """
    m = mappings["movie2idx"]
    pairs = [(m[int(mid)], float(r)) for mid, r in user_ratings.items() if int(mid) in m]
    cols = [c for c, _ in pairs]
    vals = [v for _, v in pairs]
    return csr_matrix((vals, ([0] * len(cols), cols)), shape=(1, len(m)), dtype=np.float32)
 
 
# ----------------------------------------------------------------------------
# 5. Surprise yardımcıları (Kişi 2)
# ----------------------------------------------------------------------------
def load_surprise_dataset(ratings_df: pd.DataFrame):
    from surprise import Dataset, Reader  # type: ignore
 
    reader = Reader(rating_scale=(0.5, 5.0))
    return Dataset.load_from_df(ratings_df[["userId", "movieId", "rating"]], reader)
 
 
def to_surprise_trainset(train_df: pd.DataFrame):
    return load_surprise_dataset(train_df).build_full_trainset()
 
 
def to_surprise_testset(df: pd.DataFrame) -> list[tuple]:
    """algo.test(testset) için (uid, iid, rating) listesi."""
    return list(df[["userId", "movieId", "rating"]].itertuples(index=False, name=None))
 
 
# ----------------------------------------------------------------------------
# 6. Ortak değerlendirme metrikleri
# ----------------------------------------------------------------------------
def evaluate_rating_predictions(y_true, y_pred) -> dict:
    """RMSE / MAE. Tahminler 0.5-5.0 aralığına kırpılır."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.5, 5.0)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"RMSE": round(rmse, 4), "MAE": round(mae, 4)}
 
 
def build_seen_dict(*dfs: pd.DataFrame) -> dict[int, set]:
    """Kullanıcının daha önce oyladığı filmler (öneriden çıkarılacak). Örn: build_seen_dict(train, val)"""
    all_df = pd.concat(dfs)
    return all_df.groupby("userId")["movieId"].apply(set).to_dict()
 
 
def filter_seen(recs: list[int], seen: set, k: int) -> list[int]:
    """Görülmüş filmleri çıkarıp ilk k öneriyi döndürür. HER MODEL bunu kullanmalı."""
    return [m for m in recs if m not in seen][:k]
 
 
def precision_recall_ndcg_at_k(
    recommendations: dict[int, list[int]],
    test_ratings: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
) -> dict:
    """
    Top-K sıralama metrikleri. Değerlendirilen kullanıcı kümesi: test'te en az bir
    relevant (rating >= eşik) filmi olan TÜM kullanıcılar. Önerisi olmayan kullanıcı
    0 puan alır, böylece modeller aynı kümede karşılaştırılır.
    NOT: recommendations içindeki listeler filter_seen() ile süzülmüş olmalıdır.
    """
    rel_df = test_ratings[test_ratings["rating"] >= relevance_threshold]
    user_relevant = rel_df.groupby("userId")["movieId"].apply(set).to_dict()
 
    precisions, recalls, ndcgs = [], [], []
    missing = 0
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
 
    for user_id, rel_items in user_relevant.items():
        rec_items = list(recommendations.get(user_id, []))[:k]
        if not rec_items:
            missing += 1
            precisions.append(0.0); recalls.append(0.0); ndcgs.append(0.0)
            continue
 
        hits = np.array([1.0 if it in rel_items else 0.0 for it in rec_items])
        precisions.append(hits.sum() / k)
        recalls.append(hits.sum() / len(rel_items))
 
        dcg = float((hits * discounts[: len(hits)]).sum())
        idcg = float(discounts[: min(len(rel_items), k)].sum())
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
 
    return {
        f"Precision@{k}": round(float(np.mean(precisions)), 4),
        f"Recall@{k}": round(float(np.mean(recalls)), 4),
        f"NDCG@{k}": round(float(np.mean(ndcgs)), 4),
        "n_users": len(precisions),
        "n_users_without_recs": missing,
    }
 
 
# ----------------------------------------------------------------------------
# 7. Ana akış ve yükleme
# ----------------------------------------------------------------------------
def prepare_all_data() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
 
    movies = pd.read_csv(RAW_DIR / "movies.csv")
    ratings = pd.read_csv(RAW_DIR / "ratings.csv")
    tags = pd.read_csv(RAW_DIR / "tags.csv")
 
    ratings = (
        ratings.sort_values("timestamp")
        .drop_duplicates(subset=["userId", "movieId"], keep="last")
        .reset_index(drop=True)
    )
 
    train_df, val_df, test_df = temporal_train_val_test_split(ratings)
    check_split(train_df, val_df, test_df, ratings)
 
    tags_train = remove_held_out_tags(tags, val_df, test_df)
    movies_clean = clean_movies_and_tags(movies, tags_train)
    popular = compute_bayesian_popularity(train_df, movies_clean)
    onboarding = build_onboarding_list(popular)
    mappings = create_id_mappings(ratings, movies_clean)
 
    movies_clean.to_csv(PROCESSED_DIR / "movies_clean.csv", index=False)
    ratings.to_csv(PROCESSED_DIR / "ratings_clean.csv", index=False)
    train_df.to_csv(PROCESSED_DIR / "train_ratings.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val_ratings.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test_ratings.csv", index=False)
    popular.to_csv(PROCESSED_DIR / "popular_movies.csv", index=False)
    onboarding.to_csv(PROCESSED_DIR / "onboarding_movies.csv", index=False)
    save_mappings(mappings, PROCESSED_DIR / "id_mappings.json")
 
    print(f"\nTamamlandı! Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"Etiketi olan film oranı: {(movies_clean['clean_tags'] != '').mean():.3f}")
    print("\nBayesian Cold Start İlk 5 Film:")
    print(popular[["title", "vote_count", "vote_average", "weighted_rating"]].head(5))
 
 
def load_processed():
    """Tek satırda temiz veri: movies, train, val, test, popular, mappings"""
    movies = pd.read_csv(PROCESSED_DIR / "movies_clean.csv")
    movies[TEXT_COLS] = movies[TEXT_COLS].fillna("")  # CSV boş hücreleri NaN okur
    movies["year"] = movies["year"].astype("Int64")
 
    train = pd.read_csv(PROCESSED_DIR / "train_ratings.csv")
    val = pd.read_csv(PROCESSED_DIR / "val_ratings.csv")
    test = pd.read_csv(PROCESSED_DIR / "test_ratings.csv")
    popular = pd.read_csv(PROCESSED_DIR / "popular_movies.csv")
    mappings = load_mappings(PROCESSED_DIR / "id_mappings.json")
    return movies, train, val, test, popular, mappings
 
 
def load_onboarding() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "onboarding_movies.csv")
 
 
if __name__ == "__main__":
    prepare_all_data()