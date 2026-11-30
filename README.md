# Film Öneri Sistemi (MovieLens)

İçerik tabanlı, işbirlikçi filtreleme (SVD) ve hibrit yaklaşımı birleştiren
film öneri sistemi. Veri: MovieLens ml-latest-small (610 kullanıcı, 9742 film).

Ekip: Busenur Cirit, Zeynep Betül Bolat, İrem Cihangiroğlu

## Gereksinimler

- Python 3.13 (3.14 ve üstünde `scikit-surprise` kurulumu sorun çıkarabilir)
- Yaklaşık 2 GB boş RAM (içerik modeli büyük bir benzerlik tablosu tutar)

## Kurulum

```
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Mac/Linux için: `python3.13 -m venv .venv` ve `source .venv/bin/activate`.

Windows PowerShell "script çalıştırma kapalı" hatası verirse:
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

## Çalıştırma sırası

Komutlar proje kökünden çalıştırılır. Sıra önemlidir.

| # | Komut | Ne yapar | Süre |
|---|-------|----------|------|
| 1 | `python src/data_prep.py` | Veriyi temizler, train/val/test ayırır (`data/processed/`) | saniyeler |
| 2 | `python src/collaborative_filtering.py` | kNN ve SVD dener, en iyisini `models/` içine kaydeder | birkaç dakika |
| 3 | `python src/content_based.py` | İçerik modelini kurar ve kaydeder | birkaç dakika |
| 4 | `python -m src.tune_hybrid` | Hibrit ağırlıklarını validation üzerinde arar | ~1-2 dk |
| 5 | `python -m src.evaluate` | Modelleri test setinde karşılaştırır (`reports/model_comparison.csv`) | ~1 dk |
| 6 | `python -m uvicorn api.main:app` | API'yi başlatır | açılış 10-30 sn |
| 7 | `python -m tests.smoke_test` | API uçlarını otomatik test eder | ~30 sn |
| 8 | `python -m streamlit run ui/app.py` | Arayüzü açar (API açıkken, ayrı terminalde) | anında |

Model ve işlenmiş veri dosyaları Git'e dahil değildir, 1-3. adımlarla üretilir.

## API

Başlattıktan sonra: http://127.0.0.1:8000/docs (etkileşimli dokümantasyon)

| Uç | Girdi | Çıktı |
|----|-------|-------|
| `GET /search` | `q` (film adından parça), `limit` (varsayılan 20) | Eşleşen filmler: `movieId`, `title`, `genres` |
| `GET /similar` | `movie_id`, `k` (varsayılan 10) | Benzer filmler: `movieId`, `title`, `genres`, `score` |
| `GET /recommend` | `user_id` **veya** `movie_ids` (virgülle: `1,260,296`), `k` | `yontem` ve `oneriler` listesi |
| `GET /onboarding` | yok | Yeni kullanıcıya gösterilecek tanınan filmler: `movieId`, `title`, `genres` |

`/recommend` davranışı:
- `user_id` geçmişte varsa: hibrit model (SVD 0.3, içerik 0.1, popülerlik 0.6)
- `user_id` yeniyse: popüler filmler (soğuk başlangıç)
- `movie_ids` verilirse: seçilen filmlere göre içerik tabanlı öneri

Örnekler:
```
/search?q=toy
/similar?movie_id=1&k=5
/recommend?user_id=1&k=5
/recommend?movie_ids=1,260,296&k=5
```

## Sonuçlar (test seti, K=10)

`reports/model_comparison.csv` dosyasına bakınız.

## Proje yapısı

```
api/        FastAPI servisi
src/        veri hazırlama, modeller, adaptörler, hibrit, değerlendirme
data/raw/   MovieLens ham veri
notebooks/  keşifsel veri analizi
reports/    sonuç tabloları ve grafikler
models/     eğitilmiş modeller (Git'e dahil değil)
```