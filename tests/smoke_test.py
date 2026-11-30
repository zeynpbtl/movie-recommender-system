from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def check(name, response, expect_key=None):
    assert response.status_code == 200, f"{name}: {response.status_code} {response.text}"
    data = response.json()
    items = data[expect_key] if expect_key else data
    assert len(items) > 0, f"{name}: boş liste"
    print(f"OK  {name} ({len(items)} sonuç)")
    return items


def main():
    check("search", client.get("/search", params={"q": "toy"}))
    check("similar", client.get("/similar", params={"movie_id": 1, "k": 5}))
    check("onboarding", client.get("/onboarding"))

    items = check("recommend (kullanıcı 1)", client.get("/recommend", params={"user_id": 1, "k": 5}), "oneriler")
    assert "score" in items[0], "hibrit çıktısında skor yok"

    r = client.get("/recommend", params={"user_id": 99999, "k": 5})
    assert "soğuk" in r.json()["yontem"], "yeni kullanıcı popüler listeye düşmedi"
    print("OK  recommend (yeni kullanıcı, soğuk başlangıç)")

    check("recommend (film seçimi)", client.get("/recommend", params={"movie_ids": "1,260,296", "k": 5}), "oneriler")
    assert client.get("/recommend").status_code == 400
    assert client.get("/similar", params={"movie_id": 999999}).status_code == 404
    print("OK  hatalı istekler doğru hata kodu döndürüyor")
    print("\nTüm testler geçti.")


if __name__ == "__main__":
    main()