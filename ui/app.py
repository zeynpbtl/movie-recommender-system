import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="Film Öneri Sistemi", page_icon="🎬", layout="wide")


def get(path, **params):
    try:
        r = requests.get(f"{API}{path}", params=params, timeout=120)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"API'ye ulaşılamadı. Sunucu açık mı? ({e})")
        return None


def show_cards(items, cols=5):
    columns = st.columns(cols)
    for i, m in enumerate(items):
        with columns[i % cols].container(border=True):
            st.markdown(f"**{m['title']}**")
            st.caption(m["genres"].replace("|", " · "))
            if "score" in m:
                s = min(max(float(m["score"]), 0.0), 1.0)
                st.progress(s, text=f"Skor: {m['score']:.2f}")


st.title("🎬 Film Öneri Sistemi")
st.caption("İçerik tabanlı + işbirlikçi filtreleme + popülerlik hibriti (MovieLens)")

k = st.sidebar.slider("Kaç öneri gösterilsin?", 5, 20, 10)

tab1, tab2, tab3 = st.tabs(["🎯 Beğendiğim filmlere göre", "👤 Kullanıcı numarasıyla", "🔍 Benzer filmler"])

# --- Sekme 1: yeni kullanıcı, film seçerek ---
with tab1:
    st.subheader("Beğendiğin 3-5 filmi seç")
    if "options" not in st.session_state:
        data = get("/onboarding") or []
        st.session_state.options = {m["movieId"]: m["title"] for m in data}

    q = st.text_input("Listede olmayan filmi ara", key="q1")
    if q:
        for m in get("/search", q=q, limit=10) or []:
            st.session_state.options[m["movieId"]] = m["title"]

    chosen = st.multiselect(
        "Filmler",
        options=list(st.session_state.options.keys()),
        format_func=lambda i: st.session_state.options[i],
    )
    if st.button("Bana öner", key="b1", type="primary"):
        if len(chosen) < 1:
            st.warning("En az bir film seç.")
        else:
            res = get("/recommend", movie_ids=",".join(map(str, chosen)), k=k)
            if res:
                st.success(f"Yöntem: {res['yontem']}")
                show_cards(res["oneriler"])

# --- Sekme 2: mevcut kullanıcı ---
with tab2:
    st.subheader("Kullanıcı numarası gir")
    st.caption("1-610 arası kullanıcılar sistemde kayıtlı. Başka bir numara yeni kullanıcı sayılır ve popüler filmler gösterilir.")
    uid = st.number_input("Kullanıcı No", min_value=1, value=1, step=1)
    if st.button("Öner", key="b2", type="primary"):
        res = get("/recommend", user_id=int(uid), k=k)
        if res:
            st.success(f"Yöntem: {res['yontem']}")
            show_cards(res["oneriler"])

# --- Sekme 3: benzer filmler ---
with tab3:
    st.subheader("Bir filme benzer filmler")
    q3 = st.text_input("Film adı ara", key="q3")
    if q3:
        found = get("/search", q=q3, limit=15) or []
        if found:
            pick = st.selectbox("Film seç", found, format_func=lambda m: m["title"])
            if st.button("Benzerlerini göster", key="b3", type="primary"):
                res = get("/similar", movie_id=pick["movieId"], k=k)
                if res:
                    show_cards(res)
        else:
            st.info("Eşleşen film yok.")