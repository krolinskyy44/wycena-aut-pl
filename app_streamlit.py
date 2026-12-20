"""Lekki dashboard V5 (tylko odczyt gotowych tabel SQLite; bez trenowania ML).

Uruchomienie:  pip install streamlit pandas   oraz   streamlit run app_streamlit.py
Wymaga wcześniejszego: python kalibracja_rynku.py
"""

from __future__ import annotations

import sqlite3

import pandas as pd
import streamlit as st

import config

st.set_page_config(page_title="Kalibracja rynku aut", layout="wide")
st.title("Kalibracja out-of-time: archiwum Kaggle vs Otomoto")

if not config.SCIEZKA_BAZY.is_file():
    st.error(f"Brak bazy {config.SCIEZKA_BAZY}. Uruchom potok (zob. README, sekcja V5).")
    st.stop()
conn = sqlite3.connect(f"file:{config.SCIEZKA_BAZY}?mode=ro", uri=True)  # tylko odczyt


def q(sql: str, par: tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=par)


w = q("SELECT * FROM wyceny_skalibrowane")
if w.empty:
    st.warning("Brak wyników kalibracji. Uruchom: python kalibracja_rynku.py")
    st.stop()
idx = q("SELECT * FROM kalibracja_indeksy WHERE id_kalibracji = (SELECT MAX(id_kalibracji) FROM kalibracja_indeksy)")

glob = idx[idx.poziom == 4].set_index("baza")
k = st.columns(5)
k[0].metric("Oferty porównawcze", f"{len(w):,}".replace(",", " "))
k[1].metric("W indeksie (bez flag)", int(w.czy_w_indeksie.sum()))
for kol, baza in ((k[2], "SQL"), (k[3], "ML")):
    if baza in glob.index:
        kol.metric(f"Indeks globalny ({baza})", f"{glob.loc[baza, 'mediana']:.3f}",
                   f"IQR {glob.loc[baza, 'iqr']:.3f}, N={int(glob.loc[baza, 'n'])}", delta_color="off")
k[4].metric("Zweryfikowane okazje", int(w.zweryfikowana.sum()))

st.subheader("Indeks zmiany cen wg marek (poziom 3)")
baza = st.radio("Baza wyceny", ["SQL", "ML"], horizontal=True)
marki = idx[(idx.poziom == 3) & (idx.baza == baza)].sort_values("n", ascending=False)
st.dataframe(marki[["marka", "n", "mediana", "iqr", "n_przed", "mediana_przed"]], use_container_width=True, hide_index=True)
if not marki.empty:
    st.bar_chart(marki.set_index("marka")["mediana"])

st.subheader("Najlepsze okazje po kalibracji")
bez_ryzyka = st.checkbox("Ukryj oferty z ryzykiem w opisie / podejrzeniem nowego / outlierem", value=True)
o = q("""SELECT w.id_oferty, p.marka, p.model, p.rocznik, p.przebieg_km, w.cena_pln, w.cena_skalibrowana_sql,
                w.odch_skal_sql_pct, w.potencjal_kal_pln, w.pewnosc_archiwum, w.ocena_zewnetrzna, w.flaga_ryzyko_opisu,
                p.lokalizacja, p.url_ogloszenia
         FROM wyceny_skalibrowane w JOIN v_oferty_porownawcze p USING (id_oferty)
         WHERE w.status_skalibrowany = 'SILNA_OKAZJA'""")
if bez_ryzyka:
    flagi = w.set_index("id_oferty")[["flaga_ryzyko_opisu", "flaga_podejrzenie_nowe", "flaga_outlier_kalibracji"]].sum(axis=1)
    o = o[o.id_oferty.map(flagi) == 0]
st.dataframe(o.sort_values("potencjal_kal_pln", ascending=False).head(config.KAL_TOP_N),
             use_container_width=True, hide_index=True)
st.caption("Ceny ofertowe, nie transakcyjne. priceEvaluation Otomoto to tylko zewnętrzna kontrola, nie cecha modelu.")
