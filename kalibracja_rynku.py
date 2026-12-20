"""Kalibracja out-of-time: zamrożona baza referencyjna (Kaggle) vs świeża próbka porównawcza (Otomoto).

Dla każdej POPRAWNEJ oferty zbioru POROWNAWCZEGO:
  1. wycena_sql_archiwum  - kaskada P1-P4 z ofert REFERENCYJNYCH (te same progi N co v_wycena_kaskadowa),
  2. wycena_ml_archiwum   - zamrożony model ML (plik joblib zapisany przez model_wyceny_ml.py),
  3. wskaznik_zmiany      = cena_swieza / wycena_bazowa,
  4. indeks zmiany cen    - odporna mediana wskaźnika (+ IQR, N), kaskadowo:
        poziom 1: marka+model+rocznik (N >= KAL_N_MODEL_ROCZNIK), 2: marka+rocznik (N >= KAL_N_MARKA_ROCZNIK),
        3: marka (N >= KAL_N_MARKA), 4: globalny indeks makro,
  5. cena_skalibrowana = wycena_archiwum x indeks; odchylenie i status liczone tymi samymi progami co w v_wycena_kaskadowa.

Twarda separacja: nic stąd nie wraca do median referencyjnych ani do treningu ML. Odstające oferty NIE są usuwane -
dostają flagi (OUTLIER_KALIBRACJI / PODEJRZENIE_NOWE / RYZYKO_OPISU) i są wykluczane WYŁĄCZNIE z liczenia indeksu.
`priceEvaluation` (kolumna ocena_zewnetrzna) służy tylko jako zewnętrzna kontrola w macierzy zgodności.

Użycie:  python kalibracja_rynku.py [--uruchomienie ID] [--model plik.joblib]
Wcześniej: etl_import.py <otomoto.csv> --rola porownawczy  oraz  analiza_tekstu.py --rola porownawczy (opcjonalnie).
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import config
import init_db

KLASY_NASZE = ("SILNA_OKAZJA", "CENA_RYNKOWA", "POWYZEJ_RYNKU", "ANOMALIA_BLEDNE_DANE", "BRAK_BAZY")
MAPA_NA_OCENE = {"SILNA_OKAZJA": "BELOW", "CENA_RYNKOWA": "IN", "POWYZEJ_RYNKU": "ABOVE"}
OCENY = ("BELOW", "IN", "ABOVE")


# ---------------------------------------------------------------------------
# Czyste funkcje (testowalne bez bazy)
# ---------------------------------------------------------------------------
def mediana_iqr(x: Sequence[float]) -> tuple[float, float, float, float]:
    """(mediana, Q1, Q3, IQR) - odporne statystyki wskaźnika zmiany."""
    a = np.asarray(x, dtype=float)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return float(med), float(q1), float(q3), float(q3 - q1)


def poziom_indeksu(n_model_rocznik: int, n_marka_rocznik: int, n_marka: int) -> int:
    """Najdokładniejszy poziom indeksu spełniający progi N (4 = globalny, zawsze dostępny)."""
    if n_model_rocznik >= config.KAL_N_MODEL_ROCZNIK:
        return 1
    if n_marka_rocznik >= config.KAL_N_MARKA_ROCZNIK:
        return 2
    if n_marka >= config.KAL_N_MARKA:
        return 3
    return 4


def status_z_odchylenia(odch_pct: float | None) -> str:
    """Te same progi co widok v_wycena_kaskadowa (config.PROG_*)."""
    if odch_pct is None or not np.isfinite(odch_pct):
        return "BRAK_BAZY"
    if odch_pct < config.PROG_ANOMALII_PCT:
        return "ANOMALIA_BLEDNE_DANE"
    if odch_pct < config.PROG_OKAZJI_PCT:
        return "SILNA_OKAZJA"
    if odch_pct <= config.PROG_POWYZEJ_RYNKU_PCT:
        return "CENA_RYNKOWA"
    return "POWYZEJ_RYNKU"


def z_odporne(log_ratio: np.ndarray) -> np.ndarray:
    """(x - mediana) / (1.4826 MAD); NaN dla braków; zera, gdy MAD = 0 (brak podstaw do flagi)."""
    z = np.full(len(log_ratio), np.nan)
    ok = np.isfinite(log_ratio)
    if ok.sum() < 5:
        return np.where(ok, 0.0, np.nan)
    med = np.median(log_ratio[ok])
    mad = np.median(np.abs(log_ratio[ok] - med))
    z[ok] = 0.0 if mad == 0 else (log_ratio[ok] - med) / (1.4826 * mad)
    return z


def zbuduj_indeksy(marka: Sequence[Any], model: Sequence[Any], rocznik: Sequence[Any], wskaznik: np.ndarray,
                   wazny: np.ndarray, w_indeksie: np.ndarray) -> tuple[list[dict[str, Any]], dict[tuple, dict[str, Any]]]:
    """Indeksy kaskadowe jednej bazy.

    wazny      - oferta ma poprawną bazę (wskaźnik policzalny) => statystyki "przed filtrowaniem",
    w_indeksie - wazny i brak flag => statystyki właściwe (z nich liczony jest indeks).
    Zwraca (wiersze do zapisu, słownik klucz->statystyki tylko dla poziomów spełniających progi N).
    """
    klucze = {1: lambda i: (1, marka[i], model[i], rocznik[i]), 2: lambda i: (2, marka[i], None, rocznik[i]),
              3: lambda i: (3, marka[i], None, None), 4: lambda i: (4, None, None, None)}
    progi = {1: config.KAL_N_MODEL_ROCZNIK, 2: config.KAL_N_MARKA_ROCZNIK, 3: config.KAL_N_MARKA, 4: 1}
    po: dict[tuple, list[float]] = defaultdict(list)
    przed: dict[tuple, list[float]] = defaultdict(list)
    for i in np.flatnonzero(wazny):
        for poz, fn in klucze.items():
            przed[fn(i)].append(float(wskaznik[i]))
            if w_indeksie[i]:
                po[fn(i)].append(float(wskaznik[i]))
    wiersze: list[dict[str, Any]] = []
    uzyteczne: dict[tuple, dict[str, Any]] = {}
    for k, vals in po.items():
        if len(vals) < progi[k[0]]:
            continue
        med, q1, q3, iqr = mediana_iqr(vals)
        med_p = mediana_iqr(przed[k])[0]
        st = {"poziom": k[0], "marka": k[1], "model": k[2], "rocznik": k[3], "n": len(vals), "mediana": med,
              "q1": q1, "q3": q3, "iqr": iqr, "n_przed": len(przed[k]), "mediana_przed": med_p}
        wiersze.append(st)
        uzyteczne[k] = st
    wiersze.sort(key=lambda r: (r["poziom"], str(r["marka"]), str(r["model"]), r["rocznik"] or 0))
    return wiersze, uzyteczne


def indeks_dla_oferty(uzyteczne: dict[tuple, dict[str, Any]], marka: Any, model: Any, rocznik: Any) -> dict[str, Any] | None:
    """Pierwszy dostępny poziom 1..4 (progi N są już zastosowane w `uzyteczne`)."""
    for k in ((1, marka, model, rocznik), (2, marka, None, rocznik), (3, marka, None, None), (4, None, None, None)):
        if k in uzyteczne:
            return uzyteczne[k]
    return None


# ---------------------------------------------------------------------------
# Baza archiwalna: SQL
# ---------------------------------------------------------------------------
def wycena_sql_archiwum(conn: sqlite3.Connection, id_uruchomienia: int) -> dict[int, tuple[float, int]]:
    """{id_oferty: (mediana archiwalna, poziom P1-P4)} - ta sama logika co v_wycena_kaskadowa, ale dla ofert porównawczych."""
    n = config.MIN_OFERT_W_SEGMENCIE
    krok = config.PRZEDZIAL_PRZEBIEGU_KM
    conn.executescript("DROP TABLE IF EXISTS temp.tmp_porown; DROP TABLE IF EXISTS temp.tk1; DROP TABLE IF EXISTS temp.tk2; "
                       "DROP TABLE IF EXISTS temp.tk3; DROP TABLE IF EXISTS temp.tk4;")
    conn.execute("CREATE TEMP TABLE tmp_porown (id_oferty INTEGER PRIMARY KEY, marka TEXT, model TEXT, rocznik INTEGER, "
                 "paliwo_klucz TEXT, idx INTEGER)")
    conn.execute(f"INSERT INTO tmp_porown SELECT id_oferty, marka, model, rocznik, COALESCE(paliwo, 'BRAK'), "
                 f"przebieg_km / {krok} FROM v_oferty_porownawcze WHERE id_uruchomienia = ?", (id_uruchomienia,))
    for nazwa, widok, kol in (
            ("tk1", "v_kaskada_p1", "marka, model, rocznik, paliwo_klucz, przedzial_km_idx AS idx"),
            ("tk2", "v_kaskada_p2", "marka, model, rocznik, przedzial_km_idx AS idx"),
            ("tk3", "v_kaskada_p3", "marka, model, rocznik"),
            ("tk4", "v_kaskada_p4", "marka, model, rocznik_bazowy AS rocznik")):
        conn.execute(f"CREATE TEMP TABLE {nazwa} AS SELECT {kol}, mediana_ceny AS med FROM {widok} WHERE liczba_ofert >= ?", (n,))
        conn.execute(f"CREATE INDEX temp.i_{nazwa} ON {nazwa} (marka, model, rocznik)")
    wiersze = conn.execute("""
        SELECT t.id_oferty,
               CASE WHEN s1.med IS NOT NULL THEN 1 WHEN s2.med IS NOT NULL THEN 2
                    WHEN s3.med IS NOT NULL THEN 3 WHEN s4.med IS NOT NULL THEN 4 END AS poziom,
               COALESCE(s1.med, s2.med, s3.med, s4.med) AS med
        FROM tmp_porown t
        LEFT JOIN tk1 s1 ON s1.marka = t.marka AND s1.model = t.model AND s1.rocznik = t.rocznik
                        AND s1.paliwo_klucz = t.paliwo_klucz AND s1.idx = t.idx
        LEFT JOIN tk2 s2 ON s2.marka = t.marka AND s2.model = t.model AND s2.rocznik = t.rocznik AND s2.idx = t.idx
        LEFT JOIN tk3 s3 ON s3.marka = t.marka AND s3.model = t.model AND s3.rocznik = t.rocznik
        LEFT JOIN tk4 s4 ON s4.marka = t.marka AND s4.model = t.model AND s4.rocznik = t.rocznik
    """).fetchall()
    return {int(r[0]): (float(r[2]), int(r[1])) for r in wiersze if r[2] is not None}


# ---------------------------------------------------------------------------
# Baza archiwalna: zamrożony ML
# ---------------------------------------------------------------------------
def wycena_ml_archiwum(conn: sqlite3.Connection, id_uruchomienia: int, sciezka_modelu: Path | None
                       ) -> tuple[dict[int, tuple[float, int]], int | None, str]:
    """{id_oferty: (cena ML, flaga_poza_domena)}, id_modelu, komunikat. Brak modelu => pusty słownik + powód."""
    try:
        import joblib
        import model_wyceny_ml as ml
    except ImportError as e:
        return {}, None, f"baza ML pominięta (brak biblioteki: {e.name}); pip install scikit-learn joblib"
    id_modelu: int | None = None
    if sciezka_modelu is None:
        r = conn.execute("SELECT id_modelu, sciezka_modelu FROM modele_ml WHERE sciezka_modelu IS NOT NULL "
                         "ORDER BY id_modelu DESC LIMIT 1").fetchone()
        if r is None:
            return {}, None, "baza ML pominięta: brak zamrożonego modelu (uruchom model_wyceny_ml.py bez --bez-zamrozenia)"
        id_modelu = int(r[0])
        sciezka_modelu = Path(r[1])
        if not sciezka_modelu.is_absolute():
            sciezka_modelu = config.KATALOG_PROJEKTU / sciezka_modelu
    if not sciezka_modelu.is_file():
        return {}, id_modelu, f"baza ML pominięta: brak pliku modelu {sciezka_modelu}"
    paczka = joblib.load(sciezka_modelu)  # pickle: ładuj wyłącznie własne pliki z katalogu modele/
    id_modelu = id_modelu or paczka.get("id_modelu")
    conn.row_factory = sqlite3.Row
    try:
        wiersze = conn.execute("""
            SELECT p.id_oferty, p.id_uruchomienia, p.marka, p.model, p.paliwo, p.skrzynia, p.naped, p.nadwozie,
                   p.rocznik, p.wiek_lat, p.przebieg_km, p.moc_km, p.pojemnosc_cm3, p.cena_pln,
                   NULL AS mediana_ref, NULL AS poziom_kaskady, o.faktura_vat, o.pochodzenie,
                   t.ryzyko_opisu, t.fv23, t.rhd_anglik, 0 AS w_lejku
            FROM v_oferty_porownawcze p
            JOIN oferty o ON o.id_oferty = p.id_oferty
            LEFT JOIN cechy_tekstowe t ON t.id_oferty = p.id_oferty
            WHERE p.id_uruchomienia = ?""", (id_uruchomienia,)).fetchall()
    finally:
        conn.row_factory = None
    d = ml.zbuduj_dane(wiersze, paczka["uzyj_kat"], paczka["uzyj_licz"])  # dokładnie ten układ cech co w treningu
    w = paczka["zamrozony"].przewiduj(d, np.arange(d.n))
    ceny = np.expm1(w.pred_log)
    return ({int(i): (float(c), int(p)) for i, c, p in zip(d.ids, ceny, w.poza_domena)}, id_modelu,
            f"model #{id_modelu} z {sciezka_modelu.name}")


# ---------------------------------------------------------------------------
# Główna logika
# ---------------------------------------------------------------------------
def f(x: float | None, m: int = 0) -> str:
    return "brak" if x is None or not np.isfinite(x) else f"{x:,.{m}f}".replace(",", " ")


def zapisz_csv(sciezka: Path, naglowek: list[str], wiersze: list[list[Any]]) -> None:
    def fmt(v: Any) -> Any:
        if isinstance(v, float):
            return f"{v:.4f}".replace(".", config.CSV_ZNAK_DZIESIETNY)
        return "" if v is None else v
    with sciezka.open("w", encoding=config.CSV_KODOWANIE, newline="") as fh:
        zap = csv.writer(fh, delimiter=config.CSV_SEPARATOR)
        zap.writerow(naglowek)
        zap.writerows([[fmt(v) for v in w] for w in wiersze])


def main(argv: list[str] | None = None) -> int:
    config.ustaw_utf8_konsoli()
    config.waliduj_konfiguracje()
    parser = argparse.ArgumentParser(description="Kalibracja out-of-time: archiwum referencyjne vs zbiór porównawczy")
    parser.add_argument("--db", type=Path, default=config.SCIEZKA_BAZY)
    parser.add_argument("--uruchomienie", type=int, default=None, help="id uruchomienia ETL z rolą POROWNAWCZY (domyślnie ostatnie)")
    parser.add_argument("--model", type=Path, default=None, help="plik joblib (domyślnie ostatni zamrożony model z modele_ml)")
    parser.add_argument("--wyjscie", type=Path, default=config.KATALOG_RAPORTOW)
    args = parser.parse_args(argv)

    if not args.db.is_file():
        raise SystemExit(f"Brak bazy {args.db}. Uruchom init_db.py, etl_import.py (referencyjny i porównawczy).")
    conn = init_db.polacz(args.db)
    init_db.sprawdz_wersje(conn)
    init_db.zainicjalizuj(conn)

    n_ref = conn.execute("SELECT COUNT(*) FROM v_oferty_poprawne").fetchone()[0]
    if n_ref == 0:
        raise SystemExit("Baza referencyjna jest pusta: najpierw etl_import.py <archiwum.csv> --rola referencyjny.")
    if args.uruchomienie is None:
        r = conn.execute("SELECT id_uruchomienia FROM uruchomienia_etl WHERE rola = ? AND status = 'ZAKONCZONE' "
                         "ORDER BY id_uruchomienia DESC LIMIT 1", (config.ROLA_POROWNAWCZA,)).fetchone()
        if r is None:
            raise SystemExit("Brak zakończonego uruchomienia ETL z rolą POROWNAWCZY: etl_import.py <otomoto.csv> --rola porownawczy.")
        id_run = int(r[0])
    else:
        id_run = args.uruchomienie
        r = conn.execute("SELECT rola FROM uruchomienia_etl WHERE id_uruchomienia = ?", (id_run,)).fetchone()
        if r is None or r[0] != config.ROLA_POROWNAWCZA:
            raise SystemExit(f"Uruchomienie {id_run} nie istnieje lub nie ma roli {config.ROLA_POROWNAWCZA} "
                             "(kalibracja nigdy nie działa na zbiorze referencyjnym).")

    conn.row_factory = sqlite3.Row
    oferty = conn.execute("""
        SELECT p.id_oferty, p.marka, p.model, p.rocznik, p.przebieg_km, p.cena_pln, p.lokalizacja, p.url_ogloszenia,
               p.ocena_zewnetrzna, p.wersja, COALESCE(t.ryzyko_opisu, 0) AS ryzyko_opisu, COALESCE(t.nowe_demo, 0) AS nowe_demo,
               (t.id_oferty IS NOT NULL) AS ma_tekst
        FROM v_oferty_porownawcze p LEFT JOIN cechy_tekstowe t ON t.id_oferty = p.id_oferty
        WHERE p.id_uruchomienia = ? ORDER BY p.id_oferty""", (id_run,)).fetchall()
    conn.row_factory = None
    n = len(oferty)
    if n == 0:
        raise SystemExit(f"Uruchomienie {id_run} nie ma ofert POPRAWNYCH.")
    ma_tekst = sum(1 for o in oferty if o["ma_tekst"])
    ostrzezenia: list[str] = []
    if ma_tekst < 0.5 * n:
        ostrzezenia.append(f"analiza opisów obejmuje tylko {ma_tekst}/{n} ofert: flaga RYZYKO_OPISU jest niepełna "
                           "(uruchom: python analiza_tekstu.py --rola porownawczy).")

    ids = np.array([o["id_oferty"] for o in oferty])
    marka = [o["marka"] for o in oferty]
    model = [o["model"] for o in oferty]
    rocznik = [o["rocznik"] for o in oferty]
    cena = np.array([float(o["cena_pln"]) for o in oferty])
    przebieg = np.array([np.nan if o["przebieg_km"] is None else float(o["przebieg_km"]) for o in oferty])

    sql_base = wycena_sql_archiwum(conn, id_run)
    ml_base, id_modelu, info_ml = wycena_ml_archiwum(conn, id_run, args.model)
    if not ml_base:
        ostrzezenia.append(info_ml)
    w_sql = np.array([sql_base.get(int(i), (np.nan, 0))[0] for i in ids])
    poz_sql = np.array([sql_base.get(int(i), (np.nan, 0))[1] for i in ids])
    w_ml = np.array([ml_base.get(int(i), (np.nan, 0))[0] for i in ids])
    poza_ml = np.array([ml_base.get(int(i), (np.nan, 0))[1] for i in ids], dtype=bool)
    ok_sql = np.isfinite(w_sql) & (w_sql > 0)
    ok_ml = np.isfinite(w_ml) & (w_ml > 0)
    r_sql = np.where(ok_sql, cena / np.where(ok_sql, w_sql, 1), np.nan)
    r_ml = np.where(ok_ml, cena / np.where(ok_ml, w_ml, 1), np.nan)

    # Flagi (nic nie jest usuwane; flagi wykluczają ofertę wyłącznie z liczenia indeksu)
    z_s, z_m = z_odporne(np.log(r_sql)), z_odporne(np.log(r_ml))
    outlier = ((przebieg > config.KAL_MAX_PRZEBIEG_KM) | (cena > config.KAL_MAX_CENA_PLN)
               | (np.nan_to_num(np.abs(z_s)) > config.KAL_Z_ODSTAJACE) | (np.nan_to_num(np.abs(z_m)) > config.KAL_Z_ODSTAJACE))
    nowe = np.array([(not np.isnan(p) and p <= config.KAL_PRZEBIEG_NOWE_KM) or bool(o["nowe_demo"])
                     for p, o in zip(przebieg, oferty)])
    ryzyko = np.array([o["ryzyko_opisu"] > 0 for o in oferty])
    flagi = outlier | nowe | ryzyko
    idx_sql_mask = ok_sql & ~flagi
    idx_ml_mask = ok_ml & ~flagi & ~poza_ml  # oferty poza domeną modelu nie kształtują indeksu ML

    wiersze_idx_sql, uz_sql = zbuduj_indeksy(marka, model, rocznik, r_sql, ok_sql, idx_sql_mask)
    wiersze_idx_ml, uz_ml = zbuduj_indeksy(marka, model, rocznik, r_ml, ok_ml & ~poza_ml, idx_ml_mask)

    # Wyceny skalibrowane
    id_kal = int(conn.execute("SELECT COALESCE(MAX(id_kalibracji), 0) + 1 FROM (SELECT id_kalibracji FROM kalibracja_indeksy "
                              "UNION ALL SELECT id_kalibracji FROM wyceny_skalibrowane)").fetchone()[0])
    wyniki: list[dict[str, Any]] = []
    for i, o in enumerate(oferty):
        rec: dict[str, Any] = {"id_oferty": int(ids[i]), "cena": float(cena[i]), "marka": marka[i], "model": model[i],
                               "rocznik": rocznik[i], "przebieg": None if np.isnan(przebieg[i]) else float(przebieg[i]),
                               "miasto": o["lokalizacja"], "url": o["url_ogloszenia"], "ocena": o["ocena_zewnetrzna"],
                               "w_sql": float(w_sql[i]) if ok_sql[i] else None, "poz_sql": int(poz_sql[i]) if ok_sql[i] else None,
                               "w_ml": float(w_ml[i]) if ok_ml[i] else None, "poza_ml": int(poza_ml[i]) if ok_ml[i] else None,
                               "r_sql": float(r_sql[i]) if ok_sql[i] else None, "r_ml": float(r_ml[i]) if ok_ml[i] else None,
                               "outlier": int(outlier[i]), "nowe": int(nowe[i]), "ryzyko": int(ryzyko[i])}
        rec["pewnosc"] = config.PEWNOSC_POZIOMU.get(rec["poz_sql"]) if rec["poz_sql"] else None
        for baza, uz, ok in (("sql", uz_sql, ok_sql[i]), ("ml", uz_ml, ok_ml[i])):
            ind = indeks_dla_oferty(uz, marka[i], model[i], rocznik[i]) if ok else None
            wyc = rec[f"w_{baza}"]
            rec[f"poz_idx_{baza}"] = ind["poziom"] if ind else None
            rec[f"idx_{baza}"] = ind["mediana"] if ind else None
            skal = wyc * ind["mediana"] if ind and wyc else None
            rec[f"skal_{baza}"] = skal
            rec[f"odch_{baza}"] = (cena[i] - skal) / skal * 100.0 if skal else None
            rec[f"odch_raw_{baza}"] = (cena[i] - wyc) / wyc * 100.0 if wyc else None
        rec["status_sql"] = status_z_odchylenia(rec["odch_sql"])
        rec["status_ml"] = status_z_odchylenia(rec["odch_ml"])
        rec["status"] = rec["status_sql"] if rec["odch_sql"] is not None else rec["status_ml"]
        rec["status_raw"] = status_z_odchylenia(rec["odch_raw_sql"])
        rec["zgodnosc"] = (None if rec["skal_sql"] is None or rec["skal_ml"] is None else
                           int(abs(rec["skal_sql"] - rec["skal_ml"]) / rec["skal_ml"] * 100.0 <= config.ML_PROG_ZGODNOSCI_PCT))
        rec["w_indeksie"] = int(not flagi[i] and (ok_sql[i] or ok_ml[i]))
        rec["zweryfikowana"] = int(rec["status_sql"] == "SILNA_OKAZJA" and rec["status_ml"] == "SILNA_OKAZJA" and not flagi[i])
        rec["potencjal"] = (rec["skal_sql"] - rec["cena"]) if rec["status_sql"] == "SILNA_OKAZJA" else None
        wyniki.append(rec)

    # Zapis do bazy (zastępuje wcześniejszą kalibrację tego uruchomienia)
    with conn:
        conn.execute("DELETE FROM kalibracja_indeksy WHERE id_uruchomienia = ?", (id_run,))
        conn.execute("DELETE FROM wyceny_skalibrowane WHERE id_uruchomienia = ?", (id_run,))
        conn.executemany(
            "INSERT INTO kalibracja_indeksy (id_kalibracji, id_uruchomienia, baza, poziom, marka, model, rocznik, n, mediana, "
            "q1, q3, iqr, n_przed, mediana_przed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(id_kal, id_run, b, r["poziom"], r["marka"], r["model"], r["rocznik"], r["n"], r["mediana"], r["q1"], r["q3"],
              r["iqr"], r["n_przed"], r["mediana_przed"]) for b, lista in (("SQL", wiersze_idx_sql), ("ML", wiersze_idx_ml))
             for r in lista])
        conn.executemany(
            "INSERT INTO wyceny_skalibrowane (id_oferty, id_uruchomienia, id_kalibracji, id_modelu, cena_pln, wycena_sql_archiwum, "
            "poziom_kaskady_archiwum, pewnosc_archiwum, wycena_ml_archiwum, flaga_poza_domena_ml, wskaznik_zmiany_sql, "
            "wskaznik_zmiany_ml, poziom_indeksu_sql, indeks_sql, poziom_indeksu_ml, indeks_ml, cena_skalibrowana_sql, "
            "cena_skalibrowana_ml, odch_skal_sql_pct, odch_skal_ml_pct, status_skalibrowany, zgodnosc_sql_ml, "
            "flaga_outlier_kalibracji, flaga_podejrzenie_nowe, flaga_ryzyko_opisu, czy_w_indeksie, zweryfikowana, "
            "ocena_zewnetrzna, potencjal_kal_pln) VALUES (" + ", ".join(["?"] * 29) + ")",
            [(r["id_oferty"], id_run, id_kal, id_modelu, r["cena"], r["w_sql"], r["poz_sql"], r["pewnosc"], r["w_ml"],
              r["poza_ml"], r["r_sql"], r["r_ml"], r["poz_idx_sql"], r["idx_sql"], r["poz_idx_ml"], r["idx_ml"],
              r["skal_sql"], r["skal_ml"], r["odch_sql"], r["odch_ml"], r["status"], r["zgodnosc"], r["outlier"], r["nowe"],
              r["ryzyko"], r["w_indeksie"], r["zweryfikowana"], r["ocena"], r["potencjal"]) for r in wyniki])

    # Macierz zgodności z priceEvaluation (kontrola zewnętrzna)
    def podzbiory() -> dict[str, list[dict[str, Any]]]:
        z_ocena = [r for r in wyniki if r["ocena"] in OCENY]
        return {"WSZYSTKIE": z_ocena,
                "BEZ_FLAG_RYZYKA": [r for r in z_ocena if not (r["outlier"] or r["nowe"] or r["ryzyko"])],
                "TYLKO_RYZYKO_OPISU": [r for r in z_ocena if r["ryzyko"]]}

    macierz: list[list[Any]] = []
    zgodnosc_txt: list[str] = []
    for nazwa, lista in podzbiory().items():
        for ocena in OCENY:
            sub = [r for r in lista if r["ocena"] == ocena]
            for nasz in KLASY_NASZE:
                k = sum(1 for r in sub if r["status"] == nasz)
                macierz.append([nazwa, ocena, nasz, k, (100.0 * k / len(sub)) if sub else None])
        oceniane = [r for r in lista if r["status"] in MAPA_NA_OCENE]
        oceniane_raw = [r for r in lista if r["status_raw"] in MAPA_NA_OCENE]
        zgodne = sum(1 for r in oceniane if MAPA_NA_OCENE[r["status"]] == r["ocena"])
        zgodne_raw = sum(1 for r in oceniane_raw if MAPA_NA_OCENE[r["status_raw"]] == r["ocena"])
        zgodnosc_txt.append(
            f"  {nazwa:<20} N={len(lista):>5}  zgodność po kalibracji: {100 * zgodne / max(len(oceniane), 1):5.1f}% (n={len(oceniane)})"
            f"  | bez kalibracji: {100 * zgodne_raw / max(len(oceniane_raw), 1):5.1f}% (n={len(oceniane_raw)})")
    wyjscie = args.wyjscie
    wyjscie.mkdir(parents=True, exist_ok=True)
    zapisz_csv(wyjscie / "zgodnosc_otomoto_vs_nasz_system.csv",
               ["podzbior", "priceEvaluation_otomoto", "status_nasz_skalibrowany", "liczba", "proc_w_wierszu_oceny"], macierz)
    zapisz_csv(wyjscie / "kalibracja_podsumowanie.csv",
               ["baza", "poziom", "marka", "model", "rocznik", "n", "mediana_wskaznika", "q1", "q3", "iqr", "n_przed_filtrem",
                "mediana_przed_filtrem"],
               [[b, r["poziom"], r["marka"], r["model"], r["rocznik"], r["n"], r["mediana"], r["q1"], r["q3"], r["iqr"],
                 r["n_przed"], r["mediana_przed"]] for b, lista in (("SQL", wiersze_idx_sql), ("ML", wiersze_idx_ml)) for r in lista])
    kandydaci = sorted((r for r in wyniki if r["zweryfikowana"] and r["pewnosc"] == "WYSOKI" and not r["poza_ml"]
                        and r["potencjal"]), key=lambda r: -r["potencjal"])[: config.KAL_TOP_N]
    zapisz_csv(wyjscie / "kalibracja_top20.csv",
               ["id_oferty", "marka", "model", "rocznik", "przebieg_km", "cena_pln", "cena_skalibrowana_sql", "cena_skalibrowana_ml",
                "odch_skal_sql_pct", "potencjal_pln", "poziom_kaskady", "ocena_otomoto", "miasto", "url"],
               [[r["id_oferty"], r["marka"], r["model"], r["rocznik"], r["przebieg"], r["cena"], r["skal_sql"], r["skal_ml"],
                 r["odch_sql"], r["potencjal"], r["poz_sql"], r["ocena"], r["miasto"], r["url"]] for r in kandydaci])

    # Raport tekstowy
    def glob(wiersze: list[dict[str, Any]]) -> dict[str, Any] | None:
        return next((r for r in wiersze if r["poziom"] == 4), None)

    L = [f"RAPORT KALIBRACJI OUT-OF-TIME ({datetime.now():%Y-%m-%d %H:%M})", "=" * 78,
         f"Baza referencyjna: {f(n_ref)} ofert POPRAWNYCH (zamrożona; nie zmieniana). Zbiór porównawczy: uruchomienie #{id_run}, "
         f"{f(n)} ofert POPRAWNYCH.", f"Model ML: {info_ml}", ""]
    for o in ostrzezenia:
        L.append(f"UWAGA: {o}")
    L += ["", "1. POKRYCIE BAZ ARCHIWALNYCH",
          f"  wycena SQL (kaskada P1-P4): {f(ok_sql.sum())} z {f(n)} ({100 * ok_sql.mean():.1f}%); poziomy: "
          + ", ".join(f"P{p}={int((poz_sql[ok_sql] == p).sum())}" for p in (1, 2, 3, 4)),
          f"  wycena ML (zamrożony model): {f(ok_ml.sum())} z {f(n)}; poza domeną modelu: {int(poza_ml[ok_ml].sum())}", "",
          "2. FLAGI (oferty NIE są usuwane; wykluczane tylko z liczenia indeksu)",
          f"  OUTLIER_KALIBRACJI: {int(outlier.sum())} (przebieg > {f(config.KAL_MAX_PRZEBIEG_KM)} km, cena > {f(config.KAL_MAX_CENA_PLN)} PLN "
          f"lub |z| wskaźnika > {config.KAL_Z_ODSTAJACE})",
          f"  PODEJRZENIE_NOWE:   {int(nowe.sum())} (przebieg <= {config.KAL_PRZEBIEG_NOWE_KM} km lub nowe/demo w opisie)",
          f"  RYZYKO_OPISU:       {int(ryzyko.sum())} (uszkodzenia, wyciek, RHD, do poprawek, brak OC w tytule/opisie)",
          f"  razem wykluczone z indeksu: {int((flagi & (ok_sql | ok_ml)).sum())}; w indeksie SQL: {int(idx_sql_mask.sum())}, ML: {int(idx_ml_mask.sum())}", ""]
    for baza, wiersze_i, ok, r_all, mask in (("SQL", wiersze_idx_sql, ok_sql, r_sql, idx_sql_mask), ("ML", wiersze_idx_ml, ok_ml, r_ml, idx_ml_mask)):
        g = glob(wiersze_i)
        L.append(f"3{'a' if baza == 'SQL' else 'b'}. INDEKS ZMIANY CEN - baza {baza} (cena świeża / wycena archiwalna)")
        if ok.any():
            m0, q10, q30, iqr0 = mediana_iqr(r_all[ok])
            L.append(f"  PRZED odfiltrowaniem flag: N={f(ok.sum())}  mediana={m0:.3f}  IQR={iqr0:.3f} (Q1={q10:.3f}, Q3={q30:.3f})")
        if g:
            L.append(f"  PO odfiltrowaniu flag:     N={f(g['n'])}  mediana={g['mediana']:.3f}  IQR={g['iqr']:.3f} "
                     f"(Q1={g['q1']:.3f}, Q3={g['q3']:.3f})  => przesunięcie cen {100 * (g['mediana'] - 1):+.1f}%")
            if g["n"] < 100:
                L.append("  UWAGA: mały N globalnego indeksu - traktuj jako orientacyjny.")
        else:
            L.append("  brak indeksu (zbyt mało ofert z poprawną bazą)")
        for poz, nazwa in ((1, "marka+model+rocznik"), (2, "marka+rocznik"), (3, "marka")):
            L.append(f"  poziom {poz} ({nazwa}): {sum(1 for r in wiersze_i if r['poziom'] == poz)} grup spełnia próg N")
        marki = sorted((r for r in wiersze_i if r["poziom"] == 3), key=lambda r: -r["n"])[:8]
        if marki:
            L.append("  największe marki: " + "; ".join(f"{r['marka']} {r['mediana']:.2f} (N={r['n']}, IQR={r['iqr']:.2f})" for r in marki))
        L.append("")
    zap = [r for r in wyniki if r["status"] != "BRAK_BAZY"]
    L += ["4. STATUSY PO KALIBRACJI (baza SQL, a gdy jej brak - ML)",
          "  " + ", ".join(f"{k}: {sum(1 for r in wyniki if r['status'] == k)}" for k in KLASY_NASZE),
          f"  zgodność skalibrowanych cen SQL vs ML (<= {config.ML_PROG_ZGODNOSCI_PCT:.0f}%): "
          f"{100 * np.mean([r['zgodnosc'] for r in wyniki if r['zgodnosc'] is not None]):.1f}%"
          if any(r["zgodnosc"] is not None for r in wyniki) else "  brak par SQL/ML do porównania",
          f"  oferty zweryfikowane (SILNA_OKAZJA w obu bazach, bez flag): {sum(r['zweryfikowana'] for r in wyniki)}", "",
          "5. ZGODNOŚĆ Z priceEvaluation OTOMOTO (kontrola zewnętrzna; nigdy cecha modelu)"]
    L += zgodnosc_txt
    below = [r for r in wyniki if r["ocena"] == "BELOW"]
    L += [f"  Otomoto 'below' ({len(below)}): z ryzykiem w opisie wg naszych reguł: {sum(r['ryzyko'] for r in below)}, "
          f"podejrzenie nowego: {sum(r['nowe'] for r in below)}, outlier: {sum(r['outlier'] for r in below)}",
          f"  nasze SILNA_OKAZJA ({sum(1 for r in wyniki if r['status'] == 'SILNA_OKAZJA')}) a Otomoto 'in'/'above': "
          f"{sum(1 for r in wyniki if r['status'] == 'SILNA_OKAZJA' and r['ocena'] in ('IN', 'ABOVE'))}",
          "  Macierz szczegółowa: zgodnosc_otomoto_vs_nasz_system.csv", "",
          f"6. TOP {config.KAL_TOP_N} KANDYDATÓW (zweryfikowane w SQL i ML, pewność WYSOKI, bez flag; sort wg potencjału PLN)"]
    if not kandydaci:
        L.append("  brak ofert spełniających wszystkie warunki")
    for k, r in enumerate(kandydaci, 1):
        L.append(f"  {k:>2}. {r['marka']} {r['model']} {r['rocznik']}, {f(r['przebieg'])} km: {f(r['cena'])} PLN vs skal. {f(r['skal_sql'])} "
                 f"({r['odch_sql']:+.1f}%), Otomoto: {r['ocena'] or 'brak'}  {r['url'] or ''}")
    L += ["", "OGRANICZENIA",
          f"  - {f(n)} ofert to kalibracja makro/marek (przesunięcie poziomu cen), NIE pełny retraining; modele rzadkie dostają indeks marki lub globalny.",
          "  - Oferta wchodzi do własnej mediany indeksu (przy małych N wygładza to odchylenie); indeks liczony tylko z ofert bez flag.",
          "  - Ceny ofertowe, nie transakcyjne; brak pola stanu technicznego - ryzyko wynika wyłącznie z opisów (reguły z negacjami)."]
    tekst = "\n".join(L)
    (wyjscie / "raport_kalibracji.txt").write_text(tekst + "\n", encoding="utf-8")
    init_db.zarejestruj_etap(conn, "KALIBRACJA", n, {"id_kalibracji": id_kal, "id_modelu": id_modelu,
                             "n_indeks_sql": int(idx_sql_mask.sum()), "n_indeks_ml": int(idx_ml_mask.sum())},
                             id_uruchomienia=id_run, komentarz=info_ml)
    print(tekst)
    print(f"\nZapisano: {wyjscie / 'raport_kalibracji.txt'} oraz 3 pliki CSV (podsumowanie, zgodność, top20); tabele kalibracja_indeksy, wyceny_skalibrowane.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
