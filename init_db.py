#!/usr/bin/env python3
"""Inicjalizacja bazy SQLite `rynek_aut.db`: tabele, ograniczenia CHECK, indeksy, widoki.

Użycie:
    python init_db.py                 # tworzy brakujące obiekty, odtwarza widoki (dane zostają)
    python init_db.py --reset --tak   # kasuje bazę i tworzy ją od zera (też migracja ze starszego schematu)
    python init_db.py --db inna.db    # inna ścieżka bazy

Skrypt jest idempotentny. Widoki są zawsze odtwarzane, więc po zmianie progów
w config.py wystarczy uruchomić go ponownie.

Wersja schematu (PRAGMA user_version) = WERSJA_SCHEMATU. Baza ze starszego schematu NIE jest
migrowana po cichu: nowe pola (cechy auta, status NOWE) wymagają ponownego importu CSV,
dlatego skrypty zatrzymują się z jasnym komunikatem i wskazują `--reset`.

Uwaga projektowa: ograniczenia CHECK w tabeli `oferty` są „ostatnią linią obrony"
i są celowo SZERSZE niż reguły biznesowe z config.py (te egzekwuje ETL i loguje do
`logi_jakosci`). Dzięki temu zmiana progów w config.py nie wymaga migracji schematu.
"""

import argparse
import sqlite3
import sys
from pathlib import Path
from typing import Final, Sequence

import config

WERSJA_SCHEMATU: Final[int] = 5

# ---------------------------------------------------------------------------
# DDL: tabele
# ---------------------------------------------------------------------------
DDL_TABELE: tuple[str, ...] = (
    # Audyt każdego uruchomienia ETL. Liczniki aktualizowane w tej samej
    # transakcji co wstawiane dane, więc dwa CHECK-i poniżej (bilans wierszy)
    # muszą być spełnione po każdym commicie.
    """
    CREATE TABLE IF NOT EXISTS uruchomienia_etl (
        id_uruchomienia        INTEGER PRIMARY KEY AUTOINCREMENT,
        plik_zrodlowy          TEXT    NOT NULL,
        rozmiar_pliku_bajty    INTEGER,
        czas_startu            TEXT    NOT NULL,
        czas_konca             TEXT,
        status                 TEXT    NOT NULL DEFAULT 'W_TOKU'
                               CHECK (status IN ('W_TOKU', 'ZAKONCZONE', 'BLAD', 'PRZERWANE')),
        kodowanie              TEXT,
        separator              TEXT,
        mapowanie_kolumn_json  TEXT,
        config_hash            TEXT,
        rola                   TEXT    NOT NULL DEFAULT 'REFERENCYJNY'
                               CHECK (rola IN ('REFERENCYJNY', 'POROWNAWCZY')),
        wiersze_wczytane       INTEGER NOT NULL DEFAULT 0 CHECK (wiersze_wczytane       >= 0),
        wiersze_zaakceptowane  INTEGER NOT NULL DEFAULT 0 CHECK (wiersze_zaakceptowane  >= 0),
        wiersze_poprawne       INTEGER NOT NULL DEFAULT 0 CHECK (wiersze_poprawne       >= 0),
        wiersze_uszkodzone     INTEGER NOT NULL DEFAULT 0 CHECK (wiersze_uszkodzone     >= 0),
        wiersze_inna_waluta    INTEGER NOT NULL DEFAULT 0 CHECK (wiersze_inna_waluta    >= 0),
        wiersze_nowe           INTEGER NOT NULL DEFAULT 0 CHECK (wiersze_nowe           >= 0),
        wiersze_odrzucone      INTEGER NOT NULL DEFAULT 0 CHECK (wiersze_odrzucone      >= 0),
        wiersze_zduplikowane   INTEGER NOT NULL DEFAULT 0 CHECK (wiersze_zduplikowane   >= 0),
        komunikat_bledu        TEXT,
        CHECK (wiersze_zaakceptowane =
               wiersze_poprawne + wiersze_uszkodzone + wiersze_inna_waluta + wiersze_nowe),
        CHECK (wiersze_wczytane =
               wiersze_zaakceptowane + wiersze_odrzucone + wiersze_zduplikowane)
    )
    """,
    # Oferty zaakceptowane (przeszły walidację krytyczną). Status jakości
    # rozdziela je na: POPRAWNE (wchodzą do wyceny aut używanych), USZKODZONE, INNA_WALUTA
    # i NOWE (zapisane, ale odseparowane od mediany PLN aut używanych, sprawnych).
    """
    CREATE TABLE IF NOT EXISTS oferty (
        id_oferty        INTEGER PRIMARY KEY AUTOINCREMENT,
        id_uruchomienia  INTEGER NOT NULL REFERENCES uruchomienia_etl (id_uruchomienia),
        nr_wiersza_csv   INTEGER NOT NULL,
        id_zrodlowe      TEXT,
        rola             TEXT    NOT NULL DEFAULT 'REFERENCYJNY' CHECK (rola IN ('REFERENCYJNY', 'POROWNAWCZY')),
        marka            TEXT    NOT NULL CHECK (length(marka) > 0),
        model            TEXT    NOT NULL CHECK (length(model) > 0),
        rocznik          INTEGER NOT NULL CHECK (rocznik BETWEEN 1900 AND 2100),
        przebieg_km      INTEGER NOT NULL CHECK (przebieg_km BETWEEN 0 AND 5000000),
        cena             REAL    NOT NULL CHECK (cena > 0),
        waluta           TEXT    NOT NULL CHECK (length(waluta) > 0),
        paliwo           TEXT,
        lokalizacja      TEXT,
        moc_km           INTEGER CHECK (moc_km IS NULL OR moc_km BETWEEN 1 AND 5000),
        pojemnosc_cm3    INTEGER CHECK (pojemnosc_cm3 IS NULL OR pojemnosc_cm3 BETWEEN 1 AND 50000),
        skrzynia         TEXT,
        naped            TEXT,
        nadwozie         TEXT,
        tytul            TEXT,
        opis             TEXT,
        faktura_vat      INTEGER CHECK (faktura_vat IS NULL OR faktura_vat IN (0, 1)),
        pochodzenie      TEXT,
        region           TEXT,
        wersja           TEXT,
        typ_sprzedawcy   TEXT,
        ocena_zewnetrzna TEXT CHECK (ocena_zewnetrzna IS NULL OR ocena_zewnetrzna IN ('BELOW', 'IN', 'ABOVE')),
        url_ogloszenia   TEXT,
        data_ogloszenia  TEXT,
        data_pobrania    TEXT,
        stan_oryginalny  TEXT,
        czy_uszkodzony   INTEGER NOT NULL DEFAULT 0 CHECK (czy_uszkodzony IN (0, 1)),
        czy_nowe         INTEGER NOT NULL DEFAULT 0 CHECK (czy_nowe IN (0, 1)),
        status_jakosci   TEXT    NOT NULL
                         CHECK (status_jakosci IN ('POPRAWNE', 'USZKODZONE', 'INNA_WALUTA', 'NOWE')),
        klucz_biznesowy  INTEGER NOT NULL,
        zaladowano       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime')),
        CHECK (status_jakosci <> 'POPRAWNE'
               OR (waluta = 'PLN' AND czy_uszkodzony = 0 AND czy_nowe = 0))
    )
    """,
    # Każdy problem wykryty w wierszu = jeden wpis. Wiersz z wieloma problemami
    # ma wiele wpisów; dokładnie jeden (rozstrzygający o jego losie) ma
    # czy_przyczyna_glowna = 1.
    """
    CREATE TABLE IF NOT EXISTS logi_jakosci (
        id_logu              INTEGER PRIMARY KEY AUTOINCREMENT,
        id_uruchomienia      INTEGER NOT NULL REFERENCES uruchomienia_etl (id_uruchomienia),
        nr_wiersza_csv       INTEGER,
        kod_bledu            TEXT    NOT NULL,
        kategoria            TEXT    NOT NULL,
        poziom               TEXT    NOT NULL CHECK (poziom IN ('INFO', 'OSTRZEZENIE', 'BLAD')),
        czy_przyczyna_glowna INTEGER NOT NULL DEFAULT 0 CHECK (czy_przyczyna_glowna IN (0, 1)),
        szczegoly            TEXT,
        surowy_rekord_json   TEXT,
        czas_zapisu          TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime'))
    )
    """,
    # Metadane treningu modelu ML (model_wyceny_ml.py); ostatni wiersz = aktualny model.
    """
    CREATE TABLE IF NOT EXISTS modele_ml (
        id_modelu        INTEGER PRIMARY KEY AUTOINCREMENT,
        czas_treningu    TEXT    NOT NULL,
        liczba_wierszy   INTEGER NOT NULL CHECK (liczba_wierszy >= 0),
        liczba_foldow    INTEGER NOT NULL CHECK (liczba_foldow >= 2),
        cechy_json       TEXT,
        parametry_json   TEXT,
        mae_pln          REAL,
        rmse_pln         REAL,
        mape_pct         REAL,
        medae_pln        REAL,
        metryki_json     TEXT,
        config_hash      TEXT,
        metryki_segmentowe_json TEXT,
        sciezka_modelu   TEXT,
        hash_modelu      TEXT
    )
    """,
    # Wycena ML dla każdej oferty POPRAWNEJ; predykcja zawsze out-of-sample (K-fold),
    # więc nie „zna" ceny własnej oferty. Przy każdym treningu tabela jest zastępowana.
    """
    CREATE TABLE IF NOT EXISTS wyceny_ml (
        id_oferty               INTEGER PRIMARY KEY REFERENCES oferty (id_oferty),
        id_uruchomienia         INTEGER NOT NULL REFERENCES uruchomienia_etl (id_uruchomienia),
        id_modelu               INTEGER NOT NULL REFERENCES modele_ml (id_modelu),
        fold                    INTEGER,
        cena_ml                 REAL    NOT NULL CHECK (cena_ml > 0),
        odchylenie_ml_pct       REAL    NOT NULL,
        blad_wzgl_sql_pct       REAL,
        flaga_zgodnosci_sql_ml  INTEGER CHECK (flaga_zgodnosci_sql_ml IN (0, 1)),
        przedzial_dol_pln       REAL,
        przedzial_gora_pln      REAL,
        blad_oczekiwany_pln     REAL,
        flaga_poza_domena_ml    INTEGER NOT NULL DEFAULT 0 CHECK (flaga_poza_domena_ml IN (0, 1)),
        powod_poza_domena       TEXT,
        fallback_cech           INTEGER NOT NULL DEFAULT 0 CHECK (fallback_cech IN (0, 1)),
        segment_cenowy          TEXT
    )
    """,
    # Cechy z opisów (analiza_tekstu.py). Brak wiersza = opis nie był analizowany (NIE "brak problemów").
    # Flagi: 1 = fraza wykryta w kontekście twierdzącym; negacje ("bez wypadku") nie ustawiają flag ryzyka.
    """
    CREATE TABLE IF NOT EXISTS cechy_tekstowe (
        id_oferty            INTEGER PRIMARY KEY REFERENCES oferty (id_oferty),
        id_uruchomienia      INTEGER NOT NULL REFERENCES uruchomienia_etl (id_uruchomienia),
        zrodlo               TEXT    NOT NULL CHECK (zrodlo IN ('REGULY', 'ZEWNETRZNY', 'REGULY+ZEWNETRZNY')),
        uszk_mechaniczne     INTEGER NOT NULL DEFAULT 0 CHECK (uszk_mechaniczne IN (0, 1)),
        uszk_blacharskie     INTEGER NOT NULL DEFAULT 0 CHECK (uszk_blacharskie IN (0, 1)),
        wyciek               INTEGER NOT NULL DEFAULT 0 CHECK (wyciek IN (0, 1)),
        rhd_anglik           INTEGER NOT NULL DEFAULT 0 CHECK (rhd_anglik IN (0, 1)),
        fv23                 INTEGER NOT NULL DEFAULT 0 CHECK (fv23 IN (0, 1)),
        aso                  INTEGER NOT NULL DEFAULT 0 CHECK (aso IN (0, 1)),
        rozrzad_wymieniony   INTEGER NOT NULL DEFAULT 0 CHECK (rozrzad_wymieniony IN (0, 1)),
        pierwszy_wlasciciel  INTEGER NOT NULL DEFAULT 0 CHECK (pierwszy_wlasciciel IN (0, 1)),
        bezwypadkowy         INTEGER NOT NULL DEFAULT 0 CHECK (bezwypadkowy IN (0, 1)),
        powypadkowy          INTEGER NOT NULL DEFAULT 0 CHECK (powypadkowy IN (0, 1)),
        do_poprawek          INTEGER NOT NULL DEFAULT 0 CHECK (do_poprawek IN (0, 1)),
        brak_oc              INTEGER NOT NULL DEFAULT 0 CHECK (brak_oc IN (0, 1)),
        salon_pl             INTEGER NOT NULL DEFAULT 0 CHECK (salon_pl IN (0, 1)),
        nowe_demo            INTEGER NOT NULL DEFAULT 0 CHECK (nowe_demo IN (0, 1)),
        zrodlo_stanu         TEXT    NOT NULL DEFAULT 'BRAK' CHECK (zrodlo_stanu IN ('KOLUMNA', 'OPIS', 'OBA', 'BRAK')),
        ryzyko_opisu         INTEGER NOT NULL DEFAULT 0 CHECK (ryzyko_opisu >= 0),
        szczegoly_json       TEXT,
        wersja_regul         TEXT,
        czas_analizy         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime'))
    )
    """,
    # Kandydaci lejka (lejek.py): tylko oni dostają ciężkie kroki; kontrolna próbka "reszty" ma czy_kontrola = 1.
    """
    CREATE TABLE IF NOT EXISTS lejek_kandydaci (
        id_oferty        INTEGER PRIMARY KEY REFERENCES oferty (id_oferty),
        id_uruchomienia  INTEGER NOT NULL REFERENCES uruchomienia_etl (id_uruchomienia),
        powody           TEXT    NOT NULL,
        czy_kontrola     INTEGER NOT NULL DEFAULT 0 CHECK (czy_kontrola IN (0, 1)),
        status_sql       TEXT    NOT NULL,
        id_etapu         INTEGER
    )
    """,
    # Rejestr etapów przetwarzania: kto/kiedy/z jaką konfiguracją (config_hash) - odtwarzalność na audycie.
    """
    CREATE TABLE IF NOT EXISTS rejestr_etapow (
        id_etapu         INTEGER PRIMARY KEY AUTOINCREMENT,
        etap             TEXT    NOT NULL CHECK (etap IN ('ETL', 'LEJEK', 'TEKST', 'ML', 'ANALIZA', 'KALIBRACJA')),
        czas             TEXT    NOT NULL,
        config_hash      TEXT    NOT NULL,
        id_uruchomienia  INTEGER,
        liczba_wierszy   INTEGER,
        parametry_json   TEXT,
        komentarz        TEXT
    )
    """,
    # v5: indeks zmiany cen (świeża próbka porównawcza / zamrożone archiwum), kaskadowo: poziom 1 (marka+model+rocznik),
    # 2 (marka+rocznik), 3 (marka), 4 (globalny). Odporna mediana + IQR + N; n_przed/mediana_przed = przed odfiltrowaniem flag.
    """
    CREATE TABLE IF NOT EXISTS kalibracja_indeksy (
        id_indeksu       INTEGER PRIMARY KEY AUTOINCREMENT,
        id_kalibracji    INTEGER NOT NULL,
        id_uruchomienia  INTEGER NOT NULL REFERENCES uruchomienia_etl (id_uruchomienia),
        baza             TEXT    NOT NULL CHECK (baza IN ('SQL', 'ML')),
        poziom           INTEGER NOT NULL CHECK (poziom BETWEEN 1 AND 4),
        marka            TEXT,
        model            TEXT,
        rocznik          INTEGER,
        n                INTEGER NOT NULL CHECK (n >= 0),
        mediana          REAL,
        q1               REAL,
        q3               REAL,
        iqr              REAL,
        n_przed          INTEGER,
        mediana_przed    REAL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS wyceny_skalibrowane (
        id_oferty               INTEGER PRIMARY KEY REFERENCES oferty (id_oferty),
        id_uruchomienia         INTEGER NOT NULL REFERENCES uruchomienia_etl (id_uruchomienia),
        id_kalibracji           INTEGER NOT NULL,
        id_modelu               INTEGER,
        cena_pln                REAL    NOT NULL,
        wycena_sql_archiwum     REAL,
        poziom_kaskady_archiwum INTEGER,
        pewnosc_archiwum        TEXT,
        wycena_ml_archiwum      REAL,
        flaga_poza_domena_ml    INTEGER CHECK (flaga_poza_domena_ml IN (0, 1)),
        wskaznik_zmiany_sql     REAL,
        wskaznik_zmiany_ml      REAL,
        poziom_indeksu_sql      INTEGER,
        indeks_sql              REAL,
        poziom_indeksu_ml       INTEGER,
        indeks_ml               REAL,
        cena_skalibrowana_sql   REAL,
        cena_skalibrowana_ml    REAL,
        odch_skal_sql_pct       REAL,
        odch_skal_ml_pct        REAL,
        status_skalibrowany     TEXT    NOT NULL,
        zgodnosc_sql_ml         INTEGER CHECK (zgodnosc_sql_ml IN (0, 1)),
        flaga_outlier_kalibracji INTEGER NOT NULL DEFAULT 0 CHECK (flaga_outlier_kalibracji IN (0, 1)),
        flaga_podejrzenie_nowe  INTEGER NOT NULL DEFAULT 0 CHECK (flaga_podejrzenie_nowe IN (0, 1)),
        flaga_ryzyko_opisu      INTEGER NOT NULL DEFAULT 0 CHECK (flaga_ryzyko_opisu IN (0, 1)),
        czy_w_indeksie          INTEGER NOT NULL DEFAULT 0 CHECK (czy_w_indeksie IN (0, 1)),
        zweryfikowana           INTEGER NOT NULL DEFAULT 0 CHECK (zweryfikowana IN (0, 1)),
        ocena_zewnetrzna        TEXT,
        potencjal_kal_pln       REAL
    )
    """,
)

# ---------------------------------------------------------------------------
# DDL: indeksy
# ---------------------------------------------------------------------------
DDL_INDEKSY: tuple[str, ...] = (
    "CREATE UNIQUE INDEX IF NOT EXISTS ux_oferty_klucz      ON oferty (rola, klucz_biznesowy)",
    "CREATE INDEX IF NOT EXISTS idx_kal_indeksy            ON kalibracja_indeksy (id_kalibracji, baza, poziom)",
    "CREATE INDEX IF NOT EXISTS idx_wyceny_skal_uruch      ON wyceny_skalibrowane (id_uruchomienia, status_skalibrowany)",
    "CREATE INDEX IF NOT EXISTS idx_oferty_marka_model      ON oferty (marka, model)",
    "CREATE INDEX IF NOT EXISTS idx_oferty_rocznik         ON oferty (rocznik)",
    "CREATE INDEX IF NOT EXISTS idx_oferty_przebieg        ON oferty (przebieg_km)",
    "CREATE INDEX IF NOT EXISTS idx_oferty_cena            ON oferty (cena)",
    "CREATE INDEX IF NOT EXISTS idx_oferty_waluta          ON oferty (waluta)",
    "CREATE INDEX IF NOT EXISTS idx_oferty_status          ON oferty (status_jakosci)",
    "CREATE INDEX IF NOT EXISTS idx_oferty_uruchomienie    ON oferty (id_uruchomienia)",
    # Indeksy złożone pod zapytania segmentowe i poziomy kaskady wyceny
    "CREATE INDEX IF NOT EXISTS idx_oferty_segment         ON oferty "
    "(rola, status_jakosci, marka, model, rocznik, przebieg_km, cena)",
    "CREATE INDEX IF NOT EXISTS idx_oferty_kaskada         ON oferty "
    "(rola, status_jakosci, marka, model, rocznik, paliwo, przebieg_km)",
    "CREATE INDEX IF NOT EXISTS idx_logi_uruchomienie      ON logi_jakosci (id_uruchomienia, kod_bledu)",
    "CREATE INDEX IF NOT EXISTS idx_logi_kategoria         ON logi_jakosci (kategoria, poziom)",
    "CREATE INDEX IF NOT EXISTS idx_logi_wiersz            ON logi_jakosci (id_uruchomienia, nr_wiersza_csv)",
    "CREATE INDEX IF NOT EXISTS idx_wyceny_ml_uruchomienie ON wyceny_ml (id_uruchomienia)",
    "CREATE INDEX IF NOT EXISTS idx_cechy_tekst_ryzyko     ON cechy_tekstowe (ryzyko_opisu)",
    "CREATE INDEX IF NOT EXISTS idx_cechy_tekst_uruch      ON cechy_tekstowe (id_uruchomienia)",
    "CREATE INDEX IF NOT EXISTS idx_lejek_uruchomienie     ON lejek_kandydaci (id_uruchomienia, czy_kontrola)",
    "CREATE INDEX IF NOT EXISTS idx_rejestr_etap           ON rejestr_etapow (etap, id_etapu)",
)

# Kolejność ma znaczenie: widoki zależne na końcu (przy DROP – w odwrotnej kolejności).
NAZWY_WIDOKOW: tuple[str, ...] = (
    "v_oferty_poprawne",
    "v_statystyki_segmentow",
    "v_scoring_okazji",
    "v_ranking_modeli",
    "v_jakosc_danych",
    "v_kaskada_p1",
    "v_kaskada_p2",
    "v_kaskada_p3",
    "v_kaskada_okno_rocznika",
    "v_kaskada_p4",
    "v_wycena_kaskadowa",
    "v_wycena_zweryfikowana",
    "v_kalkulator_roi",
    "v_oferty_porownawcze",
)
NAZWY_TABEL: tuple[str, ...] = ("oferty", "logi_jakosci", "uruchomienia_etl", "modele_ml", "wyceny_ml",
                                "cechy_tekstowe", "lejek_kandydaci", "rejestr_etapow", "kalibracja_indeksy",
                                "wyceny_skalibrowane")


# ---------------------------------------------------------------------------
# DDL: widoki (parametry biznesowe wstrzykiwane z config.py)
# ---------------------------------------------------------------------------
def sql_ranking_modeli(zrodlo: str = "v_scoring_okazji") -> str:
    """Zapytanie rankingowe marka+model; `zrodlo` pozwala użyć tabeli tymczasowej
    zamiast widoku (analiza_biznesowa.py materializuje scoring raz, dla szybkości)."""
    return f"""
        SELECT marka,
               model,
               COUNT(*)                                                   AS liczba_ofert,
               SUM(CASE WHEN status_wyceny = 'SILNA_OKAZJA' THEN 1 ELSE 0 END)
                                                                          AS liczba_okazji,
               ROUND(COALESCE(SUM(potencjal_oszczednosci_pln), 0), 2)     AS suma_potencjalu_pln,
               ROUND(AVG(potencjal_oszczednosci_pln), 2)                  AS sr_potencjal_okazji_pln
        FROM {zrodlo}
        WHERE status_wyceny <> 'ZA_MALO_DANYCH'
        GROUP BY marka, model
    """


def sql_statystyki_grupy(zrodlo: str, klucze: Sequence[str]) -> str:
    """SELECT ze statystykami cen (N, średnia, min, max, mediana, Q1, Q3) w grupach `klucze`.

    SQLite nie ma MEDIAN(): mediana = średnia z dwóch środkowych pozycji (ROW_NUMBER / COUNT w oknie),
    kwartyle metodą najbliższej rangi (nearest-rank). Źródło musi mieć kolumnę `cena_pln`.
    """
    k = ", ".join(klucze)
    return f"""
        WITH uporzadkowane AS (
            SELECT {k}, cena_pln,
                   ROW_NUMBER() OVER (PARTITION BY {k} ORDER BY cena_pln) AS rn,
                   COUNT(*)     OVER (PARTITION BY {k})                   AS n
            FROM {zrodlo}
        )
        SELECT {k},
               MAX(n)                                                    AS liczba_ofert,
               ROUND(AVG(cena_pln), 2)                                   AS srednia_cena,
               MIN(cena_pln)                                             AS min_cena,
               MAX(cena_pln)                                             AS max_cena,
               AVG(CASE WHEN rn IN ((n + 1) / 2, (n + 2) / 2) THEN cena_pln END) AS mediana_ceny,
               MAX(CASE WHEN rn = (n + 3) / 4     THEN cena_pln END)     AS q1_ceny,
               MAX(CASE WHEN rn = (3 * n + 3) / 4 THEN cena_pln END)     AS q3_ceny
        FROM uporzadkowane
        GROUP BY {k}
    """


def sql_widoki() -> dict[str, str]:
    """Zwraca słownik {nazwa_widoku: instrukcja CREATE VIEW}."""
    krok = config.PRZEDZIAL_PRZEBIEGU_KM
    n_min = config.MIN_OFERT_W_SEGMENCIE
    prog_anomalii = config.PROG_ANOMALII_PCT
    prog_okazji = config.PROG_OKAZJI_PCT
    prog_powyzej = config.PROG_POWYZEJ_RYNKU_PCT
    seg_paliwo = "COALESCE(o.paliwo, 'BRAK')" if config.SEGMENT_WG_PALIWA else "'WSZYSTKIE'"
    klucz = "marka, model, rocznik, przedzial_km_idx, segment_paliwo"
    okno = config.KASKADA_OKNO_ROCZNIKA
    pewnosc = " ".join(f"WHEN {p} THEN '{etykieta}'" for p, etykieta in sorted(config.PEWNOSC_POZIOMU.items()))

    # BR-01/BR-02: tylko oferty używane, sprawne, w PLN; segment = klucz + koszyk przebiegu.
    v_poprawne = f"""
        CREATE VIEW v_oferty_poprawne AS
        SELECT o.id_oferty,
               o.id_uruchomienia,
               o.nr_wiersza_csv,
               o.id_zrodlowe,
               o.marka,
               o.model,
               o.rocznik,
               o.przebieg_km,
               o.cena                                                   AS cena_pln,
               o.paliwo,
               COALESCE(o.paliwo, 'BRAK')                               AS paliwo_klucz,
               o.lokalizacja,
               o.moc_km,
               o.pojemnosc_cm3,
               o.skrzynia,
               o.naped,
               o.nadwozie,
               o.przebieg_km / {krok}                                   AS przedzial_km_idx,
               (o.przebieg_km / {krok}) * {krok}                        AS przedzial_km_od,
               (o.przebieg_km / {krok}) * {krok} + {krok}               AS przedzial_km_do,
               printf('%d-%d tys. km', (o.przebieg_km / {krok}) * {krok} / 1000,
                      ((o.przebieg_km / {krok}) * {krok} + {krok}) / 1000)
                                                                        AS przedzial_km_opis,
               {seg_paliwo}                                             AS segment_paliwo,
               CAST(strftime('%Y', 'now') AS INTEGER) - o.rocznik       AS wiek_lat
        FROM oferty o
        WHERE o.status_jakosci = 'POPRAWNE' AND o.rola = '{config.ROLA_REFERENCYJNA}'
    """

    # BR-03/BR-04: statystyki segmentu (pojedynczy koszyk; „stara" wycena N = MIN_OFERT_W_SEGMENCIE).
    v_statystyki = f"""
        CREATE VIEW v_statystyki_segmentow AS
        WITH uporzadkowane AS (
            SELECT marka, model, rocznik, przedzial_km_idx, przedzial_km_opis,
                   segment_paliwo, cena_pln,
                   ROW_NUMBER() OVER (PARTITION BY {klucz} ORDER BY cena_pln) AS rn,
                   COUNT(*)     OVER (PARTITION BY {klucz})                   AS n
            FROM v_oferty_poprawne
        ),
        agregaty AS (
            SELECT marka, model, rocznik, przedzial_km_idx, segment_paliwo,
                   MAX(przedzial_km_opis)                                      AS przedzial_km_opis,
                   MAX(n)                                                      AS liczba_ofert,
                   ROUND(AVG(cena_pln), 2)                                     AS srednia_cena,
                   MIN(cena_pln)                                               AS min_cena,
                   MAX(cena_pln)                                               AS max_cena,
                   AVG(CASE WHEN rn IN ((n + 1) / 2, (n + 2) / 2) THEN cena_pln END)
                                                                               AS mediana_ceny,
                   MAX(CASE WHEN rn = (n + 3) / 4      THEN cena_pln END)      AS q1_ceny,
                   MAX(CASE WHEN rn = (3 * n + 3) / 4  THEN cena_pln END)      AS q3_ceny
            FROM uporzadkowane
            GROUP BY {klucz}
        )
        SELECT a.*,
               a.q3_ceny - a.q1_ceny                                           AS iqr_ceny,
               CASE WHEN a.liczba_ofert >= {n_min} THEN 1 ELSE 0 END           AS czy_wiarygodny
        FROM agregaty a
    """

    # BR-05..BR-08: scoring względem mediany JEDNEGO segmentu (punkt odniesienia dla porównania z kaskadą).
    v_scoring = f"""
        CREATE VIEW v_scoring_okazji AS
        WITH z_odchyleniem AS (
            SELECT p.id_oferty, p.id_uruchomienia, p.nr_wiersza_csv, p.id_zrodlowe,
                   p.marka, p.model, p.rocznik, p.przebieg_km, p.przedzial_km_opis,
                   p.paliwo, p.lokalizacja, p.wiek_lat, p.cena_pln,
                   s.liczba_ofert        AS liczba_ofert_w_segmencie,
                   s.czy_wiarygodny,
                   s.mediana_ceny, s.srednia_cena, s.min_cena, s.max_cena,
                   s.q1_ceny, s.q3_ceny, s.iqr_ceny,
                   ROUND((p.cena_pln - s.mediana_ceny) / s.mediana_ceny * 100.0, 4) AS odch
            FROM v_oferty_poprawne p
            JOIN v_statystyki_segmentow s
              ON  s.marka = p.marka AND s.model = p.model AND s.rocznik = p.rocznik
              AND s.przedzial_km_idx = p.przedzial_km_idx
              AND s.segment_paliwo = p.segment_paliwo
        )
        SELECT id_oferty, id_uruchomienia, nr_wiersza_csv, id_zrodlowe,
               marka, model, rocznik, przebieg_km, przedzial_km_opis, paliwo, lokalizacja,
               wiek_lat, cena_pln,
               liczba_ofert_w_segmencie, czy_wiarygodny,
               mediana_ceny, srednia_cena, min_cena, max_cena, q1_ceny, q3_ceny, iqr_ceny,
               ROUND(odch, 2) AS odchylenie_od_mediany_pct,
               CASE
                   WHEN czy_wiarygodny = 0               THEN 'ZA_MALO_DANYCH'
                   WHEN odch < {prog_anomalii}           THEN 'ANOMALIA_BLEDNE_DANE'
                   WHEN odch < {prog_okazji}             THEN 'SILNA_OKAZJA'
                   WHEN odch <= {prog_powyzej}           THEN 'CENA_RYNKOWA'
                   ELSE 'POWYZEJ_RYNKU'
               END AS status_wyceny,
               CASE WHEN czy_wiarygodny = 1 AND odch >= {prog_anomalii} AND odch < {prog_okazji}
                    THEN ROUND(mediana_ceny - cena_pln, 2)
               END AS potencjal_oszczednosci_pln,
               CASE WHEN cena_pln < q1_ceny - 1.5 * iqr_ceny
                      OR cena_pln > q3_ceny + 1.5 * iqr_ceny THEN 1 ELSE 0
               END AS poza_zakresem_iqr
        FROM z_odchyleniem
    """

    v_ranking = f"""
        CREATE VIEW v_ranking_modeli AS
        {sql_ranking_modeli("v_scoring_okazji")}
    """

    v_jakosc = """
        CREATE VIEW v_jakosc_danych AS
        SELECT l.id_uruchomienia,
               u.plik_zrodlowy,
               l.kategoria,
               l.kod_bledu,
               l.poziom,
               COUNT(*)                                       AS liczba_wpisow,
               SUM(l.czy_przyczyna_glowna)                    AS liczba_wierszy_przyczyna_glowna,
               ROUND(100.0 * SUM(l.czy_przyczyna_glowna) / NULLIF(u.wiersze_wczytane, 0), 3)
                                                              AS proc_wczytanych_wierszy
        FROM logi_jakosci l
        JOIN uruchomienia_etl u USING (id_uruchomienia)
        GROUP BY l.id_uruchomienia, l.kategoria, l.kod_bledu, l.poziom
    """

    # --- Kaskada wyceny: statystyki na czterech poziomach ogólności --------------------------------
    v_p1 = ("CREATE VIEW v_kaskada_p1 AS " + sql_statystyki_grupy(
        "v_oferty_poprawne", ["marka", "model", "rocznik", "paliwo_klucz", "przedzial_km_idx"]))
    v_p2 = ("CREATE VIEW v_kaskada_p2 AS " + sql_statystyki_grupy(
        "v_oferty_poprawne", ["marka", "model", "rocznik", "przedzial_km_idx"]))
    v_p3 = ("CREATE VIEW v_kaskada_p3 AS " + sql_statystyki_grupy(
        "v_oferty_poprawne", ["marka", "model", "rocznik"]))
    # Poziom 4: dla każdego rocznika bazowego ceny ofert z rocznika +/- okno (ta sama marka i model).
    v_okno = f"""
        CREATE VIEW v_kaskada_okno_rocznika AS
        SELECT b.marka, b.model, b.rocznik AS rocznik_bazowy, p.cena_pln
        FROM (SELECT DISTINCT marka, model, rocznik FROM v_oferty_poprawne) b
        JOIN v_oferty_poprawne p
          ON p.marka = b.marka AND p.model = b.model
         AND p.rocznik BETWEEN b.rocznik - {okno} AND b.rocznik + {okno}
    """
    v_p4 = ("CREATE VIEW v_kaskada_p4 AS " + sql_statystyki_grupy(
        "v_kaskada_okno_rocznika", ["marka", "model", "rocznik_bazowy"]))

    # BR-16: oferta dostaje medianę z pierwszego poziomu, który ma >= N ofert; brak poziomu => ZA_MALO_DANYCH.
    v_kaskada = f"""
        CREATE VIEW v_wycena_kaskadowa AS
        WITH laczone AS (
            SELECT p.id_oferty, p.id_uruchomienia, p.nr_wiersza_csv, p.id_zrodlowe,
                   p.marka, p.model, p.rocznik, p.przebieg_km, p.przedzial_km_opis,
                   p.paliwo, p.lokalizacja, p.wiek_lat, p.cena_pln,
                   p.moc_km, p.pojemnosc_cm3, p.skrzynia, p.naped, p.nadwozie,
                   s1.liczba_ofert AS n1, s1.mediana_ceny AS med1, s1.q1_ceny AS q1_1, s1.q3_ceny AS q3_1,
                   s2.liczba_ofert AS n2, s2.mediana_ceny AS med2, s2.q1_ceny AS q1_2, s2.q3_ceny AS q3_2,
                   s3.liczba_ofert AS n3, s3.mediana_ceny AS med3, s3.q1_ceny AS q1_3, s3.q3_ceny AS q3_3,
                   s4.liczba_ofert AS n4, s4.mediana_ceny AS med4, s4.q1_ceny AS q1_4, s4.q3_ceny AS q3_4
            FROM v_oferty_poprawne p
            LEFT JOIN v_kaskada_p1 s1
                   ON s1.marka = p.marka AND s1.model = p.model AND s1.rocznik = p.rocznik
                  AND s1.paliwo_klucz = p.paliwo_klucz AND s1.przedzial_km_idx = p.przedzial_km_idx
                  AND s1.liczba_ofert >= {n_min}
            LEFT JOIN v_kaskada_p2 s2
                   ON s2.marka = p.marka AND s2.model = p.model AND s2.rocznik = p.rocznik
                  AND s2.przedzial_km_idx = p.przedzial_km_idx AND s2.liczba_ofert >= {n_min}
            LEFT JOIN v_kaskada_p3 s3
                   ON s3.marka = p.marka AND s3.model = p.model AND s3.rocznik = p.rocznik
                  AND s3.liczba_ofert >= {n_min}
            LEFT JOIN v_kaskada_p4 s4
                   ON s4.marka = p.marka AND s4.model = p.model AND s4.rocznik_bazowy = p.rocznik
                  AND s4.liczba_ofert >= {n_min}
        ),
        wybor AS (
            SELECT laczone.*,
                   CASE WHEN n1 IS NOT NULL THEN 1 WHEN n2 IS NOT NULL THEN 2
                        WHEN n3 IS NOT NULL THEN 3 WHEN n4 IS NOT NULL THEN 4 END AS poziom_kaskady,
                   COALESCE(med1, med2, med3, med4)     AS mediana_ref,
                   COALESCE(n1, n2, n3, n4)             AS n_ref,
                   COALESCE(q1_1, q1_2, q1_3, q1_4)     AS q1_ref,
                   COALESCE(q3_1, q3_2, q3_3, q3_4)     AS q3_ref
            FROM laczone
        ),
        z_odch AS (
            SELECT wybor.*,
                   ROUND((cena_pln - mediana_ref) / mediana_ref * 100.0, 4) AS odch
            FROM wybor
        )
        SELECT id_oferty, id_uruchomienia, nr_wiersza_csv, id_zrodlowe,
               marka, model, rocznik, przebieg_km, przedzial_km_opis, paliwo, lokalizacja, wiek_lat,
               moc_km, pojemnosc_cm3, skrzynia, naped, nadwozie, cena_pln,
               poziom_kaskady,
               CASE poziom_kaskady {pewnosc} ELSE 'BRAK_DANYCH' END     AS poziom_pewnosci_wyceny,
               n_ref                                                    AS liczba_ofert_ref,
               mediana_ref, q1_ref, q3_ref, q3_ref - q1_ref             AS iqr_ref,
               ROUND(odch, 2)                                           AS odchylenie_od_mediany_pct,
               CASE
                   WHEN poziom_kaskady IS NULL      THEN 'ZA_MALO_DANYCH'
                   WHEN odch < {prog_anomalii}      THEN 'ANOMALIA_BLEDNE_DANE'
                   WHEN odch < {prog_okazji}        THEN 'SILNA_OKAZJA'
                   WHEN odch <= {prog_powyzej}      THEN 'CENA_RYNKOWA'
                   ELSE 'POWYZEJ_RYNKU'
               END                                                      AS status_wyceny,
               CASE WHEN poziom_kaskady IS NOT NULL AND odch >= {prog_anomalii} AND odch < {prog_okazji}
                    THEN ROUND(mediana_ref - cena_pln, 2)
               END                                                      AS potencjal_oszczednosci_pln
        FROM z_odch
    """

    # BR-18: okazja ZWERYFIKOWANA tylko, gdy SQL i ML są zgodne, cena ML mieści się w progach okazji (nie anomalia),
    # oferta nie jest poza domeną modelu, a opis nie niesie sygnałów ryzyka (inaczej OKAZJA_RYZYKO_OPISU).
    v_zweryfikowana = f"""
        CREATE VIEW v_wycena_zweryfikowana AS
        SELECT k.*,
               m.cena_ml, m.odchylenie_ml_pct, m.blad_wzgl_sql_pct, m.flaga_zgodnosci_sql_ml,
               m.przedzial_dol_pln, m.przedzial_gora_pln, m.blad_oczekiwany_pln,
               COALESCE(m.flaga_poza_domena_ml, 0)  AS flaga_poza_domena_ml,
               COALESCE(m.fallback_cech, 0)         AS fallback_cech,
               t.ryzyko_opisu, t.fv23, t.rhd_anglik, t.bezwypadkowy,
               CASE
                   WHEN k.status_wyceny = 'SILNA_OKAZJA' AND m.flaga_zgodnosci_sql_ml = 1
                        AND COALESCE(m.flaga_poza_domena_ml, 0) = 0
                        AND m.odchylenie_ml_pct >= {prog_anomalii} AND m.odchylenie_ml_pct < {prog_okazji}
                        AND COALESCE(t.ryzyko_opisu, 0) > 0
                        THEN 'OKAZJA_RYZYKO_OPISU'
                   WHEN k.status_wyceny = 'SILNA_OKAZJA' AND m.flaga_zgodnosci_sql_ml = 1
                        AND COALESCE(m.flaga_poza_domena_ml, 0) = 0
                        AND m.odchylenie_ml_pct >= {prog_anomalii} AND m.odchylenie_ml_pct < {prog_okazji}
                        THEN 'ZWERYFIKOWANA_OKAZJA'
                   WHEN k.status_wyceny = 'SILNA_OKAZJA' THEN 'OKAZJA_NIEPOTWIERDZONA_ML'
                   ELSE k.status_wyceny
               END AS status_zweryfikowany
        FROM v_wycena_kaskadowa k
        LEFT JOIN wyceny_ml m ON m.id_oferty = k.id_oferty
        LEFT JOIN cechy_tekstowe t ON t.id_oferty = k.id_oferty
    """

    # BR-19..BR-21: kalkulator ROI. UWAGA: ceny ofertowe, nie transakcyjne.
    sprzedaz = f"(1 - {config.ROI_BUFOR_NEGOCJACYJNY_PCT} / 100.0)"
    koszty = (f"(z.cena_pln * ({config.ROI_PCC_PCT} + {config.ROI_REZERWA_NAPRAW_PCT}) / 100.0"
              f" + {config.ROI_PAKIET_STARTOWY_PLN} + {config.ROI_KOSZTY_TRANSAKCYJNE_PLN}"
              f" + {config.ROI_TRANSPORT_PLN} + {config.ROI_KOSZT_SPRZEDAZY_PLN})")
    v_roi = f"""
        CREATE VIEW v_kalkulator_roi AS
        WITH k AS (
            SELECT z.*,
                   ROUND(z.mediana_ref * {sprzedaz}, 2)                         AS cena_sprzedazy_szac_pln,
                   ROUND({koszty}, 2)                                           AS koszty_dodatkowe_pln,
                   COUNT(*) OVER (PARTITION BY z.marka, z.model)                AS liczba_ofert_modelu
            FROM v_wycena_zweryfikowana z
        )
        SELECT k.*,
               ROUND(cena_sprzedazy_szac_pln - cena_pln - koszty_dodatkowe_pln, 2) AS zysk_szacowany_pln,
               ROUND(100.0 * (cena_sprzedazy_szac_pln - cena_pln - koszty_dodatkowe_pln)
                     / (cena_pln + koszty_dodatkowe_pln), 2)                       AS roi_pct
        FROM k
    """
    # v5: oferty zbioru POROWNAWCZEGO (Otomoto). Celowo osobny widok: nigdy nie zasila median, kaskady, lejka ani ML.
    v_porownawcze = f"""
        CREATE VIEW v_oferty_porownawcze AS
        SELECT o.id_oferty, o.id_uruchomienia, o.nr_wiersza_csv, o.id_zrodlowe, o.marka, o.model, o.rocznik,
               o.przebieg_km, o.cena AS cena_pln, o.paliwo, o.lokalizacja, o.region, o.wersja, o.typ_sprzedawcy,
               o.moc_km, o.pojemnosc_cm3, o.skrzynia, o.naped, o.nadwozie, o.pochodzenie, o.ocena_zewnetrzna,
               o.url_ogloszenia, o.data_ogloszenia, o.data_pobrania, o.tytul, o.opis,
               CAST(strftime('%Y', 'now') AS INTEGER) - o.rocznik AS wiek_lat
        FROM oferty o
        WHERE o.status_jakosci = 'POPRAWNE' AND o.rola = '{config.ROLA_POROWNAWCZA}'
    """

    return {
        "v_oferty_poprawne": v_poprawne,
        "v_statystyki_segmentow": v_statystyki,
        "v_scoring_okazji": v_scoring,
        "v_ranking_modeli": v_ranking,
        "v_jakosc_danych": v_jakosc,
        "v_kaskada_p1": v_p1,
        "v_kaskada_p2": v_p2,
        "v_kaskada_p3": v_p3,
        "v_kaskada_okno_rocznika": v_okno,
        "v_kaskada_p4": v_p4,
        "v_wycena_kaskadowa": v_kaskada,
        "v_wycena_zweryfikowana": v_zweryfikowana,
        "v_kalkulator_roi": v_roi,
        "v_oferty_porownawcze": v_porownawcze,
    }


# ---------------------------------------------------------------------------
# Operacje
# ---------------------------------------------------------------------------
def polacz(sciezka: Path) -> sqlite3.Connection:
    """Otwiera połączenie z sensownymi PRAGMA dla dużych zbiorów."""
    sciezka.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(sciezka)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute("PRAGMA cache_size = -131072")  # ok. 128 MB
    return conn


def sprawdz_wersje(conn: sqlite3.Connection) -> None:
    """Zatrzymuje program (SystemExit), gdy baza ma tabele w starszym schemacie."""
    wersja = conn.execute("PRAGMA user_version").fetchone()[0]
    ma_oferty = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'oferty'").fetchone() is not None
    if ma_oferty and wersja != WERSJA_SCHEMATU:
        raise SystemExit(
            f"Baza ma starszy schemat (wersja {wersja}, wymagana {WERSJA_SCHEMATU}). Nowe pola (opisy, cechy "
            "tekstowe, rejestr etapów, wyceny ML) wymagają ponownego importu danych (brak cichej migracji).\n"
            "Rozwiązanie: python init_db.py --reset --tak, a potem python etl_import.py <plik.csv>."
        )


def utworz_tabele_i_indeksy(conn: sqlite3.Connection) -> None:
    for ddl in DDL_TABELE:
        conn.execute(ddl)
    for ddl in DDL_INDEKSY:
        conn.execute(ddl)
    conn.execute(f"PRAGMA user_version = {WERSJA_SCHEMATU}")


def odtworz_widoki(conn: sqlite3.Connection) -> None:
    for nazwa in reversed(NAZWY_WIDOKOW):
        conn.execute(f"DROP VIEW IF EXISTS {nazwa}")
    widoki = sql_widoki()
    for nazwa in NAZWY_WIDOKOW:
        conn.execute(widoki[nazwa])


def zarejestruj_etap(conn: sqlite3.Connection, etap: str, liczba_wierszy: int | None = None,
                     parametry: dict[str, object] | None = None, id_uruchomienia: int | None = None,
                     komentarz: str | None = None) -> int:
    """Wpis do rejestru etapów (kto/kiedy/z jaką konfiguracją). Zwraca id_etapu."""
    import json
    from datetime import datetime
    with conn:
        kursor = conn.execute(
            "INSERT INTO rejestr_etapow (etap, czas, config_hash, id_uruchomienia, liczba_wierszy, "
            "parametry_json, komentarz) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (etap, datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), config.hash_konfiguracji(), id_uruchomienia,
             liczba_wierszy, json.dumps(parametry, ensure_ascii=False, default=str) if parametry else None,
             komentarz))
    assert kursor.lastrowid is not None
    return kursor.lastrowid


def zainicjalizuj(conn: sqlite3.Connection) -> None:
    """Pełna, idempotentna inicjalizacja (używana też przez etl_import.py)."""
    sprawdz_wersje(conn)
    utworz_tabele_i_indeksy(conn)
    odtworz_widoki(conn)
    conn.commit()


def baza_jest_zainicjalizowana(conn: sqlite3.Connection) -> bool:
    wymagane = {*NAZWY_TABEL, *NAZWY_WIDOKOW}
    istniejace = {w[0] for w in conn.execute("SELECT name FROM sqlite_master")}
    wersja = conn.execute("PRAGMA user_version").fetchone()[0]
    return wymagane <= istniejace and wersja == WERSJA_SCHEMATU


def usun_plik_bazy(sciezka: Path) -> None:
    for przyrostek in ("", "-wal", "-shm"):
        Path(str(sciezka) + przyrostek).unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    config.ustaw_utf8_konsoli()
    config.waliduj_konfiguracje()
    parser = argparse.ArgumentParser(description="Inicjalizacja bazy SQLite rynek_aut.db")
    parser.add_argument("--db", type=Path, default=config.SCIEZKA_BAZY, help="ścieżka pliku bazy")
    parser.add_argument("--reset", action="store_true", help="usuń istniejącą bazę i utwórz od zera")
    parser.add_argument("--tak", action="store_true", help="potwierdza --reset bez pytania")
    args = parser.parse_args(argv)

    if args.reset and args.db.exists():
        if not args.tak:
            odp = input(f"Usunąć WSZYSTKIE dane z {args.db}? Wpisz TAK aby potwierdzić: ")
            if odp.strip().upper() != "TAK":
                print("Anulowano.")
                return 1
        usun_plik_bazy(args.db)
        print(f"Usunięto istniejącą bazę: {args.db}")

    conn = polacz(args.db)
    try:
        zainicjalizuj(conn)
        tabele = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY 1")]
        indeksy = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'").fetchone()[0]
        widoki = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='view' ORDER BY 1")]
    finally:
        conn.close()

    print(f"Baza gotowa: {args.db} (schemat v{WERSJA_SCHEMATU})")
    print(f"  tabele : {', '.join(tabele)}")
    print(f"  indeksy: {indeksy}")
    print(f"  widoki : {', '.join(widoki)}")
    print(f"  progi  : N={config.MIN_OFERT_W_SEGMENCIE}, koszyk przebiegu={config.PRZEDZIAL_PRZEBIEGU_KM} km, "
          f"anomalia<{config.PROG_ANOMALII_PCT}%, okazja<{config.PROG_OKAZJI_PCT}%, "
          f"powyżej>{config.PROG_POWYZEJ_RYNKU_PCT}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
