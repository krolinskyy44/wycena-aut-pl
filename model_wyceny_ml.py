#!/usr/bin/env python3
"""Model wyceny ML (scikit-learn) v4: uczciwa ewaluacja, przedziały niepewności, weryfikacja SQL vs ML.

Użycie:
    python model_wyceny_ml.py                       # trening na wszystkich POPRAWNYCH, zapis dla kandydatów lejka
    python model_wyceny_ml.py --pelny-skan          # zapis wyceny ML dla wszystkich ofert
    python model_wyceny_ml.py --max-wierszy 100000  # trening na próbce (kandydaci zawsze w próbce)

ZBIÓR: uczy się wyłącznie na ofertach REFERENCYJNYCH (v_wycena_kaskadowa <- v_oferty_poprawne); oferty
zbioru porównawczego i kolumna ocena_zewnetrzna (priceEvaluation) nigdy nie trafiają do cech.

Zasady anty-wyciekowe (testowane w tests/test_niezmienniki.py):
  * Cel: log1p(cena); predykcje odwracane przez expm1.
  * Każda predykcja jest out-of-fold (K-fold): model nie widział oferty, którą wycenia.
  * Przycinanie skrajnych cen i wagi próbek liczone WYŁĄCZNIE ze zbioru treningowego folda; walidacja
    nigdy nie jest przycinana ani ważona (metryki dotyczą pełnej, "brudnej" populacji).
  * Target encoding marka_model: dla wierszy treningowych liczony wewnętrznym K-fold (bez własnego celu),
    dla wierszy walidacyjnych z całego treningu; częstość modelu także tylko z treningu.
  * Przedziały niepewności z residuali OOF w koszykach cen PRZEWIDYWANYCH (nie rzeczywistych).

Źródło wysokiego RMSE (patrz config.py, sekcja 7): skośność cen, ogony premium/egzotyków i brak cech
wariantowych. Skrypt wypisuje, jaka część błędu kwadratowego pochodzi z premium i z 1% największych pudeł.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

import config
import init_db

CECHY_KATEGORII = ("marka", "paliwo", "skrzynia", "naped", "nadwozie", "pochodzenie")
CECHY_LICZBOWE_BAZOWE = ("rocznik", "wiek_lat", "przebieg_km", "log_przebieg", "przebieg_na_rok")
CECHY_OPCJONALNE = ("moc_km", "pojemnosc_cm3", "skrzynia", "naped", "nadwozie")  # do fallback_cech
CECHY_TEKSTOWE = ("txt_ryzyko", "txt_fv23", "txt_rhd")
MIN_POKRYCIE_CECHY = round(1.0 - config.KOLUMNA_MAX_BRAKOW, 6)  # cecha z > 90% braków jest pomijana
CECHY_DOMENY = ("rocznik", "przebieg_km", "moc_km", "pojemnosc_cm3")

SQL_DANE = """
    SELECT v.id_oferty, v.id_uruchomienia, v.marka, v.model, v.paliwo, v.skrzynia, v.naped, v.nadwozie,
           v.rocznik, v.wiek_lat, v.przebieg_km, v.moc_km, v.pojemnosc_cm3, v.cena_pln, v.mediana_ref,
           v.poziom_kaskady, o.faktura_vat, o.pochodzenie, t.ryzyko_opisu, t.fv23, t.rhd_anglik,
           (l.id_oferty IS NOT NULL) AS w_lejku
    FROM v_wycena_kaskadowa v
    JOIN oferty o ON o.id_oferty = v.id_oferty
    LEFT JOIN cechy_tekstowe t ON t.id_oferty = v.id_oferty
    LEFT JOIN lejek_kandydaci l ON l.id_oferty = v.id_oferty
"""


def wymagaj_sklearn() -> None:
    try:
        import sklearn
    except ImportError:
        raise SystemExit("Brak biblioteki scikit-learn. Zainstaluj: pip install scikit-learn") from None
    wersja = tuple(int(x) for x in sklearn.__version__.split(".")[:2] if x.isdigit())
    if wersja < (1, 3):
        raise SystemExit(f"Wymagany scikit-learn >= 1.3 (zainstalowano {sklearn.__version__}): "
                         "pip install -U scikit-learn")


# ---------------------------------------------------------------------------
# Dane i cechy
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class Dane:
    ids: np.ndarray
    ids_run: np.ndarray
    cena: np.ndarray
    marka_model: np.ndarray                 # object (str)
    marka: np.ndarray                       # object (str)
    kat: dict[str, np.ndarray]              # kategorie jako object z NaN dla braków (tylko użyte)
    licz: dict[str, np.ndarray]             # cechy liczbowe float z NaN (tylko użyte)
    opcjonalne_uzyte: list[str]
    mediana_sql: np.ndarray
    poziom: np.ndarray                      # poziom kaskady (0 = brak)
    w_lejku: np.ndarray
    pominiete: list[str]
    tekst_uzyty: bool

    @property
    def n(self) -> int:
        return len(self.cena)


def _kol(wiersze: list[sqlite3.Row], nazwa: str) -> list[Any]:
    return [r[nazwa] for r in wiersze]


def zbuduj_dane(wiersze: list[sqlite3.Row], uzyj_kat: list[str] | None = None,
                uzyj_licz: list[str] | None = None) -> Dane:
    """Buduje macierze cech. Bez `uzyj_*`: wybór wg pokrycia (kolumny z > KOLUMNA_MAX_BRAKOW braków są pomijane).

    Z `uzyj_*` (zamrożony model): dokładnie ten zestaw i kolejność cech co w treningu; braki = NaN.
    """
    n = len(wiersze)
    pominiete: list[str] = []

    def liczba(nazwa: str) -> np.ndarray:
        return np.array([np.nan if v is None else float(v) for v in _kol(wiersze, nazwa)], dtype=float)

    kat_wszystkie = {nazwa: np.array([np.nan if v is None else v for v in _kol(wiersze, nazwa)], dtype=object)
                     for nazwa in CECHY_KATEGORII}
    licz_wszystkie = {nazwa: liczba(nazwa) for nazwa in ("rocznik", "wiek_lat", "przebieg_km")}
    licz_wszystkie["log_przebieg"] = np.log1p(np.maximum(licz_wszystkie["przebieg_km"], 0))
    licz_wszystkie["przebieg_na_rok"] = licz_wszystkie["przebieg_km"] / (np.maximum(licz_wszystkie["wiek_lat"], 0) + 1.0)
    for nazwa in ("moc_km", "pojemnosc_cm3", "faktura_vat"):
        licz_wszystkie[nazwa] = liczba(nazwa)
    ryzyko = liczba("ryzyko_opisu")
    licz_wszystkie["txt_ryzyko"], licz_wszystkie["txt_fv23"], licz_wszystkie["txt_rhd"] = (
        ryzyko, liczba("fv23"), liczba("rhd_anglik"))
    pokrycie_tekstu = float(np.mean(~np.isnan(ryzyko)))

    if uzyj_kat is None or uzyj_licz is None:
        kat_ok = [k for k, v in kat_wszystkie.items() if np.mean([not (isinstance(x, float) and np.isnan(x)) for x in v]) >= MIN_POKRYCIE_CECHY]
        licz_ok = [k for k, v in licz_wszystkie.items()
                   if (k in CECHY_LICZBOWE_BAZOWE
                       or (k.startswith("txt_") and pokrycie_tekstu >= config.ML_MIN_POKRYCIE_TEKSTU)
                       or (not k.startswith("txt_") and np.mean(~np.isnan(v)) >= MIN_POKRYCIE_CECHY))]
        pominiete = [k for k in (*kat_wszystkie, *licz_wszystkie) if k not in (*kat_ok, *licz_ok)]
    else:
        kat_ok, licz_ok = list(uzyj_kat), list(uzyj_licz)
    kat = {k: kat_wszystkie[k] for k in kat_ok}
    licz = {k: licz_wszystkie[k] for k in licz_ok}
    opcjonalne = [c for c in CECHY_OPCJONALNE if c in kat or c in licz]
    marki = np.array(_kol(wiersze, "marka"), dtype=object)
    modele = np.array(_kol(wiersze, "model"), dtype=object)
    return Dane(
        ids=np.array(_kol(wiersze, "id_oferty")), ids_run=np.array(_kol(wiersze, "id_uruchomienia")),
        cena=liczba("cena_pln"), marka_model=np.array([f"{a} {b}" for a, b in zip(marki, modele)], dtype=object),
        marka=marki, kat=kat, licz=licz, opcjonalne_uzyte=opcjonalne, mediana_sql=liczba("mediana_ref"),
        poziom=np.nan_to_num(liczba("poziom_kaskady"), nan=0.0).astype(int),
        w_lejku=np.array(_kol(wiersze, "w_lejku"), dtype=bool), pominiete=pominiete,
        tekst_uzyty=any(k.startswith("txt_") for k in licz))


# ---------------------------------------------------------------------------
# Elementy odporne na wyciek (funkcje czyste - testowane osobno)
# ---------------------------------------------------------------------------
def maska_przyciecia(grupy: np.ndarray, y: np.ndarray, z_max: float, min_grupa: int) -> np.ndarray:
    """True = zostaje w treningu. Odporne z-score ceny (log) w grupie; WYŁĄCZNIE z przekazanych (treningowych) danych."""
    zostaje = np.ones(len(y), dtype=bool)
    _, inv = np.unique(grupy.astype(str), return_inverse=True)
    kolejnosc = np.argsort(inv, kind="stable")
    for idx in np.split(kolejnosc, np.cumsum(np.bincount(inv))[:-1]):
        if len(idx) < min_grupa:
            continue
        mediana = np.median(y[idx])
        mad = max(float(np.median(np.abs(y[idx] - mediana))), 0.05)  # podłoga: grupy o minimalnym rozrzucie
        zostaje[idx] = np.abs(0.6745 * (y[idx] - mediana) / mad) <= z_max
    return zostaje


def wagi_probek(cena_tr: np.ndarray, alfa: float, maks: float) -> np.ndarray:
    """Waga = (cena / mediana_treningowa)^alfa, obcięta do [1/maks, maks]; mediana TYLKO z treningu."""
    if alfa == 0:
        return np.ones(len(cena_tr))
    return np.clip((cena_tr / np.median(cena_tr)) ** alfa, 1.0 / maks, maks)


def _statystyki_celu(grupy_tr: np.ndarray, y_tr: np.ndarray, wygladzenie: float):
    kat, inv = np.unique(grupy_tr.astype(str), return_inverse=True)
    suma, licz = np.bincount(inv, weights=y_tr, minlength=len(kat)), np.bincount(inv, minlength=len(kat))
    srednia = float(y_tr.mean())
    return kat, (suma + wygladzenie * srednia) / (licz + wygladzenie), licz, srednia


def _zastosuj(kat: np.ndarray, wartosci: np.ndarray, grupy: np.ndarray, domyslna: float) -> np.ndarray:
    g = grupy.astype(str)
    poz = np.clip(np.searchsorted(kat, g), 0, len(kat) - 1)
    return np.where(kat[poz] == g, wartosci[poz], domyslna)


def kodowanie_celu(grupy_tr: np.ndarray, y_tr: np.ndarray, grupy_te: np.ndarray,
                   wygladzenie: float) -> np.ndarray:
    """Target encoding: statystyki z (grupy_tr, y_tr), zastosowane do grupy_te; nieznane grupy => średnia globalna."""
    kat, te, _, srednia = _statystyki_celu(grupy_tr, y_tr, wygladzenie)
    return _zastosuj(kat, te, grupy_te, srednia)


def kodowanie_celu_oof(grupy: np.ndarray, y: np.ndarray, k: int, wygladzenie: float, ziarno: int) -> np.ndarray:
    """Target encoding dla wierszy treningowych bez wycieku własnego celu (wewnętrzny K-fold)."""
    wynik = np.empty(len(y))
    kolejnosc = np.random.default_rng(ziarno).permutation(len(y))
    for czesc in np.array_split(kolejnosc, k):
        maska = np.ones(len(y), dtype=bool)
        maska[czesc] = False
        wynik[czesc] = kodowanie_celu(grupy[maska], y[maska], grupy[czesc], wygladzenie)
    return wynik


def czestosc_modelu(grupy_tr: np.ndarray, grupy_te: np.ndarray) -> np.ndarray:
    kat, _, licz, _ = _statystyki_celu(grupy_tr, np.zeros(len(grupy_tr)), 1.0)
    return np.log1p(_zastosuj(kat, licz.astype(float), grupy_te, 0.0))


@dataclass(slots=True)
class WynikFolda:
    pred_log: np.ndarray
    poza_domena: np.ndarray
    powod: list[str]
    liczba_przyciętych: int


def _kategorie(d: Dane, klucze: list[str]) -> np.ndarray:
    """Macierz kategorii w kolejności `klucze`; marka_model i segment_paliwo są cechami pochodnymi."""
    brak = np.full(d.n, np.nan, dtype=object)
    pochodne = {"marka_model": d.marka_model,
                "segment_paliwo": np.array([f"{m}|{p}" for m, p in zip(d.marka_model, d.kat.get("paliwo", brak))],
                                           dtype=object)}
    return np.column_stack([pochodne[k] if k in pochodne else d.kat.get(k, brak) for k in klucze]).astype(object)


@dataclass(slots=True)
class Zamrozony:
    """Model + wszystko, co wyuczono WYŁĄCZNIE na treningu (enkoder, statystyki TE/częstości, zakresy domeny).

    Dzięki temu da się go zapisać (joblib) i użyć na NOWYCH danych (kalibracja out-of-time) bez ponownego uczenia.
    """
    model: Any
    enc: Any
    klucze_kat: list[str]
    nazwy_licz: list[str]
    te_kat: np.ndarray
    te_wart: np.ndarray
    te_srednia: float
    freq_kat: np.ndarray
    freq_licz: np.ndarray
    zakresy: dict[str, tuple[float, float]]

    def przewiduj(self, d: Dane, te: np.ndarray) -> WynikFolda:
        grupy = d.marka_model[te]
        te_te = _zastosuj(self.te_kat, self.te_wart, grupy, self.te_srednia)
        freq_te = np.log1p(_zastosuj(self.freq_kat, self.freq_licz.astype(float), grupy, 0.0))
        z_te = np.hstack([self.enc.transform(_kategorie(d, self.klucze_kat)[te]),
                          np.column_stack([d.licz[k][te] for k in self.nazwy_licz] + [te_te, freq_te])])
        pred = self.model.predict(z_te)
        poza = np.zeros(len(te), dtype=bool)
        powod: list[str] = [""] * len(te)
        for i in np.flatnonzero(np.expm1(freq_te) < config.ML_MIN_OFERT_MODELU_DOMENA):
            poza[i], powod[i] = True, "MODEL_RZADKI_W_TRENINGU"
        for nazwa, (lo, hi) in self.zakresy.items():
            if nazwa not in d.licz:
                continue
            x = d.licz[nazwa][te]
            for i in np.flatnonzero((x < lo) | (x > hi)):  # NaN daje False: braki nie są "poza zakresem"
                if not poza[i]:
                    poza[i], powod[i] = True, f"ZAKRES_{nazwa.upper()}"
        return WynikFolda(pred, poza, powod, 0)


def trenuj(d: Dane, tr: np.ndarray, ziarno: int, max_iter: int) -> tuple[Zamrozony, int]:
    """Uczy model na indeksach `tr` (przycięcie, wagi, enkoder, TE, domena - wyłącznie z `tr`)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.preprocessing import OrdinalEncoder

    y = np.log1p(d.cena)
    zostaje = maska_przyciecia(d.marka_model[tr], y[tr], config.ML_TRIM_Z, config.ML_TRIM_MIN_GRUPA)
    fit = tr[zostaje]
    waga = wagi_probek(d.cena[fit], config.ML_WAGA_ALFA, config.ML_WAGA_MAX)
    te_fit = kodowanie_celu_oof(d.marka_model[fit], y[fit], 5, config.ML_TE_WYGLADZANIE, ziarno)
    freq_fit = czestosc_modelu(d.marka_model[fit], d.marka_model[fit])
    te_kat, te_wart, _, te_srednia = _statystyki_celu(d.marka_model[fit], y[fit], config.ML_TE_WYGLADZANIE)
    freq_kat, _, freq_licz, _ = _statystyki_celu(d.marka_model[fit], np.zeros(len(fit)), 1.0)

    klucze_kat = [*d.kat, "marka_model"] + (["segment_paliwo"] if "paliwo" in d.kat else [])
    nazwy_licz = list(d.licz)
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan,
                         max_categories=config.ML_MAX_KATEGORII)
    kat_fit = enc.fit_transform(_kategorie(d, klucze_kat)[fit])
    z_fit = np.hstack([kat_fit, np.column_stack([d.licz[k][fit] for k in nazwy_licz] + [te_fit, freq_fit])])
    maska_kat = [True] * kat_fit.shape[1] + [False] * (z_fit.shape[1] - kat_fit.shape[1])
    model = HistGradientBoostingRegressor(
        loss="squared_error", categorical_features=maska_kat, max_iter=max_iter,
        learning_rate=config.ML_LEARNING_RATE, random_state=ziarno)
    model.fit(z_fit, y[fit], sample_weight=waga)

    zakresy: dict[str, tuple[float, float]] = {}
    lo_p, hi_p = config.ML_ZAKRES_DOMENY_PCT
    for nazwa in CECHY_DOMENY:
        if nazwa in d.licz:
            wart = d.licz[nazwa][fit]
            wart = wart[~np.isnan(wart)]
            if len(wart) >= 50:
                lo, hi = np.percentile(wart, [lo_p, hi_p])
                zakresy[nazwa] = (float(lo), float(hi))
    return (Zamrozony(model, enc, klucze_kat, nazwy_licz, te_kat, te_wart, te_srednia, freq_kat, freq_licz, zakresy),
            int((~zostaje).sum()))


def dopasuj_fold(d: Dane, tr: np.ndarray, te: np.ndarray, ziarno: int, max_iter: int) -> WynikFolda:
    """Jeden fold: wszystko uczone WYŁĄCZNIE z indeksów `tr`; predykcja dla `te`."""
    zamrozony, przyciete = trenuj(d, tr, ziarno, max_iter)
    w = zamrozony.przewiduj(d, te)
    w.liczba_przyciętych = przyciete
    return w


# ---------------------------------------------------------------------------
# Metryki
# ---------------------------------------------------------------------------
def metryki(cena: np.ndarray, przewidywana: np.ndarray) -> dict[str, float]:
    """Metryki w PLN na skali oryginalnej ceny (nie logarytmicznej)."""
    if len(cena) == 0:
        return {k: float("nan") for k in ("mae_pln", "rmse_pln", "mape_pct", "medae_pln", "mediana_ape_pct",
                                          "p90_blad_pln", "p90_ape_pct")} | {"n": 0.0}
    blad = przewidywana - cena
    bezw = np.abs(blad)
    ape = bezw / cena
    return {
        "mae_pln": float(np.mean(bezw)), "rmse_pln": float(math.sqrt(float(np.mean(blad ** 2)))),
        "mape_pct": float(np.mean(ape) * 100.0), "medae_pln": float(np.median(bezw)),
        "mediana_ape_pct": float(np.median(ape) * 100.0), "p90_blad_pln": float(np.percentile(bezw, 90)),
        "p90_ape_pct": float(np.percentile(ape, 90) * 100.0), "n": float(len(cena)),
    }


def klasa_cenowa(cena: np.ndarray) -> np.ndarray:
    etykiety = np.empty(len(cena), dtype=object)
    dolna = -np.inf
    for gorna, nazwa in config.ML_KLASY_CENOWE:
        etykiety[(cena > dolna) & (cena <= gorna)] = nazwa
        dolna = gorna
    return etykiety


def klasa_marki(marka: np.ndarray, model: np.ndarray) -> np.ndarray:
    wynik = np.empty(len(marka), dtype=object)
    for i, (a, m) in enumerate(zip(marka, model)):
        premium = str(a).casefold() in config.PREMIUM_MARKI or any(f in str(m).casefold()
                                                                  for f in config.PREMIUM_MODELE_FRAGMENTY)
        wynik[i] = "PREMIUM_EGZOTYK" if premium else "MASOWY"
    return wynik


def metryki_segmentowe(cena: np.ndarray, pred: np.ndarray, grupy: dict[str, np.ndarray]) -> dict[str, dict[str, dict[str, float]]]:
    return {nazwa: {str(e): metryki(cena[etykiety == e], pred[etykiety == e])
                    for e in sorted({str(x) for x in etykiety})} for nazwa, etykiety in grupy.items()}


def przedzialy_niepewnosci(y: np.ndarray, pred_log: np.ndarray, kwantyle: tuple[float, float],
                           koszyki: int, min_grupa: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dla każdej predykcji: (dolna, górna granica w PLN, oczekiwany błąd bezwzględny w PLN) z residuali OOF.

    Koszyki wg PRZEWIDYWANEJ ceny (dostępnej także dla nowych ofert); za mało residuali => kwantyle globalne.
    """
    reszty = y - pred_log
    pred_cena = np.expm1(pred_log)
    krawedzie = np.quantile(pred_log, np.linspace(0, 1, koszyki + 1)[1:-1]) if koszyki > 1 else np.array([])
    nr = np.digitize(pred_log, krawedzie)
    globalne = (np.quantile(reszty, kwantyle[0]), np.quantile(reszty, kwantyle[1]),
                float(np.median(np.abs(np.expm1(reszty)))))
    dol, gora, blad = np.empty(len(y)), np.empty(len(y)), np.empty(len(y))
    for b in range(koszyki):
        m = nr == b
        if not m.any():
            continue
        q = ((np.quantile(reszty[m], kwantyle[0]), np.quantile(reszty[m], kwantyle[1]),
              float(np.median(np.abs(np.expm1(reszty[m]))))) if m.sum() >= min_grupa else globalne)
        dol[m], gora[m] = np.expm1(pred_log[m] + q[0]), np.expm1(pred_log[m] + q[1])
        blad[m] = pred_cena[m] * q[2]
    return np.maximum(dol, 1.0), gora, blad


def f(x: float, miejsca: int = 0) -> str:
    return f"{x:,.{miejsca}f}".replace(",", " ")


def main(argv: list[str] | None = None) -> int:
    config.ustaw_utf8_konsoli()
    config.waliduj_konfiguracje()
    parser = argparse.ArgumentParser(description="Model wyceny ML i weryfikacja SQL vs ML (v4)")
    parser.add_argument("--db", type=Path, default=config.SCIEZKA_BAZY)
    parser.add_argument("--foldy", type=int, default=config.ML_LICZBA_FOLDOW)
    parser.add_argument("--max-iter", type=int, default=config.ML_MAX_ITER)
    parser.add_argument("--min-wierszy", type=int, default=config.ML_MIN_WIERSZY_TRENINGU)
    parser.add_argument("--max-wierszy", type=int, default=None,
                        help="trenuj na losowej próbce (kandydaci lejka zawsze w próbce)")
    parser.add_argument("--ziarno", type=int, default=config.ML_ZIARNO)
    parser.add_argument("--bez-zamrozenia", action="store_true", help="nie zapisuj zamrożonego modelu (kalibracja go wymaga)")
    parser.add_argument("--katalog-modeli", type=Path, default=config.KATALOG_MODELI)
    parser.add_argument("--pelny-skan", action="store_true", help="zapisz wycenę ML dla wszystkich ofert, nie tylko kandydatów")
    args = parser.parse_args(argv)

    wymagaj_sklearn()
    from sklearn.model_selection import KFold

    if not args.db.is_file():
        raise SystemExit(f"Brak bazy {args.db}. Uruchom: python init_db.py i python etl_import.py <plik.csv>")
    conn = init_db.polacz(args.db)
    conn.row_factory = sqlite3.Row
    init_db.sprawdz_wersje(conn)
    if not init_db.baza_jest_zainicjalizowana(conn):
        raise SystemExit("Baza nie ma pełnego schematu v4. Uruchom: python init_db.py --reset --tak i zaimportuj dane.")
    init_db.odtworz_widoki(conn)
    conn.commit()

    if not args.pelny_skan and conn.execute("SELECT COUNT(*) FROM lejek_kandydaci").fetchone()[0] == 0:
        import lejek
        print("Tabela lejek_kandydaci jest pusta - wyznaczam kandydatów (etap 2 lejka).")
        lejek.wyznacz_kandydatow(conn)

    t0 = time.perf_counter()
    wiersze = conn.execute(SQL_DANE).fetchall()
    n_calkowite = len(wiersze)
    if args.max_wierszy and n_calkowite > args.max_wierszy:
        rng = np.random.default_rng(args.ziarno)
        w_lejku = np.array([bool(r["w_lejku"]) for r in wiersze])
        reszta = np.flatnonzero(~w_lejku)
        zapas = max(0, args.max_wierszy - int(w_lejku.sum()))
        wybrane = np.sort(np.concatenate([np.flatnonzero(w_lejku),
                                          rng.choice(reszta, size=min(zapas, len(reszta)), replace=False)]))
        wiersze = [wiersze[i] for i in wybrane]
        print(f"Próbka treningowa: {f(len(wiersze))} z {f(n_calkowite)} ofert (kandydaci lejka zawsze w próbce; "
              "metryki są lekko skrzywione w stronę kandydatów)")
    n = len(wiersze)
    print(f"Oferty POPRAWNE do modelu: {f(n)}")
    if n < args.min_wierszy:
        raise SystemExit(f"Za mało danych do treningu: {n} ofert POPRAWNYCH (minimum {args.min_wierszy}). "
                         "Wczytaj większy plik CSV albo obniż próg: --min-wierszy (kosztem wiarygodności modelu).")
    k = min(args.foldy, n // 50)
    if k < 2:
        raise SystemExit(f"Za mało ofert na walidację krzyżową ({n} ofert, potrzeba >= 100).")

    d = zbuduj_dane(wiersze)
    print("Cechy kategorialne: " + ", ".join([*d.kat, "marka_model"] + (["segment_paliwo"] if "paliwo" in d.kat else [])))
    print("Cechy liczbowe    : " + ", ".join([*d.licz, "te_marka_model", "freq_marka_model"]))
    if d.pominiete:
        print(f"Pominięte cechy (pokrycie < {MIN_POKRYCIE_CECHY:.0%}): {', '.join(d.pominiete)}")
    if not d.opcjonalne_uzyte:
        print("UWAGA: w danych brak cech opcjonalnych (moc, pojemność, skrzynia, napęd, nadwozie) - "
              "model działa na cechach podstawowych; błędy będą wyższe (zob. config.py, sekcja 7).")
    if not d.tekst_uzyty:
        print(f"Cechy z opisów nie wchodzą do modelu (pokrycie analizą tekstu < {config.ML_MIN_POKRYCIE_TEKSTU:.0%}).")

    y = np.log1p(d.cena)
    pred_log = np.full(n, np.nan)
    poza = np.zeros(n, dtype=bool)
    powod = [""] * n
    fold_id = np.zeros(n, dtype=int)
    przyciete = 0
    metryki_foldow: list[dict[str, float]] = []
    for nr, (tr, te) in enumerate(KFold(n_splits=k, shuffle=True, random_state=args.ziarno).split(np.arange(n)), 1):
        w = dopasuj_fold(d, tr, te, args.ziarno, args.max_iter)
        pred_log[te], poza[te], fold_id[te] = w.pred_log, w.poza_domena, nr
        for i, p in zip(te, w.powod):
            powod[i] = p
        przyciete += w.liczba_przyciętych
        m = metryki(d.cena[te], np.expm1(w.pred_log))
        metryki_foldow.append(m)
        print(f"  fold {nr}/{k}: MAE {f(m['mae_pln'])} PLN  MAPE {m['mape_pct']:.1f}%  MedAE {f(m['medae_pln'])} PLN "
              f"(przycięto z treningu: {w.liczba_przyciętych}) ({time.perf_counter() - t0:.0f} s)")
    pred = np.maximum(np.expm1(pred_log), 1.0)
    calosc = metryki(d.cena, pred)

    # --- ewaluacja segmentowa (nie maskujemy błędów średnią) ---
    marki_modele = [str(x).split(" ", 1) for x in d.marka_model]
    klasy_marki = klasa_marki(d.marka, np.array([m[1] if len(m) > 1 else "" for m in marki_modele], dtype=object))
    poziomy = np.array([f"P{p}" if p else "BRAK_REFERENCJI" for p in d.poziom], dtype=object)
    grupy = {"klasa_cenowa": klasa_cenowa(d.cena), "klasa_marki": klasy_marki, "poziom_kaskady": poziomy,
             "domena_ml": np.where(poza, "POZA_DOMENA", "W_DOMENIE").astype(object)}
    segmentowe = metryki_segmentowe(d.cena, pred, grupy)

    # --- diagnostyka źródła RMSE ---
    sse = (pred - d.cena) ** 2
    udzial_premium = float(sse[klasy_marki == "PREMIUM_EGZOTYK"].sum() / sse.sum())
    udzial_ponad_150k = float(sse[d.cena > 150_000].sum() / sse.sum())
    prog_top = np.quantile(sse, 0.99)
    udzial_top1 = float(sse[sse >= prog_top].sum() / sse.sum())
    diagnostyka = {"udzial_premium_marki_w_sse": udzial_premium, "udzial_cena_pow_150k_w_sse": udzial_ponad_150k,
                   "udzial_top1pct_bledow_w_sse": udzial_top1,
                   "udzial_ofert_premium_marki": float(np.mean(klasy_marki == "PREMIUM_EGZOTYK")),
                   "udzial_ofert_pow_150k": float(np.mean(d.cena > 150_000))}

    ma_sql = ~np.isnan(d.mediana_sql)
    baza_sql = metryki(d.cena[ma_sql], d.mediana_sql[ma_sql]) if ma_sql.any() else None
    ml_na_tych = metryki(d.cena[ma_sql], pred[ma_sql]) if ma_sql.any() else None

    dol, gora, blad_oczek = przedzialy_niepewnosci(y, np.log1p(pred), config.ML_PRZEDZIAL_KWANTYLE,
                                                  config.ML_LICZBA_KOSZYKOW_PRZEDZIALU, config.ML_PRZEDZIAL_MIN_GRUPA)
    pokrycie_przedzialu = float(np.mean((d.cena >= dol) & (d.cena <= gora)))
    klasa_pred = klasa_cenowa(pred)

    # --- zapis: kandydaci lejka (albo wszystko przy --pelny-skan) ---
    zakres = np.ones(n, dtype=bool) if args.pelny_skan else d.w_lejku
    prog = config.ML_PROG_ZGODNOSCI_PCT
    brakujace = np.zeros(n, dtype=int)
    for nazwa in d.opcjonalne_uzyte:
        zrodlo = d.licz[nazwa] if nazwa in d.licz else d.kat[nazwa]
        brakujace += np.array([(isinstance(v, float) and math.isnan(v)) for v in zrodlo], dtype=int)
    fallback = (brakujace >= config.ML_FALLBACK_MIN_BRAKUJACYCH) & (len(d.opcjonalne_uzyte) >= config.ML_FALLBACK_MIN_BRAKUJACYCH)

    dane_zapisu: list[tuple[Any, ...]] = []
    zgodne = 0
    for i in np.flatnonzero(zakres):
        cena_ml = round(float(pred[i]), 2)
        odch = (d.cena[i] - cena_ml) / cena_ml * 100.0
        if ma_sql[i]:
            blad_sql = (d.mediana_sql[i] - cena_ml) / cena_ml * 100.0
            flaga: int | None = 1 if abs(blad_sql) <= prog else 0
            zgodne += flaga
            blad_sql_w: float | None = round(float(blad_sql), 2)
        else:
            flaga, blad_sql_w = None, None
        dane_zapisu.append((int(d.ids[i]), int(d.ids_run[i]), int(fold_id[i]), cena_ml, round(float(odch), 2),
                            blad_sql_w, flaga, round(float(dol[i]), 2), round(float(gora[i]), 2),
                            round(float(blad_oczek[i]), 2), int(poza[i]), powod[i] or None, int(fallback[i]),
                            str(klasa_pred[i])))

    parametry = {"max_iter": args.max_iter, "learning_rate": config.ML_LEARNING_RATE, "foldy": k,
                 "ziarno": args.ziarno, "cel": "log1p(cena_pln) -> expm1", "trim_z": config.ML_TRIM_Z,
                 "waga_alfa": config.ML_WAGA_ALFA, "te_wygladzanie": config.ML_TE_WYGLADZANIE,
                 "prog_zgodnosci_pct": prog, "kwantyle": config.ML_PRZEDZIAL_KWANTYLE,
                 "zapis": "pelny_skan" if args.pelny_skan else "kandydaci_lejka",
                 "cechy_tekstowe": d.tekst_uzyty}
    metryki_json = {"ml_oof": calosc, "foldy": metryki_foldow, "sql_mediana_kaskady": baza_sql,
                    "ml_na_ofertach_z_wyceną_sql": ml_na_tych, "diagnostyka_rmse": diagnostyka,
                    "pokrycie_przedzialu": pokrycie_przedzialu, "przyciete_w_treningu_lacznie": przyciete}
    with conn:
        conn.execute("DELETE FROM wyceny_ml")
        kursor = conn.execute(
            "INSERT INTO modele_ml (czas_treningu, liczba_wierszy, liczba_foldow, cechy_json, parametry_json,"
            " mae_pln, rmse_pln, mape_pct, medae_pln, metryki_json, config_hash, metryki_segmentowe_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), n, k,
             json.dumps({"kategorie": list(d.kat), "liczbowe": list(d.licz)}, ensure_ascii=False),
             json.dumps(parametry, ensure_ascii=False), calosc["mae_pln"], calosc["rmse_pln"], calosc["mape_pct"],
             calosc["medae_pln"], json.dumps(metryki_json, ensure_ascii=False), config.hash_konfiguracji(),
             json.dumps(segmentowe, ensure_ascii=False)))
        id_modelu = kursor.lastrowid
        conn.executemany(
            "INSERT INTO wyceny_ml (id_oferty, id_uruchomienia, id_modelu, fold, cena_ml, odchylenie_ml_pct,"
            " blad_wzgl_sql_pct, flaga_zgodnosci_sql_ml, przedzial_dol_pln, przedzial_gora_pln, blad_oczekiwany_pln,"
            " flaga_poza_domena_ml, powod_poza_domena, fallback_cech, segment_cenowy)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [(x[0], x[1], id_modelu, *x[2:]) for x in dane_zapisu])
    sciezka_modelu: str | None = None
    if not args.bez_zamrozenia:
        # Model finalny na WSZYSTKICH ofertach referencyjnych; klasa musi pochodzić z modułu `model_wyceny_ml`
        # (a nie z __main__), inaczej joblib nie odczyta pliku w kalibracja_rynku.py.
        import joblib
        import model_wyceny_ml as modul
        zamrozony, _ = modul.trenuj(d, np.arange(n), args.ziarno, args.max_iter)
        args.katalog_modeli.mkdir(parents=True, exist_ok=True)
        plik = args.katalog_modeli / f"model_ml_{id_modelu}.joblib"
        joblib.dump({"zamrozony": zamrozony, "uzyj_kat": list(d.kat), "uzyj_licz": list(d.licz),
                     "id_modelu": id_modelu, "config_hash": config.hash_konfiguracji()}, plik)
        import hashlib
        hash_pliku = hashlib.sha256(plik.read_bytes()).hexdigest()[:16]
        try:
            sciezka_modelu = str(plik.resolve().relative_to(config.KATALOG_PROJEKTU))
        except ValueError:
            sciezka_modelu = str(plik.resolve())
        with conn:
            conn.execute("UPDATE modele_ml SET sciezka_modelu = ?, hash_modelu = ? WHERE id_modelu = ?",
                         (sciezka_modelu, hash_pliku, id_modelu))
        print(f"Zamrożony model zapisany: {sciezka_modelu} (hash {hash_pliku}); używa go kalibracja_rynku.py")
    init_db.zarejestruj_etap(conn, "ML", len(dane_zapisu), parametry, komentarz=f"id_modelu={id_modelu}")
    statusy = conn.execute(
        "SELECT status_zweryfikowany, COUNT(*) FROM v_wycena_zweryfikowana GROUP BY 1 ORDER BY 2 DESC").fetchall()
    conn.close()

    print("\n" + "=" * 70)
    print(f"MODEL ML #{id_modelu}: {f(n)} ofert, {k}-fold, {time.perf_counter() - t0:.0f} s; "
          f"zapisano wyceny dla {f(len(dane_zapisu))} ofert ({'pełny skan' if args.pelny_skan else 'kandydaci lejka'})")
    print("=" * 70)
    print("Metryki out-of-fold (cała populacja, bez przycinania walidacji):")
    print(f"  MAE {f(calosc['mae_pln'])} | RMSE {f(calosc['rmse_pln'])} | MAPE {calosc['mape_pct']:.1f}% | "
          f"MedAE {f(calosc['medae_pln'])} PLN | P90 błędu {f(calosc['p90_blad_pln'])} PLN ({calosc['p90_ape_pct']:.0f}%)")
    print("Źródło RMSE: oferty premium/egzotyki to "
          f"{100 * diagnostyka['udzial_ofert_premium_marki']:.1f}% ofert, ale {100 * udzial_premium:.0f}% błędu kwadratowego; "
          f"1% największych pudeł daje {100 * udzial_top1:.0f}% błędu kwadratowego.")
    print(f"{'Segment':<34}{'N':>8}{'MAE':>10}{'MedAE':>9}{'MAPE%':>8}{'P90 PLN':>10}")
    for nazwa, grupa in segmentowe.items():
        for etykieta, m in grupa.items():
            if m["n"] > 0:
                print(f"{nazwa + ': ' + etykieta:<34}{f(m['n']):>8}{f(m['mae_pln']):>10}{f(m['medae_pln']):>9}"
                      f"{m['mape_pct']:>8.1f}{f(m['p90_blad_pln']):>10}")
    print(f"Przedział {config.ML_PRZEDZIAL_KWANTYLE[0]:.0%}-{config.ML_PRZEDZIAL_KWANTYLE[1]:.0%}: "
          f"empiryczne pokrycie {100 * pokrycie_przedzialu:.1f}% (nominalnie "
          f"{100 * (config.ML_PRZEDZIAL_KWANTYLE[1] - config.ML_PRZEDZIAL_KWANTYLE[0]):.0f}%); "
          f"poza domeną: {f(int(poza.sum()))} ofert; fallback cech: {f(int(fallback.sum()))}")
    if baza_sql and ml_na_tych:
        print(f"Porównanie na {f(baza_sql['n'])} ofertach z wyceną SQL:")
        print(f"  SQL (mediana kaskady): MAE {f(baza_sql['mae_pln'])}, MAPE {baza_sql['mape_pct']:.1f}%, "
              f"MedAE {f(baza_sql['medae_pln'])} PLN")
        print(f"  ML  (out-of-fold)    : MAE {f(ml_na_tych['mae_pln'])}, MAPE {ml_na_tych['mape_pct']:.1f}%, "
              f"MedAE {f(ml_na_tych['medae_pln'])} PLN")
        print("  (mediana SQL jest liczona z cen całej bazy, także oferty ocenianej, więc to porównanie "
              "faworyzuje SQL; ML nigdy nie widzi własnej ceny)")
    print("Statusy po weryfikacji: " + ", ".join(f"{s}={c}" for s, c in statusy))
    print("Uwaga: cena_ml oszacowana z cen OFERTOWYCH; to punkt odniesienia, nie wycena rzeczoznawcy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
