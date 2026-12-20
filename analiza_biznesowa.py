#!/usr/bin/env python3
"""Raporty menedżerskie i wykresy na podstawie bazy `rynek_aut.db`.

Użycie:
    python analiza_biznesowa.py
    python analiza_biznesowa.py --db inna.db --wyjscie raporty --uruchomienie 3

Wyniki w folderze raporty/:
    raport_biznesowy.txt            raport tekstowy
    jakosc_danych.csv               przyczyny główne: ODRZUT_ETL / SEPARACJA / DUPLIKAT
    statusy_wyceny.csv              rozkład statusów (wycena kaskadowa)
    kaskada_vs_n15.csv              pokrycie wyceny: stary jeden koszyk (N) vs kaskada
    ranking_modeli.csv, ranking_marek.csv   okazje, potencjał (suma / średnia / mediana), zysk, ROI, płynność
    macierz_decyzyjna.csv           klasy decyzyjne modeli (płynność x marża x ryzyko wyceny)
    okazje_szczegoly.csv            najlepsze oferty SILNA_OKAZJA (wg zysku szacowanego)
    segmenty_wiarygodne.csv         statystyki segmentów jednego koszyka o liczności >= N
    ml_metryki_segmentowe.csv       błędy ML per klasa (cenowa, marki, poziom kaskady, domena)
    lejek_kandydaci.csv             kandydaci lejka z powodami; kolejka_audytu.csv: pułapki opisowe / premium
    wykres_1_jakosc_danych.png ... wykres_8_ml_bledy_segmenty.png

CSV zapisywane są w formacie polskiego Excela (średnik, przecinek dziesiętny, UTF-8 z BOM).
Wszystkie wyceny i zyski oparte są na cenach OFERTOWYCH, nie transakcyjnych.
"""

from __future__ import annotations

import argparse
import csv
import random
import sqlite3
import statistics
import sys
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")  # bez okna GUI - działa na serwerze i w Windows bez Tk
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import config  # noqa: E402
import init_db  # noqa: E402

# ---------------------------------------------------------------------------
# Wygląd wykresów (kolor stały dla bytu; zestaw przetestowany pod kątem daltonizmu,
# a każdy słupek/punkt ma dodatkowo etykietę lub inny kształt znacznika)
# ---------------------------------------------------------------------------
KOLOR_TEKST = "#191919"
KOLOR_TEKST_2 = "#666666"
KOLOR_SIATKA = "#e3e3e3"
KOLOR_NEUTRALNY = "#9c9c9c"
KOLOR_NIEBIESKI = "#257de0"
KOLOR_POMARANCZ = "#f47230"
KOLORY_STATUSOW: dict[str, str] = {
    "SILNA_OKAZJA": "#00b894",
    "CENA_RYNKOWA": KOLOR_NIEBIESKI,
    "POWYZEJ_RYNKU": KOLOR_POMARANCZ,
    "ANOMALIA_BLEDNE_DANE": "#6a4ce2",
    "ZA_MALO_DANYCH": KOLOR_NEUTRALNY,
}
OPISY_STATUSOW: dict[str, str] = {
    "SILNA_OKAZJA": "Silna okazja",
    "CENA_RYNKOWA": "Cena rynkowa",
    "POWYZEJ_RYNKU": "Powyżej rynku",
    "ANOMALIA_BLEDNE_DANE": "Anomalia / błędne dane",
    "ZA_MALO_DANYCH": "Za mało danych w segmencie",
}
KOLEJNOSC_STATUSOW = tuple(OPISY_STATUSOW)
# Pewność wyceny = skala porządkowa -> jeden odcień niebieskiego (ciemny = wysoka)
KOLORY_PEWNOSCI: dict[str, str] = {
    "WYSOKI": "#12489a", "SREDNI": "#4c8de0", "NISKI": "#a9c8f2", "BRAK_DANYCH": KOLOR_NEUTRALNY,
}
# klasa decyzyjna -> (kolor, znacznik, opis)
DECYZJE: dict[str, tuple[str, str, str]] = {
    "PRIORYTET": (KOLOR_NIEBIESKI, "o", "Priorytet: płynny i wysoka marża"),
    "SZYBKI_OBROT": ("#00b894", "s", "Szybki obrót: płynny, niższa marża"),
    "WYSOKA_MARZA_WOLNY_OBROT": (KOLOR_POMARANCZ, "^", "Wysoka marża, wolny obrót"),
    "UNIKAJ": (KOLOR_NEUTRALNY, "D", "Unikaj: niepłynny, niska marża"),
    "RYZYKO_WYCENY": ("#6a4ce2", "X", "Ryzyko wyceny: niska pewność"),
}
NAZWY_KATEGORII: dict[str, str] = {
    "BRAK_WARTOSCI": "Braki w polach krytycznych",
    "PARSOWANIE": "Błędy typów / parsowania",
    "WARTOSC_NIEREALNA": "Wartości nierealne",
    "WALUTA": "Inna waluta",
    "DUPLIKAT": "Duplikaty",
    "STAN_TECHNICZNY": "Auta uszkodzone",
    "NOWOSC": "Auta nowe",
    "STRUKTURA": "Błędna struktura wiersza",
    "CECHY_OPCJONALNE": "Cechy opcjonalne",
}
GRUPY_PRZYCZYN: dict[str, str] = {
    "ODRZUT_ETL": "Odrzuty ETL (BLAD)", "SEPARACJA": "Separacje (poza wyceną aut używanych)",
    "DUPLIKAT": "Duplikaty (pominięte)",
}
KOLORY_GRUP: dict[str, str] = {"ODRZUT_ETL": KOLOR_NIEBIESKI, "SEPARACJA": KOLOR_POMARANCZ, "DUPLIKAT": "#00b894"}


def spacje(liczba: float, miejsca: int = 0) -> str:
    """Liczba z separatorem tysięcy-spacją i przecinkiem dziesiętnym (format polski)."""
    return f"{liczba:,.{miejsca}f}".replace(",", " ").replace(".", ",")


def procent(czesc: float, calosc: float) -> str:
    return f"{100 * czesc / calosc:.1f}%".replace(".", ",") if calosc else "-"


def grupa_przyczyny(kod: str, poziom: str) -> str:
    if poziom == "BLAD":
        return "ODRZUT_ETL"
    return "DUPLIKAT" if kod == "DUPLIKAT" else "SEPARACJA"


def ustaw_styl() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": KOLOR_TEKST, "axes.labelcolor": KOLOR_TEKST_2,
        "xtick.color": KOLOR_TEKST_2, "ytick.color": KOLOR_TEKST_2,
        "axes.edgecolor": KOLOR_SIATKA, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": KOLOR_SIATKA, "grid.linewidth": 0.8,
        "axes.axisbelow": True,
    })


def tytul(fig: Figure, naglowek: str, podtytul: str) -> None:
    fig.text(0.02, 0.975, naglowek, fontsize=14, fontweight="bold", ha="left", va="top")
    fig.text(0.02, 0.925, podtytul, fontsize=10, color=KOLOR_TEKST_2, ha="left", va="top")


def etykiety_slupkow(ax: Axes, slupki: Any, teksty: Sequence[str], margines: float = 0.01) -> None:
    """Etykiety bezpośrednio przy poziomych słupkach (tekst w kolorze tekstu, nie serii)."""
    xmax = ax.get_xlim()[1]
    for s, t in zip(slupki, teksty):
        ax.text(s.get_width() + xmax * margines, s.get_y() + s.get_height() / 2, t,
                va="center", ha="left", fontsize=9, color=KOLOR_TEKST)


def zapisz_wykres(fig: Figure, sciezka: Path) -> None:
    fig.savefig(sciezka, dpi=150)
    plt.close(fig)


def wykres_pusty(sciezka: Path, naglowek: str, komunikat: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set_axis_off()
    ax.text(0.5, 0.5, komunikat, ha="center", va="center", transform=ax.transAxes, fontsize=11)
    tytul(fig, naglowek, "")
    zapisz_wykres(fig, sciezka)


def zapytaj(conn: sqlite3.Connection, sql: str, parametry: Sequence[Any] = ()) -> list[sqlite3.Row]:
    return conn.execute(sql, parametry).fetchall()


def zapisz_csv(sciezka: Path, naglowki: Sequence[str], wiersze: Sequence[Sequence[Any]]) -> None:
    def fmt(v: Any) -> Any:
        if isinstance(v, float):
            return f"{v:.2f}".replace(".", config.CSV_ZNAK_DZIESIETNY)
        return "" if v is None else v

    with sciezka.open("w", encoding=config.CSV_KODOWANIE, newline="") as f:
        zapis = csv.writer(f, delimiter=config.CSV_SEPARATOR)
        zapis.writerow(naglowki)
        for w in wiersze:
            zapis.writerow([fmt(v) for v in w])


# ---------------------------------------------------------------------------
# Agregaty modeli / marek (liczone w Pythonie, żeby podać medianę na ofertę)
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class Agregat:
    klucz: tuple[str, ...]
    liczba_ofert: int            # płynność: wszystkie poprawne oferty tego modelu / marki
    udzial_niskiej: float        # udział ofert z pewnością wyceny NISKI / BRAK_DANYCH
    liczba_okazji: int
    liczba_zweryfikowanych: int
    suma_potencjalu: float
    sr_potencjalu: float
    med_potencjalu: float
    suma_zysku: float
    med_zysk: float
    med_roi: float

    @property
    def nazwa(self) -> str:
        return " ".join(self.klucz)


def agreguj(okazje: Sequence[sqlite3.Row], klucz: Callable[[sqlite3.Row], tuple[str, ...]],
            liczniki: dict[tuple[str, ...], tuple[int, int]]) -> list[Agregat]:
    grupy: dict[tuple[str, ...], list[sqlite3.Row]] = defaultdict(list)
    for r in okazje:
        grupy[klucz(r)].append(r)
    wynik: list[Agregat] = []
    for k, rows in grupy.items():
        n, niska = liczniki.get(k, (0, 0))
        pot = [float(r["potencjal_oszczednosci_pln"]) for r in rows]
        zysk = [float(r["zysk_szacowany_pln"]) for r in rows]
        roi = [float(r["roi_pct"]) for r in rows]
        wynik.append(Agregat(
            k, n, niska / n if n else 0.0, len(rows),
            sum(r["status_zweryfikowany"] == "ZWERYFIKOWANA_OKAZJA" for r in rows),
            sum(pot), statistics.fmean(pot), statistics.median(pot),
            sum(zysk), statistics.median(zysk), statistics.median(roi)))
    return wynik


def klasyfikuj_macierz(agregaty: Sequence[Agregat]) -> tuple[list[tuple[Agregat, str]], float, float]:
    """Macierz decyzyjna: płynność (liczba ofert modelu) x marża (mediana zysku z okazji) + ryzyko wyceny.

    Progi podziału = mediany wśród modeli z >= MACIERZ_MIN_OKAZJI okazji (klasyfikacja względna).
    """
    kandydaci = [a for a in agregaty if a.liczba_okazji >= config.MACIERZ_MIN_OKAZJI]
    if len(kandydaci) < 2:
        return [], 0.0, 0.0
    med_x = float(statistics.median(a.liczba_ofert for a in kandydaci))
    med_y = float(statistics.median(a.med_zysk for a in kandydaci))
    wynik: list[tuple[Agregat, str]] = []
    for a in kandydaci:
        if a.udzial_niskiej > config.MACIERZ_MAX_UDZIAL_NISKIEJ_PEWNOSCI:
            klasa = "RYZYKO_WYCENY"
        else:
            plynny = a.liczba_ofert >= med_x
            marza = a.med_zysk >= med_y and a.med_zysk > 0
            klasa = ("PRIORYTET" if plynny and marza else "SZYBKI_OBROT" if plynny else
                     "WYSOKA_MARZA_WOLNY_OBROT" if marza else "UNIKAJ")
        wynik.append((a, klasa))
    return wynik, med_x, med_y


# ---------------------------------------------------------------------------
# Wykresy
# ---------------------------------------------------------------------------
def wykres_jakosc(sciezka: Path, przyczyny: list[dict[str, Any]], wczytane: int,
                  odrzucone: int, separacje: int, duplikaty: int) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.4))
    fig.subplots_adjust(top=0.82, left=0.30, right=0.93, bottom=0.12)
    if not przyczyny:
        ax.text(0.5, 0.5, "Brak wpisów jakości danych - wszystkie wiersze poprawne.",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        dane = sorted(przyczyny, key=lambda r: r["n"])
        wartosci = [100 * r["n"] / wczytane for r in dane]
        slupki = ax.barh([r["kod_bledu"] for r in dane], wartosci,
                         color=[KOLORY_GRUP[r["grupa"]] for r in dane], height=0.62)
        ax.set_xlim(0, max(wartosci) * 1.28)
        etykiety_slupkow(ax, slupki, [f"{spacje(r['n'])}  ({spacje(100 * r['n'] / wczytane, 2)}%)" for r in dane])
        ax.set_xlabel("% wszystkich wczytanych wierszy (przyczyna główna)")
        ax.grid(axis="y", visible=False)
        obecne = [g for g in GRUPY_PRZYCZYN if any(r["grupa"] == g for r in dane)]
        ax.legend(handles=[Patch(color=KOLORY_GRUP[g], label=GRUPY_PRZYCZYN[g]) for g in obecne],
                  loc="lower right", frameon=False, fontsize=9)
    tytul(fig, f"Jakość danych: {procent(odrzucone, wczytane)} odrzuconych, {procent(separacje, wczytane)} "
               f"w separacji, {procent(duplikaty, wczytane)} duplikatów",
          f"Wczytano {spacje(wczytane)} wierszy: odrzucono {spacje(odrzucone)} (błąd krytyczny), "
          f"odseparowano {spacje(separacje)} (obca waluta, uszkodzone, nowe), pominięto {spacje(duplikaty)} duplikatów")
    zapisz_wykres(fig, sciezka)


def wykres_statusy(sciezka: Path, statusy: dict[str, int]) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.4))
    fig.subplots_adjust(top=0.80, left=0.27, right=0.93, bottom=0.13)
    suma = sum(statusy.values())
    kolejnosc = [s for s in KOLEJNOSC_STATUSOW if s in statusy][::-1]
    wartosci = [statusy[s] for s in kolejnosc]
    slupki = ax.barh([OPISY_STATUSOW[s] for s in kolejnosc], wartosci,
                     color=[KOLORY_STATUSOW[s] for s in kolejnosc], height=0.62)
    ax.set_xlim(0, max(wartosci, default=1) * 1.25)
    etykiety_slupkow(ax, slupki, [f"{spacje(v)}  ({procent(v, suma)})" for v in wartosci])
    ax.set_xlabel("Liczba ofert")
    ax.grid(axis="y", visible=False)
    wycenione = suma - statusy.get("ZA_MALO_DANYCH", 0)
    tytul(fig, "Rozkład statusów wyceny ofert (wycena kaskadowa)",
          f"{spacje(suma)} ofert używanych w PLN; {procent(wycenione, suma)} ma wycenę (N ≥ {config.MIN_OFERT_W_SEGMENCIE} "
          f"na którymś poziomie kaskady). Progi: anomalia < {config.PROG_ANOMALII_PCT:g}%, "
          f"okazja < {config.PROG_OKAZJI_PCT:g}%, powyżej rynku > +{config.PROG_POWYZEJ_RYNKU_PCT:g}%".replace(".", ","))
    zapisz_wykres(fig, sciezka)


def wykres_top_okazje(sciezka: Path, wg_liczby: list[Agregat], wg_potencjalu: list[Agregat], z_ml: bool) -> None:
    if not wg_liczby:
        wykres_pusty(sciezka, f"Top {config.TOP_N} modeli: okazje i potencjał marży",
                     "Brak okazji w wycenionych segmentach.")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.4))
    fig.subplots_adjust(top=0.82, left=0.15, right=0.97, bottom=0.11, wspace=0.62)
    d1 = wg_liczby[::-1]
    s1 = ax1.barh([a.nazwa for a in d1], [a.liczba_okazji for a in d1], color=KOLORY_STATUSOW["SILNA_OKAZJA"],
                  height=0.62)
    ax1.set_xlim(0, max(a.liczba_okazji for a in d1) * 1.3)
    etykiety_slupkow(ax1, s1, [f"{spacje(a.liczba_okazji)}" + (f" ({spacje(a.liczba_zweryfikowanych)} zweryf.)" if z_ml else "")
                               for a in d1])
    ax1.set_xlabel("Liczba ofert SILNA_OKAZJA")
    ax1.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax1.set_title("Najwięcej okazji", loc="left", fontsize=11, fontweight="bold")

    d2 = wg_potencjalu[::-1]
    s2 = ax2.barh([a.nazwa for a in d2], [a.suma_potencjalu / 1000 for a in d2], color=KOLOR_NIEBIESKI, height=0.62)
    ax2.set_xlim(0, max(a.suma_potencjalu for a in d2) / 1000 * 1.45)
    etykiety_slupkow(ax2, s2, [f"{spacje(a.suma_potencjalu / 1000)} tys. (śr. {spacje(a.sr_potencjalu / 1000, 1)} tys.)"
                               for a in d2])
    ax2.set_xlabel("Suma potencjału marży względem mediany (tys. PLN)")
    ax2.set_title("Największy potencjał marży (suma i średnia na okazję)", loc="left", fontsize=11, fontweight="bold")
    for ax in (ax1, ax2):
        ax.grid(axis="y", visible=False)
    tytul(fig, f"Top {config.TOP_N} modeli: okazje i potencjał marży",
          "Tylko wyceniane segmenty. Potencjał = mediana referencyjna − cena oferty (ceny ofertowe, nie transakcyjne)")
    zapisz_wykres(fig, sciezka)


def wykres_cena_przebieg(sciezka: Path, marka: str, model: str, wiersze: list[sqlite3.Row],
                         liczba_calkowita: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(top=0.82, left=0.07, right=0.98, bottom=0.12, wspace=0.18)
    przebieg = np.array([r["przebieg_km"] for r in wiersze], dtype=float) / 1000
    cena = np.array([r["cena_pln"] for r in wiersze], dtype=float) / 1000
    status = [r["status_wyceny"] for r in wiersze]
    rocznik = np.array([r["rocznik"] for r in wiersze])

    maska_okazji = np.array([s == "SILNA_OKAZJA" for s in status])
    gesto = len(przebieg) > 2000  # przy tysiącach punktów: drobniejsze, bardziej przezroczyste znaczniki
    ax1.scatter(przebieg[~maska_okazji], cena[~maska_okazji], s=6 if gesto else 18, alpha=0.25 if gesto else 0.5,
                color=KOLOR_NIEBIESKI, linewidths=0, label="Pozostałe oferty", rasterized=True)
    if maska_okazji.any():
        ax1.scatter(przebieg[maska_okazji], cena[maska_okazji], s=7 if gesto else 26, alpha=0.5 if gesto else 0.9,
                    color=KOLORY_STATUSOW["SILNA_OKAZJA"], edgecolors="none" if gesto else "white",
                    linewidths=0 if gesto else 0.8, label="Silna okazja", rasterized=True)
    if len(przebieg) >= 30:
        # trend = mediana ceny w koszykach 25 tys. km (odporny na outliery, bez ekstrapolacji)
        szer = 25.0
        koszyk = np.floor(przebieg / szer).astype(int)
        xs_t: list[float] = []
        ys_t: list[float] = []
        for k in np.unique(koszyk):
            maska = koszyk == k
            if maska.sum() >= max(20, len(przebieg) // 500):
                xs_t.append((float(k) + 0.5) * szer)
                ys_t.append(float(np.median(cena[maska])))
        if len(xs_t) >= 2:
            ax1.plot(xs_t, ys_t, color=KOLOR_TEKST, linewidth=2, label="Mediana ceny (koszyki 25 tys. km)")
    ax1.set_xlabel("Przebieg (tys. km)")
    ax1.set_ylabel("Cena (tys. PLN)")
    ax1.legend(frameon=False, fontsize=9, loc="upper right")
    ax1.set_title("Cena a przebieg", loc="left", fontsize=11, fontweight="bold")

    xs_l: list[int] = []
    med: list[float] = []
    q1s: list[float] = []
    q3s: list[float] = []
    for r in sorted({int(x) for x in rocznik}):
        c = cena[rocznik == r]
        if len(c) >= 5:
            xs_l.append(r)
            med.append(float(np.median(c)))
            q1s.append(float(np.percentile(c, 25)))
            q3s.append(float(np.percentile(c, 75)))
    if xs_l:
        ax2.errorbar(xs_l, med, yerr=[[m - a for m, a in zip(med, q1s)], [b - m for m, b in zip(med, q3s)]],
                     color=KOLOR_NIEBIESKI, linewidth=2, marker="o", markersize=7, capsize=4,
                     markeredgecolor="white", label="Mediana ceny i rozstęp ćwiartkowy (IQR)")
        ax2.set_xlim(min(xs_l) - 0.7, max(xs_l) + 0.7)
        if len(xs_l) <= 15:
            ax2.set_xticks(xs_l)
        ax2.legend(frameon=False, fontsize=9, loc="upper left")
    else:
        ax2.text(0.5, 0.5, "Za mało ofert w poszczególnych rocznikach (min. 5).", ha="center", va="center",
                 transform=ax2.transAxes)
    ax2.set_xlabel("Rocznik")
    ax2.set_ylabel("Cena (tys. PLN)")
    ax2.set_title("Cena a wiek (rocznik)", loc="left", fontsize=11, fontweight="bold")
    if len(xs_l) > 15:
        ax2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))

    uwaga = "" if len(wiersze) == liczba_calkowita else f" (próbka {spacje(len(wiersze))} z {spacje(liczba_calkowita)})"
    tytul(fig, f"{marka} {model}: cena a przebieg i wiek",
          f"Najczęściej występujący model w bazie, {spacje(liczba_calkowita)} poprawnych ofert{uwaga}")
    zapisz_wykres(fig, sciezka)


def wykres_kaskada(sciezka: Path, stary: dict[str, int], pewnosc: dict[str, int]) -> None:
    """Porównanie pokrycia wyceny: jeden koszyk (N) vs kaskada czterech poziomów."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    fig.subplots_adjust(top=0.78, left=0.20, right=0.97, bottom=0.14, wspace=0.55)
    suma = sum(stary.values())
    za_malo_stary = stary.get("ZA_MALO_DANYCH", 0)
    nazwy1 = ["Wyceniane", "ZA_MALO_DANYCH"][::-1]
    wart1 = [suma - za_malo_stary, za_malo_stary][::-1]
    kol1 = [KOLOR_NIEBIESKI, KOLORY_STATUSOW["ZA_MALO_DANYCH"]][::-1]
    s1 = ax1.barh(nazwy1, wart1, color=kol1, height=0.55)
    kolejnosc = ["WYSOKI", "SREDNI", "NISKI", "BRAK_DANYCH"][::-1]
    wart2 = [pewnosc.get(p, 0) for p in kolejnosc]
    s2 = ax2.barh([f"Pewność: {p}" if p != "BRAK_DANYCH" else "BRAK_DANYCH" for p in kolejnosc], wart2,
                  color=[KOLORY_PEWNOSCI[p] for p in kolejnosc], height=0.55)
    xmax = max(max(wart1), max(wart2), 1) * 1.3
    for ax, slupki, wart in ((ax1, s1, wart1), (ax2, s2, wart2)):
        ax.set_xlim(0, xmax)
        etykiety_slupkow(ax, slupki, [f"{spacje(v)}  ({procent(v, suma)})" for v in wart])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Liczba ofert")
    ax1.set_title(f"Jeden koszyk, N ≥ {config.MIN_OFERT_W_SEGMENCIE}", loc="left", fontsize=11, fontweight="bold")
    ax2.set_title("Kaskada P1-P4", loc="left", fontsize=11, fontweight="bold")
    brak_kaskada = pewnosc.get("BRAK_DANYCH", 0)
    tytul(fig, f"Kaskada wyceny: ZA_MALO_DANYCH spada z {procent(za_malo_stary, suma)} do {procent(brak_kaskada, suma)}",
          "P1 marka+model+rocznik+paliwo+koszyk, P2 bez paliwa, P3 wszystkie przebiegi, P4 rocznik ±"
          f"{config.KASKADA_OKNO_ROCZNIKA}. Wyższy poziom = węższy segment = pewniejsza wycena")
    zapisz_wykres(fig, sciezka)


def wykres_roi(sciezka: Path, okazje: Sequence[sqlite3.Row], agregaty: Sequence[Agregat]) -> None:
    if not okazje:
        wykres_pusty(sciezka, "Zysk szacowany i ROI okazji", "Brak okazji do policzenia ROI.")
        return
    roi = np.array([float(r["roi_pct"]) for r in okazje])
    zysk = np.array([float(r["zysk_szacowany_pln"]) for r in okazje])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(top=0.82, left=0.06, right=0.97, bottom=0.12, wspace=0.62)
    lo, hi = np.percentile(roi, [1, 99])
    ax1.hist(np.clip(roi, lo, hi), bins=40, color=KOLOR_NIEBIESKI, edgecolor="white", linewidth=0.6)
    ax1.axvline(0, color=KOLOR_TEKST, linestyle="--", linewidth=1.2, label="ROI = 0")
    med = float(np.median(roi))
    ax1.axvline(med, color=KOLORY_STATUSOW["SILNA_OKAZJA"], linewidth=2.2, label=f"Mediana ROI: {spacje(med, 1)}%")
    ax1.set_xlabel("ROI po kosztach (%), skrajne 1% obcięte")
    ax1.set_ylabel("Liczba okazji")
    ax1.legend(frameon=False, fontsize=9, loc="upper right")
    ax1.set_title(f"Rozkład ROI okazji ({procent(int((zysk <= 0).sum()), len(zysk))} bez zysku po kosztach)",
                  loc="left", fontsize=11, fontweight="bold")

    kandydaci = [a for a in agregaty if a.liczba_okazji >= config.MACIERZ_MIN_OKAZJI] or list(agregaty)
    top = sorted(kandydaci, key=lambda a: a.med_zysk, reverse=True)[: config.TOP_N][::-1]
    slupki = ax2.barh([a.nazwa for a in top], [a.med_zysk / 1000 for a in top], color=KOLOR_NIEBIESKI, height=0.62)
    ax2.set_xlim(min(0, min(a.med_zysk for a in top) / 1000 * 1.2), max(a.med_zysk for a in top) / 1000 * 1.55)
    etykiety_slupkow(ax2, slupki, [f"{spacje(a.med_zysk / 1000, 1)} tys. (ROI {spacje(a.med_roi, 0)}%, n={a.liczba_okazji})"
                                   for a in top])
    ax2.set_xlabel("Mediana zysku szacowanego z okazji (tys. PLN)")
    ax2.grid(axis="y", visible=False)
    ax2.set_title(f"Top {config.TOP_N} modeli wg mediany zysku", loc="left", fontsize=11, fontweight="bold")
    tytul(fig, "Zysk netto i ROI okazji po kosztach transakcji",
          f"Sprzedaż = mediana − {config.ROI_BUFOR_NEGOCJACYJNY_PCT:g}% bufora; koszty: PCC, naprawy, transport, "
          "sprzedaż. Ceny ofertowe, nie transakcyjne".replace(".", ","))
    zapisz_wykres(fig, sciezka)


def wykres_ml_segmenty(sciezka: Path, klasy: dict[str, dict[str, float]]) -> None:
    """Błędy ML per klasa cenowa: MedAE / MAE / P90 (średnia nie maskuje ogona premium)."""
    kolejnosc = [n for _, n in config.ML_KLASY_CENOWE if n in klasy and klasy[n]["n"] > 0]
    if not kolejnosc:
        wykres_pusty(sciezka, "Błędy modelu ML wg klasy cenowej", "Brak wyceny ML (uruchom model_wyceny_ml.py).")
        return
    metryki_def = (("medae_pln", "Mediana błędu (MedAE)", KOLOR_NIEBIESKI), ("mae_pln", "Średni błąd (MAE)", KOLOR_POMARANCZ),
                   ("p90_blad_pln", "P90 błędu", "#6a4ce2"))
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.subplots_adjust(top=0.84, left=0.31, right=0.95, bottom=0.12)
    wys = 0.26
    poz = np.arange(len(kolejnosc))[::-1]
    xmax = max(klasy[n][m] for n in kolejnosc for m, _, _ in metryki_def)
    ax.set_xlim(0, xmax * 1.22)
    for j, (klucz, opis, kolor) in enumerate(metryki_def):
        slupki = ax.barh(poz + (1 - j) * wys, [klasy[n][klucz] for n in kolejnosc], height=wys * 0.92, color=kolor, label=opis)
        etykiety_slupkow(ax, slupki, [spacje(klasy[n][klucz]) for n in kolejnosc])
    ax.set_yticks(poz, [f"{n}  (n={spacje(klasy[n]['n'])}, MAPE {klasy[n]['mape_pct']:.0f}%)" for n in kolejnosc])
    ax.set_xlabel("Błąd bezwzględny (PLN), predykcje out-of-fold")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    tytul(fig, "Błąd wyceny ML wg klasy cenowej: średnia ukrywa ogon błędów",
          "Klasy wg ceny rzeczywistej oferty; mediana błędu pokazuje typowy przypadek, P90 ogon. Ceny ofertowe")
    zapisz_wykres(fig, sciezka)


def wykres_macierz(sciezka: Path, wiersze: Sequence[tuple[Agregat, str]], med_x: float, med_y: float) -> None:
    if not wiersze:
        wykres_pusty(sciezka, "Macierz decyzyjna: płynność x marża",
                     f"Za mało modeli z >= {config.MACIERZ_MIN_OKAZJI} okazjami (potrzeba co najmniej 2).")
        return
    fig, ax = plt.subplots(figsize=(12, 7.2))
    fig.subplots_adjust(top=0.85, left=0.08, right=0.97, bottom=0.11)
    for klasa, (kolor, znacznik, opis) in DECYZJE.items():
        punkty = [a for a, k in wiersze if k == klasa]
        if punkty:
            ax.scatter([a.liczba_ofert for a in punkty], [a.med_zysk / 1000 for a in punkty], s=70, marker=znacznik,
                       color=kolor, edgecolors="white", linewidths=0.8, label=f"{opis} ({len(punkty)})", zorder=3)
    ax.axvline(med_x, color=KOLOR_NEUTRALNY, linestyle="--", linewidth=1)
    ax.axhline(med_y / 1000, color=KOLOR_NEUTRALNY, linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Płynność: liczba ofert modelu w bazie (skala log)")
    ax.set_ylabel("Marża: mediana zysku szacowanego z okazji (tys. PLN)")
    for a, _ in sorted(wiersze, key=lambda w: w[0].suma_zysku, reverse=True)[:8]:
        ax.annotate(a.nazwa, (a.liczba_ofert, a.med_zysk / 1000), xytext=(6, 5), textcoords="offset points",
                    fontsize=8, color=KOLOR_TEKST)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    tytul(fig, "Macierz decyzyjna: płynność x marża x ryzyko wyceny",
          f"Modele z ≥ {config.MACIERZ_MIN_OKAZJI} okazjami; linie = mediany ({spacje(med_x)} ofert, "
          f"{spacje(med_y / 1000, 1)} tys. PLN). Etykiety: 8 modeli o największym łącznym zysku")
    zapisz_wykres(fig, sciezka)


# ---------------------------------------------------------------------------
# Raport tekstowy
# ---------------------------------------------------------------------------
def tabela_tekst(naglowki: Sequence[str], wiersze: Sequence[Sequence[Any]], wyrownanie: str) -> str:
    """Prosta tabela monospace; wyrownanie: string z 'l'/'r' dla każdej kolumny."""
    komorki = [[str(x) for x in naglowki]] + [[str(x) for x in w] for w in wiersze]
    szer = [max(len(w[i]) for w in komorki) for i in range(len(naglowki))]
    linie = []
    for n, w in enumerate(komorki):
        linie.append("  ".join(c.ljust(szer[i]) if wyrownanie[i] == "l" else c.rjust(szer[i])
                               for i, c in enumerate(w)))
        if n == 0:
            linie.append("  ".join("-" * s for s in szer))
    return "\n".join(linie)


def wiersz_agregatu(a: Agregat, z_marka: bool = False) -> list[Any]:
    return [a.nazwa, spacje(a.liczba_okazji), spacje(a.liczba_zweryfikowanych), spacje(a.suma_potencjalu),
            spacje(a.sr_potencjalu), spacje(a.med_potencjalu), spacje(a.med_zysk), spacje(a.med_roi, 1),
            spacje(a.liczba_ofert)]


NAGLOWKI_AGREGATU = ["Pozycja", "Okazje", "Zweryf.", "Potencjał suma", "Potencjał śr.", "Potencjał med.",
                     "Zysk med.", "ROI med. %", "Ofert (płynn.)"]


def main(argv: list[str] | None = None) -> int:
    config.ustaw_utf8_konsoli()
    config.waliduj_konfiguracje()
    parser = argparse.ArgumentParser(description="Raporty i wykresy z bazy rynek_aut.db")
    parser.add_argument("--db", type=Path, default=config.SCIEZKA_BAZY)
    parser.add_argument("--wyjscie", type=Path, default=config.KATALOG_RAPORTOW)
    parser.add_argument("--uruchomienie", type=int, default=None,
                        help="ogranicz statystyki jakości ORAZ listę ocenianych ofert do jednego uruchomienia ETL "
                             "(mediany segmentów liczone są nadal ze wszystkich uruchomień w bazie)")
    args = parser.parse_args(argv)

    if not args.db.is_file():
        raise SystemExit(f"Brak bazy {args.db}. Uruchom najpierw: python init_db.py i python etl_import.py <plik.csv>")
    args.wyjscie.mkdir(parents=True, exist_ok=True)
    ustaw_styl()

    conn = init_db.polacz(args.db)
    conn.row_factory = sqlite3.Row
    init_db.sprawdz_wersje(conn)
    if not init_db.baza_jest_zainicjalizowana(conn):
        raise SystemExit("Baza nie ma pełnego schematu. Uruchom: python init_db.py")
    init_db.odtworz_widoki(conn)  # widoki zgodne z aktualnymi progami z config.py
    conn.commit()

    # --- audyt ETL (filtr --uruchomienie) ---
    # v5: raport dotyczy WYŁĄCZNIE bazy referencyjnej; zbiór porównawczy opisuje raport_kalibracji.txt
    filtr_run = f"WHERE rola = '{config.ROLA_REFERENCYJNA}'" + (" AND id_uruchomienia = ?" if args.uruchomienie else "")
    par_run: tuple[Any, ...] = (args.uruchomienie,) if args.uruchomienie else ()
    uruchomienia = zapytaj(conn, f"SELECT * FROM uruchomienia_etl {filtr_run} ORDER BY id_uruchomienia", par_run)
    if not uruchomienia:
        raise SystemExit("Brak uruchomień ETL z rolą REFERENCYJNY. Uruchom: python etl_import.py <archiwum.csv> --rola referencyjny")
    suma_u = lambda kol: sum(u[kol] for u in uruchomienia)  # noqa: E731
    wczytane, poprawne = suma_u("wiersze_wczytane"), suma_u("wiersze_poprawne")
    uszkodzone, inna_waluta, nowe = suma_u("wiersze_uszkodzone"), suma_u("wiersze_inna_waluta"), suma_u("wiersze_nowe")
    odrzucone, duplikaty = suma_u("wiersze_odrzucone"), suma_u("wiersze_zduplikowane")
    separacje = uszkodzone + inna_waluta + nowe
    if wczytane == 0:
        raise SystemExit("Uruchomienia ETL nie wczytały żadnego wiersza - brak danych do analizy.")

    ostrzezenia: list[str] = []
    wszystkie = zapytaj(conn, "SELECT COUNT(*) AS n, COUNT(DISTINCT plik_zrodlowy) AS pliki FROM uruchomienia_etl "
                       f"WHERE rola = '{config.ROLA_REFERENCYJNA}'")[0]
    if args.uruchomienie is None and wszystkie["n"] > 1:
        ostrzezenia.append(f"W bazie jest {wszystkie['n']} uruchomień ETL z {wszystkie['pliki']} plik(ów) źródłowych; "
                           "mediany liczone są łącznie ze wszystkich. Użyj --uruchomienie ID, by zawęzić raport.")
    if args.uruchomienie is not None and wszystkie["n"] > 1:
        ostrzezenia.append(f"Raport ogranicza oferty do uruchomienia #{args.uruchomienie}, ale mediany segmentów "
                           f"liczone są ze wszystkich {wszystkie['n']} uruchomień w bazie.")

    przyczyny_sql = zapytaj(
        conn,
        f"""SELECT kod_bledu, kategoria, poziom, COUNT(*) AS n
              FROM logi_jakosci
             WHERE czy_przyczyna_glowna = 1 {'AND id_uruchomienia = ?' if args.uruchomienie else ''}
             GROUP BY kod_bledu, kategoria, poziom
             ORDER BY n DESC, kod_bledu""", par_run)
    przyczyny = [{"kod_bledu": r["kod_bledu"], "kategoria": r["kategoria"], "poziom": r["poziom"], "n": r["n"],
                  "grupa": grupa_przyczyny(r["kod_bledu"], r["poziom"])} for r in przyczyny_sql]

    # --- scoring: materializacja widoku raz (filtr uruchomienia także tutaj) ---
    filtr_oferty = f"WHERE id_uruchomienia = {int(args.uruchomienie)}" if args.uruchomienie else ""
    conn.execute(f"CREATE TEMP TABLE t_scoring AS SELECT * FROM v_kalkulator_roi {filtr_oferty}")
    conn.execute("CREATE INDEX temp.i_ts_status ON t_scoring (status_wyceny)")
    conn.execute("CREATE INDEX temp.i_ts_model ON t_scoring (marka, model)")
    statusy = {r[0]: r[1] for r in zapytaj(conn, "SELECT status_wyceny, COUNT(*) FROM t_scoring GROUP BY 1")}
    if not statusy:
        raise SystemExit("Brak poprawnych ofert używanych w PLN do wyceny (wszystkie odrzucone lub odseparowane).")
    suma_ofert = sum(statusy.values())
    pewnosc = {r[0]: r[1] for r in zapytaj(conn, "SELECT poziom_pewnosci_wyceny, COUNT(*) FROM t_scoring GROUP BY 1")}
    poziomy = {r[0]: r[1] for r in zapytaj(conn, "SELECT poziom_kaskady, COUNT(*) FROM t_scoring GROUP BY 1")}
    stary = {r[0]: r[1] for r in zapytaj(
        conn, f"SELECT status_wyceny, COUNT(*) FROM v_scoring_okazji {filtr_oferty} GROUP BY 1")}
    zweryf = {r[0]: r[1] for r in zapytaj(conn, "SELECT status_zweryfikowany, COUNT(*) FROM t_scoring GROUP BY 1")}

    ml = zapytaj(conn, "SELECT * FROM modele_ml ORDER BY id_modelu DESC LIMIT 1")
    hash_biezacy = config.hash_konfiguracji()
    for r in zapytaj(conn, "SELECT etap, config_hash, czas FROM rejestr_etapow WHERE id_etapu IN "
                           "(SELECT MAX(id_etapu) FROM rejestr_etapow GROUP BY etap)"):
        if r["config_hash"] != hash_biezacy and r["etap"] != "ANALIZA":
            ostrzezenia.append(f"Etap {r['etap']} ({r['czas']}) liczony przy innej konfiguracji (hash {r['config_hash']} "
                               f"vs bieżący {hash_biezacy}); uruchom go ponownie, by wyniki były spójne z config.py.")
    ml_seg = json.loads(ml[0]["metryki_segmentowe_json"]) if ml and ml[0]["metryki_segmentowe_json"] else {}
    ml_diag = (json.loads(ml[0]["metryki_json"]) if ml else {})
    lejek_stat = zapytaj(conn, "SELECT COUNT(*) AS n, COALESCE(SUM(czy_kontrola), 0) AS k FROM lejek_kandydaci")[0]
    powody_lejka: Counter[str] = Counter()
    for (pw,) in conn.execute("SELECT powody FROM lejek_kandydaci"):
        powody_lejka.update(pw.split(","))
    ostrz_lejek = lejek_stat["n"] == 0
    if ostrz_lejek:
        ostrzezenia.append("Tabela lejek_kandydaci jest pusta: sekcje lejka i kolejki audytu pominięte (python lejek.py).")
    ml_pokrycie = zapytaj(conn, "SELECT COUNT(*) AS n FROM t_scoring WHERE cena_ml IS NOT NULL")[0]["n"]
    z_ml = ml_pokrycie > 0
    if not z_ml:
        ostrzezenia.append("Brak wycen ML w bazie: okazje są oznaczone OKAZJA_NIEPOTWIERDZONA_ML. "
                           "Uruchom python model_wyceny_ml.py, aby uzyskać status ZWERYFIKOWANA_OKAZJA.")
    elif ml_pokrycie < (lejek_stat["n"] or suma_ofert) * 0.9:
        ostrzezenia.append(f"Wyceny ML obejmują {spacje(ml_pokrycie)} ofert, mniej niż zakres lejka/bazy (nowe dane po "
                           "treningu lub trening na próbce); uruchom ponownie python model_wyceny_ml.py.")

    n_okazji = statusy.get("SILNA_OKAZJA", 0)
    suma_potencjalu = zapytaj(conn, "SELECT COALESCE(SUM(potencjal_oszczednosci_pln), 0) AS s FROM t_scoring")[0]["s"]
    segmenty_jedn = zapytaj(conn, "SELECT COUNT(*) AS n, COALESCE(SUM(czy_wiarygodny), 0) AS w FROM v_statystyki_segmentow")[0]

    okazje = zapytaj(
        conn, """SELECT id_oferty, nr_wiersza_csv, marka, model, rocznik, przebieg_km, paliwo, lokalizacja,
                        cena_pln, mediana_ref, odchylenie_od_mediany_pct, potencjal_oszczednosci_pln,
                        zysk_szacowany_pln, roi_pct, liczba_ofert_ref, poziom_pewnosci_wyceny,
                        status_zweryfikowany, cena_ml, odchylenie_ml_pct, liczba_ofert_modelu,
                        przedzial_dol_pln, przedzial_gora_pln, flaga_poza_domena_ml, ryzyko_opisu
                   FROM t_scoring WHERE status_wyceny = 'SILNA_OKAZJA'
                  ORDER BY zysk_szacowany_pln DESC""")
    kontrola = zapytaj(
        conn, """SELECT COUNT(*) AS n, COALESCE(SUM(s.cena_ml IS NOT NULL), 0) AS z_ml,
                        COALESCE(SUM(s.odchylenie_ml_pct < ?), 0) AS fn
                   FROM t_scoring s JOIN lejek_kandydaci l ON l.id_oferty = s.id_oferty
                  WHERE l.czy_kontrola = 1""", (config.PROG_OKAZJI_PCT,))[0]
    pop_reszty = zapytaj(conn, "SELECT COUNT(*) AS n FROM t_scoring WHERE status_wyceny IN "
                               "('CENA_RYNKOWA', 'POWYZEJ_RYNKU')")[0]["n"]
    kolejka = zapytaj(
        conn, """SELECT s.id_oferty, s.marka, s.model, s.rocznik, s.przebieg_km, s.cena_pln, s.mediana_ref,
                        s.odchylenie_od_mediany_pct, s.poziom_pewnosci_wyceny, s.status_wyceny,
                        COALESCE(t.ryzyko_opisu, 0) AS ryzyko_opisu, t.szczegoly_json, l.powody
                   FROM t_scoring s JOIN lejek_kandydaci l ON l.id_oferty = s.id_oferty
                   LEFT JOIN cechy_tekstowe t ON t.id_oferty = s.id_oferty
                  WHERE s.odchylenie_od_mediany_pct <= ?
                    AND (COALESCE(t.ryzyko_opisu, 0) > 0 OR l.powody LIKE '%PREMIUM_AUDYT%')
                  ORDER BY s.odchylenie_od_mediany_pct LIMIT 5000""", (config.LEJEK_PROG_BLISKO_OKAZJI_PCT,))
    tekst_pokrycie = zapytaj(conn, "SELECT COUNT(*) AS n FROM cechy_tekstowe")[0]["n"]
    liczniki_modeli = {(r["marka"], r["model"]): (r["n"], r["niska"]) for r in zapytaj(
        conn, """SELECT marka, model, COUNT(*) AS n,
                        SUM(CASE WHEN poziom_pewnosci_wyceny IN ('NISKI', 'BRAK_DANYCH') THEN 1 ELSE 0 END) AS niska
                   FROM t_scoring GROUP BY marka, model""")}
    liczniki_marek: dict[tuple[str, ...], tuple[int, int]] = defaultdict(lambda: (0, 0))
    for (marka, _), (n, niska) in liczniki_modeli.items():
        stare = liczniki_marek[(marka,)]
        liczniki_marek[(marka,)] = (stare[0] + n, stare[1] + niska)
    agr_modele = agreguj(okazje, lambda r: (r["marka"], r["model"]), liczniki_modeli)
    agr_marki = agreguj(okazje, lambda r: (r["marka"],), liczniki_marek)
    rank_liczba = sorted(agr_modele, key=lambda a: (a.liczba_okazji, a.suma_potencjalu), reverse=True)[: config.TOP_N]
    rank_potencjal = sorted(agr_modele, key=lambda a: a.suma_potencjalu, reverse=True)[: config.TOP_N]
    macierz, med_x, med_y = klasyfikuj_macierz(agr_modele)

    segmenty = zapytaj(
        conn, """SELECT marka, model, rocznik, przedzial_km_opis, liczba_ofert, mediana_ceny, srednia_cena,
                        min_cena, max_cena, q1_ceny, q3_ceny, iqr_ceny
                   FROM v_statystyki_segmentow WHERE czy_wiarygodny = 1
                  ORDER BY liczba_ofert DESC, marka, model, rocznik""")
    top_model = zapytaj(
        conn, "SELECT marka, model, COUNT(*) AS n FROM t_scoring GROUP BY marka, model ORDER BY n DESC LIMIT 1")[0]
    dane_modelu = zapytaj(
        conn, "SELECT przebieg_km, cena_pln, rocznik, status_wyceny FROM t_scoring WHERE marka = ? AND model = ?",
        (top_model["marka"], top_model["model"]))
    probka = dane_modelu
    if len(dane_modelu) > config.MAX_PUNKTOW_WYKRESU:
        probka = random.Random(42).sample(dane_modelu, config.MAX_PUNKTOW_WYKRESU)

    # --- CSV ---
    wczyt = float(wczytane)
    zapisz_csv(args.wyjscie / "jakosc_danych.csv",
               ["kod_bledu", "kategoria", "poziom", "grupa", "liczba_wierszy_przyczyna_glowna", "proc_wczytanych"],
               [(p["kod_bledu"], p["kategoria"], p["poziom"], p["grupa"], p["n"], round(100 * p["n"] / wczyt, 3))
                for p in przyczyny])
    zapisz_csv(args.wyjscie / "statusy_wyceny.csv", ["status_wyceny", "liczba_ofert", "proc_ofert"],
               [(s, statusy[s], round(100 * statusy[s] / suma_ofert, 3)) for s in KOLEJNOSC_STATUSOW if s in statusy])
    zapisz_csv(args.wyjscie / "kaskada_vs_n15.csv", ["metoda", "kategoria", "liczba_ofert", "proc_ofert"],
               [("JEDEN_KOSZYK", "WYCENIANE", suma_ofert - stary.get("ZA_MALO_DANYCH", 0),
                 round(100 * (suma_ofert - stary.get("ZA_MALO_DANYCH", 0)) / suma_ofert, 3)),
                ("JEDEN_KOSZYK", "ZA_MALO_DANYCH", stary.get("ZA_MALO_DANYCH", 0),
                 round(100 * stary.get("ZA_MALO_DANYCH", 0) / suma_ofert, 3))] +
               [("KASKADA", p, pewnosc.get(p, 0), round(100 * pewnosc.get(p, 0) / suma_ofert, 3))
                for p in ("WYSOKI", "SREDNI", "NISKI", "BRAK_DANYCH")])

    def csv_agregatow(sciezka: Path, agregaty: Sequence[Agregat], kolumny_klucza: Sequence[str]) -> None:
        zapisz_csv(
            sciezka,
            [*kolumny_klucza, "liczba_ofert_plynnosc", "liczba_okazji", "liczba_zweryfikowanych",
             "suma_potencjalu_pln", "sr_potencjal_na_okazje_pln", "mediana_potencjalu_pln",
             "suma_zysku_szacowanego_pln", "mediana_zysku_pln", "mediana_roi_pct", "udzial_niskiej_pewnosci_pct"],
            [(*a.klucz, a.liczba_ofert, a.liczba_okazji, a.liczba_zweryfikowanych, round(a.suma_potencjalu, 2),
              round(a.sr_potencjalu, 2), round(a.med_potencjalu, 2), round(a.suma_zysku, 2), round(a.med_zysk, 2),
              round(a.med_roi, 2), round(100 * a.udzial_niskiej, 1))
             for a in sorted(agregaty, key=lambda x: x.suma_potencjalu, reverse=True)])

    csv_agregatow(args.wyjscie / "ranking_modeli.csv", agr_modele, ["marka", "model"])
    csv_agregatow(args.wyjscie / "ranking_marek.csv", agr_marki, ["marka"])
    zapisz_csv(args.wyjscie / "macierz_decyzyjna.csv",
               ["marka", "model", "klasa_decyzyjna", "liczba_ofert_plynnosc", "liczba_okazji", "mediana_zysku_pln",
                "mediana_roi_pct", "udzial_niskiej_pewnosci_pct"],
               [(*a.klucz, k, a.liczba_ofert, a.liczba_okazji, round(a.med_zysk, 2), round(a.med_roi, 2),
                 round(100 * a.udzial_niskiej, 1)) for a, k in sorted(macierz, key=lambda w: w[0].suma_zysku, reverse=True)])
    zapisz_csv(args.wyjscie / "okazje_szczegoly.csv",
               list(okazje[0].keys()) if okazje else ["brak_okazji"],
               [tuple(r) for r in okazje[: config.MAX_WIERSZY_EKSPORTU_OKAZJI]])
    zapisz_csv(args.wyjscie / "ml_metryki_segmentowe.csv",
               ["grupowanie", "segment", "n", "mae_pln", "rmse_pln", "medae_pln", "mape_pct", "p90_blad_pln", "p90_ape_pct"],
               [(g, e, int(m["n"]), round(m["mae_pln"], 2), round(m["rmse_pln"], 2), round(m["medae_pln"], 2),
                 round(m["mape_pct"], 2), round(m["p90_blad_pln"], 2), round(m["p90_ape_pct"], 2))
                for g, grupa in ml_seg.items() for e, m in grupa.items() if m["n"] > 0])
    zapisz_csv(args.wyjscie / "lejek_kandydaci.csv", ["powod", "liczba_ofert"], list(powody_lejka.most_common()))
    zapisz_csv(args.wyjscie / "kolejka_audytu.csv",
               ["id_oferty", "marka", "model", "rocznik", "przebieg_km", "cena_pln", "mediana_ref", "odch_pct",
                "pewnosc_wyceny", "status_sql", "ryzyko_opisu", "powod_audytu", "szczegoly_opisu"],
               [(r["id_oferty"], r["marka"], r["model"], r["rocznik"], r["przebieg_km"], r["cena_pln"], r["mediana_ref"],
                 r["odchylenie_od_mediany_pct"], r["poziom_pewnosci_wyceny"], r["status_wyceny"], r["ryzyko_opisu"],
                 "OPIS_RYZYKO" if r["ryzyko_opisu"] else "PREMIUM_NISKA_PEWNOSC", r["szczegoly_json"]) for r in kolejka])
    zapisz_csv(args.wyjscie / "segmenty_wiarygodne.csv",
               ["marka", "model", "rocznik", "przedzial_przebiegu", "liczba_ofert", "mediana_ceny", "srednia_cena",
                "min_cena", "max_cena", "q1_ceny", "q3_ceny", "iqr_ceny"],
               [tuple(r) for r in segmenty])

    # --- wykresy ---
    wykres_jakosc(args.wyjscie / "wykres_1_jakosc_danych.png", przyczyny, wczytane, odrzucone, separacje, duplikaty)
    wykres_statusy(args.wyjscie / "wykres_2_statusy_wyceny.png", statusy)
    wykres_top_okazje(args.wyjscie / "wykres_3_top_okazje.png", rank_liczba, rank_potencjal, z_ml)
    wykres_cena_przebieg(args.wyjscie / "wykres_4_cena_vs_przebieg.png", top_model["marka"], top_model["model"],
                         list(probka), len(dane_modelu))
    wykres_kaskada(args.wyjscie / "wykres_5_kaskada_vs_n15.png", stary, pewnosc)
    wykres_roi(args.wyjscie / "wykres_6_zysk_roi.png", okazje, agr_modele)
    wykres_macierz(args.wyjscie / "wykres_7_macierz_decyzyjna.png", macierz, med_x, med_y)
    wykres_ml_segmenty(args.wyjscie / "wykres_8_ml_bledy_segmenty.png", ml_seg.get("klasa_cenowa", {}))

    # --- raport tekstowy ---
    L: list[str] = []

    def sekcja(tytul_sekcji: str) -> None:
        L.extend(["", tytul_sekcji, "-" * 76])

    L.append("RAPORT RYNKU AUT UŻYWANYCH - WYCENA, WERYFIKACJA I OPŁACALNOŚĆ")
    L.append("=" * 76)
    L.append(f"Baza: {args.db.name} | uruchomień ETL w raporcie: {len(uruchomienia)}"
             + (f" (tylko #{args.uruchomienie})" if args.uruchomienie else ""))
    L.append(f"Parametry: N min. = {config.MIN_OFERT_W_SEGMENCIE}, koszyk przebiegu = "
             f"{spacje(config.PRZEDZIAL_PRZEBIEGU_KM)} km, anomalia < {config.PROG_ANOMALII_PCT:g}%, "
             f"okazja < {config.PROG_OKAZJI_PCT:g}%, powyżej rynku > +{config.PROG_POWYZEJ_RYNKU_PCT:g}%")
    L.append("UWAGA: wszystkie ceny, wyceny i zyski dotyczą cen OFERTOWYCH z ogłoszeń, nie transakcyjnych.")
    L.append(f"Konfiguracja (hash): {hash_biezacy} | schemat v{init_db.WERSJA_SCHEMATU}")
    for o in ostrzezenia:
        L.append(f"OSTRZEŻENIE: {o}")

    sekcja("1. KLUCZOWE WNIOSKI")
    wycenione = suma_ofert - statusy.get("ZA_MALO_DANYCH", 0)
    roi_wszystkie = [float(r["roi_pct"]) for r in okazje]
    L.append(f"* Wczytano {spacje(wczytane)} wierszy: odrzucono {spacje(odrzucone)} ({procent(odrzucone, wczytane)}), "
             f"odseparowano {spacje(separacje)} ({procent(separacje, wczytane)}), duplikatów {spacje(duplikaty)} "
             f"({procent(duplikaty, wczytane)}); do wyceny aut używanych trafiło {spacje(poprawne)}.")
    L.append(f"* Wycena kaskadowa obejmuje {procent(wycenione, suma_ofert)} ofert (jeden koszyk N≥{config.MIN_OFERT_W_SEGMENCIE}: "
             f"{procent(suma_ofert - stary.get('ZA_MALO_DANYCH', 0), suma_ofert)}); ZA_MALO_DANYCH: "
             f"{procent(statusy.get('ZA_MALO_DANYCH', 0), suma_ofert)} zamiast {procent(stary.get('ZA_MALO_DANYCH', 0), suma_ofert)}.")
    L.append(f"* Silnych okazji (SQL): {spacje(n_okazji)} ({procent(n_okazji, suma_ofert)}), potencjał względem mediany: "
             f"{spacje(suma_potencjalu)} PLN; zweryfikowanych przez ML: {spacje(zweryf.get('ZWERYFIKOWANA_OKAZJA', 0))}.")
    L.append(f"* Anomalii (odch. < {config.PROG_ANOMALII_PCT:g}%): {spacje(statusy.get('ANOMALIA_BLEDNE_DANE', 0))} - "
             "sygnał do weryfikacji, nie okazja; nie wchodzą do potencjału ani ROI.")
    if roi_wszystkie:
        dodatnie = sum(1 for x in roi_wszystkie if x > 0)
        L.append(f"* ROI okazji po kosztach: mediana {spacje(statistics.median(roi_wszystkie), 1)}%; "
                 f"{procent(dodatnie, len(roi_wszystkie))} okazji ma dodatni zysk szacowany.")

    sekcja("2. BILANS ŁADOWANIA DANYCH (każda kategoria osobno)")
    L.append(tabela_tekst(
        ["Kategoria wierszy", "Liczba", "% wczytanych"],
        [("Wczytane", spacje(wczytane), "100,0%"),
         ("  [wycena] poprawne: auta używane, sprawne, PLN", spacje(poprawne), procent(poprawne, wczytane)),
         ("  [odrzut ETL] błąd krytyczny (BLAD)", spacje(odrzucone), procent(odrzucone, wczytane)),
         ("  [separacja] uszkodzone", spacje(uszkodzone), procent(uszkodzone, wczytane)),
         ("  [separacja] inna waluta", spacje(inna_waluta), procent(inna_waluta, wczytane)),
         ("  [separacja] auta nowe", spacje(nowe), procent(nowe, wczytane)),
         ("  [pominięte] duplikaty", spacje(duplikaty), procent(duplikaty, wczytane))], "lrr"))
    for grupa, opis in GRUPY_PRZYCZYN.items():
        wiersze_g = [p for p in przyczyny if p["grupa"] == grupa]
        L.append("")
        L.append(f"{opis}: przyczyny główne")
        L.append(tabela_tekst(
            ["Kod", "Kategoria", "Wiersze", "% wczyt."],
            [(p["kod_bledu"], NAZWY_KATEGORII.get(p["kategoria"], p["kategoria"]), spacje(p["n"]),
              procent(p["n"], wczytane)) for p in wiersze_g] or [("-", "-", "0", "-")], "llrr"))
    L.append("")
    L.append("Historia uruchomień:")
    L.append(tabela_tekst(
        ["ID", "Plik", "Start", "Status", "Wczyt.", "Popraw.", "Odrz.", "Sepa.", "Dupl."],
        [(u["id_uruchomienia"], Path(u["plik_zrodlowy"]).name, u["czas_startu"], u["status"],
          spacje(u["wiersze_wczytane"]), spacje(u["wiersze_poprawne"]), spacje(u["wiersze_odrzucone"]),
          spacje(u["wiersze_uszkodzone"] + u["wiersze_inna_waluta"] + u["wiersze_nowe"]),
          spacje(u["wiersze_zduplikowane"])) for u in uruchomienia], "lllrrrrrr"))

    sekcja("3. WYCENA: POKRYCIE I POZIOM PEWNOŚCI (osobno od odrzutów ETL)")
    L.append(f"Segmenty jednego koszyka: {spacje(segmenty_jedn['n'])}, wiarygodnych (N ≥ {config.MIN_OFERT_W_SEGMENCIE}): "
             f"{spacje(segmenty_jedn['w'])}.")
    L.append(tabela_tekst(
        ["Metoda / kategoria", "Oferty", "% ofert"],
        [("Jeden koszyk: wyceniane", spacje(suma_ofert - stary.get("ZA_MALO_DANYCH", 0)),
          procent(suma_ofert - stary.get("ZA_MALO_DANYCH", 0), suma_ofert)),
         ("Jeden koszyk: ZA_MALO_DANYCH", spacje(stary.get("ZA_MALO_DANYCH", 0)),
          procent(stary.get("ZA_MALO_DANYCH", 0), suma_ofert)),
         *[(f"Kaskada: pewność {p}", spacje(pewnosc.get(p, 0)), procent(pewnosc.get(p, 0), suma_ofert))
           for p in ("WYSOKI", "SREDNI", "NISKI", "BRAK_DANYCH")]], "lrr"))
    L.append("Poziomy kaskady: " + ", ".join(
        f"P{p} = {spacje(poziomy.get(p, 0))}" for p in (1, 2, 3, 4)) + f", brak = {spacje(poziomy.get(None, 0))}")
    L.append("")
    L.append("Rozkład statusów wyceny (kaskada):")
    L.append(tabela_tekst(
        ["Status", "Oferty", "% ofert"],
        [(s, spacje(statusy[s]), procent(statusy[s], suma_ofert)) for s in KOLEJNOSC_STATUSOW if s in statusy], "lrr"))

    sekcja("4. WERYFIKACJA SQL vs ML")
    if ml and z_ml:
        m = ml[0]
        L.append(f"Model #{m['id_modelu']} z {m['czas_treningu']}: {spacje(m['liczba_wierszy'])} ofert, "
                 f"{m['liczba_foldow']}-fold (predykcje out-of-sample).")
        L.append(f"MAE {spacje(m['mae_pln'])} PLN | RMSE {spacje(m['rmse_pln'])} PLN | MAPE {spacje(m['mape_pct'], 1)}% | "
                 f"MedAE {spacje(m['medae_pln'])} PLN")
        L.append(tabela_tekst(
            ["Status po weryfikacji", "Oferty"],
            [(s, spacje(n)) for s, n in sorted(zweryf.items(), key=lambda kv: -kv[1])], "lr"))
        L.append("ZWERYFIKOWANA_OKAZJA = SQL: SILNA_OKAZJA + zgodność SQL/ML (±"
                 f"{config.ML_PROG_ZGODNOSCI_PCT:g}%) + cena ML w progach okazji (anomalie odfiltrowane).")
    else:
        L.append("Brak wycen ML. Uruchom: python model_wyceny_ml.py")

    sekcja("4A. BŁĘDY MODELU ML WG SEGMENTÓW (średnia nie maskuje ogona)")
    if ml_seg:
        L.append(tabela_tekst(
            ["Segment", "N", "MAE", "MedAE", "MAPE %", "P90 błędu", "P90 APE %"],
            [(f"{g}: {e}", spacje(m["n"]), spacje(m["mae_pln"]), spacje(m["medae_pln"]), spacje(m["mape_pct"], 1),
              spacje(m["p90_blad_pln"]), spacje(m["p90_ape_pct"], 0))
             for g, grupa in ml_seg.items() for e, m in grupa.items() if m["n"] > 0], "lrrrrrr"))
        dg = ml_diag.get("diagnostyka_rmse")
        if dg:
            L.append(f"Źródło RMSE: marki premium/egzotyczne = {100 * dg['udzial_ofert_premium_marki']:.1f}% ofert, "
                     f"lecz {100 * dg['udzial_premium_marki_w_sse']:.0f}% błędu kwadratowego; oferty > 150 tys. PLN = "
                     f"{100 * dg['udzial_ofert_pow_150k']:.1f}% ofert i {100 * dg['udzial_cena_pow_150k_w_sse']:.0f}% błędu; "
                     f"1% największych błędów = {100 * dg['udzial_top1pct_bledow_w_sse']:.0f}% błędu kwadratowego.")
        if "pokrycie_przedzialu" in ml_diag:
            L.append(f"Przedział niepewności {config.ML_PRZEDZIAL_KWANTYLE[0]:.0%}-{config.ML_PRZEDZIAL_KWANTYLE[1]:.0%}: "
                     f"empiryczne pokrycie {100 * ml_diag['pokrycie_przedzialu']:.1f}%. Oferty poza domeną modelu "
                     "(rzadki model / wartości poza zakresem treningu) nie mogą być ZWERYFIKOWANA_OKAZJA.")
        L.append("Metryki liczone na predykcjach out-of-fold, bez przycinania i ważenia walidacji (zero wycieku).")
    else:
        L.append("Brak metryk segmentowych (uruchom: python model_wyceny_ml.py).")

    sekcja("4B. LEJEK: KANDYDACI I KONTROLA FALSE NEGATIVES")
    if lejek_stat["n"]:
        L.append(f"Kandydaci: {spacje(lejek_stat['n'])} z {spacje(suma_ofert)} ofert ({procent(lejek_stat['n'], suma_ofert)}); "
                 f"próbka kontrolna: {spacje(lejek_stat['k'])}. Ciężkie kroki (tekst, zapis ML, kolejka audytu) tylko dla kandydatów.")
        L.append(tabela_tekst(["Powód", "Oferty"], [(k, spacje(v)) for k, v in powody_lejka.most_common()], "lr"))
        if kontrola["z_ml"]:
            odsetek = kontrola["fn"] / kontrola["z_ml"]
            L.append(f"Kontrola: z {spacje(kontrola['z_ml'])} ofert próbki (SQL: cena rynkowa / powyżej rynku) ML widzi "
                     f"okazję (odch. ML < {config.PROG_OKAZJI_PCT:g}%) w {spacje(kontrola['fn'])} ({100 * odsetek:.1f}%). "
                     f"Szacunek ukrytych okazji w pominiętej reszcie: ok. {spacje(odsetek * max(0, pop_reszty - kontrola['n']))} "
                     "ofert. To miernik (ML ma własny błąd), nie dowód; rosnący odsetek = poluzuj progi LEJEK_*.")
        else:
            L.append("Próbka kontrolna nie ma wycen ML (uruchom python model_wyceny_ml.py po lejek.py).")
    else:
        L.append("Lejek nie był uruchomiony (python lejek.py).")

    sekcja("4C. KOLEJKA AUDYTU: PUŁAPKI OPISOWE I PREMIUM O NISKIEJ PEWNOŚCI")
    L.append(f"Opisy przeanalizowano dla {spacje(tekst_pokrycie)} ofert"
             + ("" if tekst_pokrycie else " (brak kolumn opis/tytul w danych albo nie uruchomiono analiza_tekstu.py)") + ".")
    L.append(f"Kolejka: tanie oferty (odch. <= {config.LEJEK_PROG_BLISKO_OKAZJI_PCT:g}%) z sygnałem ryzyka w opisie albo "
             "w segmencie premium przy niskiej pewności wyceny. Pełna lista: kolejka_audytu.csv.")
    L.append(tabela_tekst(
        ["Oferta", "Rok", "Cena", "Mediana", "Odch. %", "Pewność", "Ryzyko opisu", "Powód"],
        [(f"{r['marka']} {r['model']}", r["rocznik"], spacje(r["cena_pln"]), spacje(r["mediana_ref"]),
          spacje(r["odchylenie_od_mediany_pct"], 1), r["poziom_pewnosci_wyceny"], r["ryzyko_opisu"],
          "OPIS_RYZYKO" if r["ryzyko_opisu"] else "PREMIUM_NISKA_PEWNOSC") for r in kolejka[:15]]
        or [("brak", "-", "-", "-", "-", "-", "-", "-")], "lrrrrrrl"))
    L.append(f"Pozycji w kolejce: {spacje(len(kolejka))}.")

    sekcja("4D. V5: KALIBRACJA OUT-OF-TIME (zbiór porównawczy - osobno od bazy referencyjnej)")
    kal = zapytaj(conn, "SELECT COUNT(*) AS n, SUM(czy_w_indeksie) AS w_idx, SUM(zweryfikowana) AS zwer, "
                        "SUM(flaga_outlier_kalibracji) AS out, SUM(flaga_podejrzenie_nowe) AS nowe, SUM(flaga_ryzyko_opisu) AS ryz "
                        "FROM wyceny_skalibrowane")[0]
    if kal["n"]:
        glob = zapytaj(conn, "SELECT baza, n, mediana, iqr, n_przed, mediana_przed FROM kalibracja_indeksy WHERE poziom = 4 "
                             "AND id_kalibracji = (SELECT MAX(id_kalibracji) FROM kalibracja_indeksy) ORDER BY baza")
        L.append(f"Ofert porównawczych: {spacje(kal['n'])}; w indeksie: {spacje(kal['w_idx'])}; flagi: outlier {kal['out']}, "
                 f"podejrzenie nowego {kal['nowe']}, ryzyko opisu {kal['ryz']}; zweryfikowanych okazji: {kal['zwer']}.")
        for g in glob:
            L.append(f"Globalny indeks zmiany cen ({g['baza']}): mediana {g['mediana']:.3f} (IQR {g['iqr']:.3f}, N={g['n']}); "
                     f"przed filtrowaniem flag: {g['mediana_przed']:.3f} (N={g['n_przed']}).")
        L.append("Szczegóły i macierz zgodności z priceEvaluation: raport_kalibracji.txt (python kalibracja_rynku.py).")
    else:
        L.append("Brak kalibracji (python etl_import.py <otomoto.csv> --rola porownawczy; python kalibracja_rynku.py).")

    sekcja(f"5. TOP {config.TOP_N} MODELI WG LICZBY OKAZJI")
    L.append(tabela_tekst(NAGLOWKI_AGREGATU, [wiersz_agregatu(a) for a in rank_liczba] or [["brak"] + ["-"] * 8],
                          "l" + "r" * 8))
    sekcja(f"6. TOP {config.TOP_N} MODELI WG SUMY POTENCJAŁU MARŻY")
    L.append(tabela_tekst(NAGLOWKI_AGREGATU, [wiersz_agregatu(a) for a in rank_potencjal] or [["brak"] + ["-"] * 8],
                          "l" + "r" * 8))
    sekcja(f"7. TOP {config.TOP_N} MAREK WG SUMY POTENCJAŁU MARŻY")
    L.append(tabela_tekst(
        NAGLOWKI_AGREGATU, [wiersz_agregatu(a) for a in sorted(agr_marki, key=lambda x: -x.suma_potencjalu)[: config.TOP_N]]
        or [["brak"] + ["-"] * 8], "l" + "r" * 8))

    sekcja("8. KALKULATOR OPŁACALNOŚCI (ROI) - ZAŁOŻENIA")
    L.append(f"Cena sprzedaży = mediana referencyjna × (1 − {config.ROI_BUFOR_NEGOCJACYJNY_PCT:g}% bufora negocjacyjnego).")
    L.append(f"Koszty: PCC {config.ROI_PCC_PCT:g}% + rezerwa napraw {config.ROI_REZERWA_NAPRAW_PCT:g}% ceny zakupu, "
             f"pakiet startowy {spacje(config.ROI_PAKIET_STARTOWY_PLN)} PLN, koszty transakcyjne "
             f"{spacje(config.ROI_KOSZTY_TRANSAKCYJNE_PLN)} PLN, transport {spacje(config.ROI_TRANSPORT_PLN)} PLN, "
             f"sprzedaż {spacje(config.ROI_KOSZT_SPRZEDAZY_PLN)} PLN.")
    L.append("Zysk = cena sprzedaży − cena oferty − koszty; ROI = zysk / (cena oferty + koszty). "
             "To ceny ofertowe: faktyczna cena zakupu i sprzedaży może się różnić.")
    if okazje:
        zyski = [float(r["zysk_szacowany_pln"]) for r in okazje]
        L.append(f"Okazje: {spacje(len(zyski))}; zysk mediana {spacje(statistics.median(zyski))} PLN, suma dodatnich "
                 f"{spacje(sum(z for z in zyski if z > 0))} PLN; ROI mediana {spacje(statistics.median(roi_wszystkie), 1)}%.")
    L.append("")
    L.append("15 największych pojedynczych okazji (wg zysku szacowanego):")
    L.append(tabela_tekst(
        ["Oferta", "Rok", "Przebieg km", "Cena", "Mediana", "Odch. %", "Zysk", "ROI %", "Pewność", "Status"],
        [(f"{r['marka']} {r['model']}", r["rocznik"], spacje(r["przebieg_km"]), spacje(r["cena_pln"]),
          spacje(r["mediana_ref"]), spacje(r["odchylenie_od_mediany_pct"], 1), spacje(r["zysk_szacowany_pln"]),
          spacje(r["roi_pct"], 1), r["poziom_pewnosci_wyceny"], r["status_zweryfikowany"]) for r in okazje[:15]]
        or [("brak", "-", "-", "-", "-", "-", "-", "-", "-", "-")], "lrrrrrrrll"))

    sekcja("9. PŁYNNOŚĆ I MACIERZ DECYZYJNA")
    if macierz:
        L.append(f"Progi względne (mediany modeli z ≥ {config.MACIERZ_MIN_OKAZJI} okazjami): płynność {spacje(med_x)} ofert, "
                 f"marża {spacje(med_y)} PLN. Klasa RYZYKO_WYCENY: udział ofert z pewnością NISKI/BRAK > "
                 f"{config.MACIERZ_MAX_UDZIAL_NISKIEJ_PEWNOSCI:.0%}.")
        L.append(tabela_tekst(
            ["Model", "Klasa", "Ofert", "Okazje", "Zysk med.", "ROI med. %", "Niska pewn. %"],
            [(a.nazwa, k, spacje(a.liczba_ofert), spacje(a.liczba_okazji), spacje(a.med_zysk), spacje(a.med_roi, 1),
              spacje(100 * a.udzial_niskiej, 0))
             for a, k in sorted(macierz, key=lambda w: (list(DECYZJE).index(w[1]), -w[0].suma_zysku))], "llrrrrr"))
    else:
        L.append(f"Za mało modeli z ≥ {config.MACIERZ_MIN_OKAZJI} okazjami do zbudowania macierzy.")

    sekcja("10. NAJPOPULARNIEJSZY MODEL W BAZIE")
    L.append(f"{top_model['marka']} {top_model['model']}: {spacje(top_model['n'])} poprawnych ofert "
             "(patrz wykres_4_cena_vs_przebieg.png).")

    sekcja("11. UWAGI DO INTERPRETACJI")
    L.append("* Wycena opiera się na cenach OFERTOWYCH; cena transakcyjna bywa niższa, więc zysk szacowany jest optymistyczny.")
    L.append("* Poziom pewności NISKI/SREDNI oznacza wycenę z szerszego segmentu (bez przebiegu lub rocznika);")
    L.append("  okazje o niskiej pewności traktuj jako sygnał do weryfikacji.")
    L.append("* ANOMALIA_BLEDNE_DANE to sygnał do sprawdzenia (błąd ogłoszenia, ukryta wada, oszustwo), a nie okazja.")
    L.append("* Auta uszkodzone, nowe i w obcych walutach są odseparowane od mediany aut używanych w PLN.")
    L.append("* Dane archiwalne z Kaggle nie oddają aktualnego rynku; scoring jest filtrem wstępnym, nie zastępuje oględzin.")
    (args.wyjscie / "raport_biznesowy.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    init_db.zarejestruj_etap(conn, "ANALIZA", suma_ofert, {"uruchomienie": args.uruchomienie})

    print("\n".join(L[:30]))
    print(f"\nZapisano raporty i wykresy w: {args.wyjscie}")
    for p in sorted(args.wyjscie.iterdir()):
        print(f"  {p.name}")
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
