#!/usr/bin/env python3
"""ETL: wsadowe ładowanie CSV z ogłoszeniami do SQLite z pełną kontrolą jakości.

Użycie:
    python etl_import.py sciezka\\do\\pliku.csv
    python etl_import.py plik.csv --map marka=Brand --map cena=Price_PLN
    python etl_import.py --generuj-test                 # tworzy dane\\test_ogloszenia.csv
    python etl_import.py --generuj-test --wiersze 1000 --wyjscie dane\\moj_test.csv

Zasady działania (szczegóły w README.md):
  * plik czytany strumieniowo (csv.reader), zapis partiami przez executemany
    w jednej transakcji na partię -> stałe zużycie RAM niezależnie od rozmiaru pliku,
  * KAŻDY problem wykryty w wierszu trafia do `logi_jakosci` (nic nie ginie po cichu),
  * wiersze z błędami krytycznymi są odrzucane (nie trafiają do `oferty`),
  * wiersze w obcej walucie / uszkodzone / duplikaty są oznaczane i odseparowane od wyceny,
  * bilans każdego uruchomienia jest zapisany w `uruchomienia_etl` i pilnowany przez CHECK:
        wczytane = poprawne + uszkodzone + inna_waluta + odrzucone + zduplikowane.
"""

from __future__ import annotations

import argparse
import codecs
import csv
import hashlib
import json
import random
import re
import sqlite3
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator, Sequence

import config
import init_db

# ---------------------------------------------------------------------------
# Katalog kodów jakości:  kod -> (kategoria, poziom)
#   BLAD         = wiersz odrzucony (nie trafia do `oferty`)
#   OSTRZEZENIE  = wiersz zaakceptowany, ale oznaczony / odseparowany / pominięty
#   INFO         = informacja, bez wpływu na wiersz
# ---------------------------------------------------------------------------
KODY: dict[str, tuple[str, str]] = {
    # 1. Braki w polach krytycznych
    "BRAK_MARKA": ("BRAK_WARTOSCI", "BLAD"),
    "BRAK_MODEL": ("BRAK_WARTOSCI", "BLAD"),
    "BRAK_CENA": ("BRAK_WARTOSCI", "BLAD"),
    "BRAK_ROCZNIK": ("BRAK_WARTOSCI", "BLAD"),
    "BRAK_PRZEBIEG": ("BRAK_WARTOSCI", "BLAD"),
    # 2. Błędy typów / parsowania
    "BLAD_PARSOWANIA_CENA": ("PARSOWANIE", "BLAD"),
    "BLAD_PARSOWANIA_ROCZNIK": ("PARSOWANIE", "BLAD"),
    "BLAD_PARSOWANIA_PRZEBIEG": ("PARSOWANIE", "BLAD"),
    "NIEPOPRAWNY_TEKST_MARKA": ("PARSOWANIE", "BLAD"),
    "NIEPOPRAWNY_TEKST_MODEL": ("PARSOWANIE", "BLAD"),
    "NIETYPOWE_ZNAKI": ("PARSOWANIE", "OSTRZEZENIE"),
    # 3. Wartości nierealne / reguły fizyczne
    "CENA_NIEPOPRAWNA": ("WARTOSC_NIEREALNA", "BLAD"),
    "CENA_PONIZEJ_MINIMUM": ("WARTOSC_NIEREALNA", "BLAD"),
    "ROCZNIK_ZA_STARY": ("WARTOSC_NIEREALNA", "BLAD"),
    "ROCZNIK_Z_PRZYSZLOSCI": ("WARTOSC_NIEREALNA", "BLAD"),
    "PRZEBIEG_UJEMNY": ("WARTOSC_NIEREALNA", "BLAD"),
    "PRZEBIEG_PONAD_LIMIT": ("WARTOSC_NIEREALNA", "BLAD"),
    "PRZEBIEG_NIEREALNY_DO_WIEKU": ("WARTOSC_NIEREALNA", "BLAD"),
    # 4. Waluty
    "INNA_WALUTA": ("WALUTA", "OSTRZEZENIE"),
    "BRAK_WALUTY_ZALOZONO_DOMYSLNA": ("WALUTA", "OSTRZEZENIE"),
    # 5. Duplikaty
    "DUPLIKAT": ("DUPLIKAT", "OSTRZEZENIE"),
    # 6. Auta uszkodzone
    "AUTO_USZKODZONE": ("STAN_TECHNICZNY", "OSTRZEZENIE"),
    # 7. Auta nowe (poza wyceną aut używanych) i cechy opcjonalne (zawsze tylko ostrzeżenie, wartość => NULL)
    "NOWE_AUTO": ("NOWOSC", "OSTRZEZENIE"),
    "CECHA_NIEPOPRAWNA": ("CECHY_OPCJONALNE", "OSTRZEZENIE"),
    # Struktura pliku
    "NIEPOPRAWNA_STRUKTURA": ("STRUKTURA", "BLAD"),
    "PUSTY_WIERSZ": ("STRUKTURA", "INFO"),
}

STATUS_ODRZUCONY = "ODRZUCONY"
STATUS_DUPLIKAT = "DUPLIKAT"

# Marki zapisywane wielkimi literami (żeby „bmw" nie stało się „Bmw").
MARKI_SKROTY: dict[str, str] = {"bmw": "BMW", "mg": "MG", "ds": "DS", "gmc": "GMC", "bmw alpina": "BMW Alpina"}

_TLUMACZENIE_PL = str.maketrans({"ł": "l", "Ł": "l", "ø": "o", "đ": "d"})
_RE_JEDNOSTKI = re.compile(r"(?:pln|zł|zl|km|eur|usd|gbp|€|\$|£|brutto|netto|cm3|ccm|hp|ps)")
_RE_ROK_SUFIKS = re.compile(r"(?<=\d)\s*r\.?$")
_RE_BIALE = re.compile(r"[\s\u00a0\u2007\u202f\u2009']+")


# ---------------------------------------------------------------------------
# Struktury danych
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class Problem:
    kod: str
    szczegoly: str

    @property
    def kategoria(self) -> str:
        return KODY[self.kod][0]

    @property
    def poziom(self) -> str:
        return KODY[self.kod][1]


@dataclass(slots=True)
class Liczniki:
    wczytane: int = 0
    poprawne: int = 0
    uszkodzone: int = 0
    inna_waluta: int = 0
    nowe: int = 0
    odrzucone: int = 0
    zduplikowane: int = 0
    pominiete_puste: int = 0          # puste linie (nie są rekordami)
    znormalizowane_formaty: int = 0   # liczby z jednostkami/spacjami/przecinkami, poprawnie sparsowane
    kody: Counter[str] = field(default_factory=Counter)
    kody_glowne: Counter[str] = field(default_factory=Counter)

    @property
    def zaakceptowane(self) -> int:
        return self.poprawne + self.uszkodzone + self.inna_waluta + self.nowe


@dataclass(slots=True)
class Kontekst:
    """Stan potrzebny do walidacji pojedynczego wiersza."""
    mapa: dict[str, int]
    liczba_kolumn: int
    naglowek: list[str]
    widziane_klucze: set[int]
    liczniki: Liczniki
    rola: str = "REFERENCYJNY"


# ---------------------------------------------------------------------------
# Normalizacja nagłówków i rozpoznanie formatu pliku
# ---------------------------------------------------------------------------
def normalizuj_naglowek(nazwa: str) -> str:
    """'Cena zł' / 'cena_zl' / 'CENA-ZŁ' -> 'cena_zl' (odporne na wielkość liter, BOM, polskie znaki)."""
    s = nazwa.replace("\ufeff", "").strip().casefold().translate(_TLUMACZENIE_PL)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def rozwiaz_mapowanie(naglowek: Sequence[str], nadpisania: dict[str, str]) -> dict[str, int]:
    """Zwraca {pole_kanoniczne: indeks_kolumny}. Rzuca SystemExit, gdy brakuje wymaganych pól."""
    znorm: dict[str, int] = {}
    for i, nazwa in enumerate(naglowek):
        znorm.setdefault(normalizuj_naglowek(nazwa), i)

    wynik: dict[str, int] = {}
    for kanon, aliasy in config.MAPOWANIE_KOLUMN.items():
        if kanon in nadpisania:
            klucz = normalizuj_naglowek(nadpisania[kanon])
            if klucz not in znorm:
                raise SystemExit(
                    f"--map {kanon}={nadpisania[kanon]}: w pliku nie ma takiej kolumny.\n"
                    f"Kolumny w pliku: {list(naglowek)}"
                )
            wynik[kanon] = znorm[klucz]
            continue
        for alias in aliasy:
            idx = znorm.get(normalizuj_naglowek(alias))
            if idx is not None and idx not in wynik.values():  # jedna kolumna = jedno pole
                wynik[kanon] = idx
                break

    brak = [k for k in config.KOLUMNY_WYMAGANE if k not in wynik]
    if brak:
        szczegoly = "\n".join(
            f"  - {k}: oczekiwano jednej z kolumn {list(config.MAPOWANIE_KOLUMN[k])}" for k in brak
        )
        raise SystemExit(
            "Nie rozpoznano wymaganych kolumn CSV:\n" + szczegoly +
            f"\nKolumny w pliku: {list(naglowek)}\n"
            "Rozwiązanie: dopisz nazwę kolumny do MAPOWANIE_KOLUMN w config.py "
            "albo uruchom z --map pole=NazwaKolumny (np. --map cena=Price_PLN)."
        )
    return wynik


def wykryj_format(sciezka: Path, kodowanie: str | None, separator: str | None) -> tuple[str, str, bool]:
    """Wykrywa kodowanie i separator. Zwraca (kodowanie, separator, czy_pewne_kodowanie)."""
    with sciezka.open("rb") as f:
        probka = f.read(1 << 20)
    if not probka.strip():
        raise SystemExit(f"Plik jest pusty: {sciezka}")

    wybrane: str | None = None
    kandydaci = (kodowanie,) if kodowanie else config.KODOWANIA_DO_PROBY
    for enc in kandydaci:
        try:
            codecs.getincrementaldecoder(enc)("strict").decode(probka, final=False)
            wybrane = enc
            break
        except UnicodeDecodeError:
            continue
    pewne = wybrane is not None
    if wybrane is None:
        wybrane = kodowanie or "utf-8-sig"

    if separator is None:
        tekst = probka.decode(wybrane, errors="replace").lstrip("\ufeff")
        pierwsza = tekst.splitlines()[0] if tekst.splitlines() else ""
        liczby = {s: pierwsza.count(s) for s in config.SEPARATORY_DO_PROBY}
        najlepszy = max(liczby, key=lambda s: liczby[s])
        separator = najlepszy if liczby[najlepszy] > 0 else ","
    return wybrane, separator, pewne


# ---------------------------------------------------------------------------
# Parsowanie i czyszczenie wartości
# ---------------------------------------------------------------------------
def jest_brak(wartosc: str) -> bool:
    return wartosc.strip().casefold() in config.WARTOSCI_BRAKU


def parsuj_liczbe(tekst: str) -> float:
    """Parsuje liczbę z „brudnego" tekstu: '120 000 km', '45 900,50 zł', '1.234.567', '12,5'.

    Heurystyka separatorów (polska konwencja):
      * oba znaki (. i ,) -> ostatni jest dziesiętny, drugi tysięczny,
      * ten sam znak wielokrotnie -> tysięczny (wymaga grup po 3 cyfry),
      * pojedynczy znak z dokładnie 3 cyframi po nim i 1-3 przed (np. '120.000') -> tysięczny,
      * w pozostałych przypadkach pojedynczy znak -> dziesiętny.
    Rzuca ValueError, gdy tekst nie jest jednoznaczną liczbą.
    """
    t = unicodedata.normalize("NFKC", tekst).strip().casefold()
    t = _RE_JEDNOSTKI.sub("", t)
    t = _RE_ROK_SUFIKS.sub("", t)
    t = _RE_BIALE.sub("", t)
    if not t:
        raise ValueError("brak cyfr")
    if re.search(r"[^\d.,+\-]", t):
        raise ValueError("nieoczekiwane znaki (nie tylko cyfry i jednostki)")
    znak = -1.0 if t.startswith("-") else 1.0
    if t[0] in "+-":
        t = t[1:]
    if not t or re.search(r"[+\-]", t) or not re.search(r"\d", t):
        raise ValueError("niepoprawny zapis znaku/liczby")

    liczba_przecinkow, liczba_kropek = t.count(","), t.count(".")
    if liczba_przecinkow and liczba_kropek:
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")
        else:
            t = t.replace(",", "")
    elif liczba_przecinkow or liczba_kropek:
        sep = "," if liczba_przecinkow else "."
        czesci = t.split(sep)
        if len(czesci) > 2:
            if not all(len(c) == 3 for c in czesci[1:]) or not 1 <= len(czesci[0]) <= 3:
                raise ValueError("niejednoznaczne separatory")
            t = "".join(czesci)
        elif len(czesci[1]) == 3 and 1 <= len(czesci[0]) <= 3 and czesci[0] != "0":
            t = "".join(czesci)
        else:
            t = czesci[0] + "." + czesci[1]
    return znak * float(t)


def czysc_tekst(wartosc: str) -> tuple[str, bool]:
    """Zwija białe znaki, usuwa znaki sterujące/zastępcze. Zwraca (tekst, czy_cos_usunieto)."""
    tekst = " ".join(wartosc.split())
    if tekst.isprintable() and "\ufffd" not in tekst:
        return tekst, False
    oczyszczony = "".join(
        c for c in tekst
        if c != "\ufffd" and unicodedata.category(c) not in ("Cc", "Cf", "Cs", "Co", "Cn")
    )
    return " ".join(oczyszczony.split()), True


def normalizuj_marke(marka: str) -> str:
    klucz = marka.casefold()
    if klucz in MARKI_SKROTY:
        return MARKI_SKROTY[klucz]
    if marka.islower() or (marka.isupper() and len(marka) > 3):
        return marka.title()
    return marka


def normalizuj_model(model: str) -> str:
    return model.title() if model.islower() else model


def normalizuj_walute(surowa: str) -> str:
    kod = unicodedata.normalize("NFKC", surowa).strip().upper()
    return config.ALIASY_WALUT.get(kod, kod)


def czy_uszkodzone(stan: str) -> bool:
    """True, gdy pole stanu wskazuje na auto uszkodzone (bez fałszywych trafień typu 'nieuszkodzony')."""
    s = stan.strip().casefold()
    if not s:
        return False
    if s in config.USZKODZONE_WARTOSCI_DOKLADNE:
        return True
    if s.startswith(("nie", "bez", "non", "not", "no ", "un")):
        return False
    return any(fragment in s for fragment in config.USZKODZONE_FRAGMENTY)


def czy_nowe(stan: str) -> bool:
    """True, gdy pole stanu oznacza auto nowe (Condition = New / Nowy)."""
    return stan.strip().casefold() in config.NOWE_WARTOSCI_DOKLADNE


def normalizuj_skrzynie(tekst: str) -> str:
    k = tekst.casefold()
    if any(x in k for x in ("manual", "mechan", "reczn", "ręczn")):
        return "Manualna"
    if any(x in k for x in ("auto", "cvt", "dsg", "dct", "tiptronic", "steptronic")):
        return "Automatyczna"
    return k.capitalize()


def normalizuj_naped(tekst: str) -> str:
    k = tekst.casefold()
    if any(x in k for x in ("4x4", "4 x 4", "awd", "4wd", "quattro", "xdrive", "4matic", "integraln",
                            "obie os", "all wheel", "all-wheel")):
        return "4x4"
    if any(x in k for x in ("fwd", "przedni", "front")):
        return "Przedni"
    if any(x in k for x in ("rwd", "tylny", "rear")):
        return "Tylny"
    return k.capitalize()


def normalizuj_nadwozie(tekst: str) -> str:
    return tekst.upper() if len(tekst) <= 3 else tekst.casefold().capitalize()


_FV_TAK = frozenset({"tak", "yes", "true", "1", "y", "t", "faktura vat", "fv", "vat 23", "fv23", "vat23"})
_FV_NIE = frozenset({"nie", "no", "false", "0", "n", "f", "brak", "bez faktury"})


def normalizuj_fakture_vat(tekst: str) -> int | None:
    """Faktura VAT: 1 / 0 / None (niejednoznaczne = NULL, nie zgadujemy)."""
    t = tekst.strip().casefold()
    if t in _FV_TAK:
        return 1
    if t in _FV_NIE or "marż" in t or "marz" in t:  # VAT-marża = brak odliczenia VAT 23%
        return 0
    return None


def normalizuj_pochodzenie(tekst: str) -> str:
    t = " ".join(tekst.split())
    return t.title() if t.islower() or t.isupper() else t


def normalizuj_typ_sprzedawcy(tekst: str) -> str | None:
    t = tekst.strip().casefold()
    if t in {"private", "prywatny", "osoba prywatna", "private_person", "individual"}:
        return "PRYWATNY"
    if t in {"business", "dealer", "firma", "dealership", "komis", "company", "professional"}:
        return "FIRMA"
    return None


def normalizuj_ocene_zewnetrzna(tekst: str) -> str | None:
    """Zewnętrzna ocena ceny (Otomoto priceEvaluation): BELOW / IN / ABOVE; nieznane = None."""
    t = tekst.strip().casefold().replace("_", " ")
    if t.startswith(("below", "poni")):
        return "BELOW"
    if t in {"in", "w cenie", "in range", "fair"}:
        return "IN"
    if t.startswith(("above", "powy")):
        return "ABOVE"
    return None


def ustal_role(naglowek: Sequence[str], zadana: str, wymus: bool = False) -> tuple[str, str]:
    """Zwraca (rola, uzasadnienie). Plik z sygnaturą scrapera Otomoto nie trafi do bazy referencyjnej bez --wymus-rola."""
    znorm = {normalizuj_naglowek(n) for n in naglowek}
    otomoto = all(k in znorm for k in config.SYGNATURA_POROWNAWCZEGO)
    if zadana == "porownawczy":
        return config.ROLA_POROWNAWCZA, "wskazana przez --rola"
    if zadana == "referencyjny":
        if otomoto and not wymus:
            raise SystemExit(
                "Plik ma sygnaturę scrapera Otomoto (kolumny " + ", ".join(config.SYGNATURA_POROWNAWCZEGO) +
                ") - wczytanie go jako REFERENCYJNY zepsułoby medianę archiwum i trening ML.\n"
                "Użyj --rola porownawczy (lub --wymus-rola, jeśli to świadoma decyzja).")
        return config.ROLA_REFERENCYJNA, "wskazana przez --rola" + (" (WYMUSZONA mimo sygnatury Otomoto)" if otomoto else "")
    if otomoto:
        return config.ROLA_POROWNAWCZA, "auto: wykryto sygnaturę Otomoto (" + ", ".join(config.SYGNATURA_POROWNAWCZEGO) + ")"
    return config.ROLA_REFERENCYJNA, "auto: brak sygnatury Otomoto, zbiór archiwalny"


def klucz_biznesowy(marka: str, model: str, rocznik: int, przebieg: int,
                    cena: float, waluta: str, lokalizacja: str | None) -> int:
    """Stabilny 63-bitowy odcisk: marka+model+rocznik+przebieg+cena+waluta+lokalizacja."""
    surowy = "\x1f".join((
        marka.casefold(), model.casefold(), str(rocznik), str(przebieg),
        f"{cena:.2f}", waluta, (lokalizacja or "").casefold(),
    ))
    return int.from_bytes(hashlib.blake2b(surowy.encode("utf-8"), digest_size=8).digest(), "big") >> 1


# ---------------------------------------------------------------------------
# Walidacja pojedynczego rekordu
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class WynikWiersza:
    status: str                      # POPRAWNE / USZKODZONE / INNA_WALUTA / ODRZUCONY / DUPLIKAT
    problemy: list[Problem]
    indeks_glowny: int | None        # który problem rozstrzygnął o losie wiersza
    oferta: tuple | None = None


def przetworz_rekord(pola: list[str], ctx: Kontekst) -> WynikWiersza:
    """Waliduje i czyści jeden rekord. Zbiera WSZYSTKIE problemy, nie tylko pierwszy."""
    problemy: list[Problem] = []
    mapa = ctx.mapa

    def dodaj(kod: str, szczegoly: str) -> None:
        problemy.append(Problem(kod, szczegoly))

    def opcjonalne(nazwa: str) -> str:
        idx = mapa.get(nazwa)
        return pola[idx] if idx is not None else ""

    def tekst_wymagany(nazwa: str, kod_brak: str, kod_zly: str) -> str | None:
        surowy = pola[mapa[nazwa]]
        if jest_brak(surowy):
            dodaj(kod_brak, f"Puste pole '{nazwa}' (wartość: {surowy!r})")
            return None
        czysty, zmieniono = czysc_tekst(surowy)
        if zmieniono:
            dodaj("NIETYPOWE_ZNAKI", f"Usunięto znaki sterujące/zastępcze z pola '{nazwa}': {surowy!r}")
        if not any(c.isalnum() for c in czysty):
            dodaj(kod_zly, f"Pole '{nazwa}' nie zawiera liter ani cyfr: {surowy!r}")
            return None
        return czysty

    def liczba_wymagana(nazwa: str, kod_brak: str, kod_parse: str) -> float | None:
        surowy = pola[mapa[nazwa]]
        if jest_brak(surowy):
            dodaj(kod_brak, f"Puste pole '{nazwa}' (wartość: {surowy!r})")
            return None
        try:
            wartosc = parsuj_liczbe(surowy)
        except (ValueError, OverflowError) as exc:
            dodaj(kod_parse, f"Nie można sparsować pola '{nazwa}' = {surowy!r}: {exc}")
            return None
        if not surowy.strip().isdigit():
            ctx.liczniki.znormalizowane_formaty += 1
        return wartosc

    marka = tekst_wymagany("marka", "BRAK_MARKA", "NIEPOPRAWNY_TEKST_MARKA")
    model = tekst_wymagany("model", "BRAK_MODEL", "NIEPOPRAWNY_TEKST_MODEL")
    if marka is not None:
        marka = normalizuj_marke(marka)
    if model is not None:
        model = normalizuj_model(model)

    # --- waluta (potrzebna do oceny progu minimalnej ceny) ---
    waluta = config.WALUTA_DOMYSLNA
    if "waluta" in mapa:
        surowa_waluta = pola[mapa["waluta"]]
        if jest_brak(surowa_waluta):
            dodaj("BRAK_WALUTY_ZALOZONO_DOMYSLNA",
                  f"Pusta waluta, przyjęto {config.WALUTA_DOMYSLNA}")
        else:
            waluta = normalizuj_walute(surowa_waluta)

    # --- cena ---
    cena = liczba_wymagana("cena", "BRAK_CENA", "BLAD_PARSOWANIA_CENA")
    if cena is not None:
        if cena <= 0:
            dodaj("CENA_NIEPOPRAWNA", f"Cena <= 0: {cena:g}")
            cena = None
        elif waluta == config.WALUTA_GLOWNA and cena < config.MIN_CENA_PLN:
            dodaj("CENA_PONIZEJ_MINIMUM",
                  f"Cena {cena:g} PLN poniżej progu {config.MIN_CENA_PLN:g} PLN "
                  "(podejrzenie raty/odstępnego/szrotu)")
            cena = None

    # --- rocznik ---
    rocznik: int | None = None
    rocznik_f = liczba_wymagana("rocznik", "BRAK_ROCZNIK", "BLAD_PARSOWANIA_ROCZNIK")
    if rocznik_f is not None:
        if abs(rocznik_f - round(rocznik_f)) > 1e-9:
            dodaj("BLAD_PARSOWANIA_ROCZNIK", f"Rocznik nie jest liczbą całkowitą: {rocznik_f:g}")
        else:
            kandydat = int(round(rocznik_f))
            if kandydat < config.MIN_ROCZNIK:
                dodaj("ROCZNIK_ZA_STARY", f"Rocznik {kandydat} < {config.MIN_ROCZNIK}")
            elif kandydat > config.MAX_ROCZNIK:
                dodaj("ROCZNIK_Z_PRZYSZLOSCI", f"Rocznik {kandydat} > {config.MAX_ROCZNIK}")
            else:
                rocznik = kandydat

    # --- przebieg ---
    przebieg: int | None = None
    przebieg_f = liczba_wymagana("przebieg", "BRAK_PRZEBIEG", "BLAD_PARSOWANIA_PRZEBIEG")
    if przebieg_f is not None:
        if przebieg_f < 0:
            dodaj("PRZEBIEG_UJEMNY", f"Przebieg ujemny: {przebieg_f:g} km")
        elif przebieg_f > config.MAX_PRZEBIEG_KM:
            dodaj("PRZEBIEG_PONAD_LIMIT", f"Przebieg {przebieg_f:g} km > {config.MAX_PRZEBIEG_KM} km")
        else:
            przebieg = int(round(przebieg_f))

    # --- relacja przebieg / wiek ---
    if rocznik is not None and przebieg is not None:
        wiek = max(0, config.BIEZACY_ROK - rocznik)
        limit = config.MAX_PRZEBIEG_NA_ROK_KM * (wiek + 1)
        if przebieg > limit:
            dodaj("PRZEBIEG_NIEREALNY_DO_WIEKU",
                  f"Przebieg {przebieg} km przy wieku {wiek} lat przekracza limit {limit} km "
                  f"({config.MAX_PRZEBIEG_NA_ROK_KM} km/rok)")

    # --- błędy krytyczne => odrzucenie ---
    for i, p in enumerate(problemy):
        if p.poziom == "BLAD":
            return WynikWiersza(STATUS_ODRZUCONY, problemy, i)

    assert marka is not None and model is not None and cena is not None
    assert rocznik is not None and przebieg is not None

    # --- pola opcjonalne ---
    paliwo_s = opcjonalne("paliwo")
    paliwo = None if jest_brak(paliwo_s) else czysc_tekst(paliwo_s)[0].casefold().capitalize() or None
    lok_s = opcjonalne("lokalizacja")
    lokalizacja = None
    if not jest_brak(lok_s):
        lokalizacja = czysc_tekst(lok_s)[0] or None
        if lokalizacja and (lokalizacja.islower() or lokalizacja.isupper()):
            lokalizacja = lokalizacja.title()
    stan_s = opcjonalne("stan")
    uszk_s = opcjonalne("uszkodzony")
    uszkodzone = czy_uszkodzone(stan_s) or czy_uszkodzone(uszk_s)
    nowe = czy_nowe(stan_s)
    id_zrodlowe = opcjonalne("id_ogloszenia").strip() or None

    def cecha_liczbowa(nazwa: str, minimum: int, maksimum: int, litry: bool = False) -> int | None:
        """Cecha liczbowa: pusta lub błędna wartość => None (+ ostrzeżenie dla błędnej); nigdy wyjątek."""
        surowy = opcjonalne(nazwa)
        if jest_brak(surowy):
            return None
        try:
            wartosc = parsuj_liczbe(surowy)
        except (ValueError, OverflowError) as exc:
            dodaj("CECHA_NIEPOPRAWNA", f"Pole '{nazwa}' = {surowy!r} nie jest liczbą ({exc}); zapisano NULL")
            return None
        if litry and 0 < wartosc < 20:  # np. 1.6 => 1600 cm3
            wartosc *= 1000
        if wartosc == 0:  # np. auta elektryczne - brak pojemności to nie błąd
            return None
        if not minimum <= wartosc <= maksimum:
            dodaj("CECHA_NIEPOPRAWNA",
                  f"Pole '{nazwa}' = {surowy!r} poza zakresem {minimum}-{maksimum}; zapisano NULL")
            return None
        return int(round(wartosc))

    def cecha_tekstowa(nazwa: str, normalizator: Callable[[str], str]) -> str | None:
        surowy = opcjonalne(nazwa)
        if jest_brak(surowy):
            return None
        czysty, _ = czysc_tekst(surowy)
        return normalizator(czysty) if czysty else None

    # --- v4: pola tekstowe (opcjonalne; brak kolumny / pusta komórka => NULL, nigdy błąd) ---
    tytul = cecha_tekstowa("tytul", lambda t: t[: config.TEKST_MAX_DLUGOSC])
    opis = cecha_tekstowa("opis", lambda t: t[: config.TEKST_MAX_DLUGOSC])
    fv_s = opcjonalne("faktura_vat")
    faktura_vat = None if jest_brak(fv_s) else normalizuj_fakture_vat(fv_s)
    pochodzenie = cecha_tekstowa("pochodzenie", normalizuj_pochodzenie)
    region = cecha_tekstowa("region", normalizuj_pochodzenie)
    wersja = cecha_tekstowa("wersja", lambda t: t[:200])
    typ_sprzedawcy = cecha_tekstowa("typ_sprzedawcy", lambda t: normalizuj_typ_sprzedawcy(t) or "")  or None
    ocena_zewn = cecha_tekstowa("ocena_zewnetrzna", lambda t: normalizuj_ocene_zewnetrzna(t) or "") or None
    url_ogl = cecha_tekstowa("url_ogloszenia", lambda t: t[:500])
    data_ogl = cecha_tekstowa("data_ogloszenia", lambda t: t[:40])
    data_pob = cecha_tekstowa("data_pobrania", lambda t: t[:40])
    moc = cecha_liczbowa("moc_km", config.MIN_MOC_KM, config.MAX_MOC_KM)
    pojemnosc = cecha_liczbowa("pojemnosc_cm3", config.MIN_POJEMNOSC_CM3, config.MAX_POJEMNOSC_CM3, litry=True)
    skrzynia = cecha_tekstowa("skrzynia", normalizuj_skrzynie)
    naped = cecha_tekstowa("naped", normalizuj_naped)
    nadwozie = cecha_tekstowa("nadwozie", normalizuj_nadwozie)

    # --- status jakości i przyczyna główna ---
    status = "POPRAWNE"
    glowny: int | None = None
    if waluta != config.WALUTA_GLOWNA:
        dodaj("INNA_WALUTA", f"Waluta {waluta} != {config.WALUTA_GLOWNA}: oferta wyłączona z wyceny PLN")
        status, glowny = "INNA_WALUTA", len(problemy) - 1
    if nowe:
        dodaj("NOWE_AUTO", f"Auto nowe (stan: {stan_s.strip()!r}): poza wyceną aut używanych")
        if status == "POPRAWNE":
            status, glowny = "NOWE", len(problemy) - 1
    if uszkodzone:
        dodaj("AUTO_USZKODZONE", f"Oznaczone jako uszkodzone (stan: {(stan_s or uszk_s).strip()!r})")
        if status == "POPRAWNE":
            status, glowny = "USZKODZONE", len(problemy) - 1

    # --- duplikaty (po walidacji, więc odrzucone wiersze nie „blokują" klucza) ---
    klucz = klucz_biznesowy(marka, model, rocznik, przebieg, cena, waluta, lokalizacja)
    if klucz in ctx.widziane_klucze:
        dodaj("DUPLIKAT", "Powtórzone ogłoszenie (ten sam klucz: marka+model+rocznik+przebieg+cena+waluta+lokalizacja)")
        return WynikWiersza(STATUS_DUPLIKAT, problemy, len(problemy) - 1)
    ctx.widziane_klucze.add(klucz)

    oferta = (
        None, None, id_zrodlowe, marka, model, rocznik, przebieg, float(cena), waluta,
        paliwo, lokalizacja, moc, pojemnosc, skrzynia, naped, nadwozie,
        (stan_s.strip() or uszk_s.strip()) or None, 1 if uszkodzone else 0, 1 if nowe else 0, status, klucz,
        tytul, opis, faktura_vat, pochodzenie,
        region, wersja, typ_sprzedawcy, ocena_zewn, url_ogl, data_ogl, data_pob, ctx.rola,
    )
    return WynikWiersza(status, problemy, glowny, oferta)


# ---------------------------------------------------------------------------
# Czytanie CSV (strumieniowo)
# ---------------------------------------------------------------------------
def czytaj_rekordy(czytnik: Iterator[list[str]], reader: "csv._reader") -> Iterator[tuple[int, list[str] | None, str]]:
    """Generuje (nr_linii, pola | None, komunikat_bledu). Pola=None oznacza błąd składni CSV."""
    kolejne_bledy = 0
    while True:
        try:
            pola = next(czytnik)
        except StopIteration:
            return
        except csv.Error as exc:
            kolejne_bledy += 1
            if kolejne_bledy > config.LIMIT_KOLEJNYCH_BLEDOW_CSV:
                raise SystemExit(f"Zbyt wiele kolejnych błędów składni CSV (linia {reader.line_num}): {exc}")
            yield reader.line_num, None, str(exc)
            continue
        kolejne_bledy = 0
        yield reader.line_num, pola, ""


# ---------------------------------------------------------------------------
# Zapis partii + audyt
# ---------------------------------------------------------------------------
SQL_INSERT_OFERTA = """
    INSERT INTO oferty (id_uruchomienia, nr_wiersza_csv, id_zrodlowe, marka, model, rocznik,
                        przebieg_km, cena, waluta, paliwo, lokalizacja, moc_km, pojemnosc_cm3,
                        skrzynia, naped, nadwozie, stan_oryginalny, czy_uszkodzony, czy_nowe,
                        status_jakosci, klucz_biznesowy, tytul, opis, faktura_vat, pochodzenie,
                        region, wersja, typ_sprzedawcy, ocena_zewnetrzna, url_ogloszenia, data_ogloszenia,
                        data_pobrania, rola)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
SQL_INSERT_LOG = """
    INSERT INTO logi_jakosci (id_uruchomienia, nr_wiersza_csv, kod_bledu, kategoria, poziom,
                              czy_przyczyna_glowna, szczegoly, surowy_rekord_json)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""
SQL_UPDATE_AUDYT = """
    UPDATE uruchomienia_etl
       SET wiersze_wczytane = ?, wiersze_zaakceptowane = ?, wiersze_poprawne = ?,
           wiersze_uszkodzone = ?, wiersze_inna_waluta = ?, wiersze_nowe = ?, wiersze_odrzucone = ?,
           wiersze_zduplikowane = ?
     WHERE id_uruchomienia = ?
"""


def teraz() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def zapisz_partie(conn: sqlite3.Connection, id_run: int, oferty: list[tuple],
                  logi: list[tuple], lic: Liczniki) -> None:
    """Jedna transakcja: oferty + logi + licznik audytu (bilans zawsze spójny)."""
    with conn:  # BEGIN ... COMMIT (ROLLBACK przy wyjątku)
        conn.executemany(SQL_INSERT_OFERTA, oferty)
        conn.executemany(SQL_INSERT_LOG, logi)
        conn.execute(SQL_UPDATE_AUDYT, (
            lic.wczytane, lic.zaakceptowane, lic.poprawne, lic.uszkodzone, lic.inna_waluta,
            lic.nowe, lic.odrzucone, lic.zduplikowane, id_run,
        ))


def zamknij_audyt(conn: sqlite3.Connection, id_run: int, status: str, komunikat: str | None) -> None:
    with conn:
        conn.execute(
            "UPDATE uruchomienia_etl SET czas_konca = ?, status = ?, komunikat_bledu = ? "
            "WHERE id_uruchomienia = ?", (teraz(), status, komunikat, id_run))


def otworz_audyt(conn: sqlite3.Connection, sciezka: Path, kodowanie: str, separator: str,
                 mapowanie_json: str | None, rola: str = "REFERENCYJNY") -> int:
    with conn:
        kursor = conn.execute(
            "INSERT INTO uruchomienia_etl (plik_zrodlowy, rozmiar_pliku_bajty, czas_startu, "
            "kodowanie, separator, mapowanie_kolumn_json, config_hash, rola) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (str(sciezka), sciezka.stat().st_size, teraz(), kodowanie, separator, mapowanie_json,
             config.hash_konfiguracji(), rola))
    assert kursor.lastrowid is not None
    return kursor.lastrowid


# ---------------------------------------------------------------------------
# Główna procedura ładowania
# ---------------------------------------------------------------------------
def zapisz_puste_kolumny(conn: sqlite3.Connection, id_run: int, naglowek: Sequence[str], mapa: dict[str, int],
                         puste: list[int], ocenione: int) -> list[str]:
    """INFO w logu dla kolumn z udziałem braków > KOLUMNA_MAX_BRAKOW (np. priceNet, badges/0). Nie wpływa na bilans."""
    kanon = {i: k for k, i in mapa.items()}
    wpisy, opisy = [], []
    for i, nazwa in enumerate(naglowek):
        if ocenione and puste[i] / ocenione > config.KOLUMNA_MAX_BRAKOW:
            opis = f"{nazwa} ({kanon.get(i, 'niezmapowana')}): {100 * puste[i] / ocenione:.1f}% braków"
            opisy.append(opis)
            wpisy.append((id_run, None, "KOLUMNA_PRAWIE_PUSTA", "STRUKTURA", "INFO", 0,
                          f"Kolumna {opis} > {config.KOLUMNA_MAX_BRAKOW:.0%}: pomijana w walidacji i modelowaniu", None))
    if wpisy:
        with conn:
            conn.executemany(SQL_INSERT_LOG, wpisy)
    return opisy


def zaladuj_csv(sciezka: Path, sciezka_bazy: Path, nadpisania: dict[str, str],
                rozmiar_partii: int, kodowanie: str | None, separator: str | None,
                rola: str = "auto", wymus_rola: bool = False) -> int:
    if not sciezka.is_file():
        raise SystemExit(f"Nie znaleziono pliku CSV: {sciezka}")

    enc, sep, pewne = wykryj_format(sciezka, kodowanie, separator)
    print(f"Plik        : {sciezka} ({sciezka.stat().st_size / 1_048_576:.1f} MB)")
    print(f"Format      : kodowanie={enc}{'' if pewne else ' (NIEPEWNE - użyto zastępowania znaków)'}, "
          f"separator={sep!r}")

    conn = init_db.polacz(sciezka_bazy)
    init_db.sprawdz_wersje(conn)  # zatrzyma import na bazie w starszym schemacie (komunikat z instrukcją)
    if not init_db.baza_jest_zainicjalizowana(conn):
        print("Baza nie była zainicjalizowana - tworzę schemat.")
        init_db.zainicjalizuj(conn)

    t0 = time.perf_counter()
    id_run: int | None = None
    lic = Liczniki()
    try:
        with sciezka.open("r", encoding=enc, errors="replace", newline="") as plik:
            reader = csv.reader(plik, delimiter=sep)
            try:
                naglowek = next(reader)
            except StopIteration:
                raise SystemExit("Plik CSV nie zawiera nagłówka.") from None

            rola_ost, powod_roli = ustal_role(naglowek, rola, wymus_rola)
            print(f"Rola zbioru : {rola_ost} ({powod_roli})")
            try:
                mapa = rozwiaz_mapowanie(naglowek, nadpisania)
            except SystemExit as exc:
                id_run = otworz_audyt(conn, sciezka, enc, sep, None, rola_ost)
                zamknij_audyt(conn, id_run, "BLAD", str(exc)[:2000])
                print(f"Audyt       : uruchomienie #{id_run} zapisane ze statusem BLAD", file=sys.stderr)
                raise

            mapowanie_opis = {k: naglowek[i] for k, i in mapa.items()}
            id_run = otworz_audyt(conn, sciezka, enc, sep,
                                  json.dumps(mapowanie_opis, ensure_ascii=False), rola_ost)
            print(f"Uruchomienie: #{id_run}")
            print("Mapowanie   : " + ", ".join(f"{k}<-{v}" for k, v in mapowanie_opis.items()))
            brak_opcjonalnych = [k for k in config.MAPOWANIE_KOLUMN if k not in mapa]
            if brak_opcjonalnych:
                print(f"Brak kolumn opcjonalnych w pliku: {', '.join(brak_opcjonalnych)}")

            istniejace = {r[0] for r in conn.execute("SELECT klucz_biznesowy FROM oferty WHERE rola = ?", (rola_ost,))}
            ctx = Kontekst(mapa, len(naglowek), list(naglowek), istniejace, lic, rola_ost)
            puste = [0] * len(naglowek)
            ocenione = 0

            oferty: list[tuple] = []
            logi: list[tuple] = []
            for nr, pola, komunikat in czytaj_rekordy(reader, reader):
                if pola is not None and not pola:
                    lic.pominiete_puste += 1
                    lic.kody["PUSTY_WIERSZ"] += 1
                    logi.append((id_run, nr, "PUSTY_WIERSZ", *KODY["PUSTY_WIERSZ"][:1], "INFO", 0,
                                 "Pusta linia w pliku (nie jest rekordem, nie wlicza się do bilansu)", None))
                    continue
                lic.wczytane += 1

                if pola is None or len(pola) != ctx.liczba_kolumn:
                    szczegoly = (f"Błąd składni CSV: {komunikat}" if pola is None else
                                 f"Liczba pól ({len(pola)}) różni się od liczby kolumn nagłówka "
                                 f"({ctx.liczba_kolumn})")
                    surowy = ({"_blad": komunikat} if pola is None else {"_pola": pola})
                    lic.odrzucone += 1
                    lic.kody["NIEPOPRAWNA_STRUKTURA"] += 1
                    lic.kody_glowne["NIEPOPRAWNA_STRUKTURA"] += 1
                    logi.append((id_run, nr, "NIEPOPRAWNA_STRUKTURA", "STRUKTURA", "BLAD", 1, szczegoly,
                                 json.dumps(surowy, ensure_ascii=False)))
                else:
                    ocenione += 1
                    for i_kol, v_kol in enumerate(pola):
                        if jest_brak(v_kol):
                            puste[i_kol] += 1
                    wynik = przetworz_rekord(pola, ctx)
                    if wynik.problemy:
                        surowy_json = json.dumps(dict(zip(ctx.naglowek, pola)), ensure_ascii=False)
                        for i, p in enumerate(wynik.problemy):
                            glowny = 1 if i == wynik.indeks_glowny else 0
                            lic.kody[p.kod] += 1
                            if glowny:
                                lic.kody_glowne[p.kod] += 1
                            logi.append((id_run, nr, p.kod, p.kategoria, p.poziom, glowny,
                                         p.szczegoly, surowy_json))
                    if wynik.status == STATUS_ODRZUCONY:
                        lic.odrzucone += 1
                    elif wynik.status == STATUS_DUPLIKAT:
                        lic.zduplikowane += 1
                    else:
                        assert wynik.oferta is not None
                        oferty.append((id_run, nr, *wynik.oferta[2:]))
                        if wynik.status == "POPRAWNE":
                            lic.poprawne += 1
                        elif wynik.status == "USZKODZONE":
                            lic.uszkodzone += 1
                        elif wynik.status == "NOWE":
                            lic.nowe += 1
                        else:
                            lic.inna_waluta += 1

                if lic.wczytane % rozmiar_partii == 0:
                    zapisz_partie(conn, id_run, oferty, logi, lic)
                    oferty.clear()
                    logi.clear()
                    print(f"  ... {lic.wczytane:>9,} wierszy ({time.perf_counter() - t0:.1f} s)".replace(",", " "),
                          flush=True)

            zapisz_partie(conn, id_run, oferty, logi, lic)
            for opis in zapisz_puste_kolumny(conn, id_run, naglowek, mapa, puste, ocenione):
                print(f"Kolumna prawie pusta (pomijana w modelowaniu): {opis}")
            zamknij_audyt(conn, id_run, "ZAKONCZONE", None)
            init_db.zarejestruj_etap(conn, "ETL", lic.wczytane, {"plik": sciezka.name, "partia": rozmiar_partii, "rola": rola_ost},
                                     id_run)
    except KeyboardInterrupt:
        if id_run is not None:
            zamknij_audyt(conn, id_run, "PRZERWANE", "Przerwano z klawiatury (zapisane partie zostają w bazie)")
        print("\nPrzerwano. Zapisane dotąd partie pozostają w bazie (uruchomienie oznaczone jako PRZERWANE).",
              file=sys.stderr)
        return 130
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - chcemy zapisać dowolną awarię w audycie
        if id_run is not None:
            zamknij_audyt(conn, id_run, "BLAD", f"{type(exc).__name__}: {exc}"[:2000])
        print(f"\nBŁĄD KRYTYCZNY: {type(exc).__name__}: {exc}\n"
              f"Uruchomienie #{id_run} oznaczone w audycie jako BLAD "
              "(wcześniej zatwierdzone partie pozostają w bazie).", file=sys.stderr)
        return 1

    czas = time.perf_counter() - t0
    print("Aktualizuję statystyki planera zapytań (ANALYZE)...")
    conn.execute("ANALYZE")
    conn.commit()
    conn.close()
    wypisz_podsumowanie(lic, czas, id_run)
    return 0


def wypisz_podsumowanie(lic: Liczniki, czas: float, id_run: int) -> None:
    def proc(x: int) -> str:
        return f"{100 * x / lic.wczytane:5.1f}%" if lic.wczytane else "   -  "

    szybkosc = lic.wczytane / czas if czas > 0 else 0
    print("\n" + "=" * 64)
    print(f"PODSUMOWANIE ETL (uruchomienie #{id_run}) - {czas:.1f} s, {szybkosc:,.0f} wierszy/s".replace(",", " "))
    print("=" * 64)
    print(f"  Wiersze wczytane              : {lic.wczytane:>10,}".replace(",", " "))
    print(f"  ├ poprawne (do wyceny)        : {lic.poprawne:>10,}  {proc(lic.poprawne)}".replace(",", " "))
    print(f"  ├ uszkodzone (osobno)         : {lic.uszkodzone:>10,}  {proc(lic.uszkodzone)}".replace(",", " "))
    print(f"  ├ inna waluta (osobno)        : {lic.inna_waluta:>10,}  {proc(lic.inna_waluta)}".replace(",", " "))
    print(f"  ├ auta nowe (osobno)          : {lic.nowe:>10,}  {proc(lic.nowe)}".replace(",", " "))
    print(f"  ├ odrzucone (błędy krytyczne) : {lic.odrzucone:>10,}  {proc(lic.odrzucone)}".replace(",", " "))
    print(f"  └ duplikaty (pominięte)       : {lic.zduplikowane:>10,}  {proc(lic.zduplikowane)}".replace(",", " "))
    bilans = lic.zaakceptowane + lic.odrzucone + lic.zduplikowane
    print(f"  Bilans kontrolny              : {'OK' if bilans == lic.wczytane else 'NIEZGODNY!'}")
    if lic.znormalizowane_formaty:
        print(f"  Liczby z jednostkami/spacjami poprawnie znormalizowane: {lic.znormalizowane_formaty:,}".replace(",", " "))
    if lic.pominiete_puste:
        print(f"  Puste linie pominięte (zalogowane jako INFO): {lic.pominiete_puste}")
    if lic.kody_glowne:
        print("\n  Przyczyny główne (wiersze):")
        for kod, n in lic.kody_glowne.most_common():
            print(f"    {kod:<30} {n:>8,}  [{KODY[kod][0]}]".replace(",", " "))
    ostrzezenia_dodatkowe = {k: n for k, n in lic.kody.items()
                             if n != lic.kody_glowne.get(k, 0) and KODY[k][1] != "INFO"}
    if ostrzezenia_dodatkowe:
        print("\n  Wszystkie wpisy w logu (łącznie z towarzyszącymi):")
        for kod, n in sorted(ostrzezenia_dodatkowe.items(), key=lambda kv: -kv[1]):
            print(f"    {kod:<30} {n:>8,}".replace(",", " "))
    print("\nSzczegóły: tabela logi_jakosci (widok v_jakosc_danych). Dalej: python analiza_biznesowa.py")


# ---------------------------------------------------------------------------
# Generator testowego CSV (--generuj-test)
# ---------------------------------------------------------------------------
KOLUMNY_TESTOWE = ["Offer_id", "Vehicle_brand", "Vehicle_model", "Production_year", "Mileage_km",
                   "Price", "Currency", "Fuel_type", "Offer_location", "Condition",
                   "Power_HP", "Displacement_cm3", "Transmission", "Drive", "Body_type",
                   "Title", "Description", "VAT_invoice", "Country_origin"]
# (opis, waga): czyste/puste dominują; negacje ("bez wypadku", "nieuszkodzony") NIE mogą dać flagi ryzyka.
OPISY_TESTOWE = [
    "", "Samochód bezwypadkowy, pierwszy właściciel, serwisowany w ASO.",
    "Auto bez wypadku, nieuszkodzone, brak rdzy. Rozrząd wymieniony.",
    "Nie wymaga wkładu finansowego, bez wypadków.",
    "Uszkodzony zderzak i błotnik, wymaga wkładu finansowego.",
    "Wyciek oleju z silnika, wymaga poprawek blacharskich.",
    "Sprowadzony z Anglii, kierownica po prawej stronie (RHD).",
    "Faktura VAT 23%, krajowy.",
]
OPISY_WAGI = [40, 14, 14, 10, 6, 5, 5, 6]
MIASTA = ["Warszawa", "Kraków", "Wrocław", "Poznań", "Gdańsk", "Łódź", "Katowice", "Lublin"]


def segmenty_testowe() -> list[tuple]:
    """(marka, model, rocznik, indeks koszyka przebiegu, cena bazowa, paliwa) - wspólne dla obu generatorów."""
    rok = config.BIEZACY_ROK
    return [
        ("Volkswagen", "Golf", rok - 8, 3, 36_000, ("Benzyna", "Diesel")),
        ("Toyota", "Corolla", rok - 6, 2, 58_000, ("Benzyna", "Hybryda")),
        ("Skoda", "Octavia", rok - 7, 3, 42_000, ("Diesel", "Benzyna")),
        ("BMW", "Seria 3", rok - 9, 4, 38_000, ("Diesel", "Benzyna")),
        ("Audi", "A4", rok - 8, 3, 45_000, ("Diesel",)),
        ("Opel", "Astra", rok - 10, 4, 21_000, ("Benzyna", "Diesel")),
    ]


KOLUMNY_OTOMOTO = ["adId", "make", "model", "year", "mileageKm", "price", "currency", "fuel", "gearbox", "powerHp",
                   "engineCc", "city", "region", "origin", "sellerType", "title", "shortDescription", "version",
                   "priceEvaluation", "url", "createdAt", "scrapedAt", "priceNet", "badges/0", "vatDeductible",
                   "priceDropPercent", "dealerUrl", "dealerName", "country"]


def generuj_testowy_otomoto(sciezka: Path, liczba_wierszy: int = 240, ziarno: int = 7, dryf: float = 1.12) -> int:
    """Mały CSV w formacie scrapera Otomoto: te same segmenty co archiwum, ceny przesunięte o `dryf`.

    Zawiera kolumny prawie puste (priceNet, badges/0, vatDeductible, ...), priceEvaluation (zewnętrzna ocena) oraz
    kilka celowych outlierów (przebieg 1 km, 880 000 km, cena 1 290 000 i 2 200 PLN), które mają zostać
    ZAFLAGOWANE w kalibracji, a nie usunięte w ETL.
    """
    rng = random.Random(ziarno)
    krok = config.PRZEDZIAL_PRZEBIEGU_KM
    segmenty = segmenty_testowe()
    wiersze: list[list[str]] = []
    for i in range(liczba_wierszy):
        marka, model, rocznik, koszyk, cena_baz, paliwa = segmenty[i % len(segmenty)]
        przebieg = rng.randint(koszyk * krok + 1_000, koszyk * krok + krok - 1_000)
        mnoznik = 0.68 if rng.random() < 0.06 else 1.0
        cena = round(cena_baz * dryf * mnoznik * min(1.15, max(0.85, rng.lognormvariate(0, 0.06))) / 100) * 100
        stosunek = cena / (cena_baz * dryf)
        ocena = "" if rng.random() < 0.22 else ("below" if stosunek < 0.9 else "above" if stosunek > 1.1 else "in")
        opis = rng.choices(OPISY_TESTOWE, weights=OPISY_WAGI)[0]
        miasto = rng.choice(MIASTA)
        wiersze.append([
            str(1_000_000 + i), marka.lower(), model.lower(), str(rocznik), str(przebieg), str(cena), "PLN",
            rng.choice(paliwa), rng.choice(("manual", "automatic")), rng.choice(("110", "150", "190")),
            rng.choice(("1598", "1968", "1984")), miasto, "Mazowieckie", rng.choice(("Polska", "Niemcy", "")),
            rng.choice(("private", "business")), f"{marka} {model} {rocznik}", opis, rng.choice(("", "Comfortline", "Sport")),
            ocena, f"https://www.otomoto.pl/osobowe/oferta/{1_000_000 + i}", "2026-12-10T09:00:00Z",
            "2026-12-19T18:37:13Z", "", "badge" if rng.random() < 0.01 else "", "", "", "", "", "Polska"])
    # celowe outliery (zostają POPRAWNE w ETL; kalibracja je flaguje)
    for idx, (przebieg, cena) in zip((3, 11, 17, 23), (("1", None), ("880000", None), (None, "1290000"), (None, "2200"))):
        if idx < len(wiersze):
            if przebieg:
                wiersze[idx][4] = przebieg
            if cena:
                wiersze[idx][5] = cena
    if len(wiersze) > 5:
        wiersze[3][15] = "Nowy " + wiersze[3][15]
        wiersze[3][16] = "Samochód nowy, demo, salon Polska."
    sciezka.parent.mkdir(parents=True, exist_ok=True)
    with sciezka.open("w", encoding="utf-8-sig", newline="") as plik:
        zapis = csv.writer(plik, delimiter=",")
        zapis.writerow(KOLUMNY_OTOMOTO)
        zapis.writerows(wiersze)
    return len(wiersze)


def generuj_testowy_csv(sciezka: Path, liczba_wierszy: int = 200, ziarno: int = 42) -> Counter[str]:
    """Tworzy CSV (separator ';', UTF-8 z BOM) z celowo wstrzykniętymi błędami.

    Struktura: 6 „gorących" segmentów z >= 15 ofertami (zawierają zaplanowane okazje,
    anomalie i oferty powyżej rynku), kilkanaście rozproszonych ofert (-> ZA_MALO_DANYCH)
    oraz ~22% wierszy z błędami 21 różnych rodzajów. Zwraca licznik wstrzykniętych rodzajów.
    """
    rng = random.Random(ziarno)
    rok = config.BIEZACY_ROK
    krok = config.PRZEDZIAL_PRZEBIEGU_KM
    # (marka, model, rocznik, indeks koszyka przebiegu, cena bazowa, paliwa)
    segmenty = segmenty_testowe()
    rozproszone = [("Fiat", "500"), ("Mazda", "CX-5"), ("Ford", "Focus"), ("Renault", "Clio"),
                   ("Peugeot", "308"), ("Kia", "Ceed"), ("Honda", "Civic"), ("Hyundai", "i30"),
                   ("Seat", "Leon"), ("Volvo", "V60"), ("Nissan", "Qashqai"), ("Citroen", "C3")]

    def cechy_losowe() -> dict[str, str]:
        """Cechy opcjonalne w różnych zapisach (test normalizacji: '110 KM', '1.4', '4x4' vs 'AWD')."""
        return {"moc": rng.choice(("90", "110 KM", "130", "150 KM", "190")),
                "pojemnosc": rng.choice(("1 598 cm3", "1968", "1.4", "1 984 cm3", "2.0")),
                "skrzynia": rng.choice(("Manualna", "Automatyczna", "manual", "Automatic")),
                "naped": rng.choice(("Przedni", "4x4", "FWD", "AWD", "Tylny")),
                "nadwozie": rng.choice(("Kombi", "Sedan", "Hatchback", "SUV")),
                "tytul": rng.choice(("", "Ładny egzemplarz", "Okazja!", "Stan bardzo dobry")),
                "opis": rng.choices(OPISY_TESTOWE, weights=OPISY_WAGI)[0],
                "faktura": rng.choice(("Tak", "Nie", "")), "pochodzenie": rng.choice(("Polska", "Niemcy", ""))}

    uzyte_klucze: set[tuple] = set()

    def nowy_wiersz(seg: tuple, mnoznik: float) -> dict[str, str]:
        marka, model, rocznik, koszyk, cena_bazowa, paliwa = seg
        while True:
            przebieg = rng.randint(koszyk * krok + 1_000, koszyk * krok + krok - 1_000)
            szum = min(1.12, max(0.88, rng.lognormvariate(0, 0.06)))
            cena = round(cena_bazowa * szum * mnoznik / 100) * 100
            lok = rng.choice(MIASTA)
            klucz = (marka, model, rocznik, przebieg, cena, lok)
            if klucz not in uzyte_klucze:
                uzyte_klucze.add(klucz)
                return {"marka": marka, "model": model, "rocznik": str(rocznik), "przebieg": str(przebieg),
                        "cena": str(cena), "waluta": "PLN", "paliwo": rng.choice(paliwa),
                        "lokalizacja": lok, "stan": "Used", **cechy_losowe()}

    n_bledow = round(0.22 * liczba_wierszy)
    n_rozproszonych = round(0.09 * liczba_wierszy)
    n_gorace = max(0, liczba_wierszy - n_bledow - n_rozproszonych)

    wiersze: list[dict[str, str]] = []
    bazowe: list[dict[str, str]] = []
    # gorące segmenty z zaplanowanymi odchyleniami cen
    mnozniki_planowane = [0.70, 0.70, 0.40, 1.30, 1.30]
    for i in range(n_gorace):
        seg = segmenty[i % len(segmenty)]
        poz = i // len(segmenty)
        mnoznik = mnozniki_planowane[poz] if poz < len(mnozniki_planowane) else 1.0
        w = nowy_wiersz(seg, mnoznik)
        bazowe.append(dict(w))
        wiersze.append(w)

    # część poprawnych wierszy dostaje „brudne" formatowanie liczb (nadal poprawne)
    licznik = Counter[str]()
    for w in rng.sample(wiersze, k=min(len(wiersze), max(0, round(0.06 * liczba_wierszy)))):
        przebieg, cena = int(w["przebieg"]), int(w["cena"])
        wariant = rng.randint(0, 2)
        if wariant == 0:
            w["przebieg"] = f"{przebieg:,}".replace(",", " ") + " km"
            w["cena"] = f"{cena:,}".replace(",", " ") + ",00 zł"
        elif wariant == 1:
            w["przebieg"] = f"{przebieg}km"
            w["cena"] = f"{cena} PLN"
        else:
            w["przebieg"] = f"{przebieg:,}".replace(",", "\u00a0")
            w["cena"] = f"{cena:,}".replace(",", "\u00a0")
        licznik["poprawny_brudny_format"] += 1

    # rozproszone oferty (małe segmenty -> ZA_MALO_DANYCH)
    for _ in range(n_rozproszonych):
        marka, model = rng.choice(rozproszone)
        rocznik = rng.randint(rok - 14, rok - 1)
        przebieg = rng.randint(5_000, min(260_000, 30_000 * (rok - rocznik) + 10_000))
        cena = max(4_000, round(70_000 * (0.87 ** (rok - rocznik)) * (1 - przebieg / 700_000) / 100) * 100)
        w = {"marka": marka, "model": model, "rocznik": str(rocznik), "przebieg": str(przebieg),
             "cena": str(cena), "waluta": "PLN", "paliwo": rng.choice(("Benzyna", "Diesel")),
             "lokalizacja": rng.choice(MIASTA), "stan": "Used", **cechy_losowe()}
        wiersze.append(w)
    licznik["poprawny_rozproszony"] = n_rozproszonych

    # wstrzyknięte błędy
    def baza() -> dict[str, str]:
        return dict(rng.choice(bazowe)) if bazowe else nowy_wiersz(segmenty[0], 1.0)

    def mut(**zmiany: str) -> dict[str, str]:
        w = baza()
        w.update(zmiany)
        return w

    rodzaje = [
        ("brak_marka", lambda: mut(marka="")),
        ("brak_model", lambda: mut(model="N/A")),
        ("brak_cena", lambda: mut(cena="")),
        ("brak_rocznik", lambda: mut(rocznik="null")),
        ("brak_przebieg", lambda: mut(przebieg="-")),
        ("cena_tekst", lambda: mut(cena="do negocjacji")),
        ("przebieg_tekst", lambda: mut(przebieg="około stu tysięcy")),
        ("rocznik_tekst", lambda: mut(rocznik="dwa tysiące piętnaście")),
        ("cena_zero_lub_ujemna", lambda: mut(cena=rng.choice(("0", "-5000")))),
        ("cena_ponizej_1500", lambda: mut(cena=str(rng.choice((299, 800, 1200))))),
        ("rocznik_przed_1950", lambda: mut(rocznik="1920")),
        ("rocznik_z_przyszlosci", lambda: mut(rocznik=str(rok + 3))),
        ("przebieg_ujemny", lambda: mut(przebieg="-1500")),
        ("przebieg_ponad_1_5_mln", lambda: mut(przebieg="2 300 000 km")),
        ("nowe_auto_800tys_km", lambda: mut(rocznik=str(rok), przebieg="800000")),
        ("zla_liczba_kolumn", lambda: {"_nadmiar": "1"}),
        ("inna_waluta_eur", lambda: mut(waluta="EUR", cena=str(rng.randint(6, 12) * 1000))),
        ("inna_waluta_usd", lambda: mut(waluta="USD", cena=str(rng.randint(7, 13) * 1000))),
        ("uszkodzone", lambda: {**nowy_wiersz(rng.choice(segmenty), 0.55),
                                "stan": rng.choice(("Uszkodzony", "Damaged", "tak"))}),
        ("nowe_auto", lambda: mut(stan="New", przebieg=str(rng.randint(0, 50)))),
        ("cecha_niepoprawna", lambda: mut(moc=rng.choice(("abc", "99999")), pojemnosc="b.d.")),
        ("duplikat", lambda: dict(rng.choice(bazowe)) if bazowe else baza()),
        ("nietypowe_znaki_i_wielkosc_liter", lambda: mut(marka=rng.choice(("toyota\ufffd", "  VOLKSWAGEN ")),
                                                          model=rng.choice(("corolla", "golf")))),
    ]
    # „nietypowe znaki" w modelu/marce muszą pasować do siebie, żeby wiersz był poprawny
    for i in range(n_bledow):
        nazwa, fabryka = rodzaje[i % len(rodzaje)]
        w = fabryka()
        if nazwa == "nietypowe_znaki_i_wielkosc_liter":
            if "toyota" in w["marka"]:
                w.update(model="corolla", rocznik=str(rok - 6),
                         przebieg=str(segmenty[1][3] * krok + 5_000 + rng.randint(0, 500)),
                         cena=str(rng.randint(50, 60) * 1000), lokalizacja="Gdynia")
            else:
                w.update(model="golf", rocznik=str(rok - 8),
                         przebieg=str(segmenty[0][3] * krok + 7_000 + rng.randint(0, 500)),
                         cena=str(rng.randint(32, 40) * 1000), lokalizacja="Sopot")
        licznik[nazwa] += 1
        wiersze.append(w)

    rng.shuffle(wiersze)
    sciezka.parent.mkdir(parents=True, exist_ok=True)
    with sciezka.open("w", encoding="utf-8-sig", newline="") as plik:
        zapis = csv.writer(plik, delimiter=";")
        zapis.writerow(KOLUMNY_TESTOWE)
        for i, w in enumerate(wiersze, start=1):
            if "_nadmiar" in w:
                zapis.writerow([i, "Opel", "Astra", "2016", "150000", "20000", "PLN", "Benzyna",
                                "Łódź", "Used", "110", "1598", "Manualna", "Przedni", "Kombi", "", "", "", "",
                                "NADMIAROWE_POLE"])
                continue
            zapis.writerow([i, w["marka"], w["model"], w["rocznik"], w["przebieg"], w["cena"],
                            w["waluta"], w["paliwo"], w["lokalizacja"], w["stan"],
                            w.get("moc", ""), w.get("pojemnosc", ""), w.get("skrzynia", ""),
                            w.get("naped", ""), w.get("nadwozie", ""), w.get("tytul", ""), w.get("opis", ""),
                            w.get("faktura", ""), w.get("pochodzenie", "")])
    return licznik


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parsuj_nadpisania(lista: list[str]) -> dict[str, str]:
    wynik: dict[str, str] = {}
    for element in lista:
        if "=" not in element:
            raise SystemExit(f"--map oczekuje formatu pole=NazwaKolumny, otrzymano: {element!r}")
        pole, nazwa = element.split("=", 1)
        pole = pole.strip()
        if pole not in config.MAPOWANIE_KOLUMN:
            raise SystemExit(f"--map: nieznane pole {pole!r}. Dozwolone: {sorted(config.MAPOWANIE_KOLUMN)}")
        wynik[pole] = nazwa.strip()
    return wynik


def main(argv: list[str] | None = None) -> int:
    config.ustaw_utf8_konsoli()
    config.waliduj_konfiguracje()
    parser = argparse.ArgumentParser(
        description="Wsadowy import CSV z ogłoszeniami do SQLite (z kontrolą jakości danych).")
    parser.add_argument("csv", nargs="?", type=Path, help="ścieżka do pliku CSV z ogłoszeniami")
    parser.add_argument("--db", type=Path, default=config.SCIEZKA_BAZY, help="ścieżka bazy SQLite")
    parser.add_argument("--map", action="append", default=[], metavar="POLE=KOLUMNA",
                        help="jednorazowe nadpisanie mapowania, np. --map cena=Price_PLN (można powtarzać)")
    parser.add_argument("--partia", type=int, default=config.ROZMIAR_PARTII, help="wierszy na transakcję")
    parser.add_argument("--kodowanie", default=None, help="wymuś kodowanie (np. utf-8, cp1250)")
    parser.add_argument("--separator", default=None, help="wymuś separator (np. ';')")
    parser.add_argument("--generuj-test", action="store_true",
                        help="wygeneruj testowy CSV z celowymi błędami (bez importu) i zakończ")
    parser.add_argument("--wiersze", type=int, default=200, help="liczba wierszy testowego CSV (domyślnie 200)")
    parser.add_argument("--wyjscie", type=Path, default=config.SCIEZKA_CSV_TESTOWEGO,
                        help="gdzie zapisać testowy CSV")
    parser.add_argument("--seed", type=int, default=42, help="ziarno generatora testowego")
    parser.add_argument("--rola", choices=("auto", "referencyjny", "porownawczy"), default="auto",
                        help="rola zbioru: referencyjny (archiwum Kaggle), porownawczy (świeża próbka Otomoto, tylko "
                             "kalibracja); auto = wykrycie po nagłówku")
    parser.add_argument("--wymus-rola", action="store_true", help="pozwól wczytać plik Otomoto jako referencyjny")
    parser.add_argument("--generuj-test-otomoto", action="store_true",
                        help="wygeneruj mały CSV w formacie Otomoto (zbiór porównawczy, dryf cen +12%%) i zakończ")
    args = parser.parse_args(argv)

    if args.generuj_test:
        if args.wiersze < 20:
            raise SystemExit("--wiersze: minimum 20")
        licznik = generuj_testowy_csv(args.wyjscie, args.wiersze, args.seed)
        print(f"Zapisano testowy CSV: {args.wyjscie} ({args.wiersze} wierszy)")
        print("Wstrzyknięte rodzaje wierszy:")
        for nazwa, n in sorted(licznik.items()):
            print(f"  {nazwa:<36} {n:>4}")
        print(f"\nNastępny krok:  python etl_import.py \"{args.wyjscie}\"")
        return 0

    if args.generuj_test_otomoto:
        cel = args.wyjscie if args.wyjscie != config.SCIEZKA_CSV_TESTOWEGO else config.KATALOG_DANYCH / "test_otomoto.csv"
        n = generuj_testowy_otomoto(cel, max(args.wiersze, 60), args.seed)
        print(f"Zapisano testowy CSV Otomoto: {cel} ({n} wierszy)\nNastępny krok:  python etl_import.py \"{cel}\" --rola porownawczy")
        return 0

    if args.csv is None:
        parser.error("podaj ścieżkę do pliku CSV albo użyj --generuj-test")
    if args.partia < 1:
        parser.error("--partia musi być >= 1")
    return zaladuj_csv(args.csv, args.db, parsuj_nadpisania(args.map), args.partia,
                       args.kodowanie, args.separator, args.rola, args.wymus_rola)


if __name__ == "__main__":
    sys.exit(main())
