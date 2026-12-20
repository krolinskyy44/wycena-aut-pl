#!/usr/bin/env python3
"""Deterministyczna analiza opisów ogłoszeń (bez LLM w pętli): flagi cech z obsługą negacji i kontekstu.

Użycie:
    python analiza_tekstu.py                          # tylko kandydaci lejka (najpierw: python lejek.py)
    python analiza_tekstu.py --pelny-skan             # wszystkie oferty POPRAWNE z tekstem
    python analiza_tekstu.py --wzbogacenie cache.json # + wyniki zewnętrznego wzbogacacza (JSON/cache)

Reguły (skrót):
  * Tekst jest normalizowany (małe litery, bez polskich znaków), dzielony na zdania, kontrasty ("ale",
    "jednak") i segmenty po przecinkach. Frazy dopasowywane są po PREFIKSACH tokenów (fleksja).
  * Negacja ("bez", "brak", "nie", "nigdy", "zero", "ani", "wolny od") obejmuje fraze do
    TEKST_OKNO_NEGACJI_SLOW słów wcześniej w tym samym segmencie; przez przecinek przechodzi tylko na
    pojedynczy kolejny wyraz (lista: "brak rdzy, korozji"). Negacja po frazie: "wypadków brak".
    Fraza zanegowana NIE ustawia flagi ryzyka; zanegowany wypadek/kolizja ustawia `bezwypadkowy`.
  * ryzyko_opisu = liczba flag: uszk_mechaniczne, uszk_blacharskie, wyciek, rhd_anglik.
    fv23, aso, rozrzad_wymieniony, pierwszy_wlasciciel, bezwypadkowy są informacyjne (nie ryzyko).
ZAŁOŻENIA NIEPEWNE: ogólne "uszkodzony" bez wskazania części = uszk_blacharskie; kolumna faktura_vat = 1
ustawia fv23 (nie znamy stawki); brak opisu = brak wiersza w cechy_tekstowe (nie "brak problemów").
Ograniczenie: ironia, błędy ortograficzne i długie zdania złożone nie są obsługiwane (patrz tests/).
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Final, Iterable

import config
import init_db

FLAGI: Final[tuple[str, ...]] = (
    "uszk_mechaniczne", "uszk_blacharskie", "wyciek", "rhd_anglik", "fv23", "aso",
    "rozrzad_wymieniony", "pierwszy_wlasciciel", "bezwypadkowy",
    "powypadkowy", "do_poprawek", "brak_oc", "salon_pl", "nowe_demo",
)
# Ryzyko = liczba RÓŻNYCH flag z tej listy (powypadkowy jest podtagiem uszk_blacharskie, nowe_demo to osobny tag
# "podejrzenie nowego/demo" używany w kalibracji, nie ryzyko opisu).
FLAGI_RYZYKA: Final[tuple[str, ...]] = ("uszk_mechaniczne", "uszk_blacharskie", "wyciek", "rhd_anglik",
                                        "do_poprawek", "brak_oc")

_PL = str.maketrans({"ł": "l", "Ł": "l", "ø": "o", "đ": "d"})
_NEGATORY = frozenset({"bez", "brak", "braku", "nie", "nigdy", "zero", "ani", "niema", "pozbawion", "pozbawiony",
                       "pozbawiona", "wolny", "wolna", "wolne", "wolni"})
_NEGATOR_POST = frozenset({"brak", "nie", "nigdy"})
_KONTRAST = re.compile(r"\b(?:ale|jednak|natomiast|aczkolwiek|lecz)\b")
_ZDANIA = re.compile(r"[.;!?\n\r]+")
_TOKEN = re.compile(r"[a-z0-9]+")

Wzorzec = tuple[str, ...]  # kolejne tokeny; element = prefiks, albo "slowo$" = dokładne dopasowanie

USZK_CUE: Final[Wzorzec] = ("uszkodz", "zniszcz", "rozbit", "pekni", "poobijan", "porysowan", "zniszczon")
OBIEKTY_BLACHARSKIE: Final[Wzorzec] = ("zderzak", "blotnik", "drzwi", "mask", "klap", "dach", "slup", "prog",
                                       "lakier", "karoser", "nadwozi", "reflektor", "lamp", "szyb")
OBIEKTY_MECHANICZNE: Final[Wzorzec] = ("silnik", "skrzyn", "sprzegl", "zawiesz", "turbo", "rozrzad", "wtrysk",
                                       "hamul", "dwumas", "dpf", "egr", "przeniesien", "wahacz", "amortyz",
                                       "glowic", "uszczelk")
WYPADKOWE_BEZPOSREDNIE: Final[tuple[Wzorzec, ...]] = (
    ("powypadk",), ("stluczk",), ("kolizj",), ("wypadk",), ("bit$",), ("bita$",), ("bite$",),
)
BLACHARSKIE_INNE: Final[tuple[Wzorzec, ...]] = (
    ("blacharsk",), ("lakiernicz",), ("rdz",), ("korozj",), ("pordzewia",), ("skorodow",), ("wgniec",),
    ("wgniot",), ("szrot",), ("na", "czesci"),
)
DO_POPRAWEK: Final[tuple[Wzorzec, ...]] = (
    ("do", "poprawek"), ("do", "poprawy"), ("wymaga", "poprawek"), ("do", "napraw"), ("wymaga", "napraw"),
    ("do", "remont"), ("wymaga", "remont"), ("wymaga", "wklad"), ("do", "wklad"), ("do", "dokonczenia"),
)
BRAK_OC: Final[tuple[Wzorzec, ...]] = (
    ("brak", "oc$"), ("bez", "oc$"), ("brak", "ubezpieczeni"), ("bez", "ubezpieczeni"), ("nieubezpieczon",),
)
SALON_PL: Final[tuple[Wzorzec, ...]] = (
    ("salon", "polsk"), ("salon", "pl$"), ("polski", "salon"), ("polskim", "salonie"), ("polskiego", "salonu"),
)
# "nowy zderzak / nowe opony" w używanych autach jest powszechne, więc tylko frazy o samym POJEŹDZIE.
NOWE_DEMO: Final[tuple[Wzorzec, ...]] = (
    ("demo$",), ("demonstracyjn",), ("fabrycznie", "now"), ("samochod", "now"), ("auto", "now"), ("pojazd", "now"),
    ("niejezdzon",), ("nowy", "egzemplarz"), ("nowka$",),
)
WYPADKOWE: Final[Wzorzec] = ("wypadk", "kolizj", "stluczk", "powypadk")  # zanegowane => bezwypadkowy
MECHANICZNE_BEZPOSREDNIE: Final[tuple[Wzorzec, ...]] = (
    ("wymaga", "napraw"), ("do", "napraw"), ("wymaga", "wklad"), ("do", "wklad"), ("do", "remont"),
    ("wymaga", "remont"), ("nie", "odpala"), ("nie", "jezdzi"), ("niesprawn",), ("awari",), ("do", "poprawek"),
)
WYCIEK: Final[tuple[Wzorzec, ...]] = (("wyciek",), ("ciekn",))
RHD: Final[tuple[Wzorzec, ...]] = (("anglik",), ("z", "angli"), ("rhd$",), ("uk$",), ("kierownic", "po", "prawej"),
                                   ("kierownic", "prawostronn"))
FV: Final[tuple[Wzorzec, ...]] = (("fv23",), ("fv", "23"), ("vat", "23"), ("faktur", "vat"), ("fvat",), ("fv$",))
ASO: Final[tuple[Wzorzec, ...]] = (("aso$",), ("autoryzowan",))
PIERWSZY: Final[tuple[Wzorzec, ...]] = (
    ("pierwszy", "wlasciciel"), ("1", "wlasciciel"), ("jeden", "wlasciciel"), ("jedyny", "wlasciciel"),
    ("jednego", "wlasciciel"), ("pierwsz", "rek"),
)
BEZWYPADKOWE_LEKSEMY: Final[Wzorzec] = ("bezwypadkow", "nieuszkodzon", "niebit", "bezkolizyjn")
ROZRZAD_CUE: Final[Wzorzec] = ("rozrzad", "grm")
ROZRZAD_AKCJA: Final[Wzorzec] = ("wymieni", "nowy", "nowe", "nowa", "swiez")


def normalizuj(tekst: str) -> str:
    t = tekst.casefold().translate(_PL)
    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))


def _pasuje(token: str, prefiks: str) -> bool:
    return token == prefiks[:-1] if prefiks.endswith("$") else token.startswith(prefiks)


def _znajdz(tokeny: list[str], wzorzec: Wzorzec) -> list[tuple[int, int]]:
    """Wszystkie spany [start, koniec) kolejnych tokenów pasujących do wzorca."""
    n = len(wzorzec)
    return [(i, i + n) for i in range(len(tokeny) - n + 1)
            if all(_pasuje(tokeny[i + k], wzorzec[k]) for k in range(n))]


def _znajdz_pojedyncze(tokeny: list[str], prefiksy: Iterable[str]) -> list[tuple[int, int]]:
    return [(i, i + 1) for i, t in enumerate(tokeny) if any(_pasuje(t, p) for p in prefiksy)]


@dataclass(slots=True)
class WynikTekstu:
    flagi: dict[str, int] = field(default_factory=lambda: {f: 0 for f in FLAGI})
    szczegoly: dict[str, list[str]] = field(default_factory=dict)  # dopasowane frazy; "negowane:*" = zanegowane

    @property
    def ryzyko(self) -> int:
        return sum(self.flagi[f] for f in FLAGI_RYZYKA)


class _Segment:
    """Jeden segment (zdanie / część między przecinkami) z informacją o negatorach."""

    __slots__ = ("tokeny", "negatory", "poprzedni_koniec_neg")

    def __init__(self, tokeny: list[str], poprzedni_koniec_neg: bool) -> None:
        self.tokeny = tokeny
        self.negatory = [i for i, t in enumerate(tokeny)
                         if t in _NEGATORY and (t not in {"wolny", "wolna", "wolne", "wolni"}
                                                or (i + 1 < len(tokeny) and tokeny[i + 1] == "od"))]
        self.poprzedni_koniec_neg = poprzedni_koniec_neg

    def czy_zanegowane(self, start: int, koniec: int, okno: int, dodatkowe: frozenset[str] = frozenset()) -> bool:
        negatory = self.negatory + [i for i, t in enumerate(self.tokeny) if t in dodatkowe]
        if any(0 < start - p <= okno for p in negatory):
            return True
        if self.poprzedni_koniec_neg and len(self.tokeny) <= 1:  # lista: "brak rdzy, korozji"
            return True
        return koniec < len(self.tokeny) and self.tokeny[koniec] in _NEGATOR_POST  # "wypadkow brak"

    def negacja_aktywna_na_koncu(self, okno: int) -> bool:
        return any(len(self.tokeny) - p <= okno for p in self.negatory)


def _segmenty(tekst_norm: str, okno: int) -> list[list[_Segment]]:
    """Zdania -> segmenty; negacja przechodzi przez przecinek tylko na jednowyrazowy segment."""
    wynik: list[list[_Segment]] = []
    for zdanie in _ZDANIA.split(tekst_norm):
        for klauzula in _KONTRAST.split(zdanie):
            czesci = [_TOKEN.findall(c) for c in klauzula.split(",")]
            segmenty: list[_Segment] = []
            poprzedni = False
            for tokeny in czesci:
                if not tokeny:
                    continue
                seg = _Segment(tokeny, poprzedni)
                segmenty.append(seg)
                poprzedni = seg.negacja_aktywna_na_koncu(okno) or (poprzedni and len(tokeny) <= 1)
            if segmenty:
                wynik.append(segmenty)
    return wynik


def analizuj_tekst(tekst: str, okno: int | None = None) -> WynikTekstu:
    """Czysta funkcja: tekst -> flagi + dopasowane frazy. Bez dostępu do bazy (łatwa do testów)."""
    okno = config.TEKST_OKNO_NEGACJI_SLOW if okno is None else okno
    wynik = WynikTekstu()

    def zapisz(flaga: str, seg: _Segment, span: tuple[int, int], negowane: bool) -> None:
        fraza = " ".join(seg.tokeny[span[0]:span[1]])
        klucz = f"negowane:{flaga}" if negowane else flaga
        lista = wynik.szczegoly.setdefault(klucz, [])
        if fraza not in lista and len(lista) < 3:
            lista.append(fraza)
        if not negowane:
            wynik.flagi[flaga] = 1

    for segmenty in _segmenty(normalizuj(tekst), okno):
        for seg in segmenty:
            tok = seg.tokeny

            def sprawdz(flaga: str, spany: list[tuple[int, int]], dodatkowe: frozenset[str] = frozenset()) -> bool:
                znaleziono = False
                for sp in spany:
                    neg = seg.czy_zanegowane(sp[0], sp[1], okno, dodatkowe)
                    zapisz(flaga, seg, sp, neg)
                    znaleziono = znaleziono or not neg
                return znaleziono

            def wzorce(lista: tuple[Wzorzec, ...]) -> list[tuple[int, int]]:
                return [sp for w in lista for sp in _znajdz(tok, w)]

            # --- uszkodzenia blacharskie/mechaniczne: wskazanie + część (±3 słowa) -----------------------
            mech = wzorce(MECHANICZNE_BEZPOSREDNIE)
            wyp = wzorce(WYPADKOWE_BEZPOSREDNIE)
            blach = wzorce(BLACHARSKIE_INNE) + wyp
            for sp in _znajdz_pojedyncze(tok, USZK_CUE):
                bliskie = range(max(0, sp[0] - 3), min(len(tok), sp[1] + 3))
                if any(any(_pasuje(tok[i], o) for o in OBIEKTY_MECHANICZNE) for i in bliskie):
                    mech.append(sp)
                else:  # obiekt blacharski lub brak wskazania => blacharskie (założenie)
                    blach.append(sp)
            sprawdz("uszk_mechaniczne", mech)
            sprawdz("powypadkowy", wyp)
            wypadek_pozytywny = sprawdz("uszk_blacharskie", blach)
            # zanegowany wypadek/kolizja => sygnał pozytywny (bezwypadkowy), o ile nie ma wypadku twierdzącego
            zanegowane_wypadki = [sp for sp in _znajdz_pojedyncze(tok, WYPADKOWE)
                                  if seg.czy_zanegowane(sp[0], sp[1], okno)]
            if (zanegowane_wypadki or _znajdz_pojedyncze(tok, BEZWYPADKOWE_LEKSEMY)) and not wypadek_pozytywny:
                for sp in zanegowane_wypadki or _znajdz_pojedyncze(tok, BEZWYPADKOWE_LEKSEMY):
                    zapisz("bezwypadkowy", seg, sp, False)
            sprawdz("wyciek", wzorce(WYCIEK))
            sprawdz("do_poprawek", wzorce(DO_POPRAWEK))
            sprawdz("brak_oc", wzorce(BRAK_OC))
            sprawdz("salon_pl", wzorce(SALON_PL))
            sprawdz("nowe_demo", wzorce(NOWE_DEMO))
            sprawdz("rhd_anglik", wzorce(RHD))
            fv = [sp for sp in wzorce(FV)
                  if not any(t.startswith("marz") for t in tok[sp[1]:sp[1] + 2])]  # VAT-marża != FV23
            sprawdz("fv23", fv)
            sprawdz("aso", wzorce(ASO), frozenset({"poza"}))
            sprawdz("pierwszy_wlasciciel", wzorce(PIERWSZY))
            rozrzad = [sp for sp in _znajdz_pojedyncze(tok, ROZRZAD_AKCJA)
                       if any(any(_pasuje(tok[i], c) for c in ROZRZAD_CUE)
                              for i in range(max(0, sp[0] - 4), min(len(tok), sp[1] + 4)))]
            sprawdz("rozrzad_wymieniony", rozrzad)
    # sprzeczność: wypadek twierdzący unieważnia "bezwypadkowy" ustawiony w innym zdaniu
    if wynik.flagi["uszk_blacharskie"] and any(k == "bezwypadkowy" for k in wynik.szczegoly):
        wynik.flagi["bezwypadkowy"] = 0
        wynik.szczegoly["sprzeczne"] = ["bezwypadkowy vs uszkodzenia w tym samym opisie"]
    return wynik


# ---------------------------------------------------------------------------
# Hook: zewnętrzny wzbogacacz (JSON/cache) - bez wywołań LLM w pętli ETL
# ---------------------------------------------------------------------------
Wzbogacacz = Callable[[int, str | None], "dict[str, int] | None"]


def wczytaj_cache_wzbogacenia(sciezka: Path) -> Wzbogacacz:
    """JSON: {"oferty": {"<id_oferty>": {"rhd_anglik": 1, ...}, "zrodlo:<id_zrodlowe>": {...}}}.

    Wartości spoza {0, 1} i nieznane flagi są pomijane (z ostrzeżeniem). Zwraca funkcję (id_oferty, id_zrodlowe) -> flagi.
    """
    try:
        surowe = json.loads(sciezka.read_text(encoding="utf-8"))
        oferty = surowe["oferty"]
        if not isinstance(oferty, dict):
            raise TypeError("'oferty' musi być słownikiem")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Nieczytelny plik wzbogacenia {sciezka}: {exc}. "
                         'Oczekiwano {"oferty": {"<id_oferty>": {"flaga": 0|1}}}.') from None
    czyste: dict[str, dict[str, int]] = {}
    pominiete = 0
    for klucz, flagi in oferty.items():
        if not isinstance(flagi, dict):
            pominiete += 1
            continue
        ok = {f: int(v) for f, v in flagi.items() if f in FLAGI and v in (0, 1)}
        pominiete += len(flagi) - len(ok)
        if ok:
            czyste[str(klucz)] = ok
    if pominiete:
        print(f"OSTRZEŻENIE: pominięto {pominiete} niepoprawnych wpisów w {sciezka.name}", file=sys.stderr)

    def wzbogacacz(id_oferty: int, id_zrodlowe: str | None) -> dict[str, int] | None:
        return czyste.get(str(id_oferty)) or (czyste.get(f"zrodlo:{id_zrodlowe}") if id_zrodlowe else None)

    return wzbogacacz


def polacz_wyniki(regulowy: WynikTekstu | None, faktura_vat: int | None,
                  zewnetrzny: dict[str, int] | None) -> tuple[WynikTekstu, str]:
    """Scala: reguły -> kolumna faktura_vat (fv23) -> zewnętrzny wzbogacacz (nadpisuje). Zwraca (wynik, zrodlo)."""
    wynik = regulowy or WynikTekstu()
    if faktura_vat == 1:
        wynik.flagi["fv23"] = 1
    zrodlo = "REGULY"
    if zewnetrzny:
        wynik.flagi.update(zewnetrzny)
        wynik.szczegoly["zewnetrzny"] = sorted(zewnetrzny)
        zrodlo = "REGULY+ZEWNETRZNY" if regulowy is not None else "ZEWNETRZNY"
    return wynik, zrodlo


SQL_ZAKRES_LEJEK = """
    SELECT o.id_oferty, o.id_uruchomienia, o.id_zrodlowe, o.tytul, o.opis, o.faktura_vat, o.stan_oryginalny
      FROM oferty o JOIN lejek_kandydaci l ON l.id_oferty = o.id_oferty
     WHERE o.status_jakosci = 'POPRAWNE' AND o.rola = 'REFERENCYJNY'
"""
SQL_ZAKRES_PELNY = """
    SELECT o.id_oferty, o.id_uruchomienia, o.id_zrodlowe, o.tytul, o.opis, o.faktura_vat, o.stan_oryginalny
      FROM oferty o WHERE o.status_jakosci = 'POPRAWNE' AND o.rola = ?
"""
SQL_INSERT = f"""
    INSERT OR REPLACE INTO cechy_tekstowe (id_oferty, id_uruchomienia, zrodlo, {', '.join(FLAGI)},
                                           ryzyko_opisu, szczegoly_json, wersja_regul, zrodlo_stanu)
    VALUES (?, ?, ?, {', '.join('?' for _ in FLAGI)}, ?, ?, ?, ?)
"""


def main(argv: list[str] | None = None) -> int:
    config.ustaw_utf8_konsoli()
    config.waliduj_konfiguracje()
    parser = argparse.ArgumentParser(description="Analiza opisów ogłoszeń (reguły + negacje)")
    parser.add_argument("--db", type=Path, default=config.SCIEZKA_BAZY)
    parser.add_argument("--pelny-skan", action="store_true", help="analizuj wszystkie oferty POPRAWNE, nie tylko kandydatów lejka")
    parser.add_argument("--wzbogacenie", type=Path, default=None, help="JSON/cache zewnętrznego wzbogacacza")
    parser.add_argument("--rola", choices=("referencyjny", "porownawczy"), default="referencyjny",
                        help="porownawczy: analizuje WSZYSTKIE poprawne oferty zbioru porównawczego (bez lejka)")
    args = parser.parse_args(argv)

    if not args.db.is_file():
        raise SystemExit(f"Brak bazy {args.db}. Uruchom najpierw init_db.py i etl_import.py.")
    conn = init_db.polacz(args.db)
    init_db.sprawdz_wersje(conn)
    if not init_db.baza_jest_zainicjalizowana(conn):
        raise SystemExit("Baza nie ma pełnego schematu v4. Uruchom: python init_db.py --reset --tak i zaimportuj dane.")
    wzbogacacz = wczytaj_cache_wzbogacenia(args.wzbogacenie) if args.wzbogacenie else None

    porownawczy = args.rola == "porownawczy"
    if not (args.pelny_skan or porownawczy) and conn.execute("SELECT COUNT(*) FROM lejek_kandydaci").fetchone()[0] == 0:
        raise SystemExit("Brak kandydatów lejka. Uruchom najpierw: python lejek.py (albo użyj --pelny-skan).")
    rola_db = config.ROLA_POROWNAWCZA if porownawczy else config.ROLA_REFERENCYJNA
    if args.pelny_skan or porownawczy:
        wiersze = conn.execute(SQL_ZAKRES_PELNY, (rola_db,)).fetchall()
    else:
        wiersze = conn.execute(SQL_ZAKRES_LEJEK).fetchall()

    dane: list[tuple] = []
    bez_tekstu = 0
    for id_oferty, id_run, id_zrodlowe, tytul, opis, fv, stan_kol in wiersze:
        tekst = " . ".join(x for x in (tytul, opis) if x)
        ext = wzbogacacz(id_oferty, id_zrodlowe) if wzbogacacz else None
        if not tekst and not ext and fv is None:
            bez_tekstu += 1
            continue
        wynik, zrodlo = polacz_wyniki(analizuj_tekst(tekst) if tekst else None, fv, ext)
        dane.append((id_oferty, id_run, zrodlo, *(wynik.flagi[f] for f in FLAGI), wynik.ryzyko,
                     json.dumps(wynik.szczegoly, ensure_ascii=False) if wynik.szczegoly else None,
                     config.TEKST_WERSJA_REGUL,
                     "OBA" if (stan_kol and tekst) else "KOLUMNA" if stan_kol else "OPIS" if tekst else "BRAK"))

    if not dane:
        print(f"Brak ofert z opisem/tytułem w zakresie ({len(wiersze)} ofert) - krok pominięty "
              "(kolumny opis/tytul mogą nie istnieć w CSV; to nie jest błąd).")
        conn.close()
        return 0
    with conn:
        if args.pelny_skan or porownawczy:
            conn.execute("DELETE FROM cechy_tekstowe WHERE id_oferty IN (SELECT id_oferty FROM oferty WHERE rola = ?)",
                         (rola_db,))
        else:
            conn.executemany("DELETE FROM cechy_tekstowe WHERE id_oferty = ?", [(d[0],) for d in dane])
        conn.executemany(SQL_INSERT, dane)
    init_db.zarejestruj_etap(conn, "TEKST", len(dane), {"pelny_skan": args.pelny_skan, "rola": rola_db,
                                                          "wzbogacenie": bool(args.wzbogacenie)})
    ryzyko = sum(1 for d in dane if d[3 + len(FLAGI)] > 0)
    print(f"Rola: {rola_db}")
    print(f"Przeanalizowano {len(dane):,} opisów (pominięto {bez_tekstu:,} bez tekstu); "
          f"z sygnałem ryzyka: {ryzyko:,}.".replace(",", " "))
    for i, f in enumerate(FLAGI):
        print(f"  {f:<20} {sum(d[3 + i] for d in dane):>8,}".replace(",", " "))
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
