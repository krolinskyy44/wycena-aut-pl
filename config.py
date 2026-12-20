"""Centralna konfiguracja projektu „Wycena aut używanych w Polsce".

Wszystkie skrypty (init_db.py, etl_import.py, analiza_tekstu.py, lejek.py,
model_wyceny_ml.py, analiza_biznesowa.py) czytają ustawienia WYŁĄCZNIE stąd.
hash_konfiguracji() (koniec pliku) daje odcisk wszystkich parametrów - zapisywany w rejestrze
uruchomień, żeby wyniki były odtwarzalne na audycie. Jeśli dataset z Kaggle ma inne nazwy kolumn niż
zakładane, jedyne miejsce do jednorazowego dopasowania to słownik
MAPOWANIE_KOLUMN (albo jednorazowo przełącznik --map w etl_import.py).

Uwaga: progi biznesowe (sekcja 4) są wstrzykiwane do widoków SQL w init_db.py.
Po zmianie progów uruchom ponownie `python init_db.py` (dane zostają, widoki
są odtwarzane).
"""

import sys
from datetime import date
from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# 1. Ścieżki (względem folderu projektu – działa z dowolnego katalogu terminala)
# ---------------------------------------------------------------------------
KATALOG_PROJEKTU: Final[Path] = Path(__file__).resolve().parent
KATALOG_DANYCH: Final[Path] = KATALOG_PROJEKTU / "dane"
KATALOG_RAPORTOW: Final[Path] = KATALOG_PROJEKTU / "raporty"
KATALOG_MODELI: Final[Path] = KATALOG_PROJEKTU / "modele"   # zamrożony model ML (joblib) dla kalibracji
SCIEZKA_BAZY: Final[Path] = KATALOG_PROJEKTU / "rynek_aut.db"
SCIEZKA_CSV_TESTOWEGO: Final[Path] = KATALOG_DANYCH / "test_ogloszenia.csv"

# ---------------------------------------------------------------------------
# 2. Mapowanie kolumn wejściowych CSV  ->  pola kanoniczne projektu
# ---------------------------------------------------------------------------
# Klucz   = nazwa kanoniczna (używana w bazie).
# Wartość = lista dozwolonych nazw kolumn w pliku CSV, od najbardziej do
#           najmniej preferowanej. Porównanie jest odporne na wielkość liter,
#           spacje, myślniki, BOM i polskie znaki ("Cena zł" == "cena_zl").
# Pierwszy alias, który istnieje w nagłówku pliku, wygrywa.
MAPOWANIE_KOLUMN: Final[dict[str, tuple[str, ...]]] = {
    "marka": (
        "marka", "vehicle_brand", "brand", "make", "mark",
        "manufacturer", "car_brand", "producent",
    ),
    "model": (
        "model", "vehicle_model", "car_model", "model_name", "vehicle_model_name",
    ),
    "cena": (
        "cena_pln", "price_pln", "cena", "price", "price_in_pln",
        "cena_brutto", "price_gross",
    ),
    "rocznik": (
        "rocznik", "production_year", "year", "rok_produkcji", "rok",
        "year_of_production", "vehicle_year", "prod_year",
    ),
    "przebieg": (
        "przebieg_km", "mileage_km", "mileage", "przebieg", "km",
        "odometer", "kilometers", "mileage_in_km", "mileagekm",
    ),
    # --- pola opcjonalne (brak kolumny w pliku nie jest błędem) -------------
    "waluta": ("waluta", "currency", "price_currency", "currency_code"),
    "paliwo": ("paliwo", "fuel_type", "fuel", "rodzaj_paliwa"),
    "lokalizacja": (
        "lokalizacja", "offer_location", "location", "city", "miasto", "region",
        "province", "voivodeship", "wojewodztwo",
    ),
    # „stan" = nowy / używany (Kaggle: Condition = New | Used); rozpoznawane są też wpisy o uszkodzeniu.
    "stan": (
        "stan", "condition", "offer_type", "stan_pojazdu", "vehicle_condition", "new_used",
    ),
    # Osobna kolumna z flagą uszkodzenia (np. Damaged = Yes/No), jeśli dataset ją ma.
    "uszkodzony": ("uszkodzony", "damaged", "stan_techniczny", "is_damaged"),
    "id_ogloszenia": ("id_ogloszenia", "adid", "offer_id", "ad_id", "listing_id", "id", "index"),
    # --- cechy opcjonalne (brak kolumny lub błędna wartość => NULL, nigdy błąd ETL) ----------
    "moc_km": ("moc_km", "moc", "powerhp", "power_hp", "power_km", "horsepower", "hp", "power",
               "engine_power", "moc_silnika"),
    "pojemnosc_cm3": ("pojemnosc_cm3", "pojemnosc", "enginecc", "displacement_cm3", "displacement",
                      "engine_capacity_cm3", "engine_capacity", "engine_size", "capacity",
                      "pojemnosc_skokowa"),
    "skrzynia": ("skrzynia", "skrzynia_biegow", "transmission", "gearbox"),
    "naped": ("naped", "drive", "drivetrain", "drive_type", "wheel_drive"),
    "nadwozie": ("nadwozie", "body_type", "body", "typ_nadwozia", "body_style"),
    # --- pola tekstowe (v4); ZAŁOŻENIE: Kaggle "Poland Used Cars" ich nie ma - brak kolumn = łagodny fallback --
    "opis": ("opis", "shortdescription", "description", "offer_description", "opis_ogloszenia", "ad_description", "details"),
    "tytul": ("tytul", "title", "offer_title", "ad_title", "naglowek_ogloszenia"),
    "faktura_vat": ("faktura_vat", "vat_invoice", "invoice_vat", "vat", "faktura", "vat_marza", "invoice"),
    "pochodzenie": ("pochodzenie", "country_origin", "origin_country", "country_of_origin", "kraj_pochodzenia",
                    "origin", "pochodzenie_pojazdu"),
    # --- v5: pola zbioru porównawczego (Otomoto scraper); w Kaggle zwykle brak => NULL ---------------------
    # "region" musi stać PO "lokalizacja" (city ma pierwszeństwo; sam region trafia do lokalizacji, gdy brak city).
    "region": ("region", "province", "voivodeship", "wojewodztwo"),
    "typ_sprzedawcy": ("sellertype", "seller_type", "typ_sprzedawcy", "sprzedawca"),
    "wersja": ("wersja", "version", "trim", "variant"),
    # ZEWNĘTRZNA ocena ceny (below/in/above): kolumna kontrolna, NIGDY cecha wejściowa ML (wyciek informacji).
    "ocena_zewnetrzna": ("priceevaluation", "price_evaluation", "ocena_ceny", "ocena_zewnetrzna"),
    "url_ogloszenia": ("url", "link", "offer_url", "listing_url", "adurl"),
    "data_ogloszenia": ("createdat", "created_at", "date_created", "data_dodania", "posted_at"),
    "data_pobrania": ("scrapedat", "scraped_at", "data_pobrania"),
}

# Role zbiorów (v5). REFERENCYJNY = archiwum (Kaggle): mediany, kaskada, trening ML, lejek.
# PORÓWNAWCZY = świeża próbka (Otomoto): TYLKO kalibracja out-of-time; nigdy w medianach ani w treningu.
ROLA_REFERENCYJNA: Final[str] = "REFERENCYJNY"
ROLA_POROWNAWCZA: Final[str] = "POROWNAWCZY"
# Sygnatura nagłówka scrapera Otomoto (znormalizowane nazwy) - auto-wykrycie roli porównawczej.
SYGNATURA_POROWNAWCZEGO: Final[tuple[str, ...]] = ("adid", "scrapedat")
# Kolumna (z pliku lub mapowana) z udziałem braków > tego progu jest pomijana w modelowaniu; ETL zapisuje INFO w logu.
KOLUMNA_MAX_BRAKOW: Final[float] = 0.90

# Pola, bez których ładowanie nie wystartuje (walidacja przed startem ETL).
KOLUMNY_WYMAGANE: Final[tuple[str, ...]] = ("marka", "model", "cena", "rocznik", "przebieg")

# ---------------------------------------------------------------------------
# 3. Progi walidacji jakości danych (BLAD = odrzucenie wiersza do logu)
# ---------------------------------------------------------------------------
BIEZACY_ROK: Final[int] = date.today().year
MIN_CENA_PLN: Final[float] = 1_500.0          # poniżej: rata / odstępne / szrot bez oznaczenia
MIN_ROCZNIK: Final[int] = 1950
ROCZNIK_MAX_NADMIAR: Final[int] = 1           # rocznik > bieżący_rok + 1 jest błędem
MAX_ROCZNIK: Final[int] = BIEZACY_ROK + ROCZNIK_MAX_NADMIAR
MAX_PRZEBIEG_KM: Final[int] = 1_500_000
# Relacja przebieg/wiek: przebieg > MAX_PRZEBIEG_NA_ROK_KM * (wiek + 1) jest nierealny
# (wiek = bieżący_rok - rocznik, minimum 0). Przykład: auto z bieżącego rocznika
# z przebiegiem 800 000 km.
MAX_PRZEBIEG_NA_ROK_KM: Final[int] = 100_000

# Waluta główna wyceny. Rekordy w innych walutach trafiają do bazy ze statusem
# INNA_WALUTA i NIE biorą udziału w medianach PLN.
WALUTA_GLOWNA: Final[str] = "PLN"
# Waluta zakładana, gdy kolumna waluty istnieje, ale komórka jest pusta.
# Gdy pliku w ogóle nie ma kolumny waluty, wszystkie ceny uznajemy za PLN.
WALUTA_DOMYSLNA: Final[str] = "PLN"
ALIASY_WALUT: Final[dict[str, str]] = {
    "PLN": "PLN", "ZŁ": "PLN", "ZL": "PLN", "PL": "PLN", "PLN.": "PLN",
    "EUR": "EUR", "EURO": "EUR", "€": "EUR",
    "USD": "USD", "US$": "USD", "$": "USD",
    "GBP": "GBP", "£": "GBP",
}

# Wartości traktowane jak „brak danych" (porównanie po .strip().casefold()).
WARTOSCI_BRAKU: Final[frozenset[str]] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", "nd", "n/d", "brak", "-", "--", "?"}
)

# Auta NOWE (Condition = New): zapisywane ze statusem NOWE, poza wyceną aut używanych.
# Dopasowanie: dokładna wartość po .strip().casefold().
NOWE_WARTOSCI_DOKLADNE: Final[frozenset[str]] = frozenset(
    {"new", "nowy", "nowe", "nowa", "brand new", "fabrycznie nowy", "fabrycznie nowe"}
)

# Zakresy cech opcjonalnych; wartość spoza zakresu => NULL + ostrzeżenie CECHA_NIEPOPRAWNA.
# Pojemność < 20 jest traktowana jako litry (1.6 => 1600 cm3); 0 / puste (auta elektryczne) => NULL bez logu.
MIN_MOC_KM: Final[int] = 20
MAX_MOC_KM: Final[int] = 2_500
MIN_POJEMNOSC_CM3: Final[int] = 300
MAX_POJEMNOSC_CM3: Final[int] = 10_000

# Rozpoznawanie aut uszkodzonych w kolumnach „stan" / „uszkodzony" (condition / damaged / ...).
# Dopasowanie: dokładna wartość LUB zawieranie fragmentu (po casefold).
USZKODZONE_WARTOSCI_DOKLADNE: Final[frozenset[str]] = frozenset(
    {"tak", "yes", "true", "1", "y", "t"}
)
USZKODZONE_FRAGMENTY: Final[tuple[str, ...]] = (
    "uszkodz", "damag", "wypad", "accident", "rozbit", "szrot", "do remontu", "na czesci",
)

# ---------------------------------------------------------------------------
# 4. Segmentacja i reguły biznesowe wyceny (wstrzykiwane do widoków SQL)
# ---------------------------------------------------------------------------
PRZEDZIAL_PRZEBIEGU_KM: Final[int] = 50_000   # szerokość koszyka przebiegu
MIN_OFERT_W_SEGMENCIE: Final[int] = 15        # N: próg wiarygodności segmentu
SEGMENT_WG_PALIWA: Final[bool] = False        # True: segment = ... + rodzaj paliwa

PROG_ANOMALII_PCT: Final[float] = -45.0       # odchylenie < -45%  -> ANOMALIA_BLEDNE_DANE
PROG_OKAZJI_PCT: Final[float] = -15.0         # -45% <= odch. < -15% -> SILNA_OKAZJA
PROG_POWYZEJ_RYNKU_PCT: Final[float] = 15.0   # odchylenie > +15%  -> POWYZEJ_RYNKU

# --- Wycena kaskadowa (v_wycena_kaskadowa): pierwszy poziom z N >= MIN_OFERT_W_SEGMENCIE wygrywa ---
#   P1: marka+model+rocznik+paliwo+koszyk przebiegu     P2: marka+model+rocznik+koszyk przebiegu
#   P3: marka+model+rocznik                              P4: marka+model, rocznik +/- KASKADA_OKNO_ROCZNIKA
KASKADA_OKNO_ROCZNIKA: Final[int] = 1
PEWNOSC_POZIOMU: Final[dict[int, str]] = {1: "WYSOKI", 2: "WYSOKI", 3: "SREDNI", 4: "NISKI"}

# ---------------------------------------------------------------------------
# 5. Parametry ETL
# ---------------------------------------------------------------------------
ROZMIAR_PARTII: Final[int] = 20_000           # wierszy na jedną transakcję / executemany
KODOWANIA_DO_PROBY: Final[tuple[str, ...]] = ("utf-8-sig", "cp1250")
SEPARATORY_DO_PROBY: Final[tuple[str, ...]] = (",", ";", "\t", "|")
LIMIT_KOLEJNYCH_BLEDOW_CSV: Final[int] = 1_000

# ---------------------------------------------------------------------------
# 6. Raporty
# ---------------------------------------------------------------------------
TOP_N: Final[int] = 10
MAX_PUNKTOW_WYKRESU: Final[int] = 20_000
MAX_WIERSZY_EKSPORTU_OKAZJI: Final[int] = 5_000
# Format CSV pod polski Excel: średnik + przecinek dziesiętny + BOM.
CSV_SEPARATOR: Final[str] = ";"
CSV_KODOWANIE: Final[str] = "utf-8-sig"
CSV_ZNAK_DZIESIETNY: Final[str] = ","


# ---------------------------------------------------------------------------
# 7. Model ML (model_wyceny_ml.py)
# ---------------------------------------------------------------------------
ML_MIN_WIERSZY_TRENINGU: Final[int] = 500     # poniżej: trening jest odmawiany z komunikatem
ML_LICZBA_FOLDOW: Final[int] = 5              # K-fold; każda predykcja jest out-of-sample
ML_ZIARNO: Final[int] = 42
ML_MAX_ITER: Final[int] = 300
ML_LEARNING_RATE: Final[float] = 0.08
ML_MAX_KATEGORII: Final[int] = 200            # rzadsze kategorie łączone w „inne" (limit HGB: 255)
ML_PROG_ZGODNOSCI_PCT: Final[float] = 15.0    # |mediana SQL - cena ML| / cena ML <= próg => zgodność
# Status ZWERYFIKOWANA_OKAZJA: SQL = SILNA_OKAZJA, zgodność SQL/ML = 1 oraz odchylenie ceny od ML
# mieści się w tych samych progach okazji (PROG_ANOMALII_PCT <= odch. ML < PROG_OKAZJI_PCT),
# oferta nie jest poza domeną modelu i opis nie zawiera sygnałów ryzyka.

# --- v4: uczciwa ewaluacja i redukcja błędu ---------------------------------------------------
# DLACZEGO RMSE (PLN) jest wysokie przy MedAE rzędu 3 tys. PLN: cena ma rozkład silnie prawoskośny;
# kilka procent ofert luksusowych/egzotycznych (Porsche, AMG, Klasa G...) ma ceny 5-20x wyższe od
# mediany, a RMSE podnosi błąd do kwadratu, więc pojedyncze pudło 200 tys. PLN waży tyle co tysiące
# pudeł po 3 tys. Dodatkowo brak cech wariantowych (wersja, silnik, wyposażenie) powoduje, że to
# samo "marka+model+rocznik" obejmuje auta różniące się ceną o dziesiątki procent. Dlatego raportujemy
# metryki segmentowo (klasa cenowa, marka masowa vs premium, poziom kaskady) i P90 błędu, a nie tylko średnią.
ML_TRIM_Z: Final[float] = 4.0                 # TYLKO zbiór treningowy: odcięcie |z_odporne| > próg w grupie marka+model
ML_TRIM_MIN_GRUPA: Final[int] = 20            # grupy mniejsze niż to nie są przycinane
ML_WAGA_ALFA: Final[float] = 0.3              # waga próbki = (cena / mediana_treningowa)^alfa; 0 = bez ważenia
ML_WAGA_MAX: Final[float] = 5.0               # górne ograniczenie wagi
ML_TE_WYGLADZANIE: Final[float] = 20.0        # wygładzenie target encoding marka_model (wewnątrz foldów)
ML_MIN_OFERT_MODELU_DOMENA: Final[int] = 5    # model rzadszy w treningu => flaga_poza_domena_ml
ML_ZAKRES_DOMENY_PCT: Final[tuple[float, float]] = (0.5, 99.5)  # percentyle cech liczbowych w treningu
ML_PRZEDZIAL_KWANTYLE: Final[tuple[float, float]] = (0.10, 0.90)  # przedział niepewności z residuali CV
ML_PRZEDZIAL_MIN_GRUPA: Final[int] = 100      # min. residuali w koszyku predykcji; mniej => kwantyle globalne
ML_LICZBA_KOSZYKOW_PRZEDZIALU: Final[int] = 5
ML_FALLBACK_MIN_BRAKUJACYCH: Final[int] = 3   # tyle brakujących UŻYWANYCH cech opcjonalnych => fallback_cech = 1
ML_MIN_POKRYCIE_TEKSTU: Final[float] = 0.9    # cechy z opisów wchodzą do modelu tylko, gdy analizą objęto >= 90% ofert
                                              # (przy lejku pokrycie jest wybiórcze => użycie ich skrzywiłoby model)
# Klasy do raportowania błędów (podział po CENIE RZECZYWISTEJ: tak liczy się błąd per klasa rynku).
ML_KLASY_CENOWE: Final[tuple[tuple[float, str], ...]] = (
    (30_000.0, "TANIE_do_30k"), (80_000.0, "SREDNIE_30_80k"), (150_000.0, "WYZSZE_80_150k"),
    (float("inf"), "PREMIUM_pow_150k"),
)
PREMIUM_MARKI: Final[frozenset[str]] = frozenset({
    "porsche", "ferrari", "lamborghini", "maserati", "bentley", "rolls-royce", "rolls royce", "aston martin",
    "mclaren", "lotus", "bugatti", "maybach", "alpina", "tesla",
})
PREMIUM_MODELE_FRAGMENTY: Final[tuple[str, ...]] = (
    "amg", "klasa g", "g-klasa", "g klasa", "g-class", "g class", "g 63", "g63", "urus", "cayenne", "911",
)

# ---------------------------------------------------------------------------
# 8. Kalkulator opłacalności (ROI) i płynność - WSZYSTKO NA CENACH OFERTOWYCH, nie transakcyjnych
# ---------------------------------------------------------------------------
# Szacowana cena sprzedaży = mediana referencyjna segmentu * (1 - bufor negocjacyjny).
ROI_BUFOR_NEGOCJACYJNY_PCT: Final[float] = 5.0
ROI_PAKIET_STARTOWY_PLN: Final[float] = 1_500.0   # przegląd, mycie, ogłoszenie, ubezpieczenie na start
ROI_REZERWA_NAPRAW_PCT: Final[float] = 3.0        # % ceny zakupu na naprawy
ROI_PCC_PCT: Final[float] = 2.0                   # PCC od zakupu od osoby prywatnej
ROI_KOSZTY_TRANSAKCYJNE_PLN: Final[float] = 300.0 # opłaty rejestracyjne, tłumaczenia, wyceny
ROI_TRANSPORT_PLN: Final[float] = 400.0
ROI_KOSZT_SPRZEDAZY_PLN: Final[float] = 600.0     # reklama, prowizja, przygotowanie do sprzedaży
# Macierz decyzyjna: model wchodzi do macierzy od tylu okazji; przy większym udziale ofert
# z pewnością wyceny NISKI/BRAK_DANYCH dostaje klasę RYZYKO_WYCENY.
MACIERZ_MIN_OKAZJI: Final[int] = 5
MACIERZ_MAX_UDZIAL_NISKIEJ_PEWNOSCI: Final[float] = 0.5

# ---------------------------------------------------------------------------
# 9. Lejek / fast-path (lejek.py): ciężkie kroki (analiza tekstu, zapis ML, ROI, eksporty) tylko dla kandydatów
# ---------------------------------------------------------------------------
# Etap 1 (tani): pełny ETL + kaskada SQL dla wszystkich ofert.
# Etap 2: kandydaci = poniższe powody + deterministyczna próbka kontrolna "reszty" (monitor false negatives).
# Etap 3: tekst, weryfikacja ML (zapis), ROI i eksporty szczegółowe skupione na kandydatach.
# --pelny-skan w lejek.py / analiza_tekstu.py / model_wyceny_ml.py wymusza przetwarzanie wszystkich ofert.
LEJEK_PROG_BLISKO_OKAZJI_PCT: Final[float] = -8.0   # odch. w (PROG_OKAZJI, tu] => BLISKO_OKAZJI (do obejrzenia)
LEJEK_TOP_MODELI: Final[int] = 25                   # modele z największą liczbą okazji: oferty z odch. <= 0 też kandydatami
LEJEK_PROBKA_KONTROLNA_PCT: Final[float] = 7.0      # % ofert CENA_RYNKOWA / POWYZEJ_RYNKU (deterministyczny skrót id)
LEJEK_PREMIUM_MEDIANA_PLN: Final[float] = 100_000.0 # segment premium = mediana referencyjna >= próg
LEJEK_MAX_KANDYDATOW: Final[int] = 200_000          # bezpiecznik rozmiaru (wtedy log ostrzeżenia, najtańsze względem mediany)

# ---------------------------------------------------------------------------
# 10. Analiza opisów (analiza_tekstu.py)
# ---------------------------------------------------------------------------
TEKST_MAX_DLUGOSC: Final[int] = 4_000               # dłuższy opis jest obcinany przy imporcie (ETL)
TEKST_OKNO_NEGACJI_SLOW: Final[int] = 4             # negacja ma zasięg tylu słów przed/po frazie
TEKST_WERSJA_REGUL: Final[str] = "2026.12-1"        # zapisywana w cechy_tekstowe (odtwarzalność)


# ---------------------------------------------------------------------------
# 11. Kalibracja out-of-time (kalibracja_rynku.py): indeks zmiany cen archiwum -> świeża próbka
# ---------------------------------------------------------------------------
KAL_N_MODEL_ROCZNIK: Final[int] = 15      # poziom 1: marka+model+rocznik
KAL_N_MARKA_ROCZNIK: Final[int] = 15      # poziom 2: marka+rocznik
KAL_N_MARKA: Final[int] = 20              # poziom 3: marka; poziom 4: indeks globalny (zawsze)
# Flagi (NIE usuwanie): takie oferty są pokazywane, ale wyłączone WYŁĄCZNIE z liczenia indeksu.
KAL_MAX_PRZEBIEG_KM: Final[int] = 600_000     # OUTLIER_KALIBRACJI
KAL_MAX_CENA_PLN: Final[float] = 500_000.0    # OUTLIER_KALIBRACJI
KAL_Z_ODSTAJACE: Final[float] = 4.0           # OUTLIER_KALIBRACJI: odporny z-score log(wskaźnika zmiany)
KAL_PRZEBIEG_NOWE_KM: Final[int] = 50         # PODEJRZENIE_NOWE: przebieg <= próg (albo tag nowe/demo w opisie)
KAL_TOP_N: Final[int] = 20


def waliduj_konfiguracje() -> None:
    """Sprawdza spójność ustawień; wywoływane na starcie każdego skryptu."""
    bledy: list[str] = []
    if not (PROG_ANOMALII_PCT < PROG_OKAZJI_PCT < 0 < PROG_POWYZEJ_RYNKU_PCT):
        bledy.append("Progi muszą spełniać: PROG_ANOMALII < PROG_OKAZJI < 0 < PROG_POWYZEJ_RYNKU.")
    if MIN_OFERT_W_SEGMENCIE < 1:
        bledy.append("MIN_OFERT_W_SEGMENCIE musi być >= 1.")
    if PRZEDZIAL_PRZEBIEGU_KM < 1000:
        bledy.append("PRZEDZIAL_PRZEBIEGU_KM musi być >= 1000.")
    if ROZMIAR_PARTII < 1:
        bledy.append("ROZMIAR_PARTII musi być >= 1.")
    if not 0 <= ROI_BUFOR_NEGOCJACYJNY_PCT < 50:
        bledy.append("ROI_BUFOR_NEGOCJACYJNY_PCT musi być w przedziale [0, 50).")
    if min(ROI_PAKIET_STARTOWY_PLN, ROI_REZERWA_NAPRAW_PCT, ROI_PCC_PCT, ROI_KOSZTY_TRANSAKCYJNE_PLN,
           ROI_TRANSPORT_PLN, ROI_KOSZT_SPRZEDAZY_PLN) < 0:
        bledy.append("Parametry kosztowe ROI nie mogą być ujemne.")
    if KASKADA_OKNO_ROCZNIKA < 0 or set(PEWNOSC_POZIOMU) != {1, 2, 3, 4}:
        bledy.append("KASKADA_OKNO_ROCZNIKA >= 0 oraz PEWNOSC_POZIOMU musi opisywać poziomy 1-4.")
    if not 2 <= ML_MAX_KATEGORII <= 250 or ML_LICZBA_FOLDOW < 2:
        bledy.append("ML_MAX_KATEGORII w [2, 250] oraz ML_LICZBA_FOLDOW >= 2.")
    if not (PROG_OKAZJI_PCT < LEJEK_PROG_BLISKO_OKAZJI_PCT < 0) or not 0 <= LEJEK_PROBKA_KONTROLNA_PCT <= 100:
        bledy.append("Lejek: PROG_OKAZJI < LEJEK_PROG_BLISKO_OKAZJI_PCT < 0 oraz próbka kontrolna w [0, 100].")
    if not 0 < ML_PRZEDZIAL_KWANTYLE[0] < ML_PRZEDZIAL_KWANTYLE[1] < 1 or ML_TRIM_Z <= 0 or ML_WAGA_ALFA < 0:
        bledy.append("ML: kwantyle przedziału w (0, 1) rosnąco, ML_TRIM_Z > 0, ML_WAGA_ALFA >= 0.")
    if min(KAL_N_MODEL_ROCZNIK, KAL_N_MARKA_ROCZNIK, KAL_N_MARKA) < 1 or not 0 < KOLUMNA_MAX_BRAKOW < 1:
        bledy.append("KAL_N_* >= 1 oraz KOLUMNA_MAX_BRAKOW w (0, 1).")
    nieznane = set(KOLUMNY_WYMAGANE) - set(MAPOWANIE_KOLUMN)
    if nieznane:
        bledy.append(f"KOLUMNY_WYMAGANE zawiera pola bez mapowania: {sorted(nieznane)}")
    if bledy:
        raise SystemExit("Błędna konfiguracja (config.py):\n  - " + "\n  - ".join(bledy))


def hash_konfiguracji() -> str:
    """Odcisk (16 znaków SHA-256) wszystkich parametrów MAIUSZKAMI poza ścieżkami.

    Dwa uruchomienia z tym samym hashem miały identyczne progi, mapowania i parametry ML/ROI/lejka.
    """
    import hashlib
    import json

    def prosty(w: object) -> object:
        if isinstance(w, dict):
            return {str(k): prosty(v) for k, v in sorted(w.items(), key=lambda kv: str(kv[0]))}
        if isinstance(w, (set, frozenset)):
            return sorted(str(x) for x in w)
        if isinstance(w, (tuple, list)):
            return [prosty(x) for x in w]
        if isinstance(w, float) and w == float("inf"):
            return "inf"
        return w

    parametry = {n: prosty(v) for n, v in sorted(globals().items())
                 if n.isupper() and not n.startswith(("KATALOG_", "SCIEZKA_"))
                 and isinstance(v, (int, float, str, bool, tuple, list, dict, set, frozenset))}
    return hashlib.sha256(json.dumps(parametry, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def ustaw_utf8_konsoli() -> None:
    """Wymusza UTF-8 na stdout/stderr (polskie znaki przy przekierowaniu w Windows)."""
    for strumien in (sys.stdout, sys.stderr):
        if hasattr(strumien, "reconfigure"):
            strumien.reconfigure(encoding="utf-8", errors="replace")
