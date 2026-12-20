# wycena-aut-pl (v5) — End-to-End Pipeline Wyceny Aut Używanych

System analityczny (**Python 3.12 + SQLite + scikit-learn + Streamlit**) wspierający decyzje zakupowe komisu, skupu lub inwestora. Ładuje duże zbiory ogłoszeń CSV, kontroluje jakość danych, wycenia oferty kaskadowo w SQL, weryfikuje je modelem ML, analizuje ryzyko w opisach (NLP regułowe z obsługą negacji) oraz kalibruje wyceny względem świeżego rynku (**out-of-time**).

> **Zastrzeżenie biznesowe:** Wszystkie ceny, wyceny, zyski i ROI bazują na **cenach ofertowych** z ogłoszeń, a nie transakcyjnych. Szacowany zysk jest punktem wyjścia do oględzin i negocjacji, nie gwarantowaną marżą.

## Podgląd aplikacji i wyników

![Karty KPI kalibracji out-of-time](docs/dashboard_kpi.png)
*Rys. 1. Karty KPI kalibracji (4 599 ofert porównawczych, 4 488 w indeksie, 376 zweryfikowanych okazji).*

![Indeks zmiany cen wg marek](docs/kalibracja_indeks.png)
*Rys. 2. Indeks zmiany cen wg marek (poziom 3) dla bazy SQL wraz z wykresem.*

![Najlepsze okazje po kalibracji](docs/top_okazje.png)
*Rys. 3. Najlepsze okazje po kalibracji (aktywny filtr ryzyka, flaga_ryzyko_opisu = 0, pewność NISKI/SREDNI).*

## 1. Executive Summary

Projekt rozwiązuje kluczowe problemy pracy z danymi ogłoszeniowymi w skali 200k+ wierszy:

| Problem biznesowy / techniczny | Wdrożone rozwiązanie |
|---|---|
| Brudne dane (braki, formaty `"120 000 km"`, waluty, duplikaty, auta nowe) | Deterministyczny ETL z bilansem `CHECK`: `poprawne` / `odseparowane` (uszkodzone, inna waluta, nowe) / `odrzucone` / `duplikat` |
| Wysoki odsetek `ZA_MALO_DANYCH` (ok. 38,7% przy jednym koszyku `N >= 15`) | 4-poziomowa **kaskada SQL (P1–P4)** z jawnym poziomem pewności (`WYSOKI` / `SREDNI` / `NISKI`) |
| Wysokie RMSE modelu ML (baza v3: 27 086 PLN przy MedAE 3 089 PLN) | Cel `log1p(cena)`, przycięcie outlierów i wagi próbek **wyłącznie w treningu**, target encoding w foldach, metryki segmentowe |
| Fałszywe okazje i ukryte pułapki w opisach | Podwójna weryfikacja `SQL + ML`, status `OKAZJA_RYZYKO_OPISU`, regułowy ekstraktor opisów z obsługą negacji |
| Dryf cenowy w czasie (stare archiwum Kaggle vs. dzisiejszy rynek) | **V5 Kalibracja out-of-time**: separacja ról (`REFERENCYJNY` vs. `POROWNAWCZY`), zamrożony model `.joblib` i kaskadowy indeks zmiany cen |
| Koszt obliczeń i audytowalność | Lejek (`lejek.py`) przetwarzający kandydatów + 7% próbki kontrolnej, `PRAGMA user_version`, `config_hash`, 21 testów niezmienników |

## 2. Architektura i przepływ danych

```text
  [Kaggle 208k CSV]                 [Otomoto 4.6k CSV]
  rola: REFERENCYJNY                rola: POROWNAWCZY
          │                                 │
          ▼                                 ▼
     etl_import.py  <── twarda separacja ─> etl_import.py
          │                                 │
          ▼                                 ▼
   v_oferty_poprawne               v_oferty_porownawcze
          │                                 │
   ┌──────┴──────┐                          ▼
   ▼             ▼                  analiza_tekstu.py
lejek.py   model_wyceny_ml.py         (title + opis)
   │       (zapis .joblib)                  │
   ▼             │                          ▼
analiza_tekstu   └──────────► kalibracja_rynku.py <── indeksy SQL/ML
   │                            (out-of-time)
   ▼                                  │
analiza_biznesowa.py                  ▼
(raporty/ CSV, TXT, PNG)       app_streamlit.py
                               (lekki dashboard)
```

## 3. Reguły biznesowe (wybrane)

Wszystkie progi są sterowalne z jednego pliku `config.py` i zapisywane w rejestrze uruchomień jako `config_hash`:

| ID | Reguła | Parametr (`config.py`) |
|---|---|---|
| **BR-01** | Do wyceny wchodzą wyłącznie oferty `POPRAWNE`: PLN, sprawne, używane | `WALUTA_GLOWNA` |
| **BR-03** | Segment wiarygodny przy `N >= 15` poprawnych ofertach | `MIN_OFERT_W_SEGMENCIE=15` |
| **BR-06..09** | `< -45%` anomalia; `-45%..-15%` silna okazja; `-15%..+15%` cena rynkowa; `> +15%` powyżej rynku | `PROG_*` |
| **BR-17** | Kaskada `P1–P4`: pierwszy poziom spełniający `N >= 15` daje medianę bazową | `KASKADA_OKNO_ROCZNIKA` |
| **BR-18** | `ZWERYFIKOWANA_OKAZJA` = okazja SQL + zgodność SQL/ML (`±15%`) + w domenie modelu + brak ryzyka w opisie | `ML_PROG_ZGODNOSCI_PCT` |
| **BR-23** | Lejek: kandydaci (okazje, anomalie, top modele) + deterministyczna próbka kontrolna (7%) | `LEJEK_*` |
| **BR-24** | Flaga ryzyka z opisu ustawiana wyłącznie w kontekście twierdzącym (negacje ją gaszą) | `TEKST_*` |

### Poziomy wyceny kaskadowej (SQL)

| Poziom | Definicja segmentu | Pewność |
|---|---|---|
| **P1** | `marka + model + rocznik + paliwo + koszyk przebiegu` | `WYSOKI` |
| **P2** | `marka + model + rocznik + koszyk przebiegu` | `WYSOKI` |
| **P3** | `marka + model + rocznik` | `SREDNI` |
| **P4** | `marka + model, rocznik ±1` | `NISKI` |
| brak | żaden poziom nie ma `N >= 15` | `BRAK_DANYCH` |

## 4. Kalibracja out-of-time (V5: Kaggle vs. Otomoto)

Zamiast mieszać świeże 4 600 ogłoszeń z 181 050 ofertami archiwalnymi (co zniekształciłoby mediany i retraining ML), V5 wprowadza **twardą separację ról**:

* **`--rola referencyjny`** (Kaggle): buduje widoki kaskady `P1–P4`, lejek, raport główny oraz trenuje i zamraża model ML (`modele/model_ml_<id>.joblib`).
* **`--rola porownawczy`** (Otomoto): trafia wyłącznie do `v_oferty_porownawcze`. Kolumny o skrajnych brakach (`>90% NULL`, np. `priceNet`, `vatDeductible`, `priceDropPercent`) są logowane i pomijane bez blokowania importu.
* **`kalibracja_rynku.py`**:
  1. Wycenia świeże oferty na bazie zamrożonego archiwum (`wycena_sql_archiwum`, `wycena_ml_archiwum`).
  2. Wylicza `wskaznik_zmiany = cena_swieza / wycena_bazowa`.
  3. Buduje odporną medianę indeksu (z `IQR` i `N`) kaskadowo: `marka+model+rocznik (N >= 15)` -> `marka+rocznik (N >= 15)` -> `marka (N >= 20)` -> `globalny indeks makro`.
  4. **Outliery nie są usuwane po cichu:** oferty ekstremalne dostają flagi (`OUTLIER_KALIBRACJI`, `PODEJRZENIE_NOWE`, `RYZYKO_OPISU`) i są wykluczane wyłącznie z liczenia samego indeksu.
  5. Zewnętrzna ocena `priceEvaluation` z Otomoto służy **wyłącznie do macierzy zgodności** (nigdy jako cecha wejściowa ML).

## 5. Analiza opisów z obsługą negacji (`analiza_tekstu.py`)

Ekstraktor regułowy (bez kosztownych wywołań LLM w pętli ETL) normalizuje tekst z `title` i `shortDescription`, wykrywa frazy ryzyka (`uszk_mechaniczne`, `uszk_blacharskie`, `wyciek`, `rhd_anglik`, `powypadkowy`, `do_poprawek`, `brak_oc`) oraz wartości (`fv23`, `aso`, `bezwypadkowy`, `salon_pl`, `pierwszy_wlasciciel`).

* **Obsługa negacji:** frazy typu „bez wypadku”, „nieuszkodzony”, „brak rdzy” nie aktywują flag ryzyka (okno negacji `TEKST_OKNO_NEGACJI_SLOW`).
* **Łagodny fallback:** jeśli zbiór CSV (np. archiwum Kaggle) nie zawiera kolumn tekstowych, etap jest bezpiecznie pomijany bez przerywania pipeline'u.

## 6. Struktura projektu

```text
wycena_aut_pl/
├── config.py                  # ścieżki, progi, mapowania kolumn (Kaggle/Otomoto), hash_konfiguracji()
├── init_db.py                 # schemat SQLite v5, CHECK, indeksy, widoki ról, rejestr etapów
├── etl_import.py              # ETL z kontrolą bilansu i rolami (referencyjny / porownawczy)
├── lejek.py                   # fast-path: kandydaci + deterministyczna próbka kontrolna (7%)
├── analiza_tekstu.py          # regułowa analiza opisów z obsługą negacji
├── model_wyceny_ml.py         # model ML (log1p), metryki segmentowe, zapis .joblib
├── kalibracja_rynku.py        # indeks zmiany cen out-of-time, top 20 i macierz zgodności
├── analiza_biznesowa.py       # raport TXT, pliki CSV (format PL) oraz wykresy PNG
├── app_streamlit.py           # lekki dashboard odczytujący gotowe dane z SQLite
├── tests/
│   └── test_niezmienniki.py   # 21 testów (separacja ról, negacje, bilans ETL, kalibracja)
└── .gitignore                 # blokuje dane/, *.csv, *.db, raporty/, modele/
```

## 7. Jak uruchomić projekt (Windows / PowerShell)

**Wymagania:** Python 3.12+ (testowane również na 3.13).

```powershell
# 1. Środowisko i zależności
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scikit-learn joblib matplotlib streamlit pytest

# 2. Testy niezmienników (szybka weryfikacja bez dużych danych)
pytest tests/test_niezmienniki.py

# 3. Reset bazy pod schemat v5 i przebieg zbioru referencyjnego (Kaggle)
python init_db.py --reset --tak
python etl_import.py dane\poland_cars.csv --rola referencyjny
python lejek.py
python analiza_tekstu.py
python model_wyceny_ml.py

# 4. Zbiór porównawczy (Otomoto) i kalibracja out-of-time
python etl_import.py dane\dataset_otomoto-scraper_2026-12-19_18-37-13-702.csv --rola porownawczy
python analiza_tekstu.py --rola porownawczy
python kalibracja_rynku.py

# 5. Raport końcowy i dashboard
python analiza_biznesowa.py
streamlit run app_streamlit.py
```

## 8. Wyniki i status weryfikacji

> `[TUTAJ WSTAW SWOJE LICZBY PO PRZEBIEGU LOKALNYM, NP.:]`
>
> * **Baza referencyjna (Kaggle):** `181 050` poprawnych ofert używanych PLN.
> * **Model ML (v3 -> v5):** MAE `...` PLN, MedAE `...` PLN, MAPE `...`%.
> * **Indeks kalibracji (Otomoto vs. archiwum):** makro `...` (przed/po odfiltrowaniu outlierów).
> * **Zgodność z `priceEvaluation`:** bez kalibracji `...`% -> po kalibracji `...`%.

* **Testy automatyczne:** `21/21` testów niezmienników (`tests/test_niezmienniki.py`) przechodzi poprawnie (separacja ról, mapowanie Otomoto, progi `N=15/15/20`, negacje w opisach).

## 9. Kluczowe decyzje architektoniczne (ADR)

* **ADR-1: Kaskada SQL + ML zamiast samego ML.** Mediana kaskadowa jest audytowalna i daje pewność statystyczną; ML wyłapuje wpływ cech wariantowych. Okazja jest „zweryfikowana” dopiero przy zgodności obu metod.
* **ADR-2: Cel logarytmiczny (`log1p`).** Błąd cenowy jest względny; logarytm stabilizuje wariancję i ogranicza dominację segmentu premium podczas uczenia.
* **ADR-3: Zero wycieku danych.** Przycięcie outlierów, wagi próbek oraz target encoding działają wyłącznie wewnątrz zbioru treningowego każdego folda.
* **ADR-4: Lejek z próbką kontrolną (7%).** Przyspiesza analizę i chroni przed cichym gubieniem okazji (estymacja *false negatives*).
* **ADR-5: Brak cichej migracji + `config_hash`.** Zmiana schematu wymaga jawnego `--reset`; każdy etap zapisuje hash konfiguracji dla pełnej odtwarzalności audytu.
* **ADR-6: Jedna baza z kolumną `rola` zamiast dwóch baz.** Upraszcza audyt, a izolację danych wymuszają widoki (`v_oferty_poprawne` vs. `v_oferty_porownawcze`).
* **ADR-7: Kalibracja makro zamiast retrainingu.** 4 600 ofert wystarcza do odpornego indeksu zmiany cen, ale nie do pełnego przetrenowania modelu dla ~800 modeli aut.

## 10. Ograniczenia

* **Ceny ofertowe vs. transakcyjne:** system stanowi filtr wstępny do oględzin i negocjacji.
* **Brak pola stanu technicznego w CSV:** wykrywanie ryzyka w próbie porównawczej opiera się na analizie tekstowej opisów (z ograniczoną odpornością na literówki i ironię).
* **Ogon premium:** brak pełnego wyposażenia/wersji silnikowych w danych źródłowych sprawia, że segment premium generuje wyższe RMSE.
* **Bezpieczeństwo `.joblib`:** pliki modeli oparte są na formacie `pickle` — wczytuj wyłącznie modele wygenerowane lokalnie.