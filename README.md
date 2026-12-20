# Wycena aut używanych w Polsce (Python 3.12 + SQLite) - wersja 5

Narzędzie dla komisu, skupu lub inwestora: ładuje duże pliki CSV z ogłoszeń (np. Otomoto / Poland Used Cars z Kaggle), kontroluje jakość danych, wycenia oferty kaskadowo w SQL, weryfikuje wycenę modelem ML, analizuje opisy ogłoszeń i liczy zysk, ROI oraz płynność. **V5** dodaje kalibrację out-of-time: świeża próbka Otomoto jest porównywana z zamrożonym archiwum Kaggle, bez mieszania obu zbiorów. Ciężkie kroki działają w **lejku**: tylko na kandydatach, z próbką kontrolną reszty.

> **Wszystkie ceny, wyceny, zyski i ROI dotyczą cen OFERTOWYCH z ogłoszeń, nie transakcyjnych.** Zysk szacowany jest więc zwykle optymistyczny.

## 1. Executive Summary

| Problem | Rozwiązanie |
|---|---|
| Brudne dane (braki, "120 000 km", waluty, duplikaty, auta nowe) | ETL z walidacją; każdy wiersz ma los w bilansie: poprawne / odseparowane (uszkodzone, inna waluta, nowe) / odrzucone (`BLAD`) / duplikat; `CHECK` pilnuje bilansu |
| Jeden koszyk N ≥ 15 dawał ok. 38,7% `ZA_MALO_DANYCH` | Kaskada P1-P4 z poziomem pewności (`v_wycena_kaskadowa`) |
| Wysokie RMSE modelu ML (27 086 PLN przy MedAE 3 089 PLN, wynik v3 na 208 304 wierszach) | Cel log1p, przycięcie i wagi tylko w treningu, target encoding w foldach, metryki segmentowe, przedziały niepewności |
| Fałszywe okazje i pułapki w opisach | Weryfikacja SQL+ML, status `OKAZJA_RYZYKO_OPISU`, analiza opisów z negacjami, kolejka audytu |
| Koszt obliczeń na całym zbiorze | Lejek: kandydaci + 7% próbki kontrolnej; `--pelny-skan` wymusza całość |
| Audyt i odtwarzalność | `PRAGMA user_version`, blokada cichej migracji, `config_hash` w rejestrze uruchomień i modeli, testy niezmienników |

Wynik: raport tekstowy, 13 plików CSV (format polskiego Excela) i 8 wykresów PNG w `raporty/`.

## 2. Reguły biznesowe

| ID | Reguła | Parametr (`config.py`) |
|---|---|---|
| BR-01 | Do wyceny wchodzą tylko oferty `POPRAWNE`: PLN, sprawne, **używane**, po walidacji | `WALUTA_GLOWNA` |
| BR-02 | Segment = marka + model + rocznik + koszyk przebiegu (+ paliwo na poziomie P1) | `PRZEDZIAL_PRZEBIEGU_KM` |
| BR-03 | Segment wiarygodny, gdy ma ≥ N poprawnych ofert | `MIN_OFERT_W_SEGMENCIE=15` |
| BR-05 | Odchylenie = (cena − mediana referencyjna) / mediana × 100 | |
| BR-06..09 | `< −45%` anomalia; `−45…−15%` silna okazja; `−15…+15%` cena rynkowa; `> +15%` powyżej rynku | `PROG_*` |
| BR-10 | Potencjał marży = mediana − cena, tylko dla `SILNA_OKAZJA` | |
| BR-11/12 | Odrzucenie: braki i błędy parsowania pól krytycznych; wartości nierealne (cena < 1500, rocznik, przebieg, przebieg/wiek) | `MIN_CENA_PLN`, `MAX_*` |
| BR-13..15 | Inna waluta, auto uszkodzone, duplikat: odseparowane lub pominięte | `ALIASY_WALUT`, `USZKODZONE_*` |
| BR-16 | Auto **nowe** → `NOWE`, poza wyceną | `NOWE_WARTOSCI_DOKLADNE` |
| BR-17 | Kaskada P1-P4: pierwszy poziom z N ≥ 15 daje medianę; brak poziomu → `ZA_MALO_DANYCH` | `KASKADA_OKNO_ROCZNIKA` |
| BR-18 | `ZWERYFIKOWANA_OKAZJA` = SQL okazja + zgodność SQL/ML (±15%) + cena ML w progach okazji + oferta w domenie modelu + brak ryzyka w opisie (inaczej `OKAZJA_RYZYKO_OPISU`) | `ML_PROG_ZGODNOSCI_PCT` |
| BR-19..21 | Cena sprzedaży = mediana × (1 − bufor); koszty (PCC, naprawy, pakiet, transport, sprzedaż); `zysk`, `roi_pct` | `ROI_*` |
| BR-22 | Płynność = liczba ofert modelu; macierz decyzyjna dla modeli z ≥ 5 okazjami | `MACIERZ_*` |
| BR-23 | Lejek: kandydaci = okazje, blisko okazji, anomalie, top modele, premium o niskiej pewności + próbka kontrolna | `LEJEK_*` |
| BR-24 | Flaga opisu (np. uszkodzenia, wyciek, RHD) ustawiana tylko w kontekście twierdzącym; negacje ją gaszą | `TEKST_*` |

## 3. Struktura projektu

```
wycena_aut_pl/
├── config.py             # ścieżki, mapowanie kolumn, progi, ML, ROI, lejek, hash_konfiguracji()
├── init_db.py            # schemat v5, CHECK, indeksy, widoki, rejestr etapów
├── etl_import.py         # ETL + generator testowego CSV (--generuj-test)
├── lejek.py              # etap 2: kandydaci i próbka kontrolna
├── analiza_tekstu.py     # flagi z opisów (negacje), hook na zewnętrzny JSON
├── model_wyceny_ml.py    # model ML v4, metryki segmentowe, przedziały, weryfikacja SQL vs ML
├── kalibracja_rynku.py   # v5: indeks zmiany cen Otomoto vs zamrożone archiwum (SQL + ML)
├── analiza_biznesowa.py  # raport TXT (tylko baza referencyjna + krótka sekcja 4D), 13 CSV, 8 wykresów
├── tests/test_niezmienniki.py
├── dane/  raporty/  modele/  rynek_aut.db   # modele/ = zamrożony model ML (joblib)
```

## 4. Architektura lejka (fast-path)

| Etap | Co | Zakres |
|---|---|---|
| 1 (tani) | ETL + kaskada SQL P1-P4 | wszystkie oferty |
| 2 | `lejek.py`: kandydaci wg `LEJEK_*` + deterministyczna próbka kontrolna (hash id, 7% ofert `CENA_RYNKOWA`/`POWYZEJ_RYNKU`) | tabela `lejek_kandydaci` |
| 3 | `analiza_tekstu.py`, zapis wycen w `model_wyceny_ml.py`, ROI i eksporty szczegółowe, kolejka audytu | kandydaci |

Powody wejścia: `OKAZJA`, `BLISKO_OKAZJI`, `ANOMALIA`, `TOP_MODEL`, `PREMIUM_AUDYT`, `KONTROLA`. **Model ML uczy się zawsze na wszystkich ofertach `POPRAWNYCH`** (to nie jest krok ciężki selektywny, a próbka treningowa nie może być wybiórcza); lejek ogranicza zapis wycen, analizę tekstu i eksporty. `--pelny-skan` (w `lejek.py`, `analiza_tekstu.py`, `model_wyceny_ml.py`) wymusza przetwarzanie wszystkiego. Raport (sekcja 4B) pokazuje, jaki odsetek próbki kontrolnej ML uznaje za okazje, i szacuje okazje ukryte w pominiętej reszcie. To miernik false negatives, a nie dowód (ML ma własny błąd).

Oferty `ZA_MALO_DANYCH` nie mają mediany referencyjnej i nie są kandydatami (poza `--pelny-skan`).

## 5. Wycena kaskadowa

| Poziom | Segment | Pewność |
|---|---|---|
| P1 | marka + model + rocznik + paliwo + koszyk przebiegu | `WYSOKI` |
| P2 | marka + model + rocznik + koszyk przebiegu | `WYSOKI` |
| P3 | marka + model + rocznik | `SREDNI` |
| P4 | marka + model, rocznik ±1 | `NISKI` |
| brak | żaden poziom nie ma N ≥ 15 | `BRAK_DANYCH` |

## 6. Model ML (v4)

**Skąd wysokie RMSE.** Ceny mają rozkład prawoskośny; kilka procent ofert premium/egzotycznych (Porsche, AMG, Klasa G) kosztuje wielokrotność mediany, a RMSE podnosi błąd do kwadratu, więc pojedyncze pudło 200 tys. PLN waży tyle co tysiące pudeł po 3 tys. Dodatkowo brak cech wariantowych (wersja, silnik, wyposażenie) sprawia, że to samo "marka + model + rocznik" obejmuje auta różniące się ceną o dziesiątki procent. Skrypt wypisuje, jaki udział błędu kwadratowego dają premium i 1% największych pudeł.

| Element | Decyzja |
|---|---|
| Cel | `log1p(cena_pln)`, odwracany `expm1` |
| Walidacja | K-fold; wszystkie metryki z predykcji out-of-fold na pełnej, nieprzyciętej populacji |
| Przycięcie skrajności, wagi próbek | wyłącznie w zbiorze treningowym folda (odporne z-score ceny w grupie marka+model; waga = (cena/mediana treningowa)^0,3) |
| Cechy | `wiek_lat`, `log_przebieg`, `przebieg_na_rok`, `marka_model`, `segment_paliwo`, target encoding i częstość `marka_model` (wewnątrz foldów, wewnętrzny K-fold dla wierszy treningowych), cechy opcjonalne (`moc_km`, `pojemnosc_cm3`, `skrzynia`, `naped`, `nadwozie`), `faktura_vat`, `pochodzenie` |
| Cechy z opisów | używane tylko przy pokryciu analizą tekstu ≥ 90% ofert (`ML_MIN_POKRYCIE_TEKSTU`); przy lejku pokrycie jest wybiórcze i skrzywiłoby model |
| Segmenty błędów | klasa cenowa, marka masowa vs premium, poziom kaskady P1-P4, w domenie vs poza domeną: MAE, RMSE, MedAE, MAPE, P90 |
| `wyceny_ml` | `cena_ml`, `odchylenie_ml_pct`, przedział 10-90% (`przedzial_dol_pln`, `przedzial_gora_pln`) z residuali CV w koszykach przewidywanej ceny, `blad_oczekiwany_pln`, `flaga_poza_domena_ml` (rzadki model lub cecha poza zakresem treningu, z powodem), `fallback_cech` (brak większości używanych cech opcjonalnych), `segment_cenowy` |

Wszystkie wyniki ML zapisują `config_hash` w `modele_ml`. Wynik v4 na Twoich 208 304 wierszach nie był tu mierzony; porównaj go z bazą v3 (MAE 7 888, RMSE 27 086, MAPE 18,8%, MedAE 3 089 PLN). Realnie można liczyć na poprawę MedAE/MAPE i dokładniejsze raportowanie ogona, ale wzrost RMSE-premium bez cech wariantowych będzie ograniczony.

## 7. Analiza opisów (`analiza_tekstu.py`)

Opcjonalne kolumny: `opis`, `tytul`, `faktura_vat`, `pochodzenie`. **Założenie niepewne:** zbiór Kaggle "Poland Used Cars" zwykle ich nie zawiera; wtedy krok kończy się komunikatem, a reszta potoku działa bez zmian (łagodny fallback).

Ekstraktor jest deterministyczny (bez LLM): normalizacja, podział na zdania i segmenty, dopasowanie prefiksów tokenów, negacja w oknie `TEKST_OKNO_NEGACJI_SLOW` słów ("bez", "brak", "nie", "nigdy", "zero", "ani", "wolny od", oraz negacja po frazie: "wypadków brak"). Negacja przechodzi przez przecinek tylko na pojedynczy kolejny wyraz ("brak rdzy, korozji"). "Bez wypadku", "nieuszkodzony", "brak rdzy", "nie wymaga wkładu" nie ustawiają flag ryzyka; zanegowany wypadek ustawia `bezwypadkowy`.

Flagi w `cechy_tekstowe`: `uszk_mechaniczne`, `uszk_blacharskie`, `wyciek`, `rhd_anglik` (te cztery tworzą `ryzyko_opisu`), `fv23`, `aso`, `rozrzad_wymieniony`, `pierwszy_wlasciciel`, `bezwypadkowy`. Brak wiersza = opis nie był analizowany.

Założenia niepewne: ogólne "uszkodzony" bez wskazania części = `uszk_blacharskie`; `faktura_vat = Tak` ustawia `fv23` (stawki nie znamy); `VAT marża` nie jest FV23. Ograniczenia: ironia, literówki i długie zdania złożone nie są obsługiwane.

**Hook zewnętrzny:** `python analiza_tekstu.py --wzbogacenie cache.json`, gdzie plik to `{"oferty": {"<id_oferty>": {"rhd_anglik": 1}, "zrodlo:<id_zrodlowe>": {...}}}`. Wartości z cache nadpisują reguły (`zrodlo = REGULY+ZEWNETRZNY`). Żadnych wywołań LLM w pętli ETL: cache przygotowujesz osobno.

## 8. Słownik danych (zmiany v4)

`oferty` +`tytul`, `opis`, `faktura_vat`, `pochodzenie`. `uruchomienia_etl` +`config_hash`. `modele_ml` +`config_hash`, `metryki_segmentowe_json`. `wyceny_ml` +pola z sekcji 6. Nowe tabele: `cechy_tekstowe`, `lejek_kandydaci`, `rejestr_etapow` (etap ETL/LEJEK/TEKST/ML/ANALIZA, czas, `config_hash`, parametry).

Bilans `CHECK` bez zmian: `zaakceptowane = poprawne + uszkodzone + inna_waluta + nowe`; `wczytane = zaakceptowane + odrzucone + zduplikowane`. Analiza opisów nie dodaje kategorii do bilansu.

Widoki: `v_oferty_poprawne`, `v_statystyki_segmentow`, `v_scoring_okazji` (stary N-koszyk, do porównania), `v_kaskada_p1..p4`, `v_wycena_kaskadowa`, `v_wycena_zweryfikowana` (statusy: `ZWERYFIKOWANA_OKAZJA`, `OKAZJA_RYZYKO_OPISU`, `OKAZJA_NIEPOTWIERDZONA_ML`), `v_kalkulator_roi`, `v_ranking_modeli`, `v_jakosc_danych`.

Kody w `logi_jakosci`: jak w v3, w tym `NOWE_AUTO` i `CECHA_NIEPOPRAWNA` (ostrzeżenie; wartość → `NULL`).

## 9. Uruchomienie w Windows (krok po kroku)

Wymagania: Python 3.12. Projekt trzymaj poza OneDrive, np. `C:\projekty\wycena_aut_pl`.

```bat
cd C:\projekty\wycena_aut_pl
python -m venv .venv
.venv\Scripts\activate
pip install matplotlib scikit-learn

:: 0. Migracja ze schematu v1-v3: baza NIE jest migrowana po cichu (skrypty zatrzymają się z komunikatem).
::    Zachowaj kopię rynek_aut.db, potem:
python init_db.py --reset --tak

:: 1. Test całego potoku na 200 wierszach
python etl_import.py --generuj-test
python etl_import.py dane\test_ogloszenia.csv
python lejek.py
python analiza_tekstu.py
python model_wyceny_ml.py --min-wierszy 50 --foldy 3
python analiza_biznesowa.py

:: 2. Prawdziwe dane
python init_db.py --reset --tak
python etl_import.py dane\poland_cars.csv
python lejek.py
python analiza_tekstu.py          :: pominie się łagodnie, gdy w CSV nie ma opisów
python model_wyceny_ml.py
python analiza_biznesowa.py

:: Testy niezmienników (lekkie)
python -m unittest discover -s tests -v
```

Test 200 wierszy (generator): 157 poprawnych, 32 odrzucone, 8 odseparowanych (4 inna waluta, 2 uszkodzone, 2 nowe), 3 duplikaty, ok. 12 okazji i 6 anomalii (liczba okazji może się lekko różnić między wersjami bibliotek).

Opcje: `--generuj-test --wiersze 1000`, `--map cena=Price_PLN`, `--partia 50000`, `--kodowanie cp1250`, `--separator ;`, `analiza_biznesowa.py --uruchomienie 2`, `model_wyceny_ml.py --max-wierszy 100000 --pelny-skan`. Po zmianie progów w `config.py` uruchom `python init_db.py` (odtwarza widoki) i powtórz etapy 2-3; raport ostrzeże, gdy któryś etap był liczony przy innym `config_hash`.

## V5: Kalibracja out-of-time (Kaggle vs. Otomoto)

**Problem.** Archiwum Kaggle (208 304 wierszy, 181 050 poprawnych używanych w PLN, trzon 1997-2021) to stara migawka; ceny dziś są przesunięte. Świeża próbka Otomoto (4 600 ofert, 2012-2021, 100% PLN) pozwala zmierzyć to przesunięcie, ale nie może zepsuć 181 tys. archiwalnych median.

**Dane i separacja.** Każde uruchomienie ETL ma `rola`: `REFERENCYJNY` (domyślnie dla Kaggle) albo `POROWNAWCZY` (Otomoto). `--rola auto` rozpoznaje scraper po sygnaturze kolumn `adId` + `scrapedAt` i nie pozwoli wczytać go jako referencyjnego bez `--wymus-rola`. Widoki kaskady, lejek, ML i `analiza_biznesowa.py` czytają wyłącznie `v_oferty_poprawne` (rola referencyjna); oferty porównawcze są tylko w `v_oferty_porownawcze`. Kolumny puste w >90% (`priceNet`, `badges/0`, `vatDeductible`, `priceDropPercent`, `dealerUrl`...) nie blokują importu - trafiają jedynie do logu ETL. `priceEvaluation` (below/in/above) jest zapisana jako `ocena_zewnetrzna` i służy tylko do kontroli zgodności, nigdy jako cecha ML.

**Metoda** (`kalibracja_rynku.py`):
1. `wycena_sql_archiwum` - ta sama kaskada P1-P4 (N >= 15) z ofert referencyjnych; `wycena_ml_archiwum` - zamrożony model ML (plik `modele/model_ml_<id>.joblib`, zapisywany przez `model_wyceny_ml.py`).
2. `wskaznik_zmiany = cena_swieza / wycena_bazowa` (osobno dla SQL i ML).
3. Indeks zmiany cen = odporna mediana wskaźnika (+ IQR, N): poziom 1 marka+model+rocznik (N >= 15), 2 marka+rocznik (N >= 15), 3 marka (N >= 20), 4 globalny indeks makro. Oferta dostaje najdokładniejszy dostępny poziom.
4. Cena skalibrowana = wycena archiwalna x indeks; odchylenie i status (SILNA_OKAZJA itd.) tymi samymi progami co w kaskadzie.
5. Outliery **nie są usuwane**: flagi `OUTLIER_KALIBRACJI` (przebieg > 600 tys. km, cena > 500 tys. PLN, odstający wskaźnik), `PODEJRZENIE_NOWE` (przebieg <= 50 km lub nowe/demo w opisie), `RYZYKO_OPISU` wykluczają ofertę tylko z liczenia indeksu. Raport pokazuje indeks przed i po filtrowaniu.
6. Macierz zgodności z `priceEvaluation` (całość / bez flag ryzyka / tylko ryzyko opisu), także dla cen bez kalibracji, by pokazać jej efekt; top 20 kandydatów: okazja potwierdzona w SQL i ML, pewność WYSOKI, brak flag.

**Wyniki**: tabele `kalibracja_indeksy`, `wyceny_skalibrowane`; pliki `raport_kalibracji.txt`, `kalibracja_podsumowanie.csv`, `zgodnosc_otomoto_vs_nasz_system.csv`, `kalibracja_top20.csv` (w `raporty\`).

**Ograniczenia.** 4 600 ofert wystarcza do kalibracji makro i dla największych marek/modeli, nie do pełnego retrainingu; rzadkie modele dziedziczą indeks marki lub globalny (poziomy 3-4 są mniej precyzyjne). Oferta wchodzi do własnej mediany indeksu. Brak pola stanu technicznego - ryzyko wynika tylko z opisów. Ceny ofertowe, nie transakcyjne. Plik joblib to pickle: wczytuj wyłącznie własne modele. Jakość v5 sprawdzono tylko na małych próbkach syntetycznych.

Komendy (po `python init_db.py --reset --tak`, bo schemat v5 wymaga ponownego importu):

```bat
:: 1. archiwum referencyjne + ML (zamrożony model trafia do modele\)
python etl_import.py dane\poland_cars.csv --rola referencyjny
python lejek.py
python analiza_tekstu.py
python model_wyceny_ml.py
:: 2. zbiór porównawczy + kalibracja
python etl_import.py dane\dataset_otomoto-scraper_2026-12-19_18-37-13-702.csv --rola porownawczy
python analiza_tekstu.py --rola porownawczy
python kalibracja_rynku.py
:: 3. raport referencyjny z sekcją V5
python analiza_biznesowa.py
:: opcjonalnie dashboard (czyta tylko CSV/SQLite): pip install streamlit
streamlit run app_streamlit.py
```

## 10. ADR: decyzje projektowe

**ADR-1. Kaskada SQL + ML zamiast samego ML.** Mediana kaskadowa jest przejrzysta, audytowalna i nie wymaga treningu; daje poziom pewności. ML łapie wpływ cech, których segment nie widzi (moc, skrzynia), ale ma błąd ogona. Okazja jest "zweryfikowana" dopiero, gdy obie metody się zgadzają. Koszt: dwa źródła prawdy i dodatkowe statusy.

**ADR-2. Cel logarytmiczny.** Błąd ceny jest zasadniczo względny; log stabilizuje wariancję i zmniejsza dominację premium w uczeniu. Metryki raportujemy w PLN na skali oryginalnej, bo tak je odczytuje biznes.

**ADR-3. Przycięcie i wagi tylko w treningu.** Przycięcie walidacji "poprawiłoby" wynik kosztem uczciwości. Test jednostkowy sprawdza, że zmiana cen w zbiorze walidacyjnym nie zmienia predykcji.

**ADR-4. Lejek z próbką kontrolną.** Pełna analiza każdej oferty jest droga, a większość nie ma szans być okazją. Selekcja bez monitora grozi cichym gubieniem okazji, więc stała, deterministyczna próbka kontrolna daje szacunek false negatives i sygnał do poluzowania progów. Koszt: miernik opiera się na ML, który sam się myli.

**ADR-5. Brak cichej migracji.** Zmiana schematu zmienia znaczenie danych (nowe pola z CSV). Skrypty zatrzymują się i wskazują `--reset` oraz ponowny import, zamiast wypełniać kolumny `NULL`-ami i udawać spójność.

**ADR-6. `config_hash`.** Wyniki zależą od progów, mapowań i parametrów. Odcisk w rejestrze pozwala odtworzyć, przy jakiej konfiguracji powstał raport, i wykryć etap liczony na starych ustawieniach.

**ADR-7. Ceny ofertowe i dane archiwalne Kaggle.** Zbiór to migawka z nieznanej daty i metodologii, bez dat ogłoszeń; ceny ofertowe są wyższe niż transakcyjne, a inflacja przesuwa poziom cen. Wynik jest filtrem wstępnym do oględzin, a ROI zakłada koszty z `config.py`, które trzeba dostroić do własnej działalności.

**ADR-8. Jedna baza z kolumną `rola` zamiast dwóch baz.** Jedno schemat/audyt/rejestr etapów, a separację wymuszają widoki (`v_oferty_poprawne` filtruje rolę) i unikalny indeks `(rola, klucz_biznesowy)`. Koszt: dyscyplina - nowe zapytania muszą czytać widoki, nie tabelę `oferty`.

**ADR-9. Kalibracja makro zamiast retrainingu.** 4 600 ofert na ~800 marek-modeli nie utrzyma modelu, a mieszanie z archiwum przesunęłoby bazę. Indeks (mediana wskaźnika) jest odporny, audytowalny i raportuje N oraz IQR. Koszt: korekta jest mnożnikiem, nie uczy się nowych zależności.

## 11. Ograniczenia

* Cechy wariantowe (wersja silnika, wyposażenie) i stan techniczny są niewidoczne bez opisów; RMSE dla premium pozostanie wysokie.
* Wydajność zmierzono tylko dla v1 (300 tys. syntetycznych wierszy). **v4 przetestowano wyłącznie na 200 wierszach i testach niezmienników**, nie na dużych danych; przy milionach ofert ogranicz trening `--max-wierszy`.
* Pokrycie analizą tekstu przy lejku jest wybiórcze, dlatego cechy z opisów nie wchodzą do modelu bez pełnego skanu.
* Kod pisany pod Python 3.12, testowany na 3.13; zależności: `matplotlib` (z `numpy`), `scikit-learn`.
