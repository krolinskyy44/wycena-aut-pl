"""Lekkie testy niezmienników (bez dużych plików; całość < kilku sekund).

Uruchomienie:  python -m unittest discover -s tests -v
Pokrycie: negacje w parserze opisów, bilans CHECK w ETL, progi kaskady, brak wycieku w ML (log-target,
przycięcie/TE/wagi tylko z treningu), blokada cichej migracji schematu, odcisk konfiguracji.
"""

from __future__ import annotations

import contextlib
import io
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import etl_import  # noqa: E402
import init_db  # noqa: E402
from analiza_tekstu import analizuj_tekst  # noqa: E402

try:
    import numpy as np
    import sklearn  # noqa: F401
    import model_wyceny_ml as ml
    MA_ML = True
except ImportError:  # scikit-learn opcjonalny dla pozostałych testów
    MA_ML = False


class TestNegacjiOpisow(unittest.TestCase):
    def flagi(self, tekst: str) -> dict[str, int]:
        return analizuj_tekst(tekst).flagi

    def test_negacje_nie_odpalaja_ryzyka(self) -> None:
        for tekst in ("Auto bez wypadku, nieuszkodzone.", "Brak rdzy.", "Nie wymaga wkładu finansowego.",
                      "Nieuszkodzony, bezwypadkowy.", "Uszkodzeń brak.", "Brak wycieków oleju.",
                      "Wolny od korozji.", "Bez uszkodzeń silnika i skrzyni."):
            with self.subTest(tekst=tekst):
                self.assertEqual(analizuj_tekst(tekst).ryzyko, 0, analizuj_tekst(tekst).szczegoly)

    def test_zanegowany_wypadek_daje_bezwypadkowy(self) -> None:
        self.assertEqual(self.flagi("Bez wypadku, serwisowany.")["bezwypadkowy"], 1)

    def test_twierdzace_odpalaja_ryzyko(self) -> None:
        self.assertEqual(self.flagi("Uszkodzony zderzak i błotnik.")["uszk_blacharskie"], 1)
        self.assertEqual(self.flagi("Silnik uszkodzony, do naprawy.")["uszk_mechaniczne"], 1)
        self.assertEqual(self.flagi("Wyciek oleju z silnika.")["wyciek"], 1)
        self.assertEqual(self.flagi("Sprowadzony z Anglii, RHD.")["rhd_anglik"], 1)

    def test_negacja_nie_przechodzi_przez_przecinek_na_nowe_zdanie(self) -> None:
        self.assertEqual(self.flagi("Bez wypadku, uszkodzony zderzak")["uszk_blacharskie"], 1)
        self.assertEqual(self.flagi("Brak rdzy. Uszkodzony zderzak.")["uszk_blacharskie"], 1)

    def test_fv23_aso_rozrzad_wlasciciel(self) -> None:
        self.assertEqual(self.flagi("Faktura VAT 23%")["fv23"], 1)
        self.assertEqual(self.flagi("Faktura VAT marża")["fv23"], 0)
        self.assertEqual(self.flagi("Bez faktury VAT")["fv23"], 0)
        self.assertEqual(self.flagi("Serwisowany w ASO")["aso"], 1)
        self.assertEqual(self.flagi("Serwisowany poza ASO")["aso"], 0)
        self.assertEqual(self.flagi("Rozrząd wymieniony")["rozrzad_wymieniony"], 1)
        self.assertEqual(self.flagi("Rozrząd nie wymieniany")["rozrzad_wymieniony"], 0)
        self.assertEqual(self.flagi("Pierwszy właściciel, krajowy")["pierwszy_wlasciciel"], 1)


class TestBilansEtl(unittest.TestCase):
    def test_bilans_i_check(self) -> None:
        with tempfile.TemporaryDirectory() as katalog:
            csv_path, db = Path(katalog) / "t.csv", Path(katalog) / "t.db"
            etl_import.generuj_testowy_csv(csv_path, 120)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(etl_import.zaladuj_csv(csv_path, db, {}, 50, None, None), 0)
            conn = sqlite3.connect(db)
            w, za, po, us, wa, no, od, du, h = conn.execute(
                "SELECT wiersze_wczytane, wiersze_zaakceptowane, wiersze_poprawne, wiersze_uszkodzone, "
                "wiersze_inna_waluta, wiersze_nowe, wiersze_odrzucone, wiersze_zduplikowane, config_hash "
                "FROM uruchomienia_etl").fetchone()
            self.assertEqual(za, po + us + wa + no)
            self.assertEqual(w, za + od + du)
            self.assertEqual(w, 120)
            self.assertGreater(no, 0, "generator powinien dać auta nowe (NOWE_AUTO)")
            self.assertEqual(h, config.hash_konfiguracji())
            nowe_w_ofertach = conn.execute("SELECT COUNT(*) FROM oferty WHERE status_jakosci = 'NOWE'").fetchone()[0]
            self.assertEqual(nowe_w_ofertach, no)
            with self.assertRaises(sqlite3.IntegrityError):  # CHECK bilansu faktycznie działa
                conn.execute("UPDATE uruchomienia_etl SET wiersze_poprawne = wiersze_poprawne + 1")
            conn.close()


def _wstaw(conn: sqlite3.Connection, rocznik: int, liczba: int, start: int) -> None:
    conn.executemany(
        "INSERT INTO oferty (id_uruchomienia, nr_wiersza_csv, marka, model, rocznik, przebieg_km, cena, waluta,"
        " paliwo, status_jakosci, klucz_biznesowy) VALUES (1, ?, 'Audi', 'A4', ?, 120000, ?, 'PLN', 'Diesel',"
        " 'POPRAWNE', ?)", [(start + i, rocznik, 40_000 + 100 * i, start + i) for i in range(liczba)])


class TestProgiKaskady(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        init_db.zainicjalizuj(self.conn)
        self.conn.execute("INSERT INTO uruchomienia_etl (plik_zrodlowy, czas_startu) VALUES ('x', 't')")

    def poziomy(self, rocznik: int) -> set[int | None]:
        return {r[0] for r in self.conn.execute(
            "SELECT poziom_kaskady FROM v_wycena_kaskadowa WHERE rocznik = ?", (rocznik,))}

    def test_n_minus_1_nie_wystarcza_n_wystarcza(self) -> None:
        n = config.MIN_OFERT_W_SEGMENCIE
        _wstaw(self.conn, 2015, n, 0)
        _wstaw(self.conn, 2010, n - 1, 1000)
        self.assertEqual(self.poziomy(2015), {1})          # N ofert => P1, pewność WYSOKI
        self.assertEqual(self.poziomy(2010), {None})       # N-1 ofert, brak sąsiednich roczników => brak wyceny
        status = {r[0] for r in self.conn.execute(
            "SELECT status_wyceny FROM v_wycena_kaskadowa WHERE rocznik = 2010")}
        self.assertEqual(status, {"ZA_MALO_DANYCH"})

    def test_okno_rocznika_p4(self) -> None:
        n = config.MIN_OFERT_W_SEGMENCIE
        _wstaw(self.conn, 2012, n // 2, 0)
        _wstaw(self.conn, 2013, n - n // 2, 1000)  # razem dokładnie N w oknie +/- 1
        self.assertEqual(self.poziomy(2012), {4})
        pewnosc = {r[0] for r in self.conn.execute(
            "SELECT poziom_pewnosci_wyceny FROM v_wycena_kaskadowa WHERE rocznik = 2012")}
        self.assertEqual(pewnosc, {config.PEWNOSC_POZIOMU[4]})


class TestSchemat(unittest.TestCase):
    def test_cicha_migracja_zablokowana(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE oferty (id INTEGER)")
        conn.execute("PRAGMA user_version = 3")
        with self.assertRaises(SystemExit) as ctx:
            init_db.sprawdz_wersje(conn)
        self.assertIn("--reset", str(ctx.exception))

    def test_hash_konfiguracji(self) -> None:
        h = config.hash_konfiguracji()
        self.assertEqual(h, config.hash_konfiguracji())
        with mock.patch.object(config, "MIN_OFERT_W_SEGMENCIE", config.MIN_OFERT_W_SEGMENCIE + 1):
            self.assertNotEqual(h, config.hash_konfiguracji())


@unittest.skipUnless(MA_ML, "wymaga numpy i scikit-learn")
class TestMlBezWycieku(unittest.TestCase):
    @staticmethod
    def _dane(n: int = 260):
        rng = np.random.default_rng(0)
        wiersze = []
        for i in range(n):
            rok = int(rng.integers(2008, 2022))
            przebieg = int(rng.integers(10_000, 250_000))
            marka = ("Audi", "Skoda", "Opel")[i % 3]
            cena = float(max(3_000, 90_000 * 0.9 ** (2024 - rok) * (1 - przebieg / 600_000) * (1 + 0.03 * (i % 3))
                             * rng.lognormal(0, 0.05)))
            wiersze.append({"id_oferty": i, "id_uruchomienia": 1, "marka": marka, "model": "M" + str(i % 2),
                            "paliwo": "Diesel", "skrzynia": None, "naped": None, "nadwozie": None, "rocznik": rok,
                            "wiek_lat": 2024 - rok, "przebieg_km": przebieg, "moc_km": None, "pojemnosc_cm3": None,
                            "cena_pln": cena, "mediana_ref": cena, "poziom_kaskady": 1, "faktura_vat": None,
                            "pochodzenie": None, "ryzyko_opisu": None, "fv23": None, "rhd_anglik": None,
                            "w_lejku": 0})
        return ml.zbuduj_dane(wiersze)

    def test_log_target_odwracalny(self) -> None:
        x = np.array([1_500.0, 25_000.0, 480_000.0])
        np.testing.assert_allclose(np.expm1(np.log1p(x)), x)

    def test_zmiana_ceny_walidacji_nie_zmienia_predykcji(self) -> None:
        d = self._dane()
        idx = np.arange(d.n)
        tr, te = idx[:200], idx[200:]
        bazowa = ml.dopasuj_fold(d, tr, te, 1, 30).pred_log
        d.cena[te] = d.cena[te] * 7.0 + 123_456  # drastyczna zmiana celu WALIDACJI
        po_zmianie = ml.dopasuj_fold(d, tr, te, 1, 30).pred_log
        np.testing.assert_allclose(bazowa, po_zmianie)  # model nigdy nie widzi y walidacji

    def test_target_encoding_oof_nie_zna_wlasnego_celu(self) -> None:
        grupy = np.array(["a"] * 40 + ["b"] * 40, dtype=object)
        y = np.concatenate([np.full(40, 10.0), np.full(40, 12.0)])
        przed = ml.kodowanie_celu_oof(grupy, y, 5, 5.0, 7)
        y2 = y.copy()
        y2[3] += 50.0
        po = ml.kodowanie_celu_oof(grupy, y2, 5, 5.0, 7)
        self.assertEqual(przed[3], po[3])  # zakodowana wartość wiersza nie zależy od jego własnego celu

    def test_przyciecie_i_wagi_zaleza_tylko_od_przekazanych_danych(self) -> None:
        grupy = np.array(["a"] * 50, dtype=object)
        y = np.log1p(np.full(50, 30_000.0))
        y[0] = np.log1p(900_000.0)
        maska = ml.maska_przyciecia(grupy, y, config.ML_TRIM_Z, config.ML_TRIM_MIN_GRUPA)
        self.assertFalse(maska[0])           # skrajny outlier odcięty w TRENINGU
        self.assertTrue(maska[1:].all())
        w = ml.wagi_probek(np.array([10_000.0, 20_000.0, 40_000.0]), 0.3, 5.0)
        self.assertAlmostEqual(w[1], 1.0)    # mediana treningowa => waga 1


class TestV5Separacja(unittest.TestCase):
    """v5: zbiór porównawczy nie może wpływać na bazę referencyjną ani na cechy ML."""

    def test_oferty_porownawcze_nie_zmieniaja_median_referencyjnych(self) -> None:
        conn = sqlite3.connect(":memory:")
        init_db.zainicjalizuj(conn)
        conn.execute("INSERT INTO uruchomienia_etl (plik_zrodlowy, czas_startu) VALUES ('ref', 't')")
        _wstaw(conn, 2015, config.MIN_OFERT_W_SEGMENCIE, 0)
        przed = conn.execute("SELECT mediana_ref, COUNT(*) FROM v_wycena_kaskadowa GROUP BY 1").fetchall()
        conn.execute("INSERT INTO uruchomienia_etl (plik_zrodlowy, czas_startu, rola) VALUES ('oto', 't', ?)",
                     (config.ROLA_POROWNAWCZA,))
        conn.executemany(
            "INSERT INTO oferty (id_uruchomienia, nr_wiersza_csv, marka, model, rocznik, przebieg_km, cena, waluta, paliwo,"
            " status_jakosci, klucz_biznesowy, rola) VALUES (2, ?, 'Audi', 'A4', 2015, 120000, 900000, 'PLN', 'Diesel',"
            " 'POPRAWNE', ?, ?)", [(i, i, config.ROLA_POROWNAWCZA) for i in range(40)])
        po = conn.execute("SELECT mediana_ref, COUNT(*) FROM v_wycena_kaskadowa GROUP BY 1").fetchall()
        self.assertEqual(przed, po)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM v_oferty_poprawne").fetchone()[0], config.MIN_OFERT_W_SEGMENCIE)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM v_oferty_porownawcze").fetchone()[0], 40)

    def test_sygnatura_otomoto_blokuje_role_referencyjna(self) -> None:
        naglowek = ["adId", "make", "model", "year", "mileageKm", "price", "scrapedAt"]
        self.assertEqual(etl_import.ustal_role(naglowek, "auto")[0], config.ROLA_POROWNAWCZA)
        with self.assertRaises(SystemExit):
            etl_import.ustal_role(naglowek, "referencyjny")
        self.assertEqual(etl_import.ustal_role(["marka", "model", "cena"], "auto")[0], config.ROLA_REFERENCYJNA)

    def test_naglowek_otomoto_mapuje_sie_na_pola(self) -> None:
        naglowek = ["adId", "make", "model", "year", "mileageKm", "price", "currency", "fuel", "gearbox", "powerHp",
                    "engineCc", "city", "region", "sellerType", "title", "shortDescription", "priceEvaluation", "url",
                    "createdAt", "scrapedAt"]
        m = etl_import.rozwiaz_mapowanie(naglowek, {})
        for pole in ("marka", "model", "rocznik", "przebieg", "cena", "moc_km", "pojemnosc_cm3", "tytul", "opis",
                     "ocena_zewnetrzna", "typ_sprzedawcy", "region", "lokalizacja"):
            self.assertIn(pole, m)
        self.assertEqual(naglowek[m["region"]], "region")
        self.assertEqual(naglowek[m["lokalizacja"]], "city")

    @unittest.skipUnless(MA_ML, "brak scikit-learn")
    def test_ocena_zewnetrzna_nie_jest_cecha_ml(self) -> None:
        self.assertNotIn("ocena_zewnetrzna", ml.SQL_DANE)
        self.assertNotIn("ocena", " ".join((*ml.CECHY_KATEGORII, *ml.CECHY_LICZBOWE_BAZOWE)).lower())

    def test_nowe_tagi_tekstowe_i_negacje(self) -> None:
        for tekst in ("To nie jest auto nowe", "Nowy zderzak, nowe opony"):
            self.assertEqual(analizuj_tekst(tekst).flagi.get("nowe_demo", 0), 0, tekst)
        self.assertEqual(analizuj_tekst("Auto nowe, demo, salon Polska").flagi["nowe_demo"], 1)
        self.assertEqual(analizuj_tekst("Bez OC, do poprawek").flagi["brak_oc"], 1)


class TestKalibracja(unittest.TestCase):
    def test_progi_n_poziomow_indeksu(self) -> None:
        import kalibracja_rynku as kal
        a, b, c = config.KAL_N_MODEL_ROCZNIK, config.KAL_N_MARKA_ROCZNIK, config.KAL_N_MARKA
        self.assertEqual(kal.poziom_indeksu(a, 0, 0), 1)
        self.assertEqual(kal.poziom_indeksu(a - 1, b, 0), 2)
        self.assertEqual(kal.poziom_indeksu(a - 1, b - 1, c), 3)
        self.assertEqual(kal.poziom_indeksu(a - 1, b - 1, c - 1), 4)

    def test_indeks_odporny_na_outlier_i_kaskada(self) -> None:
        import kalibracja_rynku as kal
        n = config.KAL_N_MODEL_ROCZNIK
        wsk = np.array([1.10] * n + [9.0] + [1.0] * 5)             # 1 skrajny wskaźnik + 5 innych
        marka = ["A"] * (n + 1) + ["B"] * 5
        model = ["x"] * (n + 1) + ["y"] * 5
        rok = [2015] * (n + 1) + [2016] * 5
        wazny = np.ones(len(wsk), dtype=bool)
        w_idx = wazny.copy()
        w_idx[n] = False                                           # outlier wykluczony z indeksu
        _, uz = kal.zbuduj_indeksy(marka, model, rok, wsk, wazny, w_idx)
        self.assertAlmostEqual(uz[(1, "A", "x", 2015)]["mediana"], 1.10)
        self.assertEqual(uz[(1, "A", "x", 2015)]["n_przed"], n + 1)     # statystyka "przed" zawiera outlier
        self.assertNotIn((1, "B", "y", 2016), uz)                       # N < próg => brak poziomu 1
        self.assertEqual(kal.indeks_dla_oferty(uz, "B", "y", 2016)["poziom"], 4)  # spada na indeks globalny
        self.assertEqual(kal.status_z_odchylenia(-20.0), "SILNA_OKAZJA")
        self.assertEqual(kal.status_z_odchylenia(None), "BRAK_BAZY")


if __name__ == "__main__":
    unittest.main()
