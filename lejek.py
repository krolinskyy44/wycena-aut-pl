#!/usr/bin/env python3
"""Lejek (fast-path): wybór kandydatów do ciężkich kroków (analiza tekstu, zapis ML, ROI, eksporty).

Etap 1 (tani, wszystkie oferty): ETL + kaskada SQL P1-P4          -> v_wycena_kaskadowa
Etap 2 (ten skrypt): kandydaci wg progów LEJEK_* + próbka kontrolna  -> tabela lejek_kandydaci
Etap 3: analiza_tekstu.py, model_wyceny_ml.py, analiza_biznesowa.py pracują na kandydatach.

Powody wejścia do lejka:
  OKAZJA          status SILNA_OKAZJA
  BLISKO_OKAZJI   odchylenie w (PROG_OKAZJI, LEJEK_PROG_BLISKO_OKAZJI_PCT]  (okazje "na granicy")
  ANOMALIA        status ANOMALIA_BLEDNE_DANE (do audytu, nie do ROI)
  TOP_MODEL       model z największą liczbą okazji (LEJEK_TOP_MODELI), odchylenie <= 0
  PREMIUM_AUDYT   tanio względem mediany w segmencie premium przy NISKIEJ pewności wyceny
  KONTROLA        deterministyczna próbka LEJEK_PROBKA_KONTROLNA_PCT% ofert CENA_RYNKOWA/POWYZEJ_RYNKU
                  (monitor false negatives: czy odrzucona "reszta" nie zawiera okazji, które widzi ML)
Oferty ZA_MALO_DANYCH nie mają mediany referencyjnej, więc nie są kandydatami (chyba że --pelny-skan).
Próbka kontrolna jest deterministyczna (hash id_oferty), więc wynik jest powtarzalny między uruchomieniami.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import config
import init_db

HASH_MNOZNIK = 2_654_435_761  # stała Knutha; (id * mnożnik) % 10000 < pct * 100


def wyznacz_kandydatow(conn, pelny_skan: bool = False) -> tuple[int, Counter[str]]:
    """Zastępuje zawartość lejek_kandydaci. Zwraca (id_etapu, liczniki powodów)."""
    prog_okazji = config.PROG_OKAZJI_PCT
    blisko = config.LEJEK_PROG_BLISKO_OKAZJI_PCT
    prog_kontroli = int(round(config.LEJEK_PROBKA_KONTROLNA_PCT * 100))
    conn.execute("DROP TABLE IF EXISTS temp.t_k")
    conn.execute("""CREATE TEMP TABLE t_k AS
                    SELECT id_oferty, id_uruchomienia, marka, model, status_wyceny, odchylenie_od_mediany_pct AS odch,
                           poziom_pewnosci_wyceny AS pewnosc, mediana_ref FROM v_wycena_kaskadowa""")
    conn.execute("DROP TABLE IF EXISTS temp.t_top")
    conn.execute("""CREATE TEMP TABLE t_top AS
                    SELECT marka, model FROM t_k WHERE status_wyceny = 'SILNA_OKAZJA'
                     GROUP BY marka, model ORDER BY COUNT(*) DESC, marka, model LIMIT ?""",
                 (config.LEJEK_TOP_MODELI,))
    id_etapu = init_db.zarejestruj_etap(
        conn, "LEJEK", None, {"pelny_skan": pelny_skan, "blisko_pct": blisko, "top_modeli": config.LEJEK_TOP_MODELI,
                              "kontrola_pct": config.LEJEK_PROBKA_KONTROLNA_PCT})
    with conn:
        conn.execute("DELETE FROM lejek_kandydaci")
        if pelny_skan:
            conn.execute("""INSERT INTO lejek_kandydaci (id_oferty, id_uruchomienia, powody, czy_kontrola, status_sql, id_etapu)
                            SELECT id_oferty, id_uruchomienia, 'PELNY_SKAN', 0, status_wyceny, ? FROM t_k""", (id_etapu,))
        else:
            conn.execute(f"""
                INSERT INTO lejek_kandydaci (id_oferty, id_uruchomienia, powody, czy_kontrola, status_sql, id_etapu)
                WITH r AS (
                    SELECT k.id_oferty, k.id_uruchomienia, k.status_wyceny,
                           (CASE WHEN k.status_wyceny = 'SILNA_OKAZJA' THEN 'OKAZJA,' ELSE '' END ||
                            CASE WHEN k.status_wyceny = 'ANOMALIA_BLEDNE_DANE' THEN 'ANOMALIA,' ELSE '' END ||
                            CASE WHEN k.odch > {prog_okazji} AND k.odch <= {blisko} THEN 'BLISKO_OKAZJI,' ELSE '' END ||
                            CASE WHEN t.marka IS NOT NULL AND k.odch <= 0 THEN 'TOP_MODEL,' ELSE '' END ||
                            CASE WHEN k.odch <= {blisko} AND k.mediana_ref >= {config.LEJEK_PREMIUM_MEDIANA_PLN}
                                      AND k.pewnosc IN ('NISKI', 'BRAK_DANYCH') THEN 'PREMIUM_AUDYT,' ELSE '' END
                           ) AS powody_raw,
                           (k.status_wyceny IN ('CENA_RYNKOWA', 'POWYZEJ_RYNKU')
                            AND (k.id_oferty * {HASH_MNOZNIK}) % 10000 < {prog_kontroli}) AS kontrola
                    FROM t_k k LEFT JOIN t_top t ON t.marka = k.marka AND t.model = k.model
                )
                SELECT id_oferty, id_uruchomienia,
                       CASE WHEN powody_raw = '' THEN 'KONTROLA' ELSE rtrim(powody_raw, ',') END,
                       CASE WHEN powody_raw = '' THEN 1 ELSE 0 END, status_wyceny, ?
                FROM r WHERE powody_raw <> '' OR kontrola = 1""", (id_etapu,))
        conn.execute("UPDATE rejestr_etapow SET liczba_wierszy = (SELECT COUNT(*) FROM lejek_kandydaci) "
                     "WHERE id_etapu = ?", (id_etapu,))
    powody: Counter[str] = Counter()
    for (p,) in conn.execute("SELECT powody FROM lejek_kandydaci"):
        powody.update(p.split(","))
    return id_etapu, powody


def main(argv: list[str] | None = None) -> int:
    config.ustaw_utf8_konsoli()
    config.waliduj_konfiguracje()
    parser = argparse.ArgumentParser(description="Lejek: wybór kandydatów do etapu 3")
    parser.add_argument("--db", type=Path, default=config.SCIEZKA_BAZY)
    parser.add_argument("--pelny-skan", action="store_true", help="wszystkie oferty POPRAWNE są kandydatami")
    args = parser.parse_args(argv)
    if not args.db.is_file():
        raise SystemExit(f"Brak bazy {args.db}. Uruchom najpierw init_db.py i etl_import.py.")
    conn = init_db.polacz(args.db)
    init_db.sprawdz_wersje(conn)
    if not init_db.baza_jest_zainicjalizowana(conn):
        raise SystemExit("Baza nie ma pełnego schematu v4. Uruchom: python init_db.py --reset --tak i zaimportuj dane.")
    init_db.odtworz_widoki(conn)
    conn.commit()
    ogolem = conn.execute("SELECT COUNT(*) FROM v_oferty_poprawne").fetchone()[0]
    if ogolem == 0:
        raise SystemExit("Brak ofert POPRAWNYCH - lejek nie ma czego wybierać.")
    id_etapu, powody = wyznacz_kandydatow(conn, args.pelny_skan)
    n = conn.execute("SELECT COUNT(*) FROM lejek_kandydaci").fetchone()[0]
    kontrola = conn.execute("SELECT COUNT(*) FROM lejek_kandydaci WHERE czy_kontrola = 1").fetchone()[0]
    print(f"Lejek #{id_etapu}: {n:,} kandydatów z {ogolem:,} ofert POPRAWNYCH ({100 * n / ogolem:.1f}%), "
          f"w tym próbka kontrolna {kontrola:,}.".replace(",", " "))
    for powod, ile in powody.most_common():
        print(f"  {powod:<15} {ile:>9,}".replace(",", " "))
    if n > config.LEJEK_MAX_KANDYDATOW:
        print(f"OSTRZEŻENIE: kandydatów więcej niż LEJEK_MAX_KANDYDATOW ({config.LEJEK_MAX_KANDYDATOW:,}); "
              "zaostrz progi LEJEK_* w config.py.".replace(",", " "), file=sys.stderr)
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
