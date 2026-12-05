"""
Testy przebiegu etapu 3: etykieta treningu, pula oceny, cechy kontroli i PU Bagging (małe dane syntetyczne)
oraz rozłączność układów na zamrożonych wynikach etapu 2 (pomijany, jeśli ich nie ma).

Uruchomienie z katalogu głównego: python 6-modelowanie-etap3/tests/test_przebieg.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import etap3  # noqa: E402,F401  (dodaje 2-foldy z repo pipeline’u do ścieżki)
import etap2  # noqa: E402
from etap2 import config as config2  # noqa: E402
from etap3.kontrolne import zestawy_cech  # noqa: E402
from etap3.modele import PUBagging  # noqa: E402
from etap3.przebieg import etykieta_treningu, pula_oceny  # noqa: E402

# 8 pacjentów: 1-3 KOR, 4-8 chorzy; ukryci: 5 (trening) i 8 (ocena).
ETYKIETA = pd.Series([0, 0, 0, 1, 1, 1, 1, 1], index=range(1, 9))
UKRYCI = {5, 8}


def test_etykieta_treningu_ukryci_jako_nieoznaczeni():
    trening = pd.Index([1, 2, 4, 5, 6])
    y = etykieta_treningu(trening, ETYKIETA, UKRYCI)
    assert y.to_dict() == {1: 0, 2: 0, 4: 1, 5: 0, 6: 1}, "ukryty chory ma mieć 0, widoczny 1, KOR 0"


def test_pula_oceny_to_kor_i_ukryci():
    ocena = pd.Index([3, 7, 8])
    assert list(pula_oceny(ocena, ETYKIETA, UKRYCI)) == [3, 8], "widoczny chory (7) nie wchodzi do puli"


def test_cechy_kontroli_nie_zaleza_od_etykiety():
    rek = pd.DataFrame({
        config2.KOL_PACJENT: [1, 1, 2, 3], config2.KOL_REKORD: ["a", "b", "c", "d"],
        config2.KOL_DATA: pd.to_datetime(["2020-01-06", "2021-03-01", "2015-06-01", "2020-07-01"]),
        config2.KOL_ETYKIETA: [0, 0, 1, 0], "patient_age": [60, 61, 50, 70], "patient_sex": [1, 1, 0, 0],
        "HGB": [13.0, np.nan, 12.0, 14.0], "CRP": [np.nan, np.nan, 5.0, 1.0]})
    a = zestawy_cech(rek)
    b = zestawy_cech(rek.assign(**{config2.KOL_ETYKIETA: 1 - rek[config2.KOL_ETYKIETA]}))
    for nazwa in a:
        pd.testing.assert_frame_equal(a[nazwa], b[nazwa])
    assert a["liczba badań"].loc[1, "n_rek"] == 2
    assert a["wzorzec braków"].loc[1, "HGB"] == 0.5 and a["wzorzec braków"].loc[1, "CRP"] == 0.0
    assert abs(a["okres badań"].loc[2, "pierwsze"] - (2015 + 151 / 365.25)) < 1e-9


def _dane_pu(n_p=10, n_u=100):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_p + n_u, 3))
    X[:n_p] += 1.5                                        # widoczni chorzy przesunięci
    y = np.r_[np.ones(n_p, int), np.zeros(n_u, int)]
    return X, y


def test_pu_bagging_losuje_tylko_nieoznaczonych_po_rowno_z_p():
    X, y = _dane_pu()
    m = PUBagging(liczba_modeli=7, ziarno=[1, 2]).fit(X, y)
    assert len(m.probki_u_) == len(m.modele_) == 7
    for u in m.probki_u_:
        assert len(u) == 10 and len(set(u)) == 10, "próbka U ma |P| różnych pacjentów"
        assert (y[u] == 0).all(), "próbka U tylko z nieoznaczonych"
    p = m.predict_proba(X)
    assert p.shape == (110, 2) and np.allclose(p.sum(axis=1), 1)
    assert p[:10, 1].mean() > p[10:, 1].mean(), "przesunięci chorzy mają wyższy wynik"


def test_pu_bagging_powtarzalny_przy_tym_samym_ziarnie():
    X, y = _dane_pu()
    a = PUBagging(liczba_modeli=5, ziarno=[3, 0]).fit(X, y)
    b = PUBagging(liczba_modeli=5, ziarno=[3, 0]).fit(X, y)
    c = PUBagging(liczba_modeli=5, ziarno=[3, 1]).fit(X, y)
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))
    assert any(not np.array_equal(u, v) for u, v in zip(a.probki_u_, c.probki_u_))


def test_uklady_rozlaczne_i_bez_foldu_testowego():
    """Na zamrożonych wynikach etapu 2: trening i ocena po imputacji są rozłączne, żaden pacjent foldu
    testowego nie trafia do układów roboczych, a pula każdego ziarna to KOR i ukryci foldu oceny."""
    try:
        rekordy = etap2.wczytaj_rekordy()
        przydzial, _ = etap2.wczytaj_przydzial()
        ukryci = etap2.wczytaj_ukrytych()
    except (FileNotFoundError, RuntimeError) as e:
        print(f"    [pominięty] brak zamrożonych wyników etapu 2: {e}")
        return
    testowy = int(przydzial.max())
    etykieta = rekordy.groupby(config2.KOL_PACJENT)[config2.KOL_ETYKIETA].max()
    assert testowy not in set(ukryci["fold"])
    for u in etap2.uklady(rekordy, przydzial):
        trening, ocena = etap2.wczytaj_uklad(u.nazwa)
        p_tr, p_oc = pd.Index(trening[config2.KOL_PACJENT].unique()), pd.Index(ocena[config2.KOL_PACJENT].unique())
        assert not set(p_tr) & set(p_oc), f"{u.nazwa}: pacjent w treningu i w ocenie"
        assert testowy not in set(przydzial.loc[p_tr]) | set(przydzial.loc[p_oc]), f"{u.nazwa}: fold testowy"
        for z, g in ukryci.groupby("seed"):
            pula = pula_oceny(p_oc, etykieta, set(g[config2.KOL_PACJENT]))
            ukryci_foldu = set(g.loc[g["fold"] == u.fold_oceny, config2.KOL_PACJENT])
            assert set(pula[etykieta.loc[pula].to_numpy() == 1]) == ukryci_foldu, f"{u.nazwa}, ziarno {z}"


if __name__ == "__main__":
    testy = [(nazwa, fn) for nazwa, fn in dict(globals()).items() if nazwa.startswith("test_")]
    bledy = 0
    for nazwa, fn in testy:
        try:
            fn()
            print(f"  OK   {nazwa}")
        except AssertionError as e:
            bledy += 1
            print(f"  BŁĄD {nazwa}: {e}")
    print(f"\n{len(testy) - bledy}/{len(testy)} testów przeszło")
    sys.exit(1 if bledy else 0)
