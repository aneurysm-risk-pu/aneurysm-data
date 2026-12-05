"""
Testy drugiego przebiegu: zestawy cech, regresja na rangach, lista modeli i par oraz różnice parami
(małe dane syntetyczne).

Uruchomienie z katalogu głównego: python 6-modelowanie-etap3/tests/test_porownanie.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)  # jak w uruchom.py

import etap3  # noqa: E402,F401  (dodaje 2-foldy z repo pipeline’u do ścieżki)
from etap2.config import BLOKI, DEMOGRAFIA  # noqa: E402
from etap3 import przebieg  # noqa: E402
from etap3.porownanie import (MODELE, NAZWY, PARY, ZAWSZE_MIERZONE, porownania, regresja_na_rangach,  # noqa: E402
                              zbiory_cech)

BADANIA = [c for cechy in BLOKI.values() for c in cechy]
CECHY = DEMOGRAFIA + BADANIA


def _dane(n=6):
    rng = np.random.default_rng(0)
    idx = pd.Index(range(100, 100 + n), name="patient_id")
    X38 = pd.DataFrame(rng.normal(size=(n, len(CECHY))), index=idx, columns=CECHY)
    surowe = X38.copy()
    surowe.iloc[0, 5] = np.nan
    wszyscy = idx.append(pd.Index([999], name="patient_id"))    # kontrole liczone dla szerszej grupy
    kontrole = {
        "wiek i płeć": pd.DataFrame(rng.normal(size=(n + 1, 2)), index=wszyscy, columns=DEMOGRAFIA),
        "liczba badań": pd.DataFrame({"n_rek": rng.integers(1, 4, n + 1)}, index=wszyscy),
        "okres badań": pd.DataFrame({"pierwsze": 2020.0, "ostatnie": 2021.0}, index=wszyscy),
        "wzorzec braków": pd.DataFrame(rng.random((n + 1, len(CECHY))), index=wszyscy, columns=CECHY),
    }
    return X38, kontrole, surowe


def test_zestawy_cech_bez_powtorzen_i_tylko_dla_pacjentow_czesci():
    X38, kontrole, surowe = _dane()
    zestawy = zbiory_cech(X38, kontrole, surowe)
    for nazwa, X in zestawy.items():
        assert not X.columns.duplicated().any(), f"{nazwa}: powtórzone kolumny"
        assert X.index.equals(X38.index), f"{nazwa}: inni pacjenci niż w części"
    assert all(c.startswith("braki: ") for c in zestawy["braki"].columns)
    assert list(zestawy["18 cech"].columns) == ZAWSZE_MIERZONE and len(ZAWSZE_MIERZONE) == 18
    skroty = zestawy["wszystkie skróty + 36 badań"]
    assert skroty.shape[1] == 2 + 1 + 2 + 38 + 36, "skróty (43 kolumny) i 36 badań bez powtórzenia wieku i płci"
    assert all((skroty.columns == c).sum() == 1 for c in CECHY), "każde badanie, wiek i płeć dokładnie raz"
    assert zestawy["38 cech bez imputacji"].isna().sum().sum() == 1, "braki przed imputacją zostają brakami"


def test_regresja_na_rangach_bierze_kwantyle_tylko_z_treningu():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1500, 3))
    y = (X[:, 0] + rng.normal(size=1500) > 1).astype(int)
    m = regresja_na_rangach().fit(X, y)
    rangi = m.named_steps["rangi"]
    assert np.allclose(rangi.quantiles_[-1], X.max(axis=0)), "kwantyle z danych treningu"
    skrajny = X.max(axis=0, keepdims=True) * 1000                     # wartość skrajna spoza treningu
    assert np.allclose(rangi.transform(skrajny), rangi.transform(X.max(axis=0, keepdims=True)))


def test_modele_i_pary_sa_spojne_z_pierwszym_przebiegiem():
    assert len(NAZWY) == len(set(NAZWY)), "nazwy modeli są unikalne"
    for pytanie, model, odniesienie in PARY:
        assert model in NAZWY and odniesienie in NAZWY, pytanie
    for nazwa in (przebieg.LOSOWY, przebieg.BRAKI, przebieg.BRAKI_HGB, przebieg.REGRESJA_38, przebieg.PU_BAGGING_38):
        assert nazwa in NAZWY, f"model odniesienia z pierwszego przebiegu: {nazwa}"
    assert all(zestaw is None for nazwa, zestaw, _, _ in MODELE if nazwa == przebieg.LOSOWY)


def test_porownania_licza_roznice_w_tym_samym_ziarnie():
    z = pd.DataFrame({"model": ["A"] * 3 + ["B"] * 3, "ziarno": [0, 1, 2] * 2,
                      "R@5%": [0.5, 0.4, 0.6, 0.45, 0.42, 0.5]})
    p = porownania(z, pary=[("A kontra B", "A", "B")], miary_par=["R@5%"]).iloc[0]
    assert np.isclose(p["roznica_srednio"], (0.05 - 0.02 + 0.1) / 3)
    assert np.isclose(p["roznica_min"], -0.02) and np.isclose(p["roznica_max"], 0.1)
    assert p["ziarna_z_przewaga"] == 2 and p["ziarna"] == 3
    assert np.isclose(p["rozrzut_odniesienia"], 0.08)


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
