"""
Testy imputacji w nowym układzie foldów (#47) i standaryzacji wewnątrz foldu (#51).

Wszystko na małych danych syntetycznych, bez prawdziwych danych i bez zapisanego
podziału, więc testy działają na każdym komputerze w kilka sekund.

Uruchomienie:
    python 3-sgkf-split/sgkf/tests/test_imputacja_standaryzacja.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.linear_model import LogisticRegression  # noqa: E402

from aneurysm_sgkf_mice_pipeline import (MICE_PARAMS_SZYBKIE, dopasuj_fold,  # noqa: E402
                                         prepare_fold, sprawdz_uklad_foldu)
from podzial import FOLD_TESTOWY, KOL_PACJENT, indeksy_foldow  # noqa: E402
from standaryzacja import standaryzuj_fold, z_standaryzacja  # noqa: E402

CECHY = ["a", "b", "c", "d"]


def dane(n_pac=250, seed=0) -> tuple[pd.DataFrame, pd.Series]:
    """Rekordy z brakami i przydział pacjentów do foldów 0–4."""
    rng = np.random.default_rng(seed)
    wiersze = []
    for p in range(n_pac):
        for _ in range(rng.integers(1, 4)):
            x = rng.normal(0, 1)
            wiersze.append({KOL_PACJENT: p, "label": int(p % 5 == 0),
                            "a": 10 + 2 * x + rng.normal(0, .3), "b": 5 - x + rng.normal(0, .3),
                            "c": 50 + 10 * x + rng.normal(0, 2), "d": rng.gamma(2, 2)})
    df = pd.DataFrame(wiersze)
    maska = rng.random((len(df), len(CECHY))) < 0.25
    df[CECHY] = df[CECHY].mask(maska)
    przydzial = pd.Series(np.arange(n_pac) % 5, index=np.arange(n_pac), name="fold")
    return df, przydzial


def _imputuj_uklady(df, przydzial, test_koncowy=False):
    wyniki = {}
    for fold, tr, te in indeksy_foldow(df, przydzial, test_koncowy=test_koncowy):
        sprawdz_uklad_foldu(przydzial, df[KOL_PACJENT].iloc[tr], df[KOL_PACJENT].iloc[te],
                            fold, test_koncowy=test_koncowy)
        X = df[CECHY]
        wyniki[fold] = prepare_fold(X.iloc[tr].reset_index(drop=True),
                                    X.iloc[te].reset_index(drop=True),
                                    params=MICE_PARAMS_SZYBKIE)
    return wyniki


# ---------------------------------------------------------------------------
# #47: imputer w układach roboczych nie widzi foldu 4
# ---------------------------------------------------------------------------

def test_uklady_robocze_nie_zaleza_od_foldu_4():
    """Dowolna zmiana danych foldu 4 (wartości i braki) nie zmienia zaimputowanych
    układów roboczych. Tolerancja 1e-9: ExtraTrees z n_jobs=-1 sumuje drzewa
    w zmiennej kolejności, więc dwa przebiegi na tych samych danych różnią się
    o ~1e-14 (odcisk_wyniku zaokrągla do 6 miejsc, więc go to nie dotyczy)."""
    df, przydzial = dane()
    przed = _imputuj_uklady(df, przydzial)
    assert sorted(przed) == [0, 1, 2, 3]

    zmienione = df.copy()
    w4 = zmienione[KOL_PACJENT].map(przydzial).eq(FOLD_TESTOWY)
    zmienione.loc[w4, CECHY] = zmienione.loc[w4, CECHY].fillna(0) * 100 + 7
    zmienione.loc[w4 & (zmienione.index % 2 == 0), "a"] = np.nan
    po = _imputuj_uklady(zmienione, przydzial)
    for fold in przed:
        for a, b in zip(przed[fold], po[fold]):
            assert np.allclose(a, b, rtol=0, atol=1e-9), f"układ roboczy {fold} zależy od danych foldu 4"


def test_uklad_koncowy_uczy_na_0_3_i_ocenia_fold_4():
    df, przydzial = dane()
    wyniki = _imputuj_uklady(df, przydzial, test_koncowy=True)
    assert list(wyniki) == [FOLD_TESTOWY]
    X_train_imp, X_test_imp = wyniki[FOLD_TESTOWY]
    assert len(X_test_imp) == df[KOL_PACJENT].map(przydzial).eq(FOLD_TESTOWY).sum()
    assert not np.isnan(X_train_imp).any() and not np.isnan(X_test_imp).any()


def test_kontrola_ukladu_odrzuca_fold_4_w_treningu():
    _, przydzial = dane()
    pac = lambda foldy: przydzial.index[przydzial.isin(foldy)]  # noqa: E731
    sprawdz_uklad_foldu(przydzial, pac([1, 2, 3]), pac([0]), 0)
    for train, test, koncowy in [([1, 2, 3, 4], [0], False),   # fold 4 w treningu
                                 ([1, 2], [0], False),         # brakuje foldu 3
                                 ([1, 2, 3], [0, 4], False),   # fold 4 w ocenie
                                 ([0, 1, 2], [4], True)]:      # końcowy bez foldu 3
        try:
            sprawdz_uklad_foldu(przydzial, pac(train), pac(test), 0 if not koncowy else 4,
                                test_koncowy=koncowy)
        except AssertionError:
            continue
        raise AssertionError(f"przyjęto błędny układ: trening {train}, ocena {test}")


# ---------------------------------------------------------------------------
# #51: skalowanie w imputacji i standaryzacja dla modeli tylko na treningu
# ---------------------------------------------------------------------------

def test_skaler_imputacji_dopasowany_na_kompletnych_wierszach_treningu():
    df, przydzial = dane()
    fold, tr, te = next(indeksy_foldow(df, przydzial))
    X_train = df[CECHY].iloc[tr]
    skaler, _, _ = dopasuj_fold(X_train.reset_index(drop=True), params=MICE_PARAMS_SZYBKIE)
    kompletne = X_train.dropna()
    assert np.allclose(skaler.data_min_, kompletne.min().to_numpy())
    assert np.allclose(skaler.data_max_, kompletne.max().to_numpy())
    wszystkie = df[CECHY].dropna()
    assert not np.allclose(skaler.data_max_, wszystkie.max().to_numpy()), \
        "skaler ma zakres całych danych, a nie treningu"


def test_standaryzacja_dopasowana_tylko_na_treningu():
    rng = np.random.default_rng(1)
    X_train = rng.normal(10, 2, (200, 3))
    X_test = rng.normal(30, 5, (50, 3))          # celowo inny rozkład
    skaler, X_train_s, X_test_s = standaryzuj_fold(X_train, X_test)
    assert np.allclose(skaler.mean_, X_train.mean(axis=0))
    assert np.allclose(skaler.scale_, X_train.std(axis=0))
    assert np.allclose(X_train_s.mean(axis=0), 0) and np.allclose(X_train_s.std(axis=0), 1)
    assert X_test_s.mean() > 5, "test przeskalowany własnymi statystykami (wyciek)"

    # zmiana części testowej nie zmienia ani skalera, ani treningu
    skaler2, X_train_s2, _ = standaryzuj_fold(X_train, X_test * 100)
    assert np.array_equal(skaler.mean_, skaler2.mean_) and np.array_equal(X_train_s, X_train_s2)


def test_model_ze_standaryzacja_dopasowuje_skaler_przy_fit():
    rng = np.random.default_rng(2)
    X_train = rng.normal(100, 20, (300, 3))
    y_train = (X_train[:, 0] + rng.normal(0, 10, 300) > 100).astype(int)
    X_test = rng.normal(0, 1, (40, 3))
    model = z_standaryzacja(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    assert np.allclose(model.named_steps["standaryzacja"].mean_, X_train.mean(axis=0))
    model.predict_proba(X_test)
    assert np.allclose(model.named_steps["standaryzacja"].mean_, X_train.mean(axis=0)), \
        "predykcja na teście zmieniła skaler"


def test_standaryzacja_odrzuca_braki():
    X = np.array([[1.0, np.nan], [2.0, 3.0]])
    try:
        standaryzuj_fold(X, X)
    except ValueError:
        return
    raise AssertionError("standaryzacja przyjęła dane z brakami")


if __name__ == "__main__":
    testy = [(n, f) for n, f in dict(globals()).items() if n.startswith("test_")]
    bledy = 0
    for nazwa, fn in testy:
        try:
            fn()
            print(f"  OK   {nazwa}")
        except AssertionError as e:
            bledy += 1
            print(f"  BLAD {nazwa}: {e}")
    print(f"\n{len(testy) - bledy}/{len(testy)} testow przeszlo")
    sys.exit(1 if bledy else 0)
