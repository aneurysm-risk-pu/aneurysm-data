"""
Modele pierwszego przebiegu (D8, PLAN_MODELOWANIA §14.2): regresja logistyczna, PU Bagging z regresją
jako modelem składowym i HistGradientBoosting jako stały punkt odniesienia dla kontroli braków (§14.1).

Etykieta treningu to observed_label: 1 = widoczny chory, 0 = KOR i ukryci chorzy. KOR jako 0 to etykieta
robocza, a nie „zdrowy”. Oceniamy tylko kolejność pacjentów, więc wyników nie kalibrujemy: przy losowym
ukrywaniu klasyfikator „widoczni chorzy vs reszta” porządkuje pacjentów tak samo jak klasyfikator
„chorzy vs zdrowi” (Elkan i Noto, 2008).
"""

import numpy as np
from etap2 import z_standaryzacja
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from .config import HGB, PU_BAGGING, REGRESJA


def regresja():
    """Regresja logistyczna z karą L2, poprzedzona standaryzacją dopasowywaną tylko na danych z fit()."""
    return z_standaryzacja(LogisticRegression(**REGRESJA))


def hgb():
    """HistGradientBoosting z ustawieniami kontroli Sprintu 6; obsługuje braki bez imputacji."""
    return HistGradientBoostingClassifier(**HGB)


class PUBagging(ClassifierMixin, BaseEstimator):
    """PU Bagging (Mordelet i Vert, 2014): wiele modeli „widoczni chorzy vs losowa część nieoznaczonych”.

    Każdy z `liczba_modeli` modeli uczy się na wszystkich widocznych chorych (P, etykieta 1) i na losowej
    próbce nieoznaczonych (U, etykieta 0) tej samej wielkości co P, bez zwracania. Wynik pacjenta to średnia
    z modeli. Próbki U losujemy wyłącznie spośród pacjentów treningu; `ziarno` ustala losowanie.
    """

    def __init__(self, model_skladowy=None, liczba_modeli: int = PU_BAGGING["liczba_modeli"], ziarno=0):
        self.model_skladowy = model_skladowy
        self.liczba_modeli = liczba_modeli
        self.ziarno = ziarno

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        P, U = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if len(P) == 0 or len(U) < len(P):
            raise ValueError("PU Bagging potrzebuje widocznych chorych i co najmniej tylu nieoznaczonych")
        skladowy = regresja() if self.model_skladowy is None else self.model_skladowy
        rng = np.random.default_rng(self.ziarno)
        self.probki_u_, self.modele_ = [], []
        for _ in range(self.liczba_modeli):
            u = np.sort(rng.choice(U, size=len(P), replace=False))
            idx = np.concatenate([P, u])
            self.probki_u_.append(u)
            self.modele_.append(clone(skladowy).fit(X[idx], y[idx]))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.modele_], axis=0)
        return np.column_stack([1 - p, p])
