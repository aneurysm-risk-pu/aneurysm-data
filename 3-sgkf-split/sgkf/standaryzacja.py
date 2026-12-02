"""
standaryzacja.py
================

Standaryzacja cech dla modeli, które jej wymagają (np. regresja logistyczna,
SVM, sieci), dopasowywana WYŁĄCZNIE na części treningowej foldu (#51).

Dlaczego osobny krok: imputacja (aneurysm_sgkf_mice_pipeline.py) zwraca foldy
w oryginalnych jednostkach. Jej MinMaxScaler służy tylko imputerowi: jest
dopasowany na kompletnych wierszach treningu, a po imputacji odwracany
(inverse_transform). Model dostaje więc wartości w jednostkach badań i, jeśli
potrzebuje skali, musi ją dopasować sam, znowu tylko na treningu.

Dwa równoważne sposoby użycia:

    # 1. jawnie, gdy potrzebne są same macierze
    skaler, X_train_s, X_test_s = standaryzuj_fold(X_train, X_test)

    # 2. jako część modelu: skaler dopasowuje się przy model.fit(X_train, y_train)
    model = z_standaryzacja(LogisticRegression(max_iter=1000))

Modele drzewiaste (lasy, boosting) standaryzacji nie potrzebują.

Testy: 3-sgkf-split/sgkf/tests/test_imputacja_standaryzacja.py
"""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def dopasuj_standaryzacje(X_train) -> StandardScaler:
    """StandardScaler dopasowany tylko na treningu (bez braków: dane po imputacji)."""
    X = np.asarray(X_train, dtype=float)
    if np.isnan(X).any():
        raise ValueError("standaryzacja oczekuje danych po imputacji (bez braków)")
    return StandardScaler().fit(X)


def standaryzuj_fold(X_train, X_test) -> tuple[StandardScaler, np.ndarray, np.ndarray]:
    """Dopasowanie na treningu, część oceny tylko przeliczana (nigdy fit na teście)."""
    skaler = dopasuj_standaryzacje(X_train)
    return (skaler,
            skaler.transform(np.asarray(X_train, dtype=float)),
            skaler.transform(np.asarray(X_test, dtype=float)))


def z_standaryzacja(model) -> Pipeline:
    """Model poprzedzony standaryzacją; fit całości dopasowuje skaler tylko na danych z fit."""
    return Pipeline([("standaryzacja", StandardScaler()), ("model", model)])
