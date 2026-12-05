"""
Modele kontrolne (#31). Przeniesione z aneurysm-data (5-modelowanie/kontrolne.py, 50af72c).

Model kontrolny dostaje tylko informację, która nie jest chorobą (np. ile badań miał pacjent). Jeśli już
on dobrze „znajduje” ukrytych chorych, to wynik da się osiągnąć skrótem. Właściwy model musi być od
kontroli wyraźnie lepszy.

Cechy kontroli liczymy z rekordów przed imputacją (rekordy.csv), jeden wiersz na pacjenta. Nie używają
etykiety. Każdy zestaw dostaje ten sam model co porównywany model właściwy (PLAN_MODELOWANIA §14.1),
a wzorzec braków dodatkowo HistGradientBoosting jako stały punkt odniesienia.

  - losowy ranking   (liczony w przebieg.py), oczekiwany wynik = q
  - wiek i płeć      sama demografia
  - liczba badań     ile rekordów ma pacjent (KOR: 1–3, NEURO: 1–7)
  - okres badań      data pierwszego i ostatniego badania (KOR tylko 29.12.2019–26.12.2021)
  - wzorzec braków   które badania wykonano: udział rekordów pacjenta z pomiarem każdej cechy
  - nazwy badań      jeszcze nie ma: zespół wróci do niej po pierwszych modelach (#41)
"""

import pandas as pd
from etap2.config import DEMOGRAFIA, KOL_DATA, KOL_PACJENT
from etap2.podzial import kolumny_cech

ZESTAWY = ("wiek i płeć", "liczba badań", "okres badań", "wzorzec braków")


def _rok(d: pd.Series) -> pd.Series:
    return d.dt.year + (d.dt.dayofyear - 1) / 365.25


def zestawy_cech(rekordy: pd.DataFrame) -> dict:
    """nazwa -> cechy na pacjenta (indeks: patient_id, posortowany)."""
    cechy = kolumny_cech(rekordy)
    g = rekordy.groupby(KOL_PACJENT)
    return {
        "wiek i płeć": g[DEMOGRAFIA].median(),
        "liczba badań": g.size().to_frame("n_rek"),
        "okres badań": pd.DataFrame({"pierwsze": _rok(g[KOL_DATA].min()), "ostatnie": _rok(g[KOL_DATA].max())}),
        "wzorzec braków": rekordy[cechy].notna().groupby(rekordy[KOL_PACJENT]).mean(),
    }
