"""
Profil pacjenta (#30): jak łączymy jego rekordy w jeden wiersz. Przeniesione z aneurysm-data
(5-modelowanie/profil.py, 50af72c).

Model ocenia pacjenta, a pacjent ma od 1 do 7 rekordów. Reguła: mediana każdej cechy
(uzasadnienie: docs/sprints/sprint6/zadania/30_profil_pacjenta.md w aneurysm-data). Każdy pacjent ma
w treningu jeden wiersz, więc częściej badani nie ważą więcej. Pozostałe reguły zostają do analizy
wrażliwości.
"""

import pandas as pd
from etap2.config import KOL_DATA, KOL_PACJENT

REGULY = ("mediana", "srednia", "ostatni", "pierwszy_rekord")


def profil(rekordy: pd.DataFrame, cechy: list, regula: str = "mediana") -> pd.DataFrame:
    """Jeden wiersz na pacjenta (indeks: patient_id, posortowany). Braki zostają brakami."""
    g = rekordy.sort_values([KOL_PACJENT, KOL_DATA]).groupby(KOL_PACJENT)
    if regula == "mediana":
        return g[cechy].median()
    if regula == "srednia":
        return g[cechy].mean()
    if regula == "ostatni":           # ostatnia zmierzona wartość każdej cechy
        return g[cechy].last()
    if regula == "pierwszy_rekord":   # tylko pierwsze badanie (analiza wrażliwości)
        return g.head(1).set_index(KOL_PACJENT)[cechy]
    raise ValueError(f"nieznana reguła: {regula}")
