"""
#30, analiza wrażliwości: pierwszy przebieg z profilem „pierwsze badanie” zamiast mediany.

Te same układy, listy ukrytych, pule i modele co uruchom.py. Zmienia się tylko profil pacjenta dla regresji
i PU Bagging (pierwszy rekord po imputacji MICE). Kontrole liczą się z całej historii jak w pierwszym
przebiegu, więc dają te same liczby. „Pierwsze” znaczy pierwsze z rekordów, które zostały po limicie
historii etapu 1 (KOR najwyżej 3, chorzy najwyżej 7 najnowszych).
Porównanie z medianą: results/wyniki_ziaren.csv (pierwszy przebieg). Tylko liczby zbiorcze.
"""
import sys
import warnings
from functools import partial
from pathlib import Path

ETAP = Path(__file__).resolve().parents[2]   # 6-modelowanie-etap3/
sys.path.insert(0, str(ETAP))
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

import pandas as pd

from etap3 import przebieg as P
from etap3.profil import profil

P.profil = partial(profil, regula="pierwszy_rekord")
m, _, _ = P.przebieg()
z_pierwsze = P.wyniki_ziaren(m)
z_mediana = pd.read_csv(ETAP / "results" / "wyniki_ziaren.csv")

kol = ["R@5%", "R@5% okno dat", "R@5% grupy braków", "R@5% grupy liczby rekordów", "AUC"]
wiersze = []
for model in (P.REGRESJA_38, P.PU_BAGGING_38, P.BRAKI, P.LOSOWY):
    a = z_pierwsze[z_pierwsze.model == model].set_index("ziarno")[kol]
    b = z_mediana[z_mediana.model == model].set_index("ziarno")[kol]
    for k in kol:
        r = a[k] - b[k]
        wiersze.append({"model": model, "miara": k, "mediana": b[k].mean(), "pierwsze badanie": a[k].mean(),
                        "różnica": r.mean(), "różnica min": r.min(), "różnica max": r.max()})
t = pd.DataFrame(wiersze).set_index(["model", "miara"])
pd.set_option("display.width", 200)
print(t.round(3).to_string())
t.to_csv(ETAP / "objasnienia" / "skrypty" / "wyniki" / "pierwsze_badanie.csv")
