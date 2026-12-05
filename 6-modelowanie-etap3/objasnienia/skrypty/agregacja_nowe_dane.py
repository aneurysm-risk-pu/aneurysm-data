"""
#30: tabela reguł łączenia rekordów (jak 4-pu-setup/etap0_agregacja.py) na nowym wejściu: rekordy.csv po
etapie 1 (z limitem historii), foldy robocze 0–3, wartości przed imputacją. Wypisuje tylko liczby zbiorcze.

Dla każdej reguły:
- przemycanie liczby badań: |rho| Spearmana między liczbą rekordów a wartością cechy, tylko KOR z więcej
  niż jednym rekordem (żeby nie mieszać z efektem choroby);
- wartości nierealne: pacjenci z profilem poza orientacyjnymi granicami przeżycia (te same co w etap0).
"""
import sys
import warnings
from pathlib import Path

ETAP = Path(__file__).resolve().parents[2]   # 6-modelowanie-etap3/
sys.path.insert(0, str(ETAP))
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import etap3  # noqa: F401  (dodaje 2-foldy do ścieżki)
import etap2
from etap2.config import KOL_DATA, KOL_PACJENT
from etap2.podzial import kolumny_cech, tabela_pacjentow

ZAKRESY = {"WBC": (0.1, 200.0), "Na": (100.0, 180.0), "K": (1.5, 9.0), "KREA": (0.1, 2000.0)}

rek = etap2.wczytaj_rekordy()
przydzial, _ = etap2.wczytaj_przydzial()
pac = tabela_pacjentow(rek).set_index(KOL_PACJENT)
pac["fold"] = przydzial.reindex(pac.index)
pac = pac[pac["fold"].isin([0, 1, 2, 3])]
rek = rek[rek[KOL_PACJENT].isin(pac.index)].sort_values([KOL_PACJENT, KOL_DATA])
cechy = [c for c in kolumny_cech(rek) if c not in ("patient_age", "patient_sex")]
n_rek = rek.groupby(KOL_PACJENT).size()
g = rek.groupby(KOL_PACJENT)
profile = {
    "mediana": g[cechy].median(),
    "średnia": g[cechy].mean(),
    "maksimum": g[cechy].max(),
    "ostatnia wartość": g[cechy].last(),
    "pierwsze badanie": g.head(1).set_index(KOL_PACJENT)[cechy],
}

print(f"Foldy 0–3: {len(pac):,} pacjentów, {len(rek):,} rekordów, {len(cechy)} badań")
for klasa, nazwa in ((0, "KOR"), (1, "chorzy")):
    n = n_rek[pac.index[pac["label"] == klasa]]
    print(f"  {nazwa}: rekordów na pacjenta mediana {n.median():.0f}, maks. {n.max()}, "
          f"jeden rekord {100 * (n == 1).mean():.1f}%, 4+ rekordów {100 * (n >= 4).mean():.1f}%")

kor_wiel = pac.index[(pac["label"] == 0) & (n_rek.reindex(pac.index) > 1)]
print(f"\nKOR z więcej niż jednym rekordem: {len(kor_wiel):,} (rekordów 2: {(n_rek[kor_wiel] == 2).sum():,}, "
      f"3: {(n_rek[kor_wiel] == 3).sum():,})\n")
wiersze = []
for r, P in profile.items():
    rho = []
    for c in cechy:
        v = P.loc[kor_wiel, c]
        m = v.notna()
        if m.sum() >= 100:
            rho.append(abs(spearmanr(n_rek[kor_wiel][m], v[m]).statistic))
    rho = np.array([x for x in rho if not np.isnan(x)])
    poza = {c: int(((P[c] < lo) | (P[c] > hi)).sum()) for c, (lo, hi) in ZAKRESY.items() if c in P}
    wiersze.append({"reguła": r, "cech ocenionych": len(rho), "mediana |rho|": round(np.median(rho), 3),
                    "maks |rho|": round(rho.max(), 3), "cech |rho|>0,2": int((rho > 0.2).sum()),
                    "cech |rho|>0,1": int((rho > 0.1).sum()),
                    **{f"poza zakresem {c}": n for c, n in poza.items()}})
t = pd.DataFrame(wiersze).set_index("reguła")
pd.set_option("display.width", 200)
print(t.to_string())
t.to_csv(ETAP / "objasnienia" / "skrypty" / "wyniki" / "agregacja_nowe_dane.csv")
