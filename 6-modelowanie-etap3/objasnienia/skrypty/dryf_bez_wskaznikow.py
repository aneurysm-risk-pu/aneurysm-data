"""Czy ślad okresu siedzi tylko w kilku wskaźnikach? A i D z diagnostyki okresu na podzbiorach 18 badań."""
import sys, warnings
from pathlib import Path
ETAP = Path(__file__).resolve().parents[2]   # 6-modelowanie-etap3/
sys.path.insert(0, str(ETAP))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import etap3, etap2
from etap2.config import KOL_PACJENT, KOL_DATA
from etap2.podzial import tabela_pacjentow
from etap3.porownanie import regresja_na_rangach, ZAWSZE_MIERZONE
from etap3.profil import profil
rek = etap2.wczytaj_rekordy(); przydzial, _ = etap2.wczytaj_przydzial()
pac = tabela_pacjentow(rek).set_index(KOL_PACJENT); pac["fold"] = przydzial.reindex(pac.index)
pac = pac[pac.fold.isin([0, 1, 2, 3])]
rr = rek[rek[KOL_PACJENT].isin(pac.index)]
pac["data_med"] = rr.groupby(KOL_PACJENT)[KOL_DATA].median()
X = pd.concat([profil(etap2.wczytaj_uklad(u.nazwa)[1], ZAWSZE_MIERZONE) for u in etap2.uklady(rek, przydzial)]).sort_index()
od, do = pd.Timestamp("2019-12-29"), pd.Timestamp("2021-12-26")
A = pac[(pac.label == 1) & ((pac.data_med < od) | (pac.data_med > do))]; yA = (A.data_med < od).astype(int).to_numpy()
D = pac[pac.w_oknie]; yD = D.label.to_numpy()
def auc(Xs, y):
    w = []
    for r in range(5):
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(Xs, y):
            oof[te] = regresja_na_rangach().fit(Xs.iloc[tr], y[tr]).predict_proba(Xs.iloc[te])[:, 1]
        w.append(roc_auc_score(y, oof))
    return np.mean(w)
podzbiory = {
    "18 badań": ZAWSZE_MIERZONE,
    "bez MCHC, MCV, BAZO, %BAZO (14)": [c for c in ZAWSZE_MIERZONE if c not in ("MCHC", "MCV", "BAZO", "%BAZO")],
    "sama morfologia (10)": ZAWSZE_MIERZONE[:10],
    "sam rozmaz podstawowy (8)": ZAWSZE_MIERZONE[10:],
}
for n, c in podzbiory.items():
    print(f"{n:36s} A (okres wśród chorych) AUC {auc(X.loc[A.index, c], yA):.3f}   D (chorzy kontra KOR w oknie) AUC {auc(X.loc[D.index, c], yD):.3f}")
# Pojedyncze cechy: AUC samej cechy dla A (odległość od 0,5)
print("\nPojedyncze cechy, |AUC − 0,5| dla A i D (największe):")
r = []
for c in ZAWSZE_MIERZONE:
    r.append((c, abs(roc_auc_score(yA, X.loc[A.index, c]) - 0.5), abs(roc_auc_score(yD, X.loc[D.index, c]) - 0.5)))
t = pd.DataFrame(r, columns=["cecha", "A", "D"]).sort_values("A", ascending=False)
print(t.round(3).head(8).to_string(index=False))
