"""
Diagnostyka: czy wyniki badań zdradzają okres badań i czy odróżniają chorych od KOR w tym samym okresie?
Wypisuje tylko liczby zbiorcze.

Profil pacjenta: mediany po imputacji z części OCENY każdego układu roboczego (każdy pacjent foldów 0–3
jest w ocenie dokładnie raz, a imputację dopasowano bez niego).

A. Chorzy poza oknem dat: mediana daty przed 29.12.2019 (1) czy po 26.12.2021 (0)?  -> dryf wśród chorych
B. KOR: mediana daty w 2021 (1) czy wcześniej (0)?                                   -> dryf wśród KOR
D. Okno dat: chorzy z co najmniej połową rekordów w oknie (1) kontra KOR (0)?        -> sygnał bez okresu
Modele: regresja na rangach i HGB (ustawienia jak w etapie 3); 5-krotna walidacja krzyżowa po pacjentach,
5 powtórzeń z różnym tasowaniem; AUC z predykcji poza foldem. Dla D także przedział bootstrap 95%.
"""
import sys, warnings
from pathlib import Path
ETAP = Path(__file__).resolve().parents[2]   # 6-modelowanie-etap3/
sys.path.insert(0, str(ETAP))
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.base import clone
import etap3, etap2
from etap2.config import KOL_PACJENT, KOL_DATA, DEMOGRAFIA, BLOKI
from etap2.podzial import tabela_pacjentow
from etap3.modele import hgb
from etap3.porownanie import regresja_na_rangach, ZAWSZE_MIERZONE
from etap3.profil import profil

rek = etap2.wczytaj_rekordy(); przydzial, _ = etap2.wczytaj_przydzial()
pac = tabela_pacjentow(rek).set_index(KOL_PACJENT); pac["fold"] = przydzial.reindex(pac.index)
pac = pac[pac.fold.isin([0, 1, 2, 3])]
rr = rek[rek[KOL_PACJENT].isin(pac.index)]
pac["data_med"] = rr.groupby(KOL_PACJENT)[KOL_DATA].median()
czesci = []
for u in etap2.uklady(rek, przydzial):
    _, oc = etap2.wczytaj_uklad(u.nazwa)
    cechy = [c for c in oc.columns if c not in etap2.META]
    czesci.append(profil(oc, cechy))
X = pd.concat(czesci).sort_index()
assert X.index.equals(pac.index), "każdy pacjent foldów roboczych dokładnie raz"
BADANIA36 = [c for c in X.columns if c not in DEMOGRAFIA]
ZESTAWY = {"18 badań zawsze mierzonych": ZAWSZE_MIERZONE, "36 badań": BADANIA36}
MODELE = {"regresja na rangach": regresja_na_rangach, "HGB": hgb}
od, do = pd.Timestamp("2019-12-29"), pd.Timestamp("2021-12-26")

def cv_auc(Xs, y, model, powtorzenia=5):
    wyniki, oof0 = [], None
    for r in range(powtorzenia):
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(Xs, y):
            m = clone(model()).fit(Xs.iloc[tr], y[tr]) if False else model().fit(Xs.iloc[tr], y[tr])
            oof[te] = m.predict_proba(Xs.iloc[te])[:, 1]
        wyniki.append(roc_auc_score(y, oof))
        if r == 0:
            oof0 = oof
    return np.mean(wyniki), np.min(wyniki), np.max(wyniki), oof0

def bootstrap_auc(y, p, n=1000, ziarno=0):
    rng = np.random.default_rng(ziarno); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); a = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])

zadania = {}
A = pac[(pac.label == 1) & ((pac.data_med < od) | (pac.data_med > do))]
zadania["A: chorzy przed oknem (1) kontra po oknie (0)"] = (A.index, (A.data_med < od).astype(int).to_numpy())
B = pac[pac.label == 0]
zadania["B: KOR z 2021 (1) kontra wcześniejsi (0)"] = (B.index, (B.data_med >= pd.Timestamp("2021-01-01")).astype(int).to_numpy())
D = pac[pac.w_oknie]
zadania["D: chorzy w oknie (1) kontra KOR (0)"] = (D.index, D.label.to_numpy())

for zad, (idx, y) in zadania.items():
    print(f"\n{zad}: n = {len(y):,}, w tym klasa 1: {int(y.sum()):,}")
    for nz, cechy in ZESTAWY.items():
        for nm, model in MODELE.items():
            sr, mn, mx, oof = cv_auc(X.loc[idx, cechy], y, model)
            ci = ""
            if zad.startswith("D"):
                lo, hi = bootstrap_auc(y, oof); ci = f"   przedział 95% (powtórzenie 0): {lo:.3f}–{hi:.3f}"
            print(f"   {nz:28s} {nm:20s} AUC {sr:.3f} (powtórzenia {mn:.3f}–{mx:.3f}){ci}")

# Standaryzowana różnica średnich (SMD) median pacjentów: chorzy kontra KOR, cała pula i okno dat;
# chorzy przed kontra po oknie. Tylko liczby zbiorcze na cechę.
def smd(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
rows = []
for c in ZAWSZE_MIERZONE + [c for c in BADANIA36 if c not in ZAWSZE_MIERZONE]:
    kor = X.loc[pac.index[pac.label == 0], c]
    neu = X.loc[pac.index[pac.label == 1], c]
    neu_okno = X.loc[pac.index[(pac.label == 1) & pac.w_oknie], c]
    przed = X.loc[A.index[A.data_med < od], c]; po = X.loc[A.index[A.data_med > do], c]
    rows.append({"cecha": c, "zawsze mierzona": c in ZAWSZE_MIERZONE, "SMD chorzy–KOR": smd(neu, kor),
                 "SMD chorzy w oknie–KOR": smd(neu_okno, kor), "SMD chorzy przed–po oknie": smd(przed, po)})
t = pd.DataFrame(rows).set_index("cecha")
pd.set_option("display.width", 200)
print("\nSMD (różnica średnich w odchyleniach standardowych), 18 badań zawsze mierzonych:")
print(t[t["zawsze mierzona"]].drop(columns="zawsze mierzona").round(2).to_string())
print("\nŚredni |SMD|, 18 badań:", t[t["zawsze mierzona"]].drop(columns="zawsze mierzona").abs().mean().round(3).to_dict())
print("Średni |SMD|, 36 badań:", t.drop(columns="zawsze mierzona").abs().mean().round(3).to_dict())
t.to_csv(f"{ETAP}/objasnienia/skrypty/wyniki/smd_cech.csv")
