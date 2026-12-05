"""
Eksperyment: trening tylko w oknie dat (ten sam okres dla chorych i KOR). Tylko liczby zbiorcze.

W każdym układzie roboczym i dla każdego ziarna:
  trening = pacjenci foldów treningu z co najmniej połową rekordów w oknie 29.12.2019–26.12.2021
            (wszyscy KOR i chorzy z okna); etykieta: widoczny chory z okna = 1, KOR i ukryci = 0;
  pula    = pacjenci foldu oceny w oknie: KOR i ukryci chorzy z okna (ta sama pula co „R@5% okno dat”).
Ten sam model uczony na wszystkich danych (jak w przebiegach) oceniamy na tej samej puli, więc różnica
pokazuje, ile daje dopasowanie okresu treningu do okresu oceny.
"""
import sys, warnings, math
from pathlib import Path
ETAP = Path(__file__).resolve().parents[2]   # 6-modelowanie-etap3/
sys.path.insert(0, str(ETAP))
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="n_quantiles", category=UserWarning)
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import etap3, etap2
from etap2.config import KOL_PACJENT, DEMOGRAFIA
from etap2.podzial import kolumny_cech, tabela_pacjentow
from etap3.kontrolne import zestawy_cech
from etap3.modele import regresja, hgb, PUBagging
from etap3.porownanie import regresja_na_rangach, zbiory_cech, ZAWSZE_MIERZONE
from etap3.przebieg import etykieta_treningu, pula_oceny
from etap3.ocena import recall_hidden
from etap3.profil import profil

rek = etap2.wczytaj_rekordy(); przydzial, _ = etap2.wczytaj_przydzial(); ukryci = etap2.wczytaj_ukrytych()
pac = tabela_pacjentow(rek).set_index(KOL_PACJENT); pac["fold"] = przydzial.reindex(pac.index)
pac = pac[pac.fold.isin([0, 1, 2, 3])]
rr = rek[rek[KOL_PACJENT].isin(pac.index)]
kontrole = zestawy_cech(rr); surowe = profil(rr, kolumny_cech(rr))
okno = pac.index[pac.w_oknie]

MODELE = {
    "kontrola braków (regresja)": ("braki", regresja),
    "regresja na rangach (18 badań)": ("18 cech", regresja_na_rangach),
    "regresja na rangach (36 badań)": ("36 badań", regresja_na_rangach),
    "regresja na rangach (braki + 36 badań)": ("braki + 36 badań", regresja_na_rangach),
    "HGB (36 badań)": ("36 badań", hgb),
}
wiersze, traf = [], []
for u in etap2.uklady(rek, przydzial):
    tr, oc = etap2.wczytaj_uklad(u.nazwa)
    cechy = [c for c in tr.columns if c not in etap2.META]
    X_tr, X_oc = profil(tr, cechy), profil(oc, cechy)
    Z_tr, Z_oc = zbiory_cech(X_tr, kontrole, surowe), zbiory_cech(X_oc, kontrole, surowe)
    for Z, X in ((Z_tr, X_tr), (Z_oc, X_oc)):
        Z["36 badań"] = X.drop(columns=DEMOGRAFIA)
        Z["braki + 36 badań"] = pd.concat([Z["braki"], Z["36 badań"]], axis=1)
    for z in sorted(ukryci.seed.unique()):
        ukr = set(ukryci.loc[ukryci.seed == z, KOL_PACJENT])
        y_all = etykieta_treningu(X_tr.index, pac["label"], ukr)
        y_okno = y_all[y_all.index.isin(okno)]
        pula = pula_oceny(X_oc.index, pac["label"], ukr)
        pula = pula[pula.isin(okno)]
        h = pula.isin(list(ukr))
        for nazwa, (zestaw, budowa) in MODELE.items():
            for trening, y in (("wszystkie dane", y_all), ("tylko okno", y_okno)):
                w = pd.Series(budowa().fit(Z_tr[zestaw].loc[y.index], y).predict_proba(Z_oc[zestaw].loc[pula])[:, 1],
                              index=pula)
                k = math.ceil(0.05 * len(w)); s = np.sort(w.to_numpy())[::-1]
                v = w[h].to_numpy()
                wyzej = np.searchsorted(-s, -v, side="left"); remis = np.searchsorted(-s, -v, side="right") - wyzej
                hits = np.clip((k - wyzej) / remis, 0, 1)
                wiersze.append({"model": nazwa, "trening": trening, "ziarno": z, "uklad": u.nazwa,
                                "widoczni_chorzy_w_treningu": int(y.sum()), "ukrytych": int(h.sum()),
                                "trafienia": hits.sum(), "AUC": roc_auc_score(h, w)})
                traf += [(nazwa, trening, z, p, t) for p, t in zip(pula[h], hits)]
m = pd.DataFrame(wiersze)
zz = m.groupby(["model", "trening", "ziarno"]).agg(traf=("trafienia", "sum"), ukr=("ukrytych", "sum"), AUC=("AUC", "mean"))
zz["R"] = zz.traf / zz.ukr
s = zz.groupby(["model", "trening"]).agg(R=("R", "mean"), Rmin=("R", "min"), Rmax=("R", "max"), AUC=("AUC", "mean"))
print("Widoczni chorzy w treningu (tylko okno): ", m[m.trening == "tylko okno"].widoczni_chorzy_w_treningu.agg(["min", "max"]).to_dict(),
      "; ukrytych w puli okna na ziarno:", m.groupby(["trening", "model", "ziarno"]).ukrytych.sum().agg(["min", "max"]).to_dict())
pd.set_option("display.width", 200)
print((s * 100).round(1).assign(AUC=s.AUC.round(3)).to_string())
# Bootstrap po pacjentach: różnica „tylko okno” − „wszystkie dane” dla każdego modelu
t = pd.DataFrame(traf, columns=["model", "trening", "ziarno", KOL_PACJENT, "traf"])
p = t.groupby(["model", "trening", KOL_PACJENT]).traf.mean().unstack("trening")
rng = np.random.default_rng(0)
print("\nRóżnica „tylko okno” − „wszystkie dane” (pkt proc.), bootstrap po pacjentach:")
for nazwa, g in p.groupby(level="model"):
    d = (g["tylko okno"] - g["wszystkie dane"]).to_numpy()
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"   {nazwa:42s} pacjentów {len(d):3d}  różnica {100*d.mean():6.1f}  przedział 95% {100*np.percentile(b, 2.5):6.1f} – {100*np.percentile(b, 97.5):6.1f}")
# Bootstrap: model z wynikami badań − kontrola braków, oba uczone tylko w oknie
print("\nW oknie, oba uczone tylko w oknie: model − kontrola braków (pkt proc.):")
q = t[t.trening == "tylko okno"].groupby(["model", KOL_PACJENT]).traf.mean().unstack("model")
for nazwa in [c for c in q.columns if c != "kontrola braków (regresja)"]:
    d = (q[nazwa] - q["kontrola braków (regresja)"]).to_numpy()
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"   {nazwa:42s} różnica {100*d.mean():6.1f}  przedział 95% {100*np.percentile(b, 2.5):6.1f} – {100*np.percentile(b, 97.5):6.1f}")
m.to_csv(f"{ETAP}/objasnienia/skrypty/wyniki/trening_w_oknie.csv", index=False)
