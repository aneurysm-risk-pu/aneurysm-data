"""
Analiza drugiego przebiegu z zapisanych predykcji (tylko liczby zbiorcze).

1. Modele odniesienia mają dawać te same miary co pierwszy przebieg.
2. Dla każdego ukrytego chorego: czy trafił do górnych 5% (remisy jako wartość oczekiwana) w puli, w oknie
   dat, w „ścisłym oknie” (wszystkie rekordy w oknie) i w grupach braków / liczby rekordów (grupy z ≥ 5 ukrytymi
   i ≥ 20 KOR). Średnia po ziarnach, w których pacjent był ukryty.
3. Pary modeli: różnica odsetka trafień i przedział bootstrap 95% po pacjentach (1000 losowań).
"""
import sys, warnings, math
from pathlib import Path
ETAP = Path(__file__).resolve().parents[2]   # 6-modelowanie-etap3/
sys.path.insert(0, str(ETAP))
import numpy as np, pandas as pd
import etap3, etap2
from etap2.config import KOL_PACJENT, KOL_DATA
from etap2.podzial import tabela_pacjentow
from etap3.porownanie import PARY

KAT = f"{ETAP}/results"
m2 = pd.read_csv(f"{KAT}/drugi_przebieg/miary_przebiegow.csv")
m1 = pd.read_csv(f"{KAT}/miary_przebiegow.csv")
wspolne = sorted(set(m1.model) & set(m2.model))
a = m1[m1.model.isin(wspolne)].sort_values(["model", "ziarno", "uklad"]).reset_index(drop=True)
b = m2[m2.model.isin(wspolne)].sort_values(["model", "ziarno", "uklad"]).reset_index(drop=True)
num = [c for c in a.columns if c not in ("model", "uklad")]
print("1. Modele wspólne z pierwszym przebiegiem:", wspolne)
print("   identyczne miary:", bool(np.allclose(a[num].to_numpy(float), b[num].to_numpy(float), equal_nan=True)))

rek = etap2.wczytaj_rekordy(); przydzial, _ = etap2.wczytaj_przydzial(); ukryci = etap2.wczytaj_ukrytych()
pac = tabela_pacjentow(rek).set_index(KOL_PACJENT); pac["fold"] = przydzial.reindex(pac.index)
pac["grupa_brakow"] = etap2.wczytaj_grupy_brakow().reindex(pac.index)
pac = pac[pac.fold.isin([0, 1, 2, 3])]
od, do = pd.Timestamp("2019-12-29"), pd.Timestamp("2021-12-26")
rr = rek[rek[KOL_PACJENT].isin(pac.index)]
pac["scisle_okno"] = rr[KOL_DATA].between(od, do).groupby(rr[KOL_PACJENT]).all()
print(f"   chorzy w oknie (≥ połowa rekordów): {int((pac.w_oknie & (pac.label == 1)).sum())}, "
      f"w ścisłym oknie (wszystkie rekordy): {int((pac.scisle_okno & (pac.label == 1)).sum())}")

pred = pd.read_parquet(f"{KAT}/drugi_przebieg/predykcje.parquet")

def trafienia(w: pd.Series, ukr: np.ndarray, q=0.05) -> np.ndarray:
    """Oczekiwane trafienie w górne q puli dla każdego ukrytego (remisy: część miejsc ponad progiem)."""
    s = np.sort(w.to_numpy())[::-1]
    k = math.ceil(q * len(s))
    v = w.loc[ukr].to_numpy()
    wyzej = np.searchsorted(-s, -v, side="left")            # ile wyników ściśle wyżej
    remis = np.searchsorted(-s, -v, side="right") - wyzej   # ile równych (z nim samym)
    return np.clip((k - wyzej) / remis, 0, 1)

def w_grupach(w: pd.Series, ukr_set: set, grupa: pd.Series, q=0.05, min_u=5, min_kor=20) -> pd.Series:
    out = {}
    g = grupa.loc[w.index]
    for gr, idx in w.groupby(g).groups.items():
        sub = w.loc[idx]; u = [p for p in sub.index if p in ukr_set]
        if len(u) >= min_u and len(sub) - len(u) >= min_kor:
            out.update(dict(zip(u, trafienia(sub, np.array(u), q))))
    return pd.Series(out, dtype=float)

zakresy = {"cała pula": None, "okno dat": "w_oknie", "ścisłe okno": "scisle_okno"}
wiersze = []
for (model, z, uk), g in pred.groupby(["model", "ziarno", "uklad"], sort=False):
    w = pd.Series(g["wynik"].to_numpy(), index=g[KOL_PACJENT].to_numpy())
    ukr_set = set(ukryci.loc[ukryci.seed == z, KOL_PACJENT])
    for nazwa, kol in zakresy.items():
        ww = w if kol is None else w[pac.loc[w.index, kol].to_numpy(bool)]
        ukr = np.array([p for p in ww.index if p in ukr_set])
        if len(ukr):
            for p, h in zip(ukr, trafienia(ww, ukr)):
                wiersze.append((model, z, nazwa, p, h))
    for nazwa, kol in (("grupy braków", "grupa_brakow"), ("grupy liczby rekordów", "n_rek")):
        for p, h in w_grupach(w, ukr_set, pac[kol]).items():
            wiersze.append((model, z, nazwa, p, h))
h = pd.DataFrame(wiersze, columns=["model", "ziarno", "ocena", KOL_PACJENT, "trafienie"])
h.to_parquet(f"{ETAP}/objasnienia/skrypty/wyniki/trafienia.parquet", index=False)

# Kontrola: odsetek trafień łączony po ziarnach ma się zgadzać z R@5% z przebiegu (cała pula).
z2 = pd.read_csv(f"{KAT}/drugi_przebieg/wyniki_ziaren.csv")
r = h[h.ocena == "cała pula"].groupby(["model", "ziarno"]).trafienie.mean().rename("R")
t = z2.set_index(["model", "ziarno"])["R@5%"]
print("   zgodność trafień z R@5% przebiegu (cała pula):", bool(np.allclose(r.loc[t.index], t)))

pac_h = h.groupby(["model", "ocena", KOL_PACJENT]).trafienie.mean()   # średnia po ziarnach dla pacjenta
rng = np.random.default_rng(0)
print("\n3. Pary: różnica odsetka trafień w górnych 5% (pkt proc.), średnia po pacjentach; przedział bootstrap 95%")
wyn = []
for pytanie, a_, b_ in PARY:
    for ocena in ("cała pula", "grupy braków", "grupy liczby rekordów", "okno dat", "ścisłe okno"):
        da, db = pac_h.loc[(a_, ocena)], pac_h.loc[(b_, ocena)]
        wsp = da.index.intersection(db.index)
        d = (da.loc[wsp] - db.loc[wsp]).to_numpy()
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        wyn.append({"pytanie": pytanie, "ocena": ocena, "pacjentów": len(wsp), "model": da.loc[wsp].mean(),
                    "odniesienie": db.loc[wsp].mean(), "różnica": d.mean(), "od": lo, "do": hi})
w = pd.DataFrame(wyn)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 50)
w2 = w.copy()
for c in ("model", "odniesienie", "różnica", "od", "do"):
    w2[c] = (100 * w2[c]).round(1)
print(w2.set_index(["pytanie", "ocena"]).to_string())
w.to_csv(f"{ETAP}/objasnienia/skrypty/wyniki/pary_bootstrap.csv", index=False)

print("\n4. Odsetek trafień każdego modelu (średnia po pacjentach, %):")
t4 = (100 * pac_h.groupby(["model", "ocena"]).mean()).unstack("ocena")[list(zakresy) + ["grupy braków", "grupy liczby rekordów"]]
n4 = pac_h.groupby(["model", "ocena"]).size().unstack("ocena").iloc[0]
print(t4.round(1).to_string()); print("   pacjentów w ocenie:", n4.to_dict())
