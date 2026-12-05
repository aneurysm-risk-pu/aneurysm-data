"""
Wspólna funkcja oceny (#33), przeniesiona z aneurysm-data (gałąź pu-modeling-sprint6-lk,
5-modelowanie/ocena.py, 50af72c). Funkcje recall_hidden i ocena są bez zmian.

Pula oceny w układzie = pacjenci z części oceny, których model widzi jako nieoznaczonych: wszyscy KOR
i ukryci chorzy. Widoczni chorzy z części oceny nie wchodzą do puli.

RecallHidden@q: jaka część ukrytych chorych trafia do górnych q% puli. Losowy ranking daje średnio q.

Remisy: jeśli na granicy górnych q% kilku pacjentów ma ten sam wynik, liczymy wartość oczekiwaną przy
losowym rozstrzygnięciu remisu. Rozstrzyganie po numerze pacjenta mogłoby faworyzować jedną kohortę,
a modele kontrolne, np. „liczba badań”, mają bardzo dużo remisów.

Zmiany względem Sprintu 6:
  - ocena w grupach pomija też grupy z mniej niż MIN_KOR_W_GRUPIE pacjentami KOR. Na nowych danych KOR ma
    najwyżej 3 rekordy, więc grupy pacjentów z 4–7 rekordami to sami chorzy; w takiej grupie każdy
    ranking daje około q i zaniżał średnią;
  - polacz(): łączenie foldów roboczych w jeden wynik ziarna (PLAN_MODELOWANIA §13.3).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import MIN_KOR_W_GRUPIE, MIN_UKRYTYCH_W_GRUPIE, Q


def recall_hidden(wynik: pd.Series, ukryci: set, q: float) -> float:
    """wynik: patient_id -> wynik modelu, dla wszystkich pacjentów puli."""
    s = wynik.to_numpy(dtype=float)
    assert not np.isnan(s).any(), "wynik modelu zawiera NaN"
    h = wynik.index.isin(list(ukryci))
    if h.sum() == 0:
        return float("nan")          # brak ukrytych w puli: miary nie ma (to nie jest zero)
    k = int(np.ceil(q * len(s)))
    prog = np.sort(s)[::-1][k - 1]   # wynik pacjenta na ostatnim miejscu w górnych q%
    powyzej, rowne = s > prog, s == prog
    wolne = k - powyzej.sum()        # miejsca w górnych q% dla pacjentów z wynikiem równym progowi
    trafieni = (h & powyzej).sum() + (h & rowne).sum() * wolne / rowne.sum()
    return float(trafieni / h.sum())


def ocena(wynik: pd.Series, ukryci: set, qs=Q) -> dict:
    """Komplet miar dla jednej puli: RecallHidden@q dla każdego q i AUC (ukryci vs reszta puli)."""
    h = wynik.index.isin(list(ukryci))
    out = {f"R@{int(round(q * 100))}%": recall_hidden(wynik, ukryci, q) for q in qs}
    out["AUC"] = float(roc_auc_score(h, wynik)) if 0 < h.sum() < len(h) else float("nan")
    out["n_puli"], out["n_ukrytych"] = int(len(h)), int(h.sum())
    return out


def recall_w_grupach(wynik: pd.Series, ukryci: set, grupa: pd.Series, q: float) -> pd.DataFrame:
    """Jeden wiersz na grupę puli: liczba pacjentów, KOR i ukrytych oraz RecallHidden@q w grupie."""
    g = grupa.reindex(wynik.index)
    if g.isna().any():
        raise ValueError("pacjent puli bez grupy")
    h = pd.Series(wynik.index.isin(list(ukryci)), index=wynik.index)
    wiersze = []
    for nazwa, idx in wynik.groupby(g).groups.items():
        n_h = int(h.loc[idx].sum())
        wiersze.append({"grupa": nazwa, "n_puli": len(idx), "n_kor": len(idx) - n_h, "n_ukrytych": n_h,
                        "R": recall_hidden(wynik.loc[idx], ukryci, q)})
    return pd.DataFrame(wiersze, columns=["grupa", "n_puli", "n_kor", "n_ukrytych", "R"])


def oceniane_grupy(tabela: pd.DataFrame, min_ukrytych: int = MIN_UKRYTYCH_W_GRUPIE,
                   min_kor: int = MIN_KOR_W_GRUPIE) -> pd.DataFrame:
    """Grupy, w których ocena ma sens: dość ukrytych i dość KOR, z którymi ukrytych porównujemy."""
    return tabela[(tabela["n_ukrytych"] >= min_ukrytych) & (tabela["n_kor"] >= min_kor)]


def ocena_w_grupach(wynik: pd.Series, ukryci: set, grupa: pd.Series, q: float = 0.05,
                    min_ukrytych: int = MIN_UKRYTYCH_W_GRUPIE, min_kor: int = MIN_KOR_W_GRUPIE) -> float:
    """RecallHidden@q liczony osobno w każdej grupie (np. ta sama liczba badań) i uśredniony z wagą
    liczby ukrytych.

    Ukrytych porównujemy tylko z pacjentami KOR z tej samej grupy, więc cecha, według której grupujemy,
    przestaje pomagać. Losowy ranking nadal daje około q. Grupy z mniej niż `min_ukrytych` ukrytymi albo
    z mniej niż `min_kor` pacjentami KOR pomijamy.
    """
    t = oceniane_grupy(recall_w_grupach(wynik, ukryci, grupa, q), min_ukrytych, min_kor)
    return float(np.average(t["R"], weights=t["n_ukrytych"])) if len(t) else float("nan")


def polacz(wartosci, liczby_ukrytych) -> float:
    """Wynik ziarna z kilku foldów (PLAN_MODELOWANIA §13.3): suma odnalezionych ukrytych podzielona przez
    sumę ukrytych. Każdy fold ma własny ranking i własne górne q%; nie łączymy surowych wyników modeli."""
    w = np.asarray(wartosci, dtype=float)
    n = np.asarray(liczby_ukrytych, dtype=float)
    ok = ~np.isnan(w) & (n > 0)
    return float((w[ok] * n[ok]).sum() / n[ok].sum()) if ok.any() else float("nan")
