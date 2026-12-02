"""
braki_kor_neuro.py
==================

#49: różnice w brakach danych między KOR i NEURO, na foldach roboczych 0–3.

Fold 4 (test końcowy) nie jest wczytywany do żadnej liczby w tym skrypcie.

Co liczy:
  1. Dla każdej z 36 cech laboratoryjnych odsetek braków w KOR i w NEURO
     - na rekordach (jak widzi je imputer i model rekordowy),
     - na pacjentach („badania nie wykonano ani razu”, jak w profilu pacjenta),
     - na rekordach ze wspólnego okna dat obu grup (2019-12-29 – 2021-12-26),
       żeby oddzielić różnicę między grupami od różnicy między okresami (#45),
     oraz rozrzut różnicy między foldami 0–3 (czy wynik jest stabilny).
  2. Propozycje zestawów cech do porównania w modelowaniu i, dla każdego zestawu,
     jak dobrze SAM wzorzec braków odróżnia KOR od NEURO. To regresja logistyczna
     na udziale rekordów z wykonanym badaniem (dla każdej cechy zestawu), oceniana
     na foldach 0–3 (trening na trzech, ocena na czwartym), AUC na pacjentach.
     AUC 0,5 = braki nic nie mówią o grupie; im wyżej, tym silniejszy „skrót”.

Etykieta służy tylko do rozbicia statystyk na grupy i do miary skrótu; żaden
zestaw nie jest wybierany automatycznie. Wybór zestawów to decyzja zespołu.

Wynik:
  results/braki_kor_neuro.csv     tabela cech (bez danych pacjentów)
  results/braki_kor_neuro.json    zestawy cech i miara skrótu

Uruchomienie:
    python 4-pu-setup/braki_kor_neuro.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TU = Path(__file__).parent
sys.path.insert(0, str(TU.parent / "3-sgkf-split" / "sgkf"))
from podzial import (FOLD_TESTOWY, KOL_DATA, KOL_ETYKIETA, KOL_PACJENT,  # noqa: E402
                     indeksy_foldow, kolumny_cech, wczytaj_podzial, wczytaj_rekordy)
from opcje_fakty import BLOKI, DEMO, OKNO  # noqa: E402

WYNIKI = TU / "results"
PROG_PP = 20.0   # próg z treści #49: różnica braków ponad 20 punktów procentowych


def dane_robocze() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Rekordy pacjentów z foldów 0–3 (bez foldu 4) i przydział do foldów."""
    przydzial, _ = wczytaj_podzial()
    df = wczytaj_rekordy()
    robocze = przydzial[przydzial != FOLD_TESTOWY]
    df = df[df[KOL_PACJENT].isin(robocze.index)].reset_index(drop=True)
    lab = [c for c in kolumny_cech(df, "38") if c not in DEMO]
    assert sorted(sum(BLOKI.values(), [])) == sorted(lab)
    return df, robocze, lab


def odsetek_brakow(df: pd.DataFrame, lab: list[str]) -> pd.DataFrame:
    """Odsetek braków (w %) każdej cechy, kolumny KOR / NEURO."""
    return (df[lab].isna().groupby(df[KOL_ETYKIETA]).mean().T * 100).rename(columns={0: "KOR", 1: "NEURO"})


def tabela_cech(df: pd.DataFrame, przydzial: pd.Series, lab: list[str]) -> pd.DataFrame:
    blok = {c: b for b, kol in BLOKI.items() for c in kol}
    rek = odsetek_brakow(df, lab)
    pac_df = df.groupby(KOL_PACJENT).agg({**{c: "max" for c in lab}, KOL_ETYKIETA: "max"})
    pac = odsetek_brakow(pac_df, lab)
    okno = odsetek_brakow(df[df[KOL_DATA].between(*OKNO)], lab)
    fold_rek = df[KOL_PACJENT].map(przydzial)
    per_fold = pd.DataFrame({f: odsetek_brakow(df[fold_rek == f], lab).eval("NEURO - KOR")
                             for f in sorted(przydzial.unique())})
    t = pd.DataFrame({
        "blok": [blok[c] for c in lab],
        "braki_KOR_rekordy_pct": rek["KOR"], "braki_NEURO_rekordy_pct": rek["NEURO"],
        "roznica_rekordy_pp": rek["NEURO"] - rek["KOR"],
        "roznica_min_fold_pp": per_fold.min(axis=1), "roznica_max_fold_pp": per_fold.max(axis=1),
        "braki_KOR_pacjenci_pct": pac["KOR"], "braki_NEURO_pacjenci_pct": pac["NEURO"],
        "roznica_pacjenci_pp": pac["NEURO"] - pac["KOR"],
        "roznica_wspolne_okno_pp": okno["NEURO"] - okno["KOR"],
    }, index=lab)
    t.index.name = "cecha"
    return t.round(2).sort_values("roznica_rekordy_pp", key=abs, ascending=False)


def sila_skrotu(df: pd.DataFrame, przydzial: pd.Series, cechy_lab: list[str]) -> dict:
    """AUC odróżniania KOR/NEURO wyłącznie ze wzorca braków zestawu (pacjenci, foldy 0–3)."""
    if not cechy_lab:
        return {"auc_srednie": None, "auc_foldy": [], "uwaga": "zestaw bez cech laboratoryjnych"}
    pac = df[cechy_lab].notna().groupby(df[KOL_PACJENT]).mean()
    y = df.groupby(KOL_PACJENT)[KOL_ETYKIETA].max().loc[pac.index]
    rek_pac = pd.DataFrame({KOL_PACJENT: pac.index})
    auc = []
    for fold, tr, te in indeksy_foldow(rek_pac, przydzial.loc[pac.index]):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        with warnings.catch_warnings():
            # pary cech mierzonych zawsze razem (np. NRBC i %NRBC) dają identyczne kolumny
            warnings.simplefilter("ignore", RuntimeWarning)
            model.fit(pac.iloc[tr], y.iloc[tr])
            p = model.predict_proba(pac.iloc[te])[:, 1]
        auc.append(round(float(roc_auc_score(y.iloc[te], p)), 4))
    return {"auc_srednie": round(float(np.mean(auc)), 4), "auc_foldy": auc}


def zestawy(tabela: pd.DataFrame) -> dict[str, dict]:
    lab = list(tabela.index)
    duza = tabela.index[tabela["roznica_rekordy_pp"].abs() > PROG_PP].tolist()
    morf = BLOKI["morfologia"]
    panel = BLOKI["morfologia"] + BLOKI["nerki"] + BLOKI["elektrolity"]
    return {
        "wszystkie_38": {
            "opis": "pełny zestaw projektu (36 badań + wiek i płeć)", "lab": lab},
        f"bez_roznicy_ponad_{PROG_PP:.0f}pp": {
            "opis": f"bez cech, których odsetek braków różni się między grupami o ponad {PROG_PP:.0f} pp "
                    f"(rekordy, foldy 0–3): {', '.join(duza)}",
            "lab": [c for c in lab if c not in duza]},
        "wspolny_panel": {
            "opis": "morfologia, nerki i elektrolity, czyli badania zlecane rutynowo w obu grupach",
            "lab": [c for c in lab if c in panel]},
        "morfologia": {
            "opis": "sama morfologia krwi (10 badań) + wiek i płeć", "lab": [c for c in lab if c in morf]},
    }


def main() -> None:
    df, przydzial, lab = dane_robocze()
    print(f"Foldy robocze 0–3: {len(df):,} rekordów, {df[KOL_PACJENT].nunique():,} pacjentów "
          f"(KOR {(df.groupby(KOL_PACJENT)[KOL_ETYKIETA].max() == 0).sum():,}, "
          f"NEURO {(df.groupby(KOL_PACJENT)[KOL_ETYKIETA].max() == 1).sum():,}); fold 4 pominięty")
    tabela = tabela_cech(df, przydzial, lab)
    WYNIKI.mkdir(exist_ok=True)
    tabela.to_csv(WYNIKI / "braki_kor_neuro.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tabela[["blok", "braki_KOR_rekordy_pct", "braki_NEURO_rekordy_pct", "roznica_rekordy_pp",
                      "roznica_min_fold_pp", "roznica_max_fold_pp", "roznica_pacjenci_pp",
                      "roznica_wspolne_okno_pp"]].to_string())

    wynik = {"wejscie": "data/processed/aneurysm_sgkf_input.csv, foldy 0–3", "prog_pp": PROG_PP,
             "cechy_ponad_prog": tabela.index[tabela["roznica_rekordy_pp"].abs() > PROG_PP].tolist(),
             "zestawy": {}}
    print("\nZestawy cech i siła skrótu przez braki (AUC KOR vs NEURO z samego wzorca braków):")
    for nazwa, z in zestawy(tabela).items():
        s = sila_skrotu(df, przydzial, z["lab"])
        braki = float(df[z["lab"]].isna().mean().mean() * 100)
        wynik["zestawy"][nazwa] = {**z, "liczba_cech": len(z["lab"]) + len(DEMO),
                                   "sredni_odsetek_brakow_pct": round(braki, 2), "skrot_przez_braki": s}
        print(f"  {nazwa:28s} {len(z['lab']) + len(DEMO):2d} cech, braki {braki:5.1f}%, "
              f"AUC {s['auc_srednie']} {s['auc_foldy']}")
    (WYNIKI / "braki_kor_neuro.json").write_text(json.dumps(wynik, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print("\nZapisano results/braki_kor_neuro.csv i results/braki_kor_neuro.json")


if __name__ == "__main__":
    main()
