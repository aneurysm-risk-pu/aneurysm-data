"""
Pierwszy przebieg (PLAN_MODELOWANIA §14.3, §19.2): kontrole, regresja logistyczna i PU Bagging w każdym
układzie roboczym i dla każdej listy ukrytych.

W układzie (trening = foldy robocze bez jednego, ocena = ten jeden fold) i dla ziarna ukrywania:
  1. etykieta treningu (observed_label): 1 = widoczny chory, 0 = KOR i ukryci chorzy z foldów treningu;
  2. pula oceny: KOR i ukryci chorzy z foldu oceny (widoczni chorzy foldu oceny są poza pulą);
  3. model uczy się na pacjentach treningu i daje jeden wynik każdemu pacjentowi puli;
  4. miary: RecallHidden@q i AUC na całej puli, a obok RecallHidden@5% bez części skrótów: we wspólnym
     oknie dat, w grupach braków (#50) i w grupach pacjentów z tą samą liczbą rekordów.

Wynik ziarna łączy foldy robocze (suma odnalezionych ukrytych / suma ukrytych, PLAN §13.3). W tabeli
pokazujemy średnią i zakres z ziaren. Fold testowy nie jest używany.
"""

import json
import platform

import numpy as np
import pandas as pd
import sklearn

import etap2
from etap2.config import KOL_PACJENT
from etap2.config import WYNIKI as WYNIKI_ETAPU_2
from etap2.podzial import odcisk_pliku, tabela_pacjentow

from . import config
from .kontrolne import ZESTAWY, zestawy_cech
from .modele import PUBagging, hgb, regresja
from .ocena import ocena, oceniane_grupy, polacz, recall_hidden, recall_w_grupach
from .profil import profil

LOSOWY = "losowy ranking"
BRAKI = "kontrola: wzorzec braków"                 # kontrola braków tej samej rodziny co modele (regresja)
BRAKI_HGB = "kontrola: wzorzec braków (HGB)"
REGRESJA_38 = "regresja logistyczna (38 cech)"
PU_BAGGING_38 = "PU Bagging (38 cech)"
KONTROLE = [LOSOWY] + [f"kontrola: {z}" for z in ZESTAWY] + [BRAKI_HGB]
MODELE = KONTROLE + [REGRESJA_38, PU_BAGGING_38]

# Miara i jej mianownik (liczba ukrytych, na których ją policzono) do łączenia foldów.
MIARY = [("R@5%", "n_ukrytych"), ("R@1%", "n_ukrytych"), ("R@10%", "n_ukrytych"),
         ("R@5% okno dat", "n_ukrytych okno dat"),
         ("R@5% grupy braków", "n_ukrytych grupy braków"),
         ("R@5% grupy liczby rekordów", "n_ukrytych grupy liczby rekordów")]


def etykieta_treningu(pacjenci: pd.Index, etykieta: pd.Series, ukryci: set) -> pd.Series:
    """observed_label pacjentów treningu: 1 = widoczny chory, 0 = KOR i ukryci chorzy."""
    chory = etykieta.loc[pacjenci].to_numpy() == 1
    return pd.Series((chory & ~pacjenci.isin(list(ukryci))).astype(int), index=pacjenci, name="observed_label")


def pula_oceny(pacjenci: pd.Index, etykieta: pd.Series, ukryci: set) -> pd.Index:
    """Pacjenci części oceny, których model widzi jako nieoznaczonych: KOR i ukryci chorzy."""
    kor = etykieta.loc[pacjenci].to_numpy() == 0
    return pacjenci[kor | pacjenci.isin(list(ukryci))]


def miary(wynik: pd.Series, ukryci: set, pac: pd.DataFrame) -> dict:
    """Miary jednej puli: cała pula oraz RecallHidden@5% bez części skrótów."""
    m = ocena(wynik, ukryci)
    h = wynik.index.isin(list(ukryci))
    okno = pac.loc[wynik.index, "w_oknie"].to_numpy(dtype=bool)
    m["R@5% okno dat"] = recall_hidden(wynik[okno], ukryci, config.Q_GLOWNE)
    m["n_ukrytych okno dat"] = int((h & okno).sum())
    for nazwa, kolumna in (("grupy braków", "grupa_brakow"), ("grupy liczby rekordów", "n_rek")):
        t = oceniane_grupy(recall_w_grupach(wynik, ukryci, pac[kolumna], config.Q_GLOWNE))
        m[f"R@5% {nazwa}"] = float(np.average(t["R"], weights=t["n_ukrytych"])) if len(t) else float("nan")
        m[f"n_ukrytych {nazwa}"] = int(t["n_ukrytych"].sum())
    return m


def przebieg(postep=None) -> tuple:
    """(miary: model × ziarno × układ, predykcje: model × ziarno × pacjent puli, opis wejścia i ustawień)."""
    rekordy = etap2.wczytaj_rekordy()
    przydzial, meta = etap2.wczytaj_przydzial()
    ukryci = etap2.wczytaj_ukrytych()                          # tylko foldy robocze
    uklady = etap2.uklady(rekordy, przydzial)                  # tylko układy robocze
    robocze = sorted(u.fold_oceny for u in uklady)

    pac = tabela_pacjentow(rekordy).set_index(KOL_PACJENT)     # etykieta, n_rek, w_oknie (definicje etapu 2)
    pac["fold"] = przydzial.reindex(pac.index)
    pac["grupa_brakow"] = etap2.wczytaj_grupy_brakow().reindex(pac.index)
    pac = pac[pac["fold"].isin(robocze)]                       # fold testowy zostaje nietknięty
    etykieta = pac["label"]
    kontrole = zestawy_cech(rekordy[rekordy[KOL_PACJENT].isin(pac.index)])
    ziarna = sorted(int(z) for z in ukryci["seed"].unique())

    wiersze, predykcje = [], []
    for uklad in uklady:
        trening_rek, ocena_rek = etap2.wczytaj_uklad(uklad.nazwa)          # po imputacji MICE
        cechy = [c for c in trening_rek.columns if c not in etap2.META]
        X_tr, X_oc = profil(trening_rek, cechy), profil(ocena_rek, cechy)   # mediana na pacjenta
        assert set(pac.loc[X_oc.index, "fold"]) == {uklad.fold_oceny}
        assert uklad.fold_oceny not in set(pac.loc[X_tr.index, "fold"])
        for z in ziarna:
            ukr = set(ukryci.loc[ukryci["seed"] == z, KOL_PACJENT])
            y = etykieta_treningu(X_tr.index, etykieta, ukr)
            pula = pula_oceny(X_oc.index, etykieta, ukr)
            oczekiwani = int(((ukryci["seed"] == z) & (ukryci["fold"] == uklad.fold_oceny)).sum())
            assert int(pula.isin(list(ukr)).sum()) == oczekiwani, "pula nie zawiera wszystkich ukrytych foldu"

            wyniki = {LOSOWY: np.random.default_rng([config.ZIARNO_LOSOWEGO_RANKINGU, z, uklad.fold_oceny])
                      .random(len(pula))}
            for nazwa in ZESTAWY:
                X = kontrole[nazwa]
                wyniki[f"kontrola: {nazwa}"] = regresja().fit(X.loc[y.index], y).predict_proba(X.loc[pula])[:, 1]
            X = kontrole["wzorzec braków"]
            wyniki[BRAKI_HGB] = hgb().fit(X.loc[y.index], y).predict_proba(X.loc[pula])[:, 1]
            wyniki[REGRESJA_38] = regresja().fit(X_tr, y).predict_proba(X_oc.loc[pula])[:, 1]
            pu = PUBagging(ziarno=[config.ZIARNO_PU_BAGGING, z, uklad.fold_oceny]).fit(X_tr, y)
            wyniki[PU_BAGGING_38] = pu.predict_proba(X_oc.loc[pula])[:, 1]

            for nazwa in MODELE:
                w = pd.Series(wyniki[nazwa], index=pula)
                assert np.isfinite(w.to_numpy()).all(), f"{nazwa}: wynik nieskończony albo NaN"
                wiersze.append({"model": nazwa, "ziarno": z, "uklad": uklad.nazwa, **miary(w, ukr, pac)})
                predykcje.append(pd.DataFrame({"model": nazwa, "ziarno": z, "uklad": uklad.nazwa,
                                               KOL_PACJENT: pula.to_numpy(), "wynik": w.to_numpy()}))
        if postep:
            postep(f"    {uklad.nazwa}: trening {len(X_tr):,} pacjentów (widocznych chorych {int(y.sum())}), "
                   f"pula {len(pula):,}, ukrytych {oczekiwani}; ziarna {ziarna} gotowe")

    opis = {
        "przebieg": "pierwszy przebieg bez strojenia (PLAN_MODELOWANIA §14.3)",
        "modele": MODELE,
        "uklady": [u.nazwa for u in uklady],
        "ziarna_ukrywania": ziarna,
        "ustawienia": {"Q": list(config.Q), "Q_GLOWNE": config.Q_GLOWNE,
                       "MIN_UKRYTYCH_W_GRUPIE": config.MIN_UKRYTYCH_W_GRUPIE,
                       "MIN_KOR_W_GRUPIE": config.MIN_KOR_W_GRUPIE,
                       "ZIARNO_LOSOWEGO_RANKINGU": config.ZIARNO_LOSOWEGO_RANKINGU,
                       "ZIARNO_PU_BAGGING": config.ZIARNO_PU_BAGGING,
                       "REGRESJA": config.REGRESJA, "PU_BAGGING": config.PU_BAGGING, "HGB": config.HGB,
                       "profil": "mediana cech pacjenta po imputacji MICE (#30)"},
        "wejscie": {"odcisk_danych_sha256": meta["odcisk_danych_sha256"],
                    "odcisk_przydzialu_sha256": meta["odcisk_przydzialu_sha256"],
                    **{plik: odcisk_pliku(WYNIKI_ETAPU_2 / plik) for plik in
                       ("ukryci_pacjenci.csv", "grupy_brakow_pacjenci.csv", "imputacja_38.json")}},
        "liczebnosci": {"pacjenci_foldow_roboczych": int(len(pac)), "chorzy": int(etykieta.sum()),
                        "KOR": int((etykieta == 0).sum())},
        "wersje": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                   "pandas": pd.__version__, "numpy": np.__version__},
    }
    return pd.DataFrame(wiersze), pd.concat(predykcje, ignore_index=True), opis


def wyniki_ziaren(m: pd.DataFrame) -> pd.DataFrame:
    """Jeden wiersz na model × ziarno: foldy robocze połączone (PLAN §13.3), AUC jako średnia foldów."""
    wiersze = []
    for (model, z), g in m.groupby(["model", "ziarno"], sort=False):
        w = {"model": model, "ziarno": z, **{kol: polacz(g[kol], g[n]) for kol, n in MIARY}, "AUC": g["AUC"].mean()}
        for kol, n in MIARY[3:]:
            w[f"pokrycie {kol[5:]}"] = g[n].sum() / g["n_ukrytych"].sum()   # część ukrytych objęta oceną
        wiersze.append(w)
    return pd.DataFrame(wiersze)


def podsumuj(z: pd.DataFrame) -> pd.DataFrame:
    """Średnia z ziaren; dla R@5% także najmniejsza i największa wartość ziarna."""
    kolumny = [k for k, _ in MIARY] + ["AUC"] + [k for k in z.columns if k.startswith("pokrycie")]
    s = z.groupby("model", sort=False)[kolumny].mean()
    s.insert(1, "R@5% min", z.groupby("model", sort=False)["R@5%"].min())
    s.insert(2, "R@5% max", z.groupby("model", sort=False)["R@5%"].max())
    return s


def przewaga(z: pd.DataFrame, kontrola: str, modele=(REGRESJA_38, PU_BAGGING_38)) -> pd.DataFrame:
    """Różnica model − kontrola w tym samym ziarnie (te same pule i ukryci): średnia i zakres z ziaren."""
    kolumny = ["R@5%", "R@5% okno dat", "R@5% grupy braków", "R@5% grupy liczby rekordów"]
    t = z.set_index(["model", "ziarno"])[kolumny]
    wiersze = []
    for model in modele:
        d = t.loc[model] - t.loc[kontrola]
        for kol in kolumny:
            wiersze.append({"model": model, "miara": kol, "średnio": d[kol].mean(),
                            "najmniej": d[kol].min(), "najwięcej": d[kol].max()})
    return pd.DataFrame(wiersze).set_index(["model", "miara"])


def zapisz(m: pd.DataFrame, predykcje: pd.DataFrame, opis: dict, katalog=config.WYNIKI) -> None:
    """Miary i podsumowania (bez identyfikatorów pacjentów), predykcje dla pacjentów i opis przebiegu.
    Katalog jest poza gitem; pliki nie mają znaczników czasu, więc drugie uruchomienie daje identyczne."""
    katalog.mkdir(parents=True, exist_ok=True)
    z = wyniki_ziaren(m)
    m.to_csv(katalog / "miary_przebiegow.csv", index=False)
    z.to_csv(katalog / "wyniki_ziaren.csv", index=False)
    podsumuj(z).to_csv(katalog / "podsumowanie.csv")
    predykcje.to_parquet(katalog / "predykcje.parquet", index=False)
    (katalog / "opis_przebiegu.json").write_text(json.dumps(opis, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
