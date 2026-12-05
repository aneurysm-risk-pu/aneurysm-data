"""
Drugi przebieg: porównania modeli na tych samych pulach, listach ukrytych i miarach co pierwszy przebieg.

Pytania (README, „Otwarte”):
  1. Czy model drzewiasty (HistGradientBoosting, HGB) wyciąga z wyników badań więcej niż regresja?
  2. Czy wyniki badań dodają coś do samego wzorca braków (ta sama rodzina modelu)?
  3. Czy dodają coś do wszystkich skrótów razem (wiek i płeć, liczba badań, okres badań, wzorzec braków)?
  4. Ile znajduje model na 18 badaniach mierzonych prawie zawsze (morfologia i rozmaz podstawowy: pomiar
     w co najmniej 99% rekordów obu grup)? Takie badania nie niosą skrótu przez braki ani imputację.
Obok: PU Bagging z drzewami, regresja na rangach (odporna na wartości skrajne) i HGB na medianach bez
imputacji (model odniesienia Sprintu 6, braki widzi jako NaN).

Pięć modeli pierwszego przebiegu liczymy ponownie z tymi samymi ziarnami. Dają identyczne wyniki i służą
za punkt odniesienia w porównaniach parami: ten sam układ, to samo ziarno i ta sama pula. Parametry modeli
są te same co w pierwszym przebiegu (config.py), bez strojenia.
"""

import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

import etap2
from etap2.config import BLOKI, DEMOGRAFIA, KOL_PACJENT
from etap2.config import WYNIKI as WYNIKI_ETAPU_2
from etap2.podzial import kolumny_cech, odcisk_pliku, tabela_pacjentow

from . import config
from .kontrolne import zestawy_cech
from .modele import PUBagging, hgb, regresja
from .przebieg import (BRAKI, BRAKI_HGB, LOSOWY, PU_BAGGING_38, REGRESJA_38, etykieta_treningu, miary, podsumuj,
                       pula_oceny, wyniki_ziaren)
from .profil import profil

ZAWSZE_MIERZONE = BLOKI["morfologia"] + BLOKI["rozmaz_podstawowy"]

SKROTY = "kontrola: wszystkie skróty"
SKROTY_HGB = "kontrola: wszystkie skróty (HGB)"
HGB_38 = "HGB (38 cech)"
PU_BAGGING_HGB_38 = "PU Bagging z HGB (38 cech)"
RANGI_38 = "regresja na rangach (38 cech)"
HGB_38_NAN = "HGB (38 cech bez imputacji)"
BRAKI_WYNIKI = "regresja: braki + 38 cech"
BRAKI_WYNIKI_HGB = "HGB: braki + 38 cech"
SKROTY_WYNIKI = "regresja: wszystkie skróty + 36 badań"
SKROTY_WYNIKI_HGB = "HGB: wszystkie skróty + 36 badań"
REGRESJA_18 = "regresja (18 badań zawsze mierzonych)"
HGB_18 = "HGB (18 badań zawsze mierzonych)"


def regresja_na_rangach():
    """Regresja jak w pierwszym przebiegu, ale każda cecha przechodzi najpierw przez swoje kwantyle z treningu
    (rozkład normalny). Wartość skrajna staje się po prostu najwyższą rangą, więc nie przeważa wag."""
    return Pipeline([("rangi", QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=0)),
                     ("model", LogisticRegression(**config.REGRESJA))])


# (nazwa, zestaw cech, budowa modelu z ziarna PU Bagging, opis). Zestaw None = losowy ranking.
MODELE = [
    (LOSOWY, None, None, "losowa liczba z ustalonego ziarna"),
    (BRAKI, "braki", lambda s: regresja(), "regresja jak w pierwszym przebiegu"),
    (BRAKI_HGB, "braki", lambda s: hgb(), "HGB jak w pierwszym przebiegu"),
    (REGRESJA_38, "38 cech", lambda s: regresja(), "regresja jak w pierwszym przebiegu"),
    (PU_BAGGING_38, "38 cech", lambda s: PUBagging(ziarno=s), "PU Bagging jak w pierwszym przebiegu"),
    (SKROTY, "wszystkie skróty", lambda s: regresja(), "regresja"),
    (SKROTY_HGB, "wszystkie skróty", lambda s: hgb(), "HGB"),
    (HGB_38, "38 cech", lambda s: hgb(), "HGB"),
    (PU_BAGGING_HGB_38, "38 cech", lambda s: PUBagging(model_skladowy=hgb(), ziarno=s),
     "PU Bagging: 50 HGB, te same próbki nieoznaczonych co PU Bagging z regresją"),
    (RANGI_38, "38 cech", lambda s: regresja_na_rangach(), "kwantyle z treningu, potem regresja"),
    (HGB_38_NAN, "38 cech bez imputacji", lambda s: hgb(), "HGB, mediany z rekordów przed imputacją"),
    (BRAKI_WYNIKI, "braki + 38 cech", lambda s: regresja(), "regresja"),
    (BRAKI_WYNIKI_HGB, "braki + 38 cech", lambda s: hgb(), "HGB"),
    (SKROTY_WYNIKI, "wszystkie skróty + 36 badań", lambda s: regresja(), "regresja"),
    (SKROTY_WYNIKI_HGB, "wszystkie skróty + 36 badań", lambda s: hgb(), "HGB"),
    (REGRESJA_18, "18 cech", lambda s: regresja(), "regresja"),
    (HGB_18, "18 cech", lambda s: hgb(), "HGB"),
]
NAZWY = [m[0] for m in MODELE]

# (pytanie, model, punkt odniesienia): różnica model − odniesienie w tym samym ziarnie i na tych samych pulach.
PARY = [
    ("model drzewiasty zamiast regresji", HGB_38, REGRESJA_38),
    ("PU Bagging dla drzew", PU_BAGGING_HGB_38, HGB_38),
    ("rangi zamiast wartości (wartości skrajne)", RANGI_38, REGRESJA_38),
    ("wyniki badań ponad wzorzec braków: regresja", BRAKI_WYNIKI, BRAKI),
    ("wyniki badań ponad wzorzec braków: HGB", BRAKI_WYNIKI_HGB, BRAKI_HGB),
    ("mediany bez imputacji ponad wzorzec braków: HGB", HGB_38_NAN, BRAKI_HGB),
    ("wyniki badań ponad wszystkie skróty: regresja", SKROTY_WYNIKI, SKROTY),
    ("wyniki badań ponad wszystkie skróty: HGB", SKROTY_WYNIKI_HGB, SKROTY_HGB),
    ("18 badań bez braków kontra losowy: regresja", REGRESJA_18, LOSOWY),
    ("18 badań bez braków kontra losowy: HGB", HGB_18, LOSOWY),
]
MIARY_PAR = ["R@5%", "R@5% okno dat", "R@5% grupy braków", "R@5% grupy liczby rekordów", "AUC"]


def zbiory_cech(X38: pd.DataFrame, kontrole: dict, surowe38: pd.DataFrame) -> dict:
    """Zestawy cech dla pacjentów z indeksu X38 (trening albo ocena jednego układu), jeden wiersz na pacjenta.

    X38: mediany 38 cech po imputacji (profil pierwszego przebiegu). kontrole: zestawy z kontrolne.py, liczone
    przed imputacją. surowe38: mediany 38 cech przed imputacją (NaN = cechy nigdy nie zmierzono).
    Kolumny wzorca braków dostają przedrostek, bo nazywają się tak samo jak badania.
    """
    idx = X38.index
    braki = kontrole["wzorzec braków"].loc[idx].add_prefix("braki: ")
    skroty = pd.concat([kontrole["wiek i płeć"].loc[idx], kontrole["liczba badań"].loc[idx],
                        kontrole["okres badań"].loc[idx], braki], axis=1)
    badania36 = X38.drop(columns=DEMOGRAFIA)
    return {
        "38 cech": X38,
        "18 cech": X38[ZAWSZE_MIERZONE],
        "38 cech bez imputacji": surowe38.loc[idx, X38.columns],
        "braki": braki,
        "braki + 38 cech": pd.concat([braki, X38], axis=1),
        "wszystkie skróty": skroty,
        "wszystkie skróty + 36 badań": pd.concat([skroty, badania36], axis=1),
    }


def drugi_przebieg(postep=None) -> tuple:
    """(miary: model × ziarno × układ, predykcje: model × ziarno × pacjent puli, opis wejścia i ustawień)."""
    rekordy = etap2.wczytaj_rekordy()
    przydzial, meta = etap2.wczytaj_przydzial()
    ukryci = etap2.wczytaj_ukrytych()                          # tylko foldy robocze
    uklady = etap2.uklady(rekordy, przydzial)                  # tylko układy robocze
    robocze = sorted(u.fold_oceny for u in uklady)

    pac = tabela_pacjentow(rekordy).set_index(KOL_PACJENT)
    pac["fold"] = przydzial.reindex(pac.index)
    pac["grupa_brakow"] = etap2.wczytaj_grupy_brakow().reindex(pac.index)
    pac = pac[pac["fold"].isin(robocze)]                       # fold testowy zostaje nietknięty
    etykieta = pac["label"]
    rekordy_robocze = rekordy[rekordy[KOL_PACJENT].isin(pac.index)]
    kontrole = zestawy_cech(rekordy_robocze)
    surowe38 = profil(rekordy_robocze, kolumny_cech(rekordy_robocze))   # bez dopasowania, więc bez przecieku
    ziarna = sorted(int(z) for z in ukryci["seed"].unique())

    wiersze, predykcje = [], []
    for uklad in uklady:
        trening_rek, ocena_rek = etap2.wczytaj_uklad(uklad.nazwa)          # po imputacji MICE
        cechy = [c for c in trening_rek.columns if c not in etap2.META]
        X_tr, X_oc = profil(trening_rek, cechy), profil(ocena_rek, cechy)
        assert set(pac.loc[X_oc.index, "fold"]) == {uklad.fold_oceny}
        assert uklad.fold_oceny not in set(pac.loc[X_tr.index, "fold"])
        Z_tr, Z_oc = zbiory_cech(X_tr, kontrole, surowe38), zbiory_cech(X_oc, kontrole, surowe38)
        for z in ziarna:
            ukr = set(ukryci.loc[ukryci["seed"] == z, KOL_PACJENT])
            y = etykieta_treningu(X_tr.index, etykieta, ukr)
            pula = pula_oceny(X_oc.index, etykieta, ukr)
            oczekiwani = int(((ukryci["seed"] == z) & (ukryci["fold"] == uklad.fold_oceny)).sum())
            assert int(pula.isin(list(ukr)).sum()) == oczekiwani, "pula nie zawiera wszystkich ukrytych foldu"
            ziarno_pu = [config.ZIARNO_PU_BAGGING, z, uklad.fold_oceny]
            for nazwa, zestaw, budowa, _ in MODELE:
                if zestaw is None:
                    wynik = np.random.default_rng([config.ZIARNO_LOSOWEGO_RANKINGU, z, uklad.fold_oceny]) \
                        .random(len(pula))
                else:
                    model = budowa(ziarno_pu).fit(Z_tr[zestaw].loc[y.index], y)
                    wynik = model.predict_proba(Z_oc[zestaw].loc[pula])[:, 1]
                w = pd.Series(wynik, index=pula)
                assert np.isfinite(w.to_numpy()).all(), f"{nazwa}: wynik nieskończony albo NaN"
                wiersze.append({"model": nazwa, "ziarno": z, "uklad": uklad.nazwa, **miary(w, ukr, pac)})
                predykcje.append(pd.DataFrame({"model": nazwa, "ziarno": z, "uklad": uklad.nazwa,
                                               KOL_PACJENT: pula.to_numpy(), "wynik": w.to_numpy()}))
            if postep:
                postep(f"    {uklad.nazwa}, ziarno {z}: gotowe")
        if postep:
            postep(f"  {uklad.nazwa}: trening {len(X_tr):,} pacjentów (widocznych chorych {int(y.sum())}), "
                   f"pula {len(pula):,}")

    opis = {
        "przebieg": "drugi przebieg: porównania modeli bez strojenia (6-modelowanie-etap3/etap3/porownanie.py)",
        "modele": {nazwa: {"zestaw_cech": zestaw, "model": o} for nazwa, zestaw, _, o in MODELE},
        "zestawy_cech": {
            "38 cech": "mediany 38 cech po imputacji MICE (profil #30)",
            "18 cech": "mediany po imputacji: " + ", ".join(ZAWSZE_MIERZONE),
            "38 cech bez imputacji": "mediany 38 cech z rekordów przed imputacją (NaN = nigdy nie zmierzono)",
            "braki": "udział rekordów z pomiarem każdej z 38 cech, przed imputacją",
            "braki + 38 cech": "oba zestawy obok siebie",
            "wszystkie skróty": "wiek i płeć, liczba rekordów, data pierwszego i ostatniego badania, braki",
            "wszystkie skróty + 36 badań": "skróty i mediany 36 badań po imputacji (bez powtórzenia wieku i płci)",
        },
        "pary": [{"pytanie": p, "model": a, "odniesienie": b} for p, a, b in PARY],
        "uklady": [u.nazwa for u in uklady],
        "ziarna_ukrywania": ziarna,
        "ustawienia": {"Q": list(config.Q), "Q_GLOWNE": config.Q_GLOWNE,
                       "MIN_UKRYTYCH_W_GRUPIE": config.MIN_UKRYTYCH_W_GRUPIE,
                       "MIN_KOR_W_GRUPIE": config.MIN_KOR_W_GRUPIE,
                       "ZIARNO_LOSOWEGO_RANKINGU": config.ZIARNO_LOSOWEGO_RANKINGU,
                       "ZIARNO_PU_BAGGING": config.ZIARNO_PU_BAGGING,
                       "REGRESJA": config.REGRESJA, "PU_BAGGING": config.PU_BAGGING, "HGB": config.HGB,
                       "rangi": {"output_distribution": "normal", "n_quantiles": 1000, "random_state": 0}},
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


def porownania(z: pd.DataFrame, pary=PARY, miary_par=MIARY_PAR) -> pd.DataFrame:
    """Różnica model − odniesienie w każdym ziarnie: średnia, zakres i w ilu ziarnach model jest lepszy.
    Obok rozrzut odniesienia między ziarnami (największe − najmniejsze), do porównania z różnicą."""
    t = z.set_index(["model", "ziarno"])
    wiersze = []
    for pytanie, model, odniesienie in pary:
        for kol in miary_par:
            d = t.loc[model, kol] - t.loc[odniesienie, kol]
            wiersze.append({"pytanie": pytanie, "model": model, "odniesienie": odniesienie, "miara": kol,
                            "model_srednio": t.loc[model, kol].mean(),
                            "odniesienie_srednio": t.loc[odniesienie, kol].mean(),
                            "roznica_srednio": d.mean(), "roznica_min": d.min(), "roznica_max": d.max(),
                            "ziarna_z_przewaga": int((d > 0).sum()), "ziarna": int(d.notna().sum()),
                            "rozrzut_odniesienia": t.loc[odniesienie, kol].max() - t.loc[odniesienie, kol].min()})
    return pd.DataFrame(wiersze)


def zapisz(m: pd.DataFrame, predykcje: pd.DataFrame, opis: dict, katalog=config.WYNIKI / "drugi_przebieg") -> None:
    """Te same pliki co pierwszy przebieg i porownania_parami.csv, w osobnym katalogu poza gitem."""
    katalog.mkdir(parents=True, exist_ok=True)
    z = wyniki_ziaren(m)
    m.to_csv(katalog / "miary_przebiegow.csv", index=False)
    z.to_csv(katalog / "wyniki_ziaren.csv", index=False)
    podsumuj(z).to_csv(katalog / "podsumowanie.csv")
    porownania(z).to_csv(katalog / "porownania_parami.csv", index=False)
    predykcje.to_parquet(katalog / "predykcje.parquet", index=False)
    (katalog / "opis_przebiegu.json").write_text(json.dumps(opis, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
