"""
#41 Nazwy badań (`examination_type`) w KOR i NEURO.

Liczy REKORDY i pacjentów (nazwa powtórzona w jednym rekordzie liczy się raz), na danych surowych.
Synonimy scala słownik sprawdzony ręcznie: slownik_nazw_badan.csv (nazwa -> badanie + materiał,
krew i mocz osobno, oraz które z 38 cech daje dane badanie).

Wyniki:
  results/issue41_nazwy.csv     nazwa x grupa: rekordy, pacjenci, % rekordów grupy, lata
  results/issue41_badania.csv   to samo po scaleniu synonimów (badanie + materiał)
  results/issue41_badania_wg_roku.csv  badanie x grupa x rok: liczba rekordów
  results/issue41_nazwy_badan.json  wnioski

Uruchomienie: python 1-data-preparation/kontrole/issue41_nazwy_badan.py
"""

import ast
from pathlib import Path

import pandas as pd

from wspolne import KOHORTY, WYNIKI, surowe, zapisz

SLOWNIK = Path(__file__).resolve().parent / "slownik_nazw_badan.csv"

# 1. rekord -> zbiór nazw zleconych badań
wiersze, rekordy, cechy = [], {}, {}
for k in KOHORTY:
    d = surowe(k).drop_duplicates("custom_id")
    rekordy[k] = d
    for cid, pid, data, v in d[["custom_id", "patient_id", "examination_date", "examination_type"]].itertuples(index=False):
        for nazwa in set(ast.literal_eval(v)["values"]) if isinstance(v, str) else ():
            wiersze.append((k, cid, pid, int(str(data)[:4]), nazwa))
t = pd.DataFrame(wiersze, columns=["grupa", "custom_id", "patient_id", "rok", "nazwa"])

slownik = pd.read_csv(SLOWNIK).fillna("")
brak = sorted(set(t["nazwa"]) - set(slownik["nazwa"]))
assert not brak, f"nazwy spoza słownika: {brak}"
slownik["badanie_material"] = slownik["badanie"] + " (" + slownik["material"] + ")"
t = t.merge(slownik[["nazwa", "badanie_material"]], on="nazwa")


def zestaw(kol: str) -> pd.DataFrame:
    """kol x grupa: rekordy, pacjenci, % rekordów grupy, lata (rekord liczony raz)."""
    u = t.drop_duplicates(["grupa", "custom_id", kol])
    g = u.groupby([kol, "grupa"]).agg(rekordy=("custom_id", "size"), pacjenci=("patient_id", "nunique"),
                                       od=("rok", "min"), do=("rok", "max")).reset_index()
    g["proc_rekordow_grupy"] = (100 * g["rekordy"] / g["grupa"].map({k: len(rekordy[k]) for k in KOHORTY})).round(2)
    w = g.pivot(index=kol, columns="grupa", values=["rekordy", "pacjenci", "proc_rekordow_grupy", "od", "do"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    return w.fillna({c: 0 for c in w.columns if c.startswith(("rekordy", "pacjenci", "proc"))})


nazwy, badania = zestaw("nazwa"), zestaw("badanie_material")
WYNIKI.mkdir(exist_ok=True)
nazwy.to_csv(WYNIKI / "issue41_nazwy.csv")
badania.to_csv(WYNIKI / "issue41_badania.csv")
(t.drop_duplicates(["grupa", "custom_id", "badanie_material"])
  .pivot_table(index=["badanie_material", "grupa"], columns="rok", values="custom_id", aggfunc="size", fill_value=0)
  .to_csv(WYNIKI / "issue41_badania_wg_roku.csv"))


def tylko_w(tab: pd.DataFrame, k: str) -> dict:
    inna = "neuro" if k == "kor" else "kor"
    s = tab[(tab[f"rekordy_{k}"] > 0) & (tab[f"rekordy_{inna}"] == 0)]
    return {n: f"{int(r[f'rekordy_{k}'])} rek., {int(r[f'od_{k}'])}–{int(r[f'do_{k}'])}" for n, r in s.iterrows()}


# 2. warianty nazw tego samego badania: w jakich grupach i latach występuje każdy wariant
warianty = {}
for b, g in slownik.groupby("badanie_material"):
    if len(g) > 1:
        warianty[b] = {n: {k: (f"{int(nazwy.loc[n, f'rekordy_{k}'])} rek., {int(nazwy.loc[n, f'od_{k}'])}–"
                               f"{int(nazwy.loc[n, f'do_{k}'])}" if nazwy.loc[n, f"rekordy_{k}"] > 0 else "-")
                           for k in KOHORTY} for n in g["nazwa"] if n in nazwy.index}

# 3. czy słownik dobrze łączy nazwy z cechami: rekordy z nazwą vs bez nazwy, w których zmierzono cechę
pokrycie = {}
for _, r in slownik[slownik["cechy_modelu"] != ""].drop_duplicates("badanie_material").iterrows():
    cech = r["cechy_modelu"].split(";")
    nazwy_b = set(slownik.loc[slownik["badanie_material"] == r["badanie_material"], "nazwa"])
    wynik = {}
    for k in KOHORTY:
        d = rekordy[k]
        ma = d["custom_id"].isin(t.loc[(t["grupa"] == k) & t["nazwa"].isin(nazwy_b), "custom_id"])
        zmierzona = d[cech].notna().any(axis=1)
        wynik[k] = {"z_nazwa": round(100 * zmierzona[ma].mean(), 1), "bez_nazwy": round(100 * zmierzona[~ma].mean(), 1)}
    pokrycie[r["badanie_material"]] = wynik

print(f"Nazw: {len(nazwy)} -> po scaleniu synonimów badań: {len(badania)}")
for k in KOHORTY:
    print(f"\nTylko w {k.upper()}: nazw {len(tylko_w(nazwy, k))}, badań po scaleniu {len(tylko_w(badania, k))}:")
    for n, opis in tylko_w(badania, k).items():
        print(f"   {n}: {opis}")
print("\nWarianty nazw tego samego badania (grupa: rekordy, lata):")
for b, w in warianty.items():
    print(f"  {b}")
    for n, x in w.items():
        print(f"     {n:50s} KOR {x['kor']:>22s} | NEURO {x['neuro']}")
print("\nRekordy z pomiarem cechy [%]: z nazwą badania / bez niej (sprawdzenie słownika):")
for b, w in pokrycie.items():
    print(f"  {b:40s} KOR {w['kor']['z_nazwa']:5.1f} / {w['kor']['bez_nazwy']:5.1f}   "
          f"NEURO {w['neuro']['z_nazwa']:5.1f} / {w['neuro']['bez_nazwy']:5.1f}")

zapisz("issue41_nazwy_badan", {
    "dane": "dane surowe (data/raw), wszystkie rekordy; rekord liczony raz na nazwę",
    "liczba_nazw": len(nazwy), "liczba_badan_po_scaleniu": len(badania),
    "tylko_kor": {"nazwy": tylko_w(nazwy, "kor"), "badania": tylko_w(badania, "kor")},
    "tylko_neuro": {"nazwy": tylko_w(nazwy, "neuro"), "badania": tylko_w(badania, "neuro")},
    "warianty_nazw": warianty,
    "pokrycie_cech_proc": pokrycie,
})
