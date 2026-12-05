"""Tabele do README (markdown) i do strony HTML z wyników drugiego przebiegu. Liczby z przecinkiem."""
import sys
from pathlib import Path
ETAP = Path(__file__).resolve().parents[2]   # 6-modelowanie-etap3/
import pandas as pd
KAT = f"{ETAP}/results/drugi_przebieg"
SCR = f"{ETAP}/objasnienia/skrypty/wyniki"
s = pd.read_csv(f"{KAT}/podsumowanie.csv", index_col=0)

def pr(x, n=1):
    return f"{100 * x:.{n}f}".replace(".", ",").replace("-", "−")

def auc(x):
    return f"{x:.2f}".replace(".", ",")

GRUPY = [
    ("Punkt odniesienia", ["losowy ranking"]),
    ("Kontrole (bez wyników badań)", ["kontrola: wzorzec braków", "kontrola: wzorzec braków (HGB)",
                                      "kontrola: wszystkie skróty", "kontrola: wszystkie skróty (HGB)"]),
    ("Same wyniki badań", ["regresja logistyczna (38 cech)", "PU Bagging (38 cech)", "regresja na rangach (38 cech)",
                           "HGB (38 cech)", "PU Bagging z HGB (38 cech)", "regresja (18 badań zawsze mierzonych)",
                           "HGB (18 badań zawsze mierzonych)"]),
    ("Wyniki badań razem ze skrótami", ["HGB (38 cech bez imputacji)", "regresja: braki + 38 cech", "HGB: braki + 38 cech",
                                        "regresja: wszystkie skróty + 36 badań", "HGB: wszystkie skróty + 36 badań"]),
]
print("| Model | R@5% cała pula (zakres ziaren) | AUC | R@5% okno dat | R@5% grupy braków | R@5% grupy liczby rekordów |")
print("|---|---:|---:|---:|---:|---:|")
for tytul, modele in GRUPY:
    print(f"| **{tytul}** | | | | | |")
    for m in modele:
        r = s.loc[m]
        print(f"| {m} | {pr(r['R@5%'])} ({pr(r['R@5% min'])}–{pr(r['R@5% max'])}) | {auc(r['AUC'])} | {pr(r['R@5% okno dat'])} | "
              f"{pr(r['R@5% grupy braków'])} | {pr(r['R@5% grupy liczby rekordów'])} |")

print("\n--- HTML wiersze ---")
for tytul, modele in GRUPY:
    print(f'  <tr class="sekcja"><td colspan="7">{tytul}</td></tr>')
    for m in modele:
        r = s.loc[m]
        klasa = "odn" if m == "losowy ranking" else ("" if m.startswith("kontrola") else "model")
        typ = "r" if m == "losowy ranking" else ("k" if m.startswith("kontrola") else "")
        szer = min(100, 100 * r["R@5%"])
        print(f'  <tr class="{klasa}"><td>{m}</td><td class="l">{pr(r["R@5%"])} <span class="zakres">({pr(r["R@5% min"])}–{pr(r["R@5% max"])})</span></td>'
              f'<td><div class="pasek"><span class="{typ}" style="width:{szer:.1f}%"></span><i style="left:5%"></i></div></td>'
              f'<td class="l">{auc(r["AUC"])}</td><td class="l">{pr(r["R@5% okno dat"])}</td><td class="l">{pr(r["R@5% grupy braków"])}</td>'
              f'<td class="l">{pr(r["R@5% grupy liczby rekordów"])}</td></tr>')

try:
    b = pd.read_csv(f"{SCR}/pary_bootstrap.csv")
    p = pd.read_csv(f"{KAT}/porownania_parami.csv")
except FileNotFoundError:
    sys.exit(0)
print("\n--- Pary (markdown) ---")
oceny = ["cała pula", "grupy braków", "grupy liczby rekordów", "okno dat"]
miara = {"cała pula": "R@5%", "grupy braków": "R@5% grupy braków", "grupy liczby rekordów": "R@5% grupy liczby rekordów",
         "okno dat": "R@5% okno dat"}
print("| Pytanie | " + " | ".join(oceny) + " |")
print("|---|" + "---:|" * len(oceny))
for pyt in b.pytanie.unique():
    kom = []
    for o in oceny:
        x = b[(b.pytanie == pyt) & (b.ocena == o)].iloc[0]
        y = p[(p.pytanie == pyt) & (p.miara == miara[o])].iloc[0]
        kom.append(f"{pr(y['roznica_srednio'])} [{pr(x['od'])}; {pr(x['do'])}] {int(y['ziarna_z_przewaga'])}/5")
    print(f"| {pyt} | " + " | ".join(kom) + " |")
