"""
Etap 3 jednym poleceniem, z katalogu głównego repo:

    python 6-modelowanie-etap3/uruchom.py

Pierwszy przebieg bez strojenia: losowy ranking, kontrole (wiek i płeć, liczba badań, okres badań, wzorzec
braków), regresja logistyczna i PU Bagging, w 4 układach roboczych × 5 list ukrytych. Czyta tylko wyniki
etapów 1 i 2 (przez pakiet etap2); fold testowy nie jest używany. Wyniki trafiają do 6-modelowanie-etap3/results/
(poza gitem), a drugie uruchomienie daje identyczne pliki. Kroki, miary i decyzje: 6-modelowanie-etap3/README.md.
"""

import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

# numpy 2.0 z Apple Accelerate (macOS) zgłasza fałszywe ostrzeżenia „… encountered in matmul” nawet przy
# mnożeniu zwykłych liczb, a wynik jest poprawny. Regresja daje ten sam ranking co solver liblinear, który
# z tego mnożenia nie korzysta (Spearman 0,9997). Wyciszamy tylko te komunikaty; skończoność wyników
# sprawdza przebieg.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

from etap3 import config  # noqa: E402
from etap3.przebieg import BRAKI, przebieg, przewaga, podsumuj, wyniki_ziaren, zapisz  # noqa: E402


def main() -> None:
    start = time.time()
    print("Etap 3: pierwszy przebieg (kontrole, regresja logistyczna, PU Bagging)")
    m, predykcje, opis = przebieg(postep=print)
    zapisz(m, predykcje, opis)
    z = wyniki_ziaren(m)
    s = podsumuj(z)
    licz = opis["liczebnosci"]
    print(f"\nFoldy robocze: {licz['pacjenci_foldow_roboczych']:,} pacjentów, {licz['chorzy']:,} chorych; "
          f"{len(opis['uklady'])} układy × {len(opis['ziarna_ukrywania'])} list ukrytych = "
          f"{len(m) // len(opis['modele'])} przebiegów na model")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n[1] Cała pula (wynik ziarna = foldy połączone; średnia z ziaren, dla R@5% także zakres):")
    print(s[["R@5%", "R@5% min", "R@5% max", "R@1%", "R@10%", "AUC"]].round(3).to_string())
    print("\n[2] R@5% bez części skrótów (pokrycie = jaka część ukrytych wchodzi do tej oceny):")
    kol = ["R@5% okno dat", "pokrycie okno dat", "R@5% grupy braków", "pokrycie grupy braków",
           "R@5% grupy liczby rekordów", "pokrycie grupy liczby rekordów"]
    print(s[kol].round(3).to_string())
    print("\n[3] Przewaga nad kontrolą „wzorzec braków” tej samej rodziny (regresja), te same pule i ziarna:")
    print(przewaga(z, BRAKI).round(3).to_string())
    print(f"\nZapisano do {config.WYNIKI.relative_to(config.KATALOG_GLOWNY)}/ (poza gitem). "
          f"Czas: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
