"""
Drugi przebieg etapu 3 jednym poleceniem, z katalogu głównego repo:

    python 6-modelowanie-etap3/porownaj.py

Porównania modeli bez strojenia (etap3/porownanie.py): model drzewiasty, wyniki badań obok wzorca braków
i obok wszystkich skrótów, 18 badań mierzonych prawie zawsze, PU Bagging z drzewami i regresja na rangach.
Te same układy, listy ukrytych i miary co pierwszy przebieg (uruchom.py). Wyniki trafiają do
6-modelowanie-etap3/results/drugi_przebieg/ (poza gitem), a drugie uruchomienie daje identyczne pliki.
"""

import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Fałszywe ostrzeżenia numpy 2.0 z Apple Accelerate, jak w uruchom.py.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

from etap3 import config  # noqa: E402
from etap3.porownanie import drugi_przebieg, porownania, zapisz  # noqa: E402
from etap3.przebieg import podsumuj, wyniki_ziaren  # noqa: E402


def main() -> None:
    start = time.time()
    print("Etap 3: drugi przebieg (porównania modeli)")
    m, predykcje, opis = drugi_przebieg(postep=print)
    katalog = config.WYNIKI / "drugi_przebieg"
    zapisz(m, predykcje, opis, katalog)
    z = wyniki_ziaren(m)
    s = podsumuj(z)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 60)
    print("\n[1] Średnia z ziaren (R@5% także zakres):")
    kol = ["R@5%", "R@5% min", "R@5% max", "AUC", "R@5% okno dat", "R@5% grupy braków", "R@5% grupy liczby rekordów"]
    print(s[kol].round(3).to_string())
    print("\n[2] Porównania parami (model − odniesienie w tym samym ziarnie):")
    p = porownania(z)
    p = p[p["miara"] != "AUC"].set_index(["pytanie", "miara"])
    print(p[["model_srednio", "odniesienie_srednio", "roznica_srednio", "roznica_min", "roznica_max",
             "ziarna_z_przewaga", "rozrzut_odniesienia"]].round(3).to_string())
    print(f"\nZapisano do {katalog.relative_to(config.KATALOG_GLOWNY)}/ (poza gitem). Czas: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
