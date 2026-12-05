"""
Ustawienia etapu 3 w jednym miejscu: ścieżki, zasady oceny i parametry pierwszego przebiegu.

Parametry modeli zapisujemy przed uruchomieniem i nie poprawiamy ich po obejrzeniu wyników
(PLAN_MODELOWANIA §14.2). Zmiana parametru oznacza nowy, osobno opisany przebieg.
"""

import os
from pathlib import Path

KATALOG_GLOWNY = Path(__file__).resolve().parents[2]     # katalog repo aneurysm-data
KATALOG_ETAPU = Path(__file__).resolve().parents[1]      # 6-modelowanie-etap3/

# Etapy 1 i 2 są w repo pipeline'u (aneurysm-pu-modeling), więc szukamy go obok tego repo. Inne miejsce
# ustawia zmienna ANEURYSM_PIPELINE. Checkout pipeline'u musi mieć 2-foldy/ (gałąź etap2-foldy albo nowsza).
PIPELINE = Path(os.environ.get("ANEURYSM_PIPELINE", KATALOG_GLOWNY.parent / "aneurysm-pu-modeling")).resolve()
ETAP2 = PIPELINE / "2-foldy"                             # stąd importujemy pakiet etap2 (wejście etapu)
WYNIKI = KATALOG_ETAPU / "results"                       # poza gitem: są tu predykcje dla pacjentów

if not (ETAP2 / "etap2").is_dir():
    raise FileNotFoundError(f"Nie ma pakietu etap2 w {ETAP2}. Ustaw ANEURYSM_PIPELINE na checkout "
                            "aneurysm-pu-modeling z etapem 2 (gałąź etap2-foldy albo nowsza).")

# Ocena (#29, #33).
Q = (0.01, 0.05, 0.10)            # RecallHidden@q liczymy dla tych q
Q_GLOWNE = 0.05                   # miara główna: RecallHidden@5%
MIN_UKRYTYCH_W_GRUPIE = 5         # ocena w grupach: pomijamy grupy z mniejszą liczbą ukrytych w puli
MIN_KOR_W_GRUPIE = 20             # ... i grupy, w których ukrytych nie ma z kim porównać (za mało KOR)

# Losowość: wszystko z ustalonych ziaren, więc drugie uruchomienie daje identyczne pliki.
ZIARNO_LOSOWEGO_RANKINGU = 1000
ZIARNO_PU_BAGGING = 2000

# Pierwszy przebieg (D8, PLAN §14.2–14.3): bez strojenia, ustawienia stałe.
REGRESJA = {"C": 1.0, "max_iter": 1000}          # kara L2, solver lbfgs, bez wag klas
PU_BAGGING = {"liczba_modeli": 50}                 # w każdym modelu |U_b| = |P|; model składowy = REGRESJA
HGB = {"max_iter": 300, "learning_rate": 0.05, "random_state": 0}   # jak w kontrolach Sprintu 6
