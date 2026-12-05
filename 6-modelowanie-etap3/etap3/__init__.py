"""
Etap 3: modele PU i ich ocena na zamrożonych wynikach etapów 1 i 2.

    python 6-modelowanie-etap3/uruchom.py       # z katalogu głównego repo

Etap czyta dane wyłącznie przez pakiet etap2 (2-foldy/etap2 w repo aneurysm-pu-modeling), więc nie liczy
własnych foldów ani list ukrytych. Szczegóły: 6-modelowanie-etap3/README.md.
"""

import sys

from .config import ETAP2

if str(ETAP2) not in sys.path:
    sys.path.insert(0, str(ETAP2))
