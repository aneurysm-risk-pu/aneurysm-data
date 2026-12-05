# #30 Profil pacjenta: wiele badań i jedno badanie

**Zadanie:** wybrać, jak łączymy rekordy pacjenta w jeden profil, i jak kontrolujemy to, że KOR częściej ma tylko jedno badanie.

**Stan 05.12.2026:** propozycja wdrożona w etapie 3 (`6-modelowanie-etap3/`) i sprawdzona na nowych danych (`rekordy.csv` po etapie 1, foldy robocze 0–3). Tabelę reguł policzyliśmy ponownie na tym wejściu.

## Propozycja

1. **Profil = mediana każdej cechy z rekordów pacjenta po imputacji.** Najpierw etap 2 imputuje MICE pojedyncze rekordy (#47, dopasowanie tylko na treningu układu), potem bierzemy medianę na pacjenta (`etap3/profil.py`). Tak samo zapisuje to plan (D4). Mediana z surowych rekordów, z brakami jako brakami, zostaje wariantem dla modeli drzewiastych (drugi przebieg etapu 3).
2. **Liczbę badań kontrolujemy na trzy sposoby:**
   - model kontrolny „liczba badań” (#31): sama liczba rekordów daje 25% ukrytych w górnych 5% (losowo 5%);
   - ocena w grupach liczby badań: ukrytych porównujemy tylko z KOR z tą samą liczbą rekordów (1, 2 albo 3). Pacjenci z 4 i więcej rekordami to sami chorzy (22,6% chorych), więc w tej ocenie wypadają: nie ma z kim ich porównać;
   - analiza wrażliwości: profil tylko z pierwszego badania (wyniki niżej).

## Dlaczego mediana

Powtórzyliśmy analizę z `4-pu-setup/etap0_agregacja.py` na nowym wejściu: wartości przed imputacją, tylko KOR z więcej niż jednym rekordem (12 034 pacjentów). Mierzymy, czy reguła „przemyca” liczbę badań, czyli |rho| Spearmana między liczbą rekordów a wartością cechy. Skrypt: `6-modelowanie-etap3/objasnienia/skrypty/agregacja_nowe_dane.py`.

| Reguła | mediana \|rho\| | cechy z \|rho\| > 0,2 | cechy z \|rho\| > 0,1 | pacjenci z K poza 1,5–9 |
|---|---:|---:|---:|---:|
| **mediana** | **0,061** | **2** | **12** | **6** |
| średnia | 0,093 | 4 | 18 | 5 |
| maksimum | 0,126 | 6 | 22 | 40 |
| ostatnia wartość | 0,079 | 1 | 12 | 22 |
| pierwsze badanie | 0,069 | 2 | 14 | 15 |

Wnioski są takie same jak na starych danych (`aneurysm_sgkf_input.csv`):
- maksimum wyraźnie przemyca liczbę badań: im więcej pomiarów, tym wyższe maksimum;
- ostatnia wartość i pierwsze badanie przemycają ją podobnie mało jak mediana, ale opierają się na jednym pomiarze i przepuszczają więcej wartości skrajnych;
- mediana jest najbezpieczniejsza.

Różnice są mniejsze niż wcześniej, bo limit historii z etapu 1 zostawia KOR najwyżej 3 rekordy.

## Analiza wrażliwości: pierwsze badanie zamiast mediany

Pierwszy przebieg etapu 3 z profilem „pierwsze badanie” (te same układy, listy ukrytych i pule). RecallHidden@5%, średnia z 5 ziaren, w nawiasie zakres różnicy między ziarnami. Skrypt: `objasnienia/skrypty/pierwsze_badanie.py`.

| Model | cała pula | okno dat | grupy braków | grupy liczby badań |
|---|---|---|---|---|
| regresja, mediana | 37,7% | 10,2% | 32,0% | 41,5% |
| regresja, pierwsze badanie | 43,5% (+4,6 do +6,7) | 6,5% (−9,4 do +5,4) | 39,2% | 45,2% |
| PU Bagging, mediana | 39,3% | 10,0% | 33,6% | 43,9% |
| PU Bagging, pierwsze badanie | 45,6% (+3,6 do +8,4) | 8,0% (−7,9 do +6,9) | 39,4% | 46,0% |

Pierwsze badanie daje więcej na całej puli i w grupach, ale nie w oknie dat. Najprostsze wyjaśnienie: pierwsze badanie chorego jest starsze niż mediana jego badań, więc mocniej niesie ślad lat (zob. #31, okres badań). Zysk to raczej skrót okresu niż sygnał choroby. **Zostajemy przy medianie.**

Uwaga: „pierwsze” znaczy pierwsze z rekordów, które zostały po limicie historii (zostają najnowsze). To nie jest badanie sprzed rozpoznania.

## Na co uważać

- **Jedno badanie ma 61% pacjentów KOR i 38% chorych.** Profil z jednego badania jest bardziej rozrzucony niż mediana z kilku, a model może to wykorzystać nawet bez kolumny „liczba badań”. Dlatego wynik pokazujemy też w grupach liczby badań.
- **Limit historii sam tworzy skrót.** Etap 1 liczy limit osobno w grupach (KOR 3, chorzy 7 rekordów), więc każdy pacjent z 4+ rekordami to chory. Wspólny limit 7 usunąłby 3,0% rekordów KOR i 23,4% NEURO (`1-preprocessing/README.md` w `aneurysm-pu-modeling`). **Do przegadania z zespołem:** decyzja zapadła w etapie 1, a jej koszt widać dopiero w modelowaniu.
- **Mediana miesza okresy.** Historia chorego może obejmować lata, także po leczeniu, a limit zostawia rekordy najnowsze. Bez daty rozpoznania (#34) nie wybierzemy badań „sprzed rozpoznania”.

## Do sprawdzenia po zadaniach zespołu

- #59 (Adrian, dawniej #40): czy udział pacjentów z jednym badaniem jest podobny w każdym foldzie.
- #34: czy właściciel danych poda daty rozpoznania. Jeśli tak, wracamy do wyboru badań wchodzących do profilu.
