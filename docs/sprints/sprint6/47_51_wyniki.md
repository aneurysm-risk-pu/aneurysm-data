# Zadania #47–#51: wyniki (02.12.2026)

Zadania zrobił Łukasz (zapisany jako współwykonawca). Do weryfikacji: Dominika. Praca jest na gałęzi `sprint6-dm-lk`, która wychodzi z gałęzi Adriana `26_11_Meredyk4`, bo #47 korzysta z jego funkcji foldów (#38).

Wszystkie liczby dotyczą obecnego wejścia `data/processed/aneurysm_sgkf_input.csv` (stary preprocessing) i foldów roboczych 0–3. Fold 4 nie wchodzi do żadnej liczby. Po decyzjach w #53 (nowy preprocessing) wszystko trzeba przeliczyć tymi samymi skryptami.

| Zadanie | Co powstało | Uruchomienie |
|---|---|---|
| #47 | kontrola układu foldów w imputacji, test „fold 4 nie wpływa na układy robocze”, foldy po imputacji (robocze i końcowy) | `python 3-sgkf-split/sgkf/aneurysm_sgkf_mice_pipeline.py --zapisz` (i `--test-koncowy`) |
| #48 | odpowiedź dla prowadzącego, ocena imputacji powtórzona na foldach 0–3 | `docs/sprints/sprint6/48_testy_ks_kl.md`, `python 3-sgkf-split/sgkf/ocena_imputacji.py` |
| #49 | tabela różnic w brakach, 4 zestawy cech z miarą skrótu | `python 4-pu-setup/braki_kor_neuro.py` |
| #50 | przypisanie pacjentów do grup wzorca braków, lista grup mieszanych | `python 4-pu-setup/grupy_brakow.py` |
| #51 | potwierdzenie w kodzie, krok standaryzacji dla modeli z testami | `3-sgkf-split/sgkf/standaryzacja.py` |

Testy: `python 3-sgkf-split/sgkf/tests/test_podzial.py` (18/18) i `python 3-sgkf-split/sgkf/tests/test_imputacja_standaryzacja.py` (7/7).

---

## #47: imputacja w nowym układzie foldów

**Stan wyjściowy.** Kod trybu roboczego (foldy 0–3) i układu końcowego (`--test-koncowy`: trening na 0–3, ocena na 4) jest już na gałęzi Adriana. Dodano:

- **poprawkę błędu w `ukrywanie.py`** (wiersz 143: `oczekiwana` zamiast `oczekiwane`). Bez niej odczyt zamrożonych list ukrytych kończył się błędem `NameError`. Po poprawce lista weryfikuje się poprawnie;
- **kontrolę w pętli imputacji** (`sprawdz_uklad_foldu`). Dla każdego układu sprawdza, z których foldów pochodzą pacjenci treningu i oceny. W układzie roboczym fold 4 nie może trafić ani do treningu, ani do oceny. Przebieg przerywa się, jeśli warunek nie jest spełniony;
- **test na danych syntetycznych**. Dowolna zmiana danych foldu 4 (wartości i braki) nie zmienia zaimputowanych układów roboczych, czyli imputer foldu 4 nie widzi.

Test wykazał też drobną rzecz. Dwa przebiegi na tych samych danych różnią się o około 1e-14, bo ExtraTrees z `n_jobs=-1` sumuje drzewa w zmiennej kolejności. Odcisk wyniku (`odcisk_wyniku`) zaokrągla do 6 miejsc, więc to go nie dotyczy.

**Przebieg na prawdziwych danych (02.12, Python 3.9.6, sklearn 1.6.1), parametry MICE jak w etapie 2:**

| Układ | trening | ocena | rekordy treningu / oceny | komórki uzupełnione w części oceny: KOR / NEURO | czas |
|---|---|---|---|---|---|
| roboczy 0 | foldy 1–3 | fold 0 | 46 831 / 15 609 | 12,2% / 26,0% | 2,2 min |
| roboczy 1 | foldy 0, 2, 3 | fold 1 | 46 830 / 15 610 | 12,4% / 24,1% | 2,2 min |
| roboczy 2 | foldy 0, 1, 3 | fold 2 | 46 830 / 15 610 | 12,3% / 27,3% | 2,1 min |
| roboczy 3 | foldy 0–2 | fold 3 | 46 829 / 15 611 | 12,2% / 26,9% | 2,1 min |
| końcowy | foldy 0–3 | fold 4 | 62 440 / 15 612 | 12,3% / 25,9% | 3,0 min |

Wszystkie kontrole przeszły: brak wspólnych pacjentów, w układach roboczych fold 4 nie występuje ani w treningu, ani w ocenie, po imputacji nie ma braków ani wartości ujemnych.

Wyniki:
- foldy po imputacji: `results/foldy_imputowane_38_robocze/` i `results/foldy_imputowane_final_test/` (parquet, poza gitem),
- opis przebiegu: `results/przebieg_imputacji_38.json` i `results/przebieg_imputacji_final_test.json` (dane, przydział, parametry, wersje, odcisk każdego układu).

Stary katalog `foldy_imputowane_38/` (pięć foldów po kolei testowych, imputer widział fold 4) jest nieaktualny.

Układ końcowy jest policzony, ale **nie należy go otwierać przed oceną końcową**. Fold 4 to część testowa.

---

## #49: różnice w brakach między KOR i NEURO

Tabela dla 36 badań: `4-pu-setup/results/braki_kor_neuro.csv`. Foldy 0–3 to 31 281 pacjentów KOR i 1 459 NEURO. Różnica liczona jest w punktach procentowych braków (NEURO minus KOR), w trzech ujęciach: na rekordach, na pacjentach („badania nie wykonano ani razu”) oraz na rekordach ze wspólnego okna dat obu grup (2019-12-29 – 2021-12-26).

| Blok badań | braki KOR | braki NEURO | różnica (rekordy) | różnica (wspólne okno dat) | różnica (pacjenci) |
|---|---|---|---|---|---|
| rozmaz rozszerzony (NEUT, NRBC, IG) | 2,5% | 48,0% | **+45,5 pp** | +12,3 pp | +30,6 pp |
| CRP | 18,6% | 48,3% | **+29,7 pp** | **+29,6 pp** | +11,7 pp |
| eGFR (MDRD, CKD) | 17,2% | 42,6% | **+25,4 pp** | +2,0 pp | +7,7 pp |
| morfologia | 2,5% | 12,6% | +10,1 pp | +12,3 pp | +0,4 pp |
| rozmaz podstawowy | 2,9% | 12,3% | +9,4 pp | +11,9 pp | +0,1 pp |
| KREA | 17,6% | 26,8% | +9,3 pp | +3,2 pp | −9,6 pp |
| elektrolity | 15,4% | 22,3% | +6,9 pp | +10,6 pp | −9,5 pp |
| GLU | 49,9% | 55,3% | +5,4 pp | +7,0 pp | −12,6 pp |
| koagulologia | 48,4% | 53,7% | +5,3 pp | +17,0 pp | −22,7 pp |

Różnice są stabilne między foldami: rozrzut między foldami 0–3 wynosi kilka pp (kolumny `roznica_min_fold_pp` i `roznica_max_fold_pp`). Próg 20 pp z treści zadania przekracza 9 cech: NRBC, %NRBC, NEUT, %NEUT, CRP, eGFRCKD, eGFR-MDRD, IG i %IG.

**Co z tego wynika:**

1. **Duża część różnicy wynika z okresu, a nie z grupy.** W NEURO z lat przed 2020 rok 27% rekordów ma morfologię, ale nie ma rozmazu rozszerzonego. W KOR (2019–2021) i w NEURO od 2020 takich rekordów nie ma wcale (0%). Brak NEUT, NRBC i IG przy wykonanej morfologii jest więc pewnym znakiem „NEURO sprzed 2020”. We wspólnym oknie dat różnica spada z 45 do 12 pp. Podobnie eGFR: 25 pp ogółem, ale tylko 2 pp we wspólnym oknie, czyli starsze rekordy NEURO po prostu nie mają wyliczonego eGFR. To łączy się z #45 (zmiany w czasie).
2. **CRP różni się naprawdę:** 30 pp także we wspólnym oknie.
3. **Na pacjentach obraz się odwraca** dla koagulologii, GLU i elektrolitów. Pacjenci NEURO mają więcej rekordów, więc częściej mają dane badanie choć raz. Wybór reprezentacji pacjenta (#30) zmienia więc, które cechy „różnią się brakami”.
4. **Sam wzorzec braków silnie odróżnia grupy.** Regresja logistyczna na udziale rekordów z wykonanym badaniem (dane pacjenta, foldy 0–3, trening na trzech foldach i ocena na czwartym) daje następujące wyniki:

| Zestaw | cechy | średni odsetek braków | AUC KOR vs NEURO z samych braków |
|---|---|---|---|
| wszystkie 38 | 38 | 14,2% | **0,814** |
| bez cech z różnicą ponad 20 pp | 29 | 15,4% | 0,658 |
| wspólny panel (morfologia, nerki, elektrolity) | 17 | 8,3% | 0,656 |
| sama morfologia | 12 | 3,5% | 0,582 |

**Proponowane zestawy do porównania w modelowaniu:** wszystkie 38, bez cech ponad 20 pp oraz sama morfologia. Wspólny panel daje podobny skrót jak zestaw bez cech ponad 20 pp, a ma mniej cech. Wybór zestawów należy do zespołu (#29, #31).

---

## #50: pacjenci o podobnych brakach

**Reguła.** 36 badań dzielimy na 8 bloków zlecanych razem: morfologia, rozmaz podstawowy, rozmaz rozszerzony, nerki, elektrolity, GLU, CRP i koagulologia. Blok jest „wykonany”, jeśli co najmniej jedna jego cecha była zmierzona w którymkolwiek rekordzie pacjenta. Grupa pacjenta to ciąg 8 zer i jedynek. Reguła nie używa etykiety, więc przypisuje wszystkich 40 924 pacjentów, także z foldu 4 (potrzebne przy ocenie końcowej). Liczebności poniżej obejmują tylko foldy 0–3.

- Grup jest 84. **Mieszanych**, czyli z co najmniej 20 KOR i 20 NEURO, jest **7**.
- W grupach mieszanych jest 1 181 NEURO (81,0%) i 25 863 KOR (82,7%).
- **183 pacjentów NEURO (12,5%) jest w grupach, w których nie ma żadnego KOR.** To głównie osoby bez rozmazu rozszerzonego, czyli rekordy sprzed 2020 (patrz #49). Model rozpozna ich po samym wzorcu braków.

| Grupa | wykonane bloki | KOR | NEURO | mediana rekordów KOR / NEURO |
|---|---|---|---|---|
| 11111111 | wszystkie | 15 598 | 736 | 2 / 3 |
| 11111101 | bez CRP | 605 | 177 | 1 / 2 |
| 11111011 | bez GLU | 3 719 | 138 | 1 / 1,5 |
| 11111110 | bez koagulologii | 3 750 | 46 | 1 / 1 |
| 11111001 | bez GLU i CRP | 255 | 39 | 1 / 1 |
| 11111010 | bez GLU i koagulologii | 1 851 | 24 | 1 / 1 |
| 11110011 | bez elektrolitów i GLU | 85 | 21 | 1 / 2 |

Grupy wyrównują to, **jakie** badania zlecono, ale nie to, **jak często**: NEURO ma w grupach więcej rekordów. Połowa NEURO trafia do jednej grupy „wszystko choć raz”. Pliki: `4-pu-setup/results/grupy_brakow.csv` (grupy) oraz `grupy_brakow_pacjenci.csv` (pacjent → grupa, w tym samym trybie co `pacjent_fold.csv`).

---

## #51: skalowanie i standaryzacja wewnątrz foldu

**Imputacja: potwierdzone w kodzie** (`aneurysm_sgkf_mice_pipeline.py`):
- `dopasuj_fold` dopasowuje `MinMaxScaler` tylko na kompletnych wierszach treningu foldu, a imputer tylko na treningu,
- `prepare_fold` część oceny tylko przelicza (`transform`, nigdy `fit`),
- test `test_skaler_imputacji_dopasowany_na_kompletnych_wierszach_treningu` sprawdza, że zakres skalera to zakres treningu, a nie całych danych.

Po imputacji skaler jest odwracany, więc foldy wychodzą w jednostkach badań. Model, który potrzebuje standaryzacji, musi ją dopasować sam.

**Standaryzacja dla modeli:** `3-sgkf-split/sgkf/standaryzacja.py`.
- `standaryzuj_fold(X_train, X_test)` dopasowuje `StandardScaler` na treningu, a test tylko przelicza.
- `z_standaryzacja(model)` daje Pipeline sklearn, w którym skaler dopasowuje się przy `fit` modelu (np. `z_standaryzacja(LogisticRegression())`).
- Testy sprawdzają, że średnie i odchylenia pochodzą z treningu, że zmiana części testowej nie zmienia skalera ani treningu, że predykcja nie zmienia skalera i że dane z brakami są odrzucane.

Modele drzewiaste standaryzacji nie potrzebują.
