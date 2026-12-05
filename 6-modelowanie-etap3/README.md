# Etap 3: modelowanie

Pierwszy przebieg bez strojenia na zamrożonych wynikach etapów 1 i 2:
- losowy ranking,
- cztery kontrole skrótów,
- regresja logistyczna,
- PU Bagging.

Drugi przebieg (`porownaj.py`) porównuje na tych samych pulach 12 kolejnych modeli: model drzewiasty, wyniki badań obok wzorca braków i obok wszystkich skrótów, 18 badań mierzonych prawie zawsze, regresję na rangach i PU Bagging z drzewami.

Skąd pochodzą części kodu:
- **Ocena, profil pacjenta i kontrole** pochodzą z `5-modelowanie/` (gałąź `pu-modeling-sprint6-lk`, [50af72c][sprint6]), zadania [#29]–[#33]. Zadanie przeniesienia to [#55].
- **Dane, foldy, listy ukrytych, imputacja i grupy braków** pochodzą wyłącznie z etapu 2 (pakiet `etap2`) w repo pipeline'u `aneurysm-pu-modeling`. Ten etap nie liczy własnych foldów ani list.

> **Stan 05.12.2026: wersja robocza.** Wyniki etapów 1 i 2 mogą się jeszcze zmienić: weryfikacja etapu 2 oraz [#59] (liczba foldów i odsetek ukrytych). Wtedy wystarczy uruchomić ponownie etap 1, etap 2 i ten etap.

## Uruchomienie

Z katalogu głównego tego repo, Python 3.9 i biblioteki z `requirements.txt` pipeline'u (etap nie dodaje nowych):

```bash
python 6-modelowanie-etap3/uruchom.py
python 6-modelowanie-etap3/porownaj.py
python 6-modelowanie-etap3/tests/test_ocena.py
python 6-modelowanie-etap3/tests/test_przebieg.py
python 6-modelowanie-etap3/tests/test_porownanie.py
```

- **Wejście z repo pipeline'u.** Etapy 1 i 2 są w `aneurysm-pu-modeling`. Etap szuka go obok tego repo (`../aneurysm-pu-modeling`), a inne miejsce ustawia zmienna `ANEURYSM_PIPELINE`. Checkout pipeline'u musi mieć `2-foldy/` (gałąź `etap2-foldy` albo nowsza) i policzone `data/interim/` oraz `data/processed/`.
- Cały przebieg trwa 21 s i zajmuje ok. 0,9 GB pamięci na Apple M5 (10 rdzeni, 16 GB). Najcięższa jest imputacja w etapie 2 (ok. 7 min); ten etap czyta jej gotowe pliki.
- Drugie uruchomienie daje identyczne pliki (sprawdzone sumami SHA-256).
- Drugi przebieg (`porownaj.py`, 17 modeli × 20 przebiegów) trwa ok. 18 min i zajmuje ok. 1,1 GB. Prawie cały czas zabiera PU Bagging z HGB (50 modeli w każdym przebiegu). Powtórka też daje identyczne pliki.
- Fold testowy nie jest używany. `etap2` wydaje tylko układy robocze i listy ukrytych z foldów roboczych.
- numpy 2.0 z Apple Accelerate zgłasza fałszywe ostrzeżenia „… encountered in matmul”. `uruchom.py` je wycisza, a przebieg sprawdza, że wszystkie wyniki są skończone. Regresja daje ten sam ranking co solver `liblinear`, który z tego mnożenia nie korzysta (Spearman 0,9997).

## Co liczy przebieg

Każdy model liczymy w 4 układach roboczych i dla 5 list ukrytych, czyli w 20 przebiegach. W jednym przebiegu:

1. **Profil pacjenta ([#30]).** Każda z 38 cech to mediana z rekordów pacjenta po imputacji MICE (`etap2.wczytaj_uklad`). Każdy pacjent ma jeden wiersz.
2. **Etykieta treningu** (`observed_label`, PLAN §12):
   - 1: widoczny chory,
   - 0: KOR i ukryci chorzy z foldów treningu.
3. **Pula oceny:** KOR i ukryci chorzy z foldu oceny, czyli ok. 7 926 pacjentów, w tym 130–131 ukrytych. Widoczni chorzy z foldu oceny są poza pulą.
4. **Model** uczy się na pacjentach treningu (24 366, w tym 587–588 widocznych chorych) i daje jeden wynik każdemu pacjentowi puli.
5. **Miary ([#33]) na całej puli:**
   - RecallHidden@q dla q = 1%, 5% i 10%, czyli jaka część ukrytych trafia do górnych q% rankingu;
   - AUC: ukryci kontra reszta puli.
6. **RecallHidden@5% z wyłączeniem części skrótów:**
   - we wspólnym oknie dat, czyli u pacjentów z co najmniej połową rekordów z 29.12.2019–26.12.2021;
   - w grupach braków ([#50]);
   - w grupach pacjentów z tą samą liczbą rekordów.

   W grupach liczymy tylko te, które w puli mają co najmniej 5 ukrytych i 20 KOR.
7. **Wynik ziarna** (PLAN §13.3): suma ukrytych odnalezionych w 4 foldach podzielona przez sumę ukrytych. Każdy fold ma własny ranking. W tabelach podajemy średnią z 5 ziaren.

| Model | Cechy (jeden wiersz na pacjenta) | Algorytm |
|---|---|---|
| losowy ranking | — | losowa liczba z ustalonego ziarna |
| kontrola: wiek i płeć | mediana wieku, płeć | regresja logistyczna |
| kontrola: liczba badań | liczba rekordów | regresja logistyczna |
| kontrola: okres badań | data pierwszego i ostatniego badania | regresja logistyczna |
| kontrola: wzorzec braków | udział rekordów z pomiarem każdej z 38 cech, przed imputacją | regresja logistyczna |
| kontrola: wzorzec braków (HGB) | jw. | HistGradientBoosting z ustawieniami kontroli Sprintu 6 |
| regresja logistyczna (38 cech) | profil pacjenta po imputacji | regresja logistyczna, kara L2, C = 1, standaryzacja dopasowana na treningu |
| PU Bagging (38 cech) | jw. | 50 regresji jak wyżej; każda uczy się na wszystkich widocznych chorych i na tylu samo losowych nieoznaczonych z treningu; wynik to średnia ([Mordelet i Vert][bagging]) |

Kontrole liczymy tą samą rodziną modelu co porównywane modele (PLAN §14.1). HistGradientBoosting na wzorcu braków zostaje jako stały punkt odniesienia. Parametry są w `etap3/config.py`. Zapisaliśmy je przed pierwszym uruchomieniem i nie były strojone.

## Wyjście

`6-modelowanie-etap3/results/`, poza gitem:

| Plik | Zawartość |
|---|---|
| `miary_przebiegow.csv` | jeden wiersz na model × ziarno × układ: R@1/5/10%, AUC, wielkość puli, liczba ukrytych, R@5% w oknie i w grupach z liczbą ocenionych ukrytych |
| `wyniki_ziaren.csv` | jeden wiersz na model × ziarno: foldy połączone, AUC jako średnia foldów, pokrycie ocen bez skrótów |
| `podsumowanie.csv` | średnia z ziaren, dla R@5% także najmniejsza i największa wartość |
| `predykcje.parquet` | `model`, `ziarno`, `uklad`, `patient_id`, `wynik`: jeden wynik dla każdego pacjenta puli. Dane na poziomie pacjenta, nigdy do gita |
| `opis_przebiegu.json` | modele, ustawienia, odciski wejścia (dane `5533b2a275e4a82a`, przydział `8b1e6b58b3c73ea2`, listy ukrytych, grupy braków, opis imputacji) i wersje bibliotek |

## Pierwszy przebieg (05.12.2026)

Wejście to wynik etapu 2 z gałęzi `etap2-foldy` w `aneurysm-pu-modeling` (tamtejszy PR #3). Foldy robocze obejmują 32 488 pacjentów, w tym 1 305 chorych. Na każde ziarno przypada 522 ukrytych, z czego we wspólnym oknie dat 29–38 (średnio 33).

Wszystkie wartości R@5% są w procentach:

| Model | R@5% cała pula (zakres ziaren) | AUC | R@5% okno dat | R@5% grupy braków | R@5% grupy liczby rekordów |
|---|---:|---:|---:|---:|---:|
| losowy ranking | 5,4 (4,4–6,1) | 0,50 | 6,7 | 6,0 | 5,3 |
| kontrola: wiek i płeć | 2,8 (2,1–3,3) | 0,57 | 2,5 | 2,5 | 2,9 |
| kontrola: liczba badań | 25,3 (24,6–27,2) | 0,65 | 26,1 | 29,7 | 5,0 |
| kontrola: okres badań | 59,2 (57,7–61,1) | 0,61 | 31,2 | 46,1 | 54,6 |
| kontrola: wzorzec braków | 51,0 (48,7–52,3) | 0,80 | 34,2 | 39,1 | 51,0 |
| kontrola: wzorzec braków (HGB) | 58,4 (56,6–60,8) | 0,85 | 38,6 | 47,5 | 50,8 |
| regresja logistyczna (38 cech) | 37,7 (36,4–39,3) | 0,81 | 10,2 | 32,0 | 41,5 |
| PU Bagging (38 cech) | 39,3 (37,9–41,0) | 0,82 | 10,0 | 33,6 | 43,9 |

Pokrycie ocen bez skrótów, czyli jaka część ukrytych do nich wchodzi:
- okno dat: 6,4%,
- grupy braków: 74,9%,
- grupy liczby rekordów: 77,9%.

**Co z tego wynika:**
- **Ocena działa poprawnie.** Losowy ranking daje ok. 5%. Kontrola liczby badań w grupach z tą samą liczbą rekordów spada do 5,0%, czyli ocena w grupach usuwa ten skrót.
- **Regresja i PU Bagging są poniżej kontroli braków.** Oba modele znajdują 38–39% ukrytych w górnych 5% puli, 7–8 razy więcej niż losowanie. Kontrola samego wzorca braków, liczona tą samą regresją, znajduje jednak 51%. Modele przegrywają z nią we wszystkich ocenach:
  - na całej puli o 12–13 pkt proc.,
  - w grupach braków o 6–7 pkt proc.,
  - w oknie dat o 24 pkt proc.

  Ten przebieg nie pokazuje więc, że wyniki badań dają coś ponad skróty.
- **PU Bagging wygrywa z pojedynczą regresją w każdym ziarnie**, o 0,8–2,9 pkt proc. R@5%.
- **Regresja widzi tylko zależności liniowe**, dlatego kontrole „wiek i płeć” oraz „okres badań” wychodzą słabiej niż w HistGradientBoostingu. W porównaniu z 05.12 HistGradientBoosting dał tym kontrolom 13% i 96%.
- **W oknie dat jest tylko 29–38 ukrytych na ziarno**, więc te wyniki są bardzo niepewne.

## Drugi przebieg (05.12.2026): porównania modeli

Kod jest w `etap3/porownanie.py`, a wyniki w `results/drugi_przebieg/`: te same pliki co w pierwszym przebiegu i `porownania_parami.csv`.

- Przebieg używa tych samych układów, list ukrytych, pul i miar co pierwszy. Parametry są z `config.py`, bez strojenia.
- Modele pierwszego przebiegu (losowy ranking, obie kontrole braków, regresja i PU Bagging) liczymy ponownie i dają identyczne miary. Każde porównanie jest więc parą: ten sam układ, to samo ziarno, ta sama pula.

| Nowy model | Cechy | Pytanie |
|---|---|---|
| HGB (38 cech) | profil po imputacji | czy model drzewiasty wyciąga z wyników więcej niż regresja |
| regresja na rangach (38 cech) | profil po imputacji; każda cecha przechodzi przez kwantyle z treningu | czy regresji szkodzą wartości skrajne |
| PU Bagging z HGB (38 cech) | profil po imputacji; te same próbki nieoznaczonych co PU Bagging z regresją | czy bagging pomaga drzewom |
| HGB (38 cech bez imputacji) | mediany z rekordów przed imputacją, brak = NaN | model odniesienia Sprintu 6 |
| regresja i HGB: braki + 38 cech | wzorzec braków i profil | czy wyniki badań dodają coś do wzorca braków |
| kontrola: wszystkie skróty (regresja i HGB) | wiek i płeć, liczba rekordów, data pierwszego i ostatniego badania, wzorzec braków | ile dają wszystkie skróty razem |
| regresja i HGB: wszystkie skróty + 36 badań | wszystkie skróty i 36 badań | czy wyniki badań dodają coś do wszystkich skrótów |
| regresja i HGB (18 badań zawsze mierzonych) | morfologia i rozmaz podstawowy (pomiar w co najmniej 99% rekordów obu grup) | ile dają badania bez skrótu przez braki i imputację |

Wyniki to średnia z 5 ziaren. Wszystkie wartości R@5% są w procentach:

| Model | R@5% cała pula (zakres ziaren) | AUC | R@5% okno dat | R@5% grupy braków | R@5% grupy liczby rekordów |
|---|---:|---:|---:|---:|---:|
| **Punkt odniesienia** | | | | | |
| losowy ranking | 5,4 (4,4–6,1) | 0,50 | 6,7 | 6,0 | 5,3 |
| **Kontrole (bez wyników badań)** | | | | | |
| kontrola: wzorzec braków | 51,0 (48,7–52,3) | 0,80 | 34,2 | 39,1 | 51,0 |
| kontrola: wzorzec braków (HGB) | 58,4 (56,6–60,8) | 0,85 | 38,6 | 47,5 | 50,8 |
| kontrola: wszystkie skróty | 76,0 (75,7–76,4) | 0,87 | 39,9 | 71,6 | 76,6 |
| kontrola: wszystkie skróty (HGB) | 96,6 (96,2–97,5) | 0,99 | 50,7 | 89,9 | 96,2 |
| **Same wyniki badań** | | | | | |
| regresja logistyczna (38 cech) | 37,7 (36,4–39,3) | 0,81 | 10,2 | 32,0 | 41,5 |
| PU Bagging (38 cech) | 39,3 (37,9–41,0) | 0,82 | 10,0 | 33,6 | 43,9 |
| regresja na rangach (38 cech) | 60,2 (59,6–61,1) | 0,87 | 10,9 | 52,3 | 62,6 |
| HGB (38 cech) | 64,6 (64,0–65,1) | 0,90 | 20,5 | 54,7 | 66,1 |
| PU Bagging z HGB (38 cech) | 67,8 (66,9–68,6) | 0,91 | 25,2 | 58,3 | 68,8 |
| regresja (18 badań zawsze mierzonych) | 18,6 (16,7–21,6) | 0,69 | 4,5 | 16,4 | 17,9 |
| HGB (18 badań zawsze mierzonych) | 24,4 (23,0–25,5) | 0,72 | 8,6 | 20,6 | 24,7 |
| **Wyniki badań razem ze skrótami** | | | | | |
| HGB (38 cech bez imputacji) | 69,6 (68,4–71,6) | 0,91 | 19,3 | 58,6 | 72,0 |
| regresja: braki + 38 cech | 60,3 (58,4–61,5) | 0,88 | 24,9 | 48,4 | 62,0 |
| HGB: braki + 38 cech | 73,8 (72,8–74,5) | 0,93 | 38,5 | 64,9 | 71,4 |
| regresja: wszystkie skróty + 36 badań | 75,7 (74,9–76,6) | 0,90 | 44,0 | 70,8 | 73,7 |
| HGB: wszystkie skróty + 36 badań | 96,8 (96,6–96,9) | 0,99 | 53,4 | 90,1 | 96,1 |

Porównania parami podają różnicę R@5% w punktach procentowych, średnio po chorych:
- w nawiasie: przedział bootstrap 95% po chorych (1000 losowań; każdy chory ma średnią trafień z ziaren, w których był ukryty);
- za nawiasem: w ilu ziarnach model wygrywa.

Ocena obejmuje 1 199 chorych, w oknie dat tylko 72.

| Pytanie | cała pula | grupy braków | grupy liczby rekordów | okno dat |
|---|---:|---:|---:|---:|
| model drzewiasty zamiast regresji | 28,4 [25,4; 31,2] 5/5 | 24,0 [20,8; 27,1] 5/5 | 26,0 [22,7; 29,4] 5/5 | 10,9 [0,2; 21,1] 4/5 |
| PU Bagging dla drzew | 3,1 [1,8; 4,4] 5/5 | 3,4 [1,6; 5,3] 5/5 | 3,2 [1,7; 4,7] 5/5 | 5,6 [1,0; 11,0] 5/5 |
| rangi zamiast wartości (wartości skrajne) | 23,8 [20,7; 26,6] 5/5 | 21,6 [18,4; 24,8] 5/5 | 22,2 [19,1; 25,3] 5/5 | 1,0 [−4,9; 6,9] 3/5 |
| wyniki badań ponad wzorzec braków: regresja | 9,4 [7,2; 11,5] 5/5 | 9,7 [6,9; 12,5] 5/5 | 11,1 [8,4; 13,8] 5/5 | −5,6 [−14,8; 3,7] 0/5 |
| wyniki badań ponad wzorzec braków: HGB | 16,2 [13,6; 18,4] 5/5 | 18,0 [14,9; 20,9] 5/5 | 21,3 [18,6; 24,3] 5/5 | 2,2 [−8,6; 13,7] 2/5 |
| mediany bez imputacji ponad wzorzec braków: HGB | 11,6 [8,5; 14,6] 5/5 | 11,4 [7,5; 15,4] 5/5 | 21,8 [18,7; 25,0] 5/5 | −18,0 [−29,3; −6,9] 0/5 |
| wyniki badań ponad wszystkie skróty: regresja | −0,3 [−1,7; 0,9] 2/5 | −1,0 [−2,6; 0,8] 1/5 | −3,1 [−4,6; −1,7] 0/5 | 4,4 [−2,5; 11,6] 3/5 |
| wyniki badań ponad wszystkie skróty: HGB | 0,1 [−0,2; 0,6] 4/5 | 0,6 [−0,5; 1,9] 4/5 | −0,1 [−0,6; 0,4] 2/5 | 2,1 [−5,8; 9,5] 2/5 |
| 18 badań bez braków kontra losowy: regresja | 12,2 [9,9; 14,6] 5/5 | 9,2 [6,4; 11,6] 5/5 | 11,5 [8,7; 14,1] 5/5 | −4,2 [−11,0; 3,0] 1/5 |
| 18 badań bez braków kontra losowy: HGB | 19,3 [16,9; 21,7] 5/5 | 14,4 [11,7; 17,1] 5/5 | 19,2 [16,5; 22,1] 5/5 | −0,8 [−8,7; 6,6] 3/5 |

**Co z tego wynika:**
- **Lepsze modele są lepsze technicznie.** Przedziały są powyżej zera na całej puli i w grupach:
  - HGB daje +28 pkt proc. R@5% względem regresji,
  - regresja na rangach +24 pkt względem zwykłej regresji,
  - PU Bagging z HGB +3 pkt względem samego HGB.

  Regresji z pierwszego przebiegu szkodziły głównie wartości skrajne.
- **Wyniki badań dodają dużo do samego wzorca braków:** +9 pkt w regresji i +16 pkt w HGB, także w grupach braków i w grupach liczby rekordów.
- **Nie dodają nic do wszystkich skrótów razem.** HGB na samych skrótach znajduje 97% ukrytych, a 36 badań zmienia to o +0,1 pkt (przedział od −0,2 do 0,6). W oknie dat różnica to +2 do +4 pkt, a przedziały obejmują zero.
- **Najmocniejszy skrót to okres badań, a wyniki badań go przenoszą** (diagnostyka niżej). 18 badań zawsze mierzonych znajduje na całej puli 19–24% ukrytych, ale w oknie dat tylko 4–9% przy ok. 7% losowo.
- **W oknie dat najsilniejszy zostaje wzorzec braków** (34–39%). Wyniki badań nie dodają do niego niczego, co dałoby się odróżnić od zera.
- **Bramka liczona w grupach braków przepuściłaby model, który rozpoznaje okres.** Przykład: HGB: braki + 38 cech wygrywa w grupach braków z kontrolą braków (HGB) średnio o 17–18 pkt, w każdym ziarnie. Ta przewaga znika, gdy model zna okres badań, i nie widać jej w oknie dat.

**Diagnostyka okresu.** To pomiary z 05.12.2026 spoza etapu. Skrypty leżą w `objasnienia/skrypty/`, a ich wyniki w `objasnienia/skrypty/wyniki/`. Strona z objaśnieniem od podstaw: `objasnienia/etap3_od_podstaw.html`.
- **Okresy grup.** KOR mają badania tylko z 29.12.2019–26.12.2021, a chorzy z lat 2010–2024. Mediana daty chorego wypada:
  - przed tym okresem u 57% chorych,
  - po nim u 37%,
  - w nim u 6% (82 osoby w foldach 0–3).
- **Wyniki badań zdradzają okres.** Wśród chorych regresja na rangach odróżnia lata sprzed okna od lat po oknie (walidacja krzyżowa):
  - 18 badań zawsze mierzonych: AUC 0,84 (bez MCHC, MCV, BAZO i %BAZO: 0,76);
  - 36 badań: AUC 0,94.

  Wśród KOR (2021 kontra 2020) AUC wynosi 0,59 i 0,74.
- **Przykład: WPT i INR.** Regresja na rangach najmocniej waży WPT i INR, obie dodatnio. Przy WPT 90–110% mediana INR wynosi 0,94–0,95 w latach 2019–2021, a 0,98–1,05 w pozostałych latach. To wygląda na zmianę odczynnika albo kalibracji.
- **Sygnał w tym samym okresie.** Chorych z okna od KOR wyniki badań odróżniają z AUC:
  - ok. 0,68 na 18 badaniach (przedział 95% 0,63–0,74),
  - 0,73 na 36 badaniach (0,68–0,78).
- **Trening tylko w oknie dat** (30–41 widocznych chorych):
  - podnosi AUC modeli z samymi badaniami w oknie: z 0,50 do 0,64 dla 18 badań i z 0,56 do 0,70 dla 36;
  - R@5% zostaje jednak na 8–11% przy ok. 7% losowo;
  - kontrola braków uczona tak samo daje 29%.

## Zmiany względem Sprintu 6

- Foldy, listy ukrytych, grupy braków i imputacja pochodzą z `etap2`. `dane.py` i `ukrywanie.py` ze Sprintu 6 (`5-modelowanie/`) nie są tu używane. Porównanie z 05.12.2026 na tym samym `rekordy.csv`:
  - foldy Sprintu 6 były identyczne z `etap2`;
  - tymczasowe listy ukrytych różniły się w foldach 1–3, bo `etap2` losuje osobno dla każdej pary (ziarno, fold);
  - wyniki oceny różniły się najwyżej o 0,01 R@5%.
- `ocena_w_grupach` pomija grupy z mniej niż 20 KOR w puli. Na nowych danych KOR ma najwyżej 3 rekordy, więc grupy pacjentów z 4–7 rekordami to sami chorzy. W takiej grupie każdy ranking daje około q.
- Grupy liczby rekordów to dokładna liczba rekordów zamiast klas 1 / 2 / 3–4 / 5+. Grupy 4–7 nie mają KOR i wypadają z oceny.
- Wynik ziarna łączy foldy (PLAN §13.3) zamiast średniej z 20 przebiegów.
- Kontrole liczymy regresją, czyli tą samą rodziną co modele. HistGradientBoosting zostaje tylko jako odniesienie dla braków. Modelu odniesienia Sprintu 6 (HistGradientBoosting na medianach z brakami) w tym przebiegu nie ma.
- Nowe modele: regresja logistyczna i PU Bagging (D8).

## Otwarte

- **Bramka** (OPCJE §12) i decyzje 6–8 ([#56]).
  - Propozycja po drugim przebiegu: liczyć bramkę w oknie dat, z przedziałem bootstrap po chorych. Tylko tam okres badań nie odróżnia chorych od KOR.
  - W grupach braków bramkę przeszedłby model, który rozpoznaje okres.
- **Dane.** Brakuje KOR z innych lat albo chorych z lat 2020–2021. Bez nich dla 94% chorych nie da się oddzielić choroby od okresu badań.
- **Wzorzec braków.** Jest najsilniejszy także w oknie dat. Zespół musi zdecydować, czy to skrót, czy sygnał kliniczny.
- **Kontrola „nazwy badań”** ([#41]). Zespół wróci do niej po pierwszych modelach.
- **Strojenie** (Optuna na foldach wewnętrznych `etap2.foldy_wewnetrzne`) dopiero po bramce i z oceną w oknie dat. Strojenie na całej puli uczyłoby rozpoznawania okresu.
- **Wartości skrajne.** Po standaryzacji pojedyncze wartości sięgają 124 odchyleń standardowych. Regresja na rangach rozwiązuje ten problem (+24 pkt proc. R@5%), więc proponujemy ją zamiast zwykłej regresji.
- **Analizy poza etapem.** Na razie liczą je skrypty w `objasnienia/skrypty/`. Jeśli zespół je przyjmie, przeniesiemy je do `porownanie.py`:
  - trening tylko w oknie dat,
  - ocena w ścisłym oknie (wszystkie rekordy w oknie, 45 chorych),
  - przedziały bootstrap.

[#29]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/29
[#30]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/30
[#33]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/33
[#41]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/41
[#50]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/50
[#55]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/55
[#56]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/56
[#59]: https://github.com/aneurysm-risk-pu/aneurysm-data/issues/59
[sprint6]: https://github.com/aneurysm-risk-pu/aneurysm-data/tree/50af72cc753293b7c9124f5d4a3d1a68fc1edf13/5-modelowanie
[bagging]: https://arxiv.org/abs/1010.0772
