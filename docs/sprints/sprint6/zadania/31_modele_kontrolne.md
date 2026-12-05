# #31 Modele kontrolne

**Zadanie:** ustalić modele „ślepe”, z którymi porównujemy każdy właściwy model.

**Stan 05.12.2026:** kontrole są w etapie 3 (`6-modelowanie-etap3/etap3/kontrolne.py`) i policzone na prawdziwych danych. Brakuje tylko kontroli „nazwy badań” (niżej).

## Co to jest model kontrolny

To model, który dostaje tylko informację, która **nie** jest chorobą, np. ile badań miał pacjent albo z jakich lat są jego badania. Jeśli już on „znajduje” ukrytych chorych, to wynik da się osiągnąć skrótem. Działa to jak grupa placebo w badaniu leku: lek musi być lepszy od placebo, a nie od zera. Nasz model musi być wyraźnie lepszy od kontroli.

## Lista kontroli

| Kontrola | Co widzi | Skąd pomysł |
|---|---|---|
| losowy | nic | sprawdza samą metrykę (powinno wyjść ok. 5%) |
| wiek i płeć | demografię | plan modelowania |
| wzorzec braków | które badania wykonano | plan modelowania |
| **liczba badań** | ile rekordów ma pacjent | KOR 61% z jednym badaniem, chorzy 38% |
| **okres badań** | datę pierwszego i ostatniego badania | KOR 29.12.2019–26.12.2021, chorzy 2010–2024 |
| **wszystkie skróty** | wiek i płeć, liczba badań, okres badań i wzorzec braków razem | nowe w etapie 3: sufit tego, co dają znane skróty |
| nazwy badań | nazwy zleconych badań | pytanie prowadzącego; **nie ma jej** (niżej) |

**Jakim modelem.** Każdą kontrolę liczymy tą samą rodziną modelu co porównywany model: regresją logistyczną dla regresji i PU Bagging, HGB dla modeli drzewiastych (PLAN §14.1). Kontrola braków z HGB zostaje stałym punktem odniesienia. Siła kontroli zależy od modelu: wzorzec braków daje 51% z regresją i 58% z HGB. **Do ustalenia z zespołem:** która wersja jest progiem przy bramce.

**Te same pule i listy ukrytych.** Kontrole i modele liczy jedna pętla (`etap3/przebieg.py`), więc każde porównanie to para: ten sam układ, to samo ziarno, ta sama pula. Przewagę liczymy nad każdą kontrolą osobno.

## Wyniki na prawdziwych danych

RecallHidden@5%, średnia z 5 ziaren (w każdym ziarnie łączymy 4 układy robocze); losowo oczekujemy 5%. Foldy 0–3, 522 ukrytych na ziarno.

| Kontrola | cała pula | okno dat | grupy braków | grupy liczby badań |
|---|---:|---:|---:|---:|
| losowy | 5,4% | 6,7% | 6,0% | 5,3% |
| wiek i płeć (regresja) | 2,8% | 2,5% | 2,5% | 2,9% |
| liczba badań (regresja) | 25,3% | 26,1% | 29,7% | 5,0% |
| okres badań (regresja) | 59,2% | 31,2% | 46,1% | 54,6% |
| wzorzec braków (regresja) | 51,0% | 34,2% | 39,1% | 51,0% |
| wzorzec braków (HGB) | 58,4% | 38,6% | 47,5% | 50,8% |
| wszystkie skróty (regresja) | 76,0% | 39,9% | 71,6% | 76,6% |
| wszystkie skróty (HGB) | 96,6% | 50,7% | 89,9% | 96,2% |

Dla porównania: regresja na 38 cechach daje 37,7% (w oknie dat 10,2%), a HGB na 38 cechach 64,6% (w oknie 20,5%). Szczegóły: `6-modelowanie-etap3/README.md`.

Jak to czytać:
- **Okres badań to najmocniejszy skrót.** Z HGB sam okres daje 96% (pomiar z 05.12 kodem Sprintu 6 na nowych danych). Na całej puli żaden model nie może wyraźnie pobić kontroli „wszystkie skróty”, więc bramka musi być liczona warunkowo (#29).
- **Wyniki badań też niosą okres.** Wśród samych chorych morfologia z rozmazem odróżnia lata sprzed 2020 od lat po 2021 z AUC 0,84. Przykład mechanizmu: przy tym samym WPT mediana INR to 0,94 w latach 2019–2021, a 0,98–1,05 w innych latach (zmiana przeliczenia w laboratorium). To potwierdza obawę z #45.
- **Grupy braków nie usuwają skrótu okresu:** okres badań daje w nich jeszcze 46%. Jedyna ocena bez tego skrótu to okno dat, a tam jest tylko 82 chorych z foldów 0–3 (6%), czyli 29–38 ukrytych na ziarno (ok. 8 na fold).

## Kontrola „nazwy badań”

Nie ma jej. #41 jest zamknięte, ale automatyczny słownik synonimów nazw ma błędne scalenia, więc model na nazwach policzyłby po części błędy słownika. Zostaje otwarte też pytanie z uwag prowadzącego (1.1): czy chodziło o `examination_type`, czy o jednostki albo komentarze laboratorium. Nazwy zdradzają okres (np. „Kreatynina” i „Azot Mocznika” tylko w latach 2010–2013), więc ta kontrola może być silna. **Przenosimy ją do #55** (ma na nią osobny punkt).

## Sprawdzenie kodu na danych syntetycznych (Sprint 6)

RecallHidden@5%, średnio z 20 przebiegów, kod Sprintu 6 (`5-modelowanie/`), wszystkie kontrole z HGB. Tych liczb nie interpretujemy: pokazują tylko, że kod działa.

| Model | `brak` | `wbudowany` | `realny` | `realny`, w grupach liczby badań | `realny`, tylko wspólne okno dat |
|---|---:|---:|---:|---:|---:|
| losowy | 0,053 | 0,053 | 0,061 | 0,062 | 0,052 |
| wiek i płeć | 0,047 | 0,047 | 0,116 | 0,120 | 0,138 |
| liczba badań | 0,052 | 0,052 | 0,197 | 0,100 | 0,144 |
| okres badań | 0,048 | 0,048 | **0,913** | 0,853 | 0,350 |
| wzorzec braków | 0,068 | 0,068 | 0,711 | 0,658 | 0,716 |
| **model odniesienia** | 0,074 | **0,178** | 0,537 | 0,491 | 0,528 |

- **`brak`** (etykieta niezależna od danych): kontrole dają około 0,05, czyli kod nie ma wycieku. Model i wzorzec braków są minimalnie wyżej (0,074 i 0,068), bo stary etap 1 usuwał rzadko badanych pacjentów tylko z KOR. Nowy etap 1 usuwa rekordy z ponad 60% braków tak samo w obu grupach (decyzja 5), więc ten mechanizm powinien zniknąć. Nie sprawdzaliśmy tego ponownie. Osobno w grupach liczy się nadal limit historii (#30).
- **`wbudowany`** (znany sygnał w 6 cechach): model daje 0,178, czyli ponad 0,11 więcej niż najlepsza kontrola. Kod znajduje sygnał tam, gdzie on jest.

## Na co uważać

- **Kontrole łapią tylko skróty, o których wiemy.** Inne różnice między kohortami (oddział, faza po leczeniu, aparatura) zostają niewidoczne. To ograniczenie do raportu.
- **Wzorzec braków: skrót czy sygnał?** Traktujemy go jako skrót. Neurolog może jednak zlecać inne badania, bo coś podejrzewa, i wtedy wzorzec częściowo opisuje ścieżkę leczenia. **Do decyzji zespołu:** czy kontrola braków jest progiem do pobicia, czy tylko punktem odniesienia.

## Zależności

- #41 (Liwia): zamknięte; kontrola „nazwy badań” przechodzi do #55.
- #49, #50 (Dominika): zrobione; grupy braków liczy etap 2.
- #45 (Liwia): obawa potwierdzona (wyżej).
- #46 (Liwia): zamknięte; mechanizm z trybu `brak` dotyczył starego etapu 1.
