# #29 Zasady oceny modeli

**Zadanie:** ustalić, jak oceniamy modele, zanim ktokolwiek zacznie trenować.

**Status (05.12.2026):** propozycja do przyjęcia przez zespół. Zasady 1–7 działają w etapie 3 (`6-modelowanie-etap3/`) i policzyły dwa przebiegi na prawdziwych danych. Zasada 8 czeka na prowadzącego (#34), a zasada 9 na przegląd metod (#32). Pierwsza wersja była szkicem na spotkanie 26.11 i opierała się na danych syntetycznych.

## Zasady

| # | Zasada | Kod (etap 3) | Stan |
|---|---|---|---|
| 1 | **Fold 4 to zbiór testowy.** Pracujemy na 4 układach roboczych: 3 foldy uczą, czwarty sprawdza. Fold 4 dopiero raz na końcu (D1, D3) | `etap2.uklady()` | gotowe (etap 2, #38) |
| 2 | **Ukrywamy 40% chorych**, osobno w każdym foldzie (równy udział), 5 list (ziarna 0–4). Ukryci w treningu mają etykietę 0 (D5) | `etap2.wczytaj_ukrytych()` | gotowe (etap 2, #39); udział może zmienić #59 |
| 3 | **Jednostka = pacjent**, profil = mediana cech z rekordów po imputacji (#30) | `etap3/profil.py` | gotowe |
| 4 | **Miara główna: RecallHidden@5%**, dodatkowo @1%, @10% i AUC. Remisy jako wartość oczekiwana. q nie dobieramy do wyniku (#33) | `etap3/ocena.py` | gotowe |
| 5 | **Każdy wynik obok modeli kontrolnych**: losowy, wiek i płeć, liczba badań, okres badań, wzorzec braków, wszystkie skróty razem, nazwy badań (#31). Podajemy przewagę nad każdą kontrolą w tym samym ziarnie | `etap3/kontrolne.py`, `etap3/przebieg.py` | bez „nazw badań” (przeniesione do #55) |
| 6 | **Ocena bez skrótów, obowiązkowo obok wyniku głównego:** w grupach liczby badań, w grupach podobnych braków (#50, o to prosił prowadzący) i we wspólnym oknie dat | `etap3/ocena.py`, `etap3/przebieg.py` | gotowe; zmiana roli okna dat do decyzji (niżej) |
| 7 | **Wynik z 5 ziaren, nigdy z jednego przebiegu.** W każdym ziarnie łączymy 4 układy robocze (suma odnalezionych ukrytych przez sumę ukrytych, PLAN §13.3). Podajemy średnią oraz najmniejszą i największą wartość z ziaren | `ocena.polacz()`, `przebieg.podsumuj()` | gotowe |
| 8 | **Proporcje w teście naturalne**, wersja 50/50 tylko jako uzupełnienie (D6) | — | do potwierdzenia (#34) |
| 9 | **Strojenie** Optuną, schemat do ustalenia (niżej) | — | czeka na #32 |

Zasada 7 zmieniła się względem szkicu („średnia i odchylenie z 20 przebiegów”). Pojedynczy układ ma tylko ok. 130 ukrytych, więc łączymy układy w ziarnie, tak jak przewiduje plan (PLAN §13.3).

## Dlaczego tak, a nie prościej

Ocena PU bez potwierdzonych zdrowych jest trudna (szczegóły: `33_funkcja_oceny.md`). Ukryci chorzy mają wszystkie cechy kohorty NEURO, więc sama wysoka liczba niczego nie dowodzi. Na prawdziwych danych widać to wprost (`31_modele_kontrolne.md`):
- sam **okres badań** daje RecallHidden@5% 59% z regresją i 96% z HGB; wszystkie skróty razem 76% i 97%;
- **wyniki badań niosą okres badań:** wśród samych chorych morfologia z rozmazem odróżnia lata sprzed 2020 od lat po 2021 z AUC 0,84;
- regresja na 38 cechach daje na całej puli 37,7%, a we wspólnym oknie dat tylko 10,2% (losowo 6,7%).

Dlatego wynik bez kontroli i bez oceny warunkowej nie jest wynikiem.

## Co jest nowe względem planu modelowania (`4-pu-setup/PLAN_MODELOWANIA.md`)

- fold 4 jako zbiór testowy zamiast walidacji zagnieżdżonej (do ponownej rozmowy przy strojeniu, niżej),
- nowe kontrole: liczba badań, okres badań, wszystkie skróty razem i (później) nazwy badań,
- ocena w grupach i we wspólnym oknie jako obowiązkowa część wyniku, a nie tylko analiza wrażliwości,
- remisy liczone jako wartość oczekiwana zamiast rozstrzygania po numerze pacjenta,
- testy kodu na ręcznie policzonych przykładach, a w Sprincie 6 także na danych syntetycznych w trybach `brak` i `wbudowany`.

## Do decyzji zespołu

1. **Czy przyjmujemy zasady 1–7?**
2. **Gdzie liczymy bramkę** (model musi pobić kontrole):
   - Na całej puli bramki nie da się przejść: kontrola „wszystkie skróty” ma 76–97%.
   - Grupy braków nie wystarczą: przepuszczają modele, które rozpoznają okres. Przykład: HGB na brakach i 38 cechach wygrywa w grupach braków z kontrolą braków średnio o 17–18 pkt proc., w każdym ziarnie, a w oknie dat różnica to +2,2 pkt proc. z przedziałem od −8,6 do +13,7.
   - **Propozycja:** bramka we wspólnym oknie dat, z przedziałem bootstrap po pacjentach.
   - Cena: w oknie jest tylko 82 chorych z foldów 0–3 (29–38 ukrytych na ziarno), więc przedziały mają ok. ±10 pkt proc.
   - Do wyboru definicja okna: co najmniej połowa rekordów w oknie (82 chorych, obecna definicja etapu 2) albo wszystkie rekordy w oknie (45 chorych).
3. **Strojenie (zasada 9):**
   - Cel „średnie RecallHidden@5% na całej puli” nagradza rozpoznawanie okresu, więc strojenie nauczyłoby modele skrótu.
   - Cel liczony w oknie dat to ok. 33 ukrytych na ziarno, czyli dużo szumu, do którego Optuna się dopasuje.
   - Strojenie i raportowanie na tych samych 4 układach zawyża wynik (uwaga prowadzącego 1.5).
   - Etap 2 ma już foldy wewnętrzne (`etap2.foldy_wewnetrzne`), więc pierwotna walidacja zagnieżdżona jest wykonalna.
   - Schemat zaproponuje przegląd w #32.
4. **Wzorzec braków: skrót czy sygnał?** Od tego zależy, czy kontrola braków jest progiem do pobicia, czy punktem odniesienia (`31_modele_kontrolne.md`).
5. **Udział ukrytych (zasada 2):** więcej ukrytych daje dokładniejszą ocenę, ale mniej chorych w treningu. W oknie dat to szczególnie odczuwalne. Wynik #59 (Adrian).
6. **50/50 w teście:** tylko jako uzupełnienie (czekamy na prowadzącego, #34)?

## Ograniczenie, którego zasady nie usuwają

Ukryci to chorzy z NEURO, więc RecallHidden mierzy rozpoznawanie pacjentów „typu NEURO”. Na wszystkich chorych z tętniakiem wynik przenosi się tylko wtedy, gdy kohorta NEURO jest dla nich reprezentatywna. Bez informacji o pęknięciu tętniaka (#42) i dacie rozpoznania (#34) tego nie wiemy. To zdanie powinno trafić do raportu.
