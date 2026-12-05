# #33 Wspólna funkcja oceny

**Zadanie:** jedna funkcja oceny dla wszystkich modeli, z testem na ręcznie policzonym przykładzie.

**Stan 05.12.2026:** funkcja jest w etapie 3 (`6-modelowanie-etap3/etap3/ocena.py`) i liczy oba przebiegi na prawdziwych danych. Pierwsze funkcje i 7 testów przeniesiono bez zmian ze Sprintu 6 (`5-modelowanie/ocena.py`).

## Co zrobione

`etap3/ocena.py`:
- `recall_hidden(wynik, ukryci, q)`: jaka część ukrytych chorych trafia do górnych q% puli,
- `ocena(wynik, ukryci)`: RecallHidden@1%, @5%, @10% i AUC (ukryci kontra reszta puli),
- `recall_w_grupach(...)`, `oceniane_grupy(...)` i `ocena_w_grupach(...)`: to samo liczone osobno w grupach, np. według liczby badań albo wzorca braków; ukrytych porównujemy tylko z KOR z tej samej grupy. Grupę pomijamy, gdy ma mniej niż 5 ukrytych albo mniej niż 20 KOR,
- `polacz(...)`: wynik ziarna z 4 układów roboczych, czyli suma odnalezionych ukrytych przez sumę ukrytych (PLAN §13.3).

**Pula oceny** w układzie roboczym to pacjenci z foldu walidacyjnego, których model widzi jako nieoznaczonych: wszyscy KOR i ukryci chorzy. Widoczni chorzy z tego foldu nie wchodzą do puli. Listy ukrytych i układy foldów bierzemy z etapu 2 (pakiet `etap2` w `aneurysm-pu-modeling`), więc wszyscy liczą na tych samych pulach.

**Przykład z testu:** pula 10 pacjentów A–J posortowanych od najwyższego wyniku, ukryci to B i E. Przy q = 20% górne 2 miejsca to A i B, więc RecallHidden = 1 z 2 = 0,5.

## Dlaczego RecallHidden i dlaczego ocena jest trudna

Nie mamy potwierdzonych zdrowych, więc dokładności, precyzji ani swoistości policzyć się nie da. RecallHidden to jedyna miara, która w naszych danych sprawdza, czy model wypycha znanych chorych na górę listy.

Jej słabość, o której najpewniej mówił prowadzący: ukryci chorzy pochodzą z NEURO, więc mają wszystkie cechy tej kohorty, takie jak inne lata badań, inne zestawy badań i więcej rekordów. Wysoki wynik może więc oznaczać „rozpoznaję pacjentów NEURO”, a nie „rozpoznaję tętniaka”. Na prawdziwych danych to się potwierdziło: sam okres badań daje 59–96% (#31). Dlatego:
1. wynik czytamy zawsze obok modeli kontrolnych (#31), bo liczy się przewaga nad nimi,
2. liczymy go też tam, gdzie dany skrót nie działa: w grupach liczby badań, w grupach braków (#50) i we wspólnym oknie dat,
3. AUC jest pomocnicze.

Inne miary z literatury PU nie rozwiązują tego problemu. AUC P kontra U jest wiarygodne tylko wtedy, gdy znani chorzy są losową próbką wszystkich chorych, a u nas nie są. Miara Lee i Liu (recall² / odsetek przewidzianych pozytywnych) służy do wyboru progu, a nie do rankingu. Prawdziwą swoistość dałaby tylko grupa z obrazowaniem bez tętniaka, o którą pytamy właściciela danych (#34).

## Sprawdzenie

- 9 testów w `6-modelowanie-etap3/tests/test_ocena.py`. 7 przeniesionych bez zmian: przykład ręczny, remisy, wynik stały daje q, kolejność wierszy bez znaczenia, brak ukrytych daje brak miary (nie zero), losowy ranking daje średnio q, ocena w grupach usuwa skrót grupy. 2 nowe: grupa bez KOR jest pomijana, łączenie układów to suma odnalezionych przez sumę ukrytych.
- Losowy ranking na prawdziwych pulach: RecallHidden@5% = 5,4% (zakres ziaren 4,4–6,1%), AUC 0,50.
- Sprint 6, dane syntetyczne: losowy ranking w 1000 powtórzeniach dał 0,051, a tryby `brak` i `wbudowany` zachowały się zgodnie z oczekiwaniem (`31_modele_kontrolne.md`). Funkcja w etapie 3 liczy tak samo, więc tego nie powtarzaliśmy.

## Na co uważać

- **Remisy.** Jeśli na granicy górnych q% kilku pacjentów ma ten sam wynik, liczymy wartość oczekiwaną przy losowym rozstrzygnięciu. Wcześniejszy kod (`kontrola_skrotow.py`) rozstrzygał remisy po numerze pacjenta, co przy modelach z dużą liczbą remisów (np. „liczba badań”) mogło faworyzować jedną kohortę.
- **Rozdzielczość.** W puli foldu jest ok. 7 930 pacjentów i ok. 130 ukrytych, a na ziarno 522 ukrytych. Jeden ukryty to 0,2 pkt proc. wyniku ziarna. Między ziarnami wynik waha się o 2–4 pkt proc. (regresja: 36,4–39,3%), dlatego podajemy średnią oraz najmniejszą i największą wartość z 5 ziaren.
- **Ocena w oknie dat jest bardzo niepewna.** W oknie jest 29–38 ukrytych na ziarno, więc jeden ukryty to ok. 3 pkt proc. Regresja w oknie waha się między ziarnami od 5,4% do 15,6%. Funkcja nie podaje przedziału niepewności. Przedziały bootstrap po pacjentach policzyliśmy na razie osobnym skryptem (`6-modelowanie-etap3/objasnienia/skrypty/analiza_par.py`). **Propozycja:** dodać je do `ocena.py`.
- **q ustalamy z góry** (główne 5%) i nie dobieramy go do wyniku.

## Zależności

- #38, #39 (Adrian): zrobione. Układy i zamrożone listy ukrytych daje etap 2, a etap 3 sprawdza, że każda pula zawiera wszystkich ukrytych swojego foldu.
