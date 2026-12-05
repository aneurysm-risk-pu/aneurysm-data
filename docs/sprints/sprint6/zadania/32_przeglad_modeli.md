# #32 Przegląd modeli i metod PU

**Zadanie:** wybrać, od jakich modeli i metod PU zaczynamy, co odkładamy i jak stroimy Optuną.

**Status:** propozycja do omówienia w zespole. Oparta na literaturze, dokumentacji bibliotek i dokumentach zespołu (`4-pu-setup/OPCJE_MODELOWANIA.md`, `4-pu-setup/PLAN_MODELOWANIA.md` §14–§15 i §19, `docs/sprints/sprint6/uwagi_prowadzacego.md` §1.5, `docs/sprints/sprint6/plan_szczegolowy.md` D3 i D8, sekcja 3). **Nie** opiera się na wynikach naszych pierwszych modeli. Wyjątek: przy celu strojenia (sekcja 4) korzystamy z pomiarów skrótów z etapu 3 (kontrole i okres badań, #29, #31), bo zmieniają wybór celu. Punkty oznaczone **[decyzja]** czekają na zespół.

**Liczby, od których zależy wybór** (nowy preprocessing; w starszych dokumentach jest 1 823 chorych):
- około 1 632 chorych (NEURO) i 39 tys. nieoznaczonych (KOR), jeden profil na pacjenta (mediana, #30), 36 badań plus wiek i płeć;
- fold 4 zamknięty, więc w zbiorze roboczym zostaje około 1 300 chorych. W jednym układzie roboczym model widzi tylko **około 590 widocznych chorych** (3 foldy × ~326 chorych × 60%), a ocenia się na **około 130 ukrytych**;
- przy RecallHidden ≈ 0,5 jeden układ ma szum około ±4 pp (odchylenie z rozkładu dwumianowego), średnia z 4 układów około ±2 pp. We wspólnym oknie dat (ok. 33 ukrytych na ziarno) to już około ±9 pp.

---

## 1. W skrócie

1. **Algorytm jest decyzją drugorzędną.** W teście z ukrywaniem najlepszy możliwy ranking to P(NEURO | x) (`OPCJE_MODELOWANIA.md` §10.1). Zwykły klasyfikator P kontra U (naiwny) celuje dokładnie w to. Metody PU zakładające SCAR nie mogą go więc w tym teście pobić inaczej niż dzięki efektom skończonej próby. Większy wpływ mają cechy, braki i to, co robimy ze skrótami.
2. **Zaczynamy od trzech modeli:** regresja logistyczna, PU Bagging i jeden boosting z natywną obsługą braków (HistGradientBoosting albo LightGBM).
3. **Odkładamy:** sieci tabelaryczne (TabNet, FT-Transformer), AutoGluon, metody dwuetapowe (spy), nnPU i metody SAR. TabPFN zostaje jako ciekawa opcja na później.
4. **Stroimy dopiero po bramce:** jeśli model bez strojenia nie ma przewagi nad kontrolą braków w ocenie bez skrótów, strojenie nic nie zmieni (bramka 1 w `OPCJE_MODELOWANIA.md` §12).
5. **Optuna w schemacie zagnieżdżonym 4 × 3** na foldach roboczych, z małym budżetem i stałymi listami ukrytych. Fold 4 tylko na końcu, raz (sekcja 4).

---

## 2. Metody PU: co bierzemy, co odkładamy

**Kluczowe założenie.** Prawie wszystkie metody PU zakładają **SCAR**: znani chorzy to losowa próbka wszystkich chorych, więc P(oznaczony | x, chory) jest stałe (Elkan i Noto, 2008; przegląd: Bekker i Davis, 2020). U nas tak **nie jest**: znani chorzy pochodzą z innej kohorty, z innych lat (NEURO 2010–2024, KOR 2020–2021) i mają inne zestawy badań. To sytuacja **SAR** (oznaczenie zależy od cech; Bekker i in., 2019; Coudray i in., 2023) albo wręcz **przesunięcia rozkładu chorych** między P a U (Sakai i Shimizu, 2019; Hammoudeh i Lowd, 2020). Żadna metoda SCAR tego nie naprawi. Zmienia tylko to, jak model traktuje chorych ukrytych w U.

Drugi fakt: zanieczyszczenie U jest małe. Ukryci stanowią około 1,8% puli U, a nieznani chorzy w KOR są rzędu kilku procent (3,2% w populacji ogólnej według Vlak i in., 2011). Przy tak małym zanieczyszczeniu korekty PU zmieniają ranking niewiele.

| Metoda | Na czym polega | U nas | Decyzja |
|---|---|---|---|
| **Naiwny P kontra U** | zwykły klasyfikator, U jako 0 | przy SCAR ranking jest poprawny (Elkan i Noto, 2008); w teście z ukrywaniem cel optymalny | **start**, punkt odniesienia dla wszystkiego |
| **Ważenie** (wagi klas, mniejsza waga U) | „biased SVM”, Liu i in. (2003); w praktyce `class_weight`, `scale_pos_weight` | tanie; to raczej hiperparametr niż osobna metoda | **start**, jako parametr strojenia |
| **PU Bagging** | wiele modeli: widoczni P kontra losowa podpróbka U, wynik uśredniony (Mordelet i Vert, 2014) | odporny na zanieczyszczenie U; działa z dowolnym modelem. Najwięcej daje przy modelach niestabilnych (drzewa), przy regresji logistycznej niewiele | **start**, z drzewami jako modelem bazowym; wariant z regresją jako tanie sprawdzenie |
| **Elkan–Noto** | (a) dzielenie wyniku przez stałą c; (b) ponowny trening z wagami | (a) nie zmienia kolejności, więc nie zmienia RecallHidden; (b) wymaga SCAR do oszacowania c | **odkładamy**; (b) ewentualnie razem z estymacją π |
| **Dwuetapowe** (spy, reliable negatives) | najpierw „pewne negatywy” z U, potem P kontra nie (Liu i in., 2002) | najpewniejsze negatywy to pacjenci najbardziej typowi dla KOR (okres, zlecenia), więc metoda **wzmacnia skróty**. Spy to w istocie nasze ukrywanie | **nie** jako kandydat; najwyżej jako ostrzeżenie |
| **uPU, nnPU** | strata korygująca obecność chorych w U przy znanym π (du Plessis i in., 2015; Kiryo i in., 2017) | wymaga π, którego nie znamy, i SCAR. nnPU chroni elastyczne modele (sieci) przed przeuczeniem; dla regresji logistycznej to kilkadziesiąt linii kodu | **później**, z kilkoma wartościami π (np. 1–5%) |
| **Estymacja π** (TIcE, KM, AlphaMax) | szacuje udział chorych w U (Bekker i Davis, 2018; Ramaswamy i in., 2016; Jain i in., 2016) | przy SAR obciążona. Mamy jednak sprawdzian: przy 20/40/60% ukrywania wiemy, o ile rośnie udział chorych w U | **później**, jako diagnostyka, nie jako wejście do modelu |
| **SAR-PU, PU z przesunięciem** | modeluje skłonność do oznaczenia jako funkcję wskazanych cech (Bekker i in., 2019) albo przesunięcie rozkładu P (Hammoudeh i Lowd, 2020) | jedyna rodzina, która formalnie opisuje naszą sytuację. Okres nie pasuje: poza oknem dat nie ma pacjentów KOR, więc skłonności względem okresu nie da się oszacować. Wzorzec braków pasuje lepiej (po #50) | **odkładamy**; najpierw benchmark półsyntetyczny (`OPCJE_MODELOWANIA.md` H4) |

**Wniosek.** Tak jak w `PLAN_MODELOWANIA.md` §14.2: naiwny P kontra U i PU Bagging na start, ważenie jako parametr. Ale nie oczekujemy, że metoda PU „rozwiąże” skróty. Za to odpowiadają cechy, ocena w grupach i w oknie dat (#29, #31).

---

## 3. Rodziny modeli: co bierzemy, co odkładamy

Pełne porównanie jest w tabeli w sekcji 6. Krótko:

**Start:**
- **Regresja logistyczna** (L2 albo elastic net) na imputowanych i standaryzowanych profilach (#47, #51). Stabilna przy ~590 widocznych chorych, czytelne współczynniki, naturalna dla ważenia i nnPU. Wymaga imputacji, a współliniowość cech pochodnych (MCV, INR, eGFR) zjada interpretację, więc warto mieć wariant „tylko pomiary niezależne” (`OPCJE_MODELOWANIA.md` D3).
- **Jeden boosting z natywnym NaN.** Na danych tabelarycznych średniej wielkości drzewa wzmacniane nadal zwykle wygrywają z sieciami (Grinsztajn i in., 2022; Shwartz-Ziv i Armon, 2022; McElfresh i in., 2023). **[decyzja]** Który:
  - *HistGradientBoosting* (scikit-learn): już używany w kontrolach (#31), bez nowych zależności, ten sam pomysł co LightGBM (histogramy). Rekomendacja na start, bo kontrole i model powinny być tej samej rodziny (`PLAN_MODELOWANIA.md` §14.1);
  - *LightGBM / XGBoost*: szybsze, szerzej strojone, mają wbudowane wartości SHAP (`pred_contrib`). Warto, gdy dojdziemy do interpretacji. Wtedy kontrole też liczymy tym modelem.
  - *CatBoost*: dobre ustawienia domyślne i „ordered boosting” zmniejszają przeuczenie na małych danych (Prokhorenkova i in., 2018), więc mniej strojenia. Alternatywa, nie konieczność.
- **PU Bagging** z drzewami decyzyjnymi albo płytkim boostingiem jako bazą (sekcja 2).

**Tani wariant:** Random Forest albo ExtraTrees. Mało strojenia, NaN natywnie (RF od scikit-learn 1.4). Dobry drugi model nieliniowy, gdyby boosting okazał się niestabilny.

**Odkładamy:**
- **TabNet** (Arik i Pfister, 2021): w niezależnych porównaniach zwykle słabszy od boostingu (Shwartz-Ziv i Armon, 2022; Gorishniy i in., 2021), dużo hiperparametrów, wymaga imputacji. Przy ~590 widocznych chorych w treningu ryzyko przeuczenia jest wysokie, a maski uwagi nie są wiarygodnym wyjaśnieniem.
- **FT-Transformer** (Gorishniy i in., 2021): najmocniejsza z „klasycznych” sieci tabelarycznych, ale też wymaga dużo strojenia i GPU. Przy naszym szumie strojenie sieci łatwo przeucza walidację (sekcja 4).
- **AutoGluon** (Erickson i in., 2020): sam dzieli dane, sam wybiera i składa modele (bagging i stacking) według miary liczonej na **etykietach obserwowanych**, czyli P kontra U. Optymalizuje więc rozpoznawanie kohorty, łącznie ze skrótami, i nie zna list ukrytych. Na profilach pacjenta (jeden wiersz na osobę) problem „rekordy pacjenta razem” znika; gdyby ktoś podał rekordy, trzeba ustawić grupy (`groups`, w nowszych wersjach `validation_structure={"group_on": ...}`). Sensowne tylko jako **górna granica rozpoznawalności kohorty** (`OPCJE_MODELOWANIA.md` ścieżka S4), uruchamiane w każdym układzie roboczym osobno, z limitem czasu zapisanym z góry i nigdy na foldzie 4.
- **TabPFN** (Hollmann i in., 2025): model „gotowy”, uczony na danych syntetycznych, prawie bez strojenia, z natywną obsługą braków. To zaleta przy naszym szumie. Wersja 2 działa do 10 tys. przykładów, wersja 2.5 do 50 tys. (licencja niekomercyjna). Naturalnie łączy się z PU Bagging: widoczni chorzy plus podpróbka U mieści się w limicie. Potrzebuje GPU, wyjaśnienia są ograniczone. **Opcja na później**, po pierwszym uczciwym porównaniu.
- **Modele addytywne (EBM)** (Lou i in., 2013): czytelne krzywe wpływu każdej cechy. Dobre do interpretacji i do neutralizacji skrótów; wracamy do nich po wyborze cech.

---

## 4. Strojenie Optuną: propozycja schematu

### Dlaczego nie „stroimy i raportujemy na tych samych foldach”

Wybór najlepszej z N prób na zaszumionej mierze daje wynik zawyżony: najlepsza próba to często ta, która miała szczęście (Varma i Simon, 2006; Cawley i Talbot, 2010). Przy szumie średniej z 4 układów około ±2 pp i 50 próbach o podobnej jakości maksimum jest zawyżone o kilka punktów procentowych. To tyle, ile wynoszą realne różnice między modelami. Do tego dochodzi problem specyficzny dla nas: **RecallHidden nagradza rozpoznawanie kohorty**, więc Optuna, maksymalizując go, szuka ustawień, które najlepiej wykorzystują skróty (okres zapisany w wartościach badań, wzorzec braków).

### Propozycja: zagnieżdżone 4 × 3, potem jedno strojenie końcowe i fold 4

```text
fold 4: zamknięty do samego końca

A. Porównanie rodzin (uczciwy wynik bez foldu 4):
dla każdego z 4 układów roboczych (3 foldy uczą, 1 ocenia):
    foldy wewnętrzne: etap2.foldy_wewnetrzne(rekordy, pacjenci_treningu, liczba=3)
    preprocessing dopasowany w każdym inner-train (cache, niezależny od prób)
    Optuna, osobno dla każdej rodziny, ten sam budżet:
        cel próby = dla ziaren 0–4: RecallHidden@5% z połączonych 3 walidacji
                    wewnętrznych, potem średnia z 5 ziaren   (PLAN §15.2)
    wybrane ustawienia → trening na 3 foldach układu → ocena na foldzie układu
    (z kontrolami, w grupach liczby badań i w oknie dat)

B. Model końcowy (dla 1–2 konfiguracji wybranych w A):
    jedno strojenie na 4 układach roboczych (D3), te same zakresy i budżet
    trening na foldach 0–3, jedna ocena na foldzie 4
```

Część A to `PLAN_MODELOWANIA.md` §15 przeniesiony na 4 układy robocze. Część B to schemat D3 z `plan_szczegolowy.md`. Wynik części B na 4 układach jest zawyżony i tak go opisujemy; nieobciążony jest tylko wynik na foldzie 4. **[decyzja]** Czy robimy A, czy tylko B (prościej, ale wtedy porównanie rodzin jest obciążone na korzyść modeli z większą przestrzenią strojenia).

### Ustawienia Optuny (do zapisania przed startem)

| Ustawienie | Propozycja | Dlaczego |
|---|---|---|
| Sampler | `TPESampler(seed=…, multivariate=True)`, `n_startup_trials=10` (domyślne) | TPE dobrze działa przy kilku parametrach (Bergstra i in., 2011; Watanabe, 2023); wersja wielowymiarowa uwzględnia zależności parametrów |
| Liczba prób | 40 na rodzinę i układ, równa dla wszystkich rodzin | więcej prób przy naszym szumie to głównie więcej szczęśliwych trafień |
| Ziarna | stałe ziarno samplera; listy ukrytych 0–4 te same w każdej próbie; jedno ziarno modelu, stabilność osobno | inna maska w każdej próbie myli „lepszy model” z „łatwiejszym losowaniem” (PLAN §15.2) |
| Równoległość | `n_jobs=1` albo wspólna baza (`storage`) | przy równoległych próbach wynik nie jest powtarzalny co do bitu |
| Pruning | na start **bez** | tylko 3 foldy wewnętrzne, a modele są szybkie. Ewentualnie `MedianPruner` z raportem po każdym foldzie wewnętrznym dla wolnych modeli |
| Przestrzeń | mała: LR `C`, `l1_ratio`; boosting `learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`, liczba iteracji; PU Bagging wielkość podpróbki U (1×, 2×, 5× liczba P), liczba worków stała (50–100) | mniej wymiarów, mniej przeuczenia walidacji |
| Wczesne zatrzymanie | ustawić jawnie | w `HistGradientBoostingClassifier` `early_stopping="auto"` włącza się powyżej 10 tys. wierszy i dzieli trening losowo; liczba iteracji powinna być parametrem albo ustalona |
| Reguła wyboru | nie samo maksimum: najprostsza konfiguracja (silniejsza regularyzacja) w granicy jednego odchylenia standardowego od najlepszej | przy szumie ~2 pp różnice między czołowymi próbami są nieodróżnialne |

**Koszt (orientacyjnie):** 4 układy × 40 prób × 3 foldy wewnętrzne × 5 ziaren = 2 400 dopasowań na rodzinę. Regresja: minuty, boosting na ~25 tys. profili: rzędu godzin na laptopie. Imputacja nie mnoży się przez próby, bo nie zależy od etykiet (cache, PLAN §15.3).

### Jak nie stroić pod skróty

1. **Jawne skróty usuwamy z wejścia przed strojeniem:** żadnych dat, liczby rekordów ani nazw badań w cechach. Wybór cech i obsługi braków zapada wcześniej, na przeglądzie bez strojenia. **To nie wystarcza:** same wyniki badań niosą okres. Wśród chorych morfologia z rozmazem odróżnia lata sprzed 2020 od lat po 2021 z AUC 0,84, a przeliczenie WPT→INR zmienia się z latami (#31). Usunięcie dat odbiera modelowi jawny skrót, ale nie ten ukryty w wartościach.
2. **Cel strojenia: żaden wariant nie jest dobry.** **[decyzja]** Liczby z etapu 3 (RecallHidden@5%, foldy 0–3, #29, #31):
   - *cała pula*: najwięcej ukrytych (522 na ziarno, szum ok. ±2 pp), ale nagradza okres i wzorzec braków. Kontrola „wszystkie skróty” daje tu 76% z regresją i 97% z HGB;
   - *grupy liczby badań albo grupy braków*: usuwają tylko swój skrót, a okres zostaje. Kontrola okresu badań (regresja) daje w grupach liczby badań 55%, w grupach braków 46%; „wszystkie skróty” z HGB 96% i 90%. Grupy liczby badań pomijają też ok. 22% ukrytych: pacjenci z 4+ rekordami to sami chorzy, więc nie mają KOR do porównania;
   - *okno dat*: jedyny wariant bez skrótu okresu, ale tylko ok. 33 ukrytych na ziarno (±9 pp), a w walidacji wewnętrznej jednego układu ok. 25. Optuna dopasuje się tam do szumu.

   **Propozycja:** cel na całej puli albo w grupach traktujemy tylko jako kierunek przeszukiwania. O przyjęciu ustawień decyduje okno dat (punkty 3–4): ustawienia wybrane przez Optunę przyjmujemy tylko wtedy, gdy w oknie dat nie są gorsze od domyślnych (z przedziałem bootstrap). Mały budżet, mała przestrzeń i reguła jednego odchylenia ograniczają, jak mocno strojenie może się nauczyć okresu. Alternatywa do rozważenia: cel złożony, np. średnia z wyniku na całej puli i w oknie dat.
3. **W każdej próbie zapisujemy obok** (`trial.set_user_attr`): wynik w oknie dat, w grupach braków i przewagę nad kontrolą braków. Jeśli w kolejnych próbach wynik główny rośnie, a wynik w oknie dat nie, strojenie uczy się okresu.
4. **Zysk ze strojenia musi być widoczny także bez skrótów:** porównujemy ustawienia wybrane z domyślnymi na układach roboczych w grupach i w oknie. Jeśli zysk jest tylko w wyniku głównym, zostajemy przy ustawieniach domyślnych.
5. **Kontrole dostają ten sam budżet strojenia** co model (PLAN §14.1). Inaczej przewaga mierzy strojenie, a nie informację w wynikach badań.
6. **Optuna nie wybiera rodziny modelu** w części B. Wybór rodziny jest w części A i raportujemy wszystkie rodziny, także przegrane.

---

## 5. Propozycje z notatek Liwii

Notatki modelowe Liwii są w repo tylko jako przepisany zrzut z OneNote w `plan_szczegolowy.md`, sekcja 3. Na gałęziach `origin/master`, `origin/dataset_analysis_lf` i `origin/fix/data-lf` nie ma osobnych plików o XGBoost, LightGBM, TabNet ani AutoGluon (sprawdzone `git grep`).

| Propozycja | Ocena | Co robimy |
|---|---|---|
| XGBoost | mocny boosting, NaN natywnie, SHAP | wymienny z LightGBM i HGB; jeden boosting na start (sekcja 3) |
| LightGBM | jak wyżej, szybszy na dużych danych | kandydat na boosting po HGB albo zamiast niego **[decyzja]** |
| TabNet | za mało chorych, słabszy od boostingu w porównaniach | odkładamy |
| AutoGluon | optymalizuje P kontra U, nie zna list ukrytych | tylko jako górna granica, później |
| „Kilka możliwości dla PU” | sekcja 2 | naiwny, ważenie, PU Bagging na start; reszta później |
| Optuna: model w każdym foldzie, te same hiperparametry, średnia z foldów | poprawne (D3) | część B schematu; część A dodaje uczciwe porównanie rodzin |
| „Jak najmniejsze (?) metryki dla x foldów” | rozumiemy jako stabilność między foldami | odchylenie zapisujemy; reguła jednego odchylenia przy wyborze |
| „Dobrze dobrać metrykę w Optunie” | kluczowe: RecallHidden nagradza skróty, także okres zapisany w wynikach badań | cel do decyzji (sekcja 4); o przyjęciu ustawień decyduje okno dat |
| Trening końcowy na wszystkich danych roboczych, test „bardzo z boku” | poprawne (D1, D3) | część B: foldy 0–3, jedna ocena na foldzie 4 |
| „Parametr odcięcia jako zmienna do modelowania” | jeśli to q: nie stroimy go (#29); jeśli próg braków: to wariant cech (#49) | do dopytania Liwię |

---

## 6. Tabela porównawcza modeli

„Sens u nas”: czy ma sens przy ~590 widocznych chorych w treningu układu i ~25 tys. nieoznaczonych.

| Model | Sens u nas | Braki danych | Interpretacja | Ryzyko przeuczenia | Strojenie | Decyzja |
|---|---|---|---|---|---|---|
| Regresja logistyczna (L2, elastic net) | tak | wymaga imputacji (#47) | wysoka: współczynniki | niskie | 1–2 parametry | **start** |
| PU Bagging (baza: drzewa lub LR) | tak | zależnie od bazy | jak baza, uśredniona | niskie (uśrednianie) | wielkość podpróbki U | **start** |
| HistGradientBoosting | tak | natywnie | średnia: ważność permutacyjna | średnie, rośnie ze strojeniem | 4–5 parametrów | **start** (lub LightGBM) |
| LightGBM / XGBoost | tak | natywnie | średnia: SHAP wbudowany | średnie | 5–8 parametrów | zamiennik HGB |
| CatBoost | tak | natywnie (Min/Max) | średnia: SHAP | niższe (ordered boosting) | mało, dobre domyślne | opcja |
| Random Forest / ExtraTrees | tak | natywnie (RF od sklearn 1.4) | średnia | niskie | mało | tani wariant |
| EBM (model addytywny) | tak | zależnie od implementacji | wysoka: krzywe cech | niskie | mało | później, do interpretacji |
| TabNet | wątpliwy | wymaga imputacji | niska (maski uwagi) | wysokie | dużo | odkładamy |
| FT-Transformer | wątpliwy | wymaga imputacji | niska | wysokie | dużo, GPU | odkładamy |
| TabPFN v2 / 2.5 | możliwy z podpróbką U | natywnie | niska | niskie (bez strojenia) | prawie brak; GPU | później |
| AutoGluon | tylko górna granica | natywnie | niska (zespół modeli) | wysokie względem naszego celu | automatyczne | tylko S4 |

---

## 7. Decyzje dla zespołu

1. **Zestaw startowy:** regresja logistyczna, PU Bagging i jeden boosting. Który boosting: HistGradientBoosting (spójny z kontrolami) czy LightGBM?
2. **Schemat strojenia:** zagnieżdżone 4 × 3 na foldach roboczych (część A) plus D3 i fold 4 (część B), czy tylko D3?
3. **Cel Optuny:** cała pula, grupy (liczby badań albo braków) czy cel złożony z oknem dat? Żaden nie usuwa skrótu okresu, poza oknem dat, które jest za małe na sam cel. Propozycja: okno dat jako warunek przyjęcia ustawień (sekcja 4).
4. **Bramka przed strojeniem:** stroimy tylko wtedy, gdy model bez strojenia ma przewagę nad kontrolą braków w ocenie bez skrótów.
5. **Budżet i reguła wyboru:** 40 prób na rodzinę i układ, reguła jednego odchylenia; czy kontrole stroimy tym samym budżetem?

---

## Źródła

**Uczenie PU**
- Bekker J., Davis J. (2020). Learning from positive and unlabeled data: a survey. *Machine Learning* 109, 719–760. [arXiv:1811.04820](https://arxiv.org/abs/1811.04820)
- Elkan C., Noto K. (2008). Learning classifiers from only positive and unlabeled data. KDD. [PDF](https://cseweb.ucsd.edu/~elkan/posonly.pdf)
- Mordelet F., Vert J.-P. (2014). A bagging SVM to learn from positive and unlabeled examples. *Pattern Recognition Letters* 37, 201–209. [arXiv:1010.0772](https://arxiv.org/abs/1010.0772)
- Liu B., Lee W.S., Yu P.S., Li X. (2002). Partially supervised classification of text documents. ICML.
- Liu B., Dai Y., Li X., Lee W.S., Yu P.S. (2003). Building text classifiers using positive and unlabeled examples. ICDM.
- du Plessis M.C., Niu G., Sugiyama M. (2015). Convex formulation for learning from positive and unlabeled data. ICML. [PMLR](https://proceedings.mlr.press/v37/plessis15.html)
- Kiryo R., Niu G., du Plessis M.C., Sugiyama M. (2017). Positive-unlabeled learning with non-negative risk estimator. NeurIPS. [arXiv:1703.00593](https://arxiv.org/abs/1703.00593)
- Bekker J., Davis J. (2018). Estimating the class prior in positive and unlabeled data through decision tree induction (TIcE). AAAI. [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/11715)
- Ramaswamy H., Scott C., Tewari A. (2016). Mixture proportion estimation via kernel embeddings of distributions (KM). ICML. [PMLR](https://proceedings.mlr.press/v48/ramaswamy16.html)
- Jain S., White M., Radivojac P. (2016). Estimating the class prior and posterior from noisy positives and unlabeled data (AlphaMax). NeurIPS.
- Bekker J., Robberechts P., Davis J. (2019). Beyond the selected completely at random assumption for learning from positive and unlabeled data. ECML PKDD. [arXiv:1809.03207](https://arxiv.org/abs/1809.03207); kod: [ML-KULeuven/SAR-PU](https://github.com/ML-KULeuven/SAR-PU)
- Coudray O., Keribin C., Massart P., Pamphile P. (2023). Risk bounds for positive-unlabeled learning under the selected at random assumption. *JMLR* 24(107). [JMLR](https://jmlr.org/papers/v24/22-067.html)
- Kato M., Teshima T., Honda J. (2019). Learning from positive and unlabeled data with a selection bias. ICLR.
- Sakai T., Shimizu N. (2019). Covariate shift adaptation on learning from positive and unlabeled data. AAAI. [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/4411)
- Hammoudeh Z., Lowd D. (2020). Learning from positive and unlabeled data with arbitrary positive shift. NeurIPS. [arXiv:2002.10261](https://arxiv.org/abs/2002.10261)
- Saunders J.D., Freitas A.A. (2022). Evaluating the predictive performance of positive-unlabelled classifiers: a brief critical review and practical recommendations for improvement. *SIGKDD Explorations*. [arXiv:2206.02423](https://arxiv.org/abs/2206.02423)
- Li F. i in. (2022). Positive-unlabeled learning in bioinformatics and computational biology: a brief review. *Briefings in Bioinformatics* 23(1). [DOI](https://doi.org/10.1093/bib/bbab461)
- Vlak M.H.M. i in. (2011). Prevalence of unruptured intracranial aneurysms… *Lancet Neurology* 10(7), 626–636. [PubMed](https://pubmed.ncbi.nlm.nih.gov/21641282/)

**Modele tabelaryczne**
- Grinsztajn L., Oyallon E., Varoquaux G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS Datasets and Benchmarks. [arXiv:2207.08815](https://arxiv.org/abs/2207.08815)
- Shwartz-Ziv R., Armon A. (2022). Tabular data: deep learning is not all you need. *Information Fusion* 81, 84–90. [arXiv:2106.03253](https://arxiv.org/abs/2106.03253)
- McElfresh D. i in. (2023). When do neural nets outperform boosted trees on tabular data? NeurIPS Datasets and Benchmarks. [arXiv:2305.02997](https://arxiv.org/abs/2305.02997)
- Arik S.Ö., Pfister T. (2021). TabNet: attentive interpretable tabular learning. AAAI. [arXiv:1908.07442](https://arxiv.org/abs/1908.07442)
- Gorishniy Y., Rubachev I., Khrulkov V., Babenko A. (2021). Revisiting deep learning models for tabular data (FT-Transformer). NeurIPS. [arXiv:2106.11959](https://arxiv.org/abs/2106.11959)
- Hollmann N. i in. (2025). Accurate predictions on small data with a tabular foundation model (TabPFN v2). *Nature* 637, 319–326. [DOI](https://doi.org/10.1038/s41586-024-08328-6)
- Prior Labs (2025). TabPFN-2.5: advancing the state of the art in tabular foundation models. [arXiv:2511.08667](https://arxiv.org/abs/2511.08667); licencja: [karta modelu](https://huggingface.co/Prior-Labs/tabpfn_2_5)
- Erickson N. i in. (2020). AutoGluon-Tabular: robust and accurate AutoML for structured data. [arXiv:2003.06505](https://arxiv.org/abs/2003.06505); dokumentacja `TabularPredictor` (parametr `groups`): [auto.gluon.ai](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.html)
- Chen T., Guestrin C. (2016). XGBoost: a scalable tree boosting system. KDD. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)
- Ke G. i in. (2017). LightGBM: a highly efficient gradient boosting decision tree. NeurIPS. [NeurIPS](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)
- Prokhorenkova L. i in. (2018). CatBoost: unbiased boosting with categorical features. NeurIPS. [arXiv:1706.09516](https://arxiv.org/abs/1706.09516)
- Lou Y., Caruana R., Gehrke J., Hooker G. (2013). Accurate intelligible models with pairwise interactions (EBM). KDD.
- scikit-learn: [HistGradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) (NaN, `early_stopping`), [braki w drzewach](https://scikit-learn.org/stable/modules/ensemble.html#missing-values-support)

**Strojenie i walidacja**
- Akiba T. i in. (2019). Optuna: a next-generation hyperparameter optimization framework. KDD. [arXiv:1907.10902](https://arxiv.org/abs/1907.10902)
- Bergstra J., Bardenet R., Bengio Y., Kégl B. (2011). Algorithms for hyper-parameter optimization (TPE). NeurIPS.
- Watanabe S. (2023). Tree-structured Parzen estimator: understanding its algorithm components and their roles. [arXiv:2304.11127](https://arxiv.org/abs/2304.11127)
- Optuna: [TPESampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html), [pruners](https://optuna.readthedocs.io/en/stable/reference/pruners.html), [FAQ: powtarzalność](https://optuna.readthedocs.io/en/stable/faq.html)
- Varma S., Simon R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* 7, 91. [DOI](https://doi.org/10.1186/1471-2105-7-91)
- Cawley G.C., Talbot N.L.C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR* 11, 2079–2107. [JMLR](https://jmlr.org/papers/v11/cawley10a.html)
- scikit-learn: [walidacja zagnieżdżona](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
