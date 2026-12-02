# #48: co sprawdzały testy KS i KL

Pytanie prowadzącego brzmiało: czy testy KS i KL wykonane przed imputacją i po niej posłużyły do wyboru cech?

## Krótka odpowiedź

Nie posłużyły. Oba testy oceniały **jakość imputacji**, czyli to, czy uzupełnione wartości mają sensowny rozkład. Żadna cecha nie została na ich podstawie usunięta ani dodana. Do wyboru metody i parametrów imputacji użyto RMSE, a nie KS ani KL.

## Co dokładnie liczyły

| Test | Gdzie | Co porównuje | Do czego służył |
|---|---|---|---|
| **KL** (średnia dywergencja Kullbacka–Leiblera po kolumnach) | `2-imputation/final/evaluate.py` (`compute_kl_mean`), `2-imputation/mice-lk/mice_kl_evaluation.py` | rozkład wartości zmierzonych z rozkładem tej samej kolumny po imputacji | metryka raportowana obok RMSE i MAE w benchmarku metod (KNN, MICE, MissForest). Optuna minimalizowała **tylko RMSE** (`mice_extended_optuna.py`, `methods/*_optuna.py`: `return compute_rmse(...)`), a KL pełniła rolę kontrolną |
| **KS** (Kołmogorow–Smirnow) | `2-imputation/final/validate_imputed.py` | kompletne wiersze z całym zbiorem po imputacji, dla każdej z 38 kolumn, osobno KOR i NEURO | walidacja końcowej imputacji (RAPORT_IMPUTACJA.md, sekcja 4.6). Wynik: 38/38 kolumn z p ≤ 0,05 w każdej grupie |

KS w sekcji 4.6 nie mówi wiele, z dwóch powodów. Kompletne wiersze to wybiórcza część danych (około 21 tys. z 78 tys.), a przy tak dużych liczebnościach KS wykrywa każdą, nawet minimalną różnicę. Raport sam to zaznacza i za właściwą miarę jakości uznaje RMSE z benchmarku.

## Skąd w takim razie wziął się wybór cech

W czerwcu usunięto trzy cechy: CRP, MONO i %MONO (z 38 zostało 35). Zrobiono to na podstawie **analizy korelacji** w notatniku etapu 1 (`1-data-preparation/scripts-lf/aneurysm_data_merge.ipynb`, 08.06.2026), a nie testów KS/KL. Benchmark MICE na 35 cechach (RAPORT_IMPUTACJA.md, sekcja 4.7) tylko sprawdzał, czy imputacja nadal działa. Selekcję cofnięto 04.10.2026, bo była zrobiona na wszystkich danych przed podziałem na foldy. Od tego czasu projekt ma jeden zestaw 38 cech (RAPORT_SGKF_MICE.md, sekcje 2.6 i 4.5).

## Czy powtarzamy KS/KL na nowych foldach

**Starych testów nie trzeba powtarzać w tej samej formie.** Ich odpowiednik dla foldów już istnieje: `3-sgkf-split/sgkf/ocena_imputacji.py`. Skrypt ocenia imputację poza foldem:
- imputer jest dopasowany tylko na treningu foldu,
- maskowane są kompletne wiersze z części walidacyjnej,
- wynikiem są RMSE, MAE i KL tymi samymi funkcjami co w etapie 2.

Po zmianie układu foldów (fold 4 odłożony) ocenę uruchomiono ponownie 02.12 na foldach roboczych 0–3. Wynik jest w `3-sgkf-split/sgkf/results/ocena_imputacji.json`, a log w `results/logi/B4_ocena_imputacji.log`. Liczby są średnimi z 4 foldów w skali [0, 1]. Kolumna „względem średniej” to RMSE MICE podzielone przez RMSE uzupełniania średnią z treningu: 1 oznacza, że MICE nie jest lepsze od wpisania średniej.

| Maska | Grupa | RMSE | względem średniej | KL | poprzednio (5 foldów, 31.10) |
|---|---|---|---|---|---|
| losowe 10% komórek (jak w etapie 2) | KOR | 0,083 | 0,61 | 0,005 | RMSE 0,083 |
| | NEURO | 0,081 | 0,64 | 0,077 | RMSE 0,083 |
| braki całymi panelami (jak w prawdziwych danych) | KOR | 0,109 | **0,98** | 0,100 | RMSE 0,107 |
| | NEURO | 0,079 | **0,88** | 0,506 | RMSE 0,083 |

Zmiana układu foldów praktycznie nie zmieniła jakości imputacji.

Ważniejszy jest wniosek z masek „całymi panelami”, który był znany już w październiku. Gdy brakuje całego panelu badań, MICE jest niewiele lepsze od wpisania średniej. Uzupełnienia mają tylko 34% (KOR) i 53% (NEURO) rozrzutu prawdziwych wartości. W NEURO MICE uzupełnia około 26% komórek części oceny (w KOR około 12%).

Propozycja do przyjęcia przez zespół: KS na całym zbiorze nie wraca. Jakość imputacji raportujemy z `ocena_imputacji.py`, liczoną na foldach roboczych.

Niezależnie od KS/KL: różnice w brakach między KOR i NEURO oraz zestawy cech do porównania opisuje #49 (`4-pu-setup/braki_kor_neuro.py`). Ewentualny wybór cech ma się odbywać wewnątrz foldów 0–3, nie na całych danych.
