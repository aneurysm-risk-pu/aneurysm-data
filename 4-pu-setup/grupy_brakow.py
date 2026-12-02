"""
grupy_brakow.py
===============

#50: grupy pacjentów o podobnych brakach (tych samych wykonanych badaniach).

Po co: model może odróżniać KOR od NEURO po tym, JAKIE badania komuś zlecono,
a nie po ich wartościach. W grupie, w której wszyscy mają wykonane te same
badania, tego skrótu nie ma, więc wynik modelu w takiej grupie mówi więcej.

Reguła przypisania (bez etykiety, ta sama dla każdego pacjenta):
  - 36 badań dzielimy na 8 bloków zlecanych razem (BLOKI z opcje_fakty.py,
    wyznaczone z samej macierzy braków),
  - blok jest „wykonany” u pacjenta, jeśli co najmniej jedna jego cecha była
    zmierzona w którymkolwiek rekordzie pacjenta (tak jak w profilu pacjenta
    liczonym ze wszystkich rekordów; #30 może to zmienić, np. na pierwszy rekord),
  - grupa pacjenta = ciąg 0/1 dla 8 bloków, np. 11011100.

Reguła nie korzysta z etykiety, więc przypisujemy nią wszystkich pacjentów,
także z foldu 4 (będzie potrzebne przy ocenie końcowej). Liczebności KOR/NEURO
i listę grup mieszanych liczymy tylko na foldach roboczych 0–3.

Wynik:
  results/grupy_brakow.csv            grupy: wzorzec, wykonane bloki, liczba KOR i NEURO
                                      (foldy 0–3), czy grupa jest mieszana
  results/grupy_brakow_pacjenci.csv   patient_id -> grupa (wszyscy pacjenci, bez etykiety;
                                      w tym samym trybie co pacjent_fold.csv)
  results/grupy_brakow.json           podsumowanie

Uruchomienie:
    python 4-pu-setup/grupy_brakow.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

TU = Path(__file__).parent
sys.path.insert(0, str(TU.parent / "3-sgkf-split" / "sgkf"))
from podzial import (FOLD_TESTOWY, KOL_ETYKIETA, KOL_PACJENT, wczytaj_podzial,  # noqa: E402
                     wczytaj_rekordy)
from opcje_fakty import BLOKI  # noqa: E402

WYNIKI = TU / "results"
MIN_W_GRUPIE = 20   # grupa mieszana: co najmniej tylu pacjentów KOR i tylu NEURO (foldy 0–3)


def przypisz_grupy(df: pd.DataFrame) -> pd.Series:
    """patient_id -> wzorzec 8 bloków (1 = blok wykonany choć raz). Nie używa etykiety."""
    wykonane = pd.DataFrame({b: df[kol].notna().any(axis=1) for b, kol in BLOKI.items()})
    na_pacjenta = wykonane.groupby(df[KOL_PACJENT]).max()
    return na_pacjenta.astype(int).astype(str).agg("".join, axis=1).rename("grupa")


def opis(wzorzec: str) -> str:
    bloki = [b for b, z in zip(BLOKI, wzorzec) if z == "1"]
    return ", ".join(bloki) if bloki else "(brak badań)"


def tabela_grup(grupa: pd.Series, etykieta: pd.Series, min_w_grupie: int = MIN_W_GRUPIE) -> pd.DataFrame:
    t = pd.crosstab(grupa, etykieta).reindex(columns=[0, 1], fill_value=0)
    t.columns = ["KOR", "NEURO"]
    t["bloki_wykonane"] = [opis(w) for w in t.index]
    t["mieszana"] = (t["KOR"] >= min_w_grupie) & (t["NEURO"] >= min_w_grupie)
    t["udzial_NEURO_w_grupie"] = (t["NEURO"] / (t["KOR"] + t["NEURO"])).round(4)
    t.index.name = "grupa"
    return t.sort_values("NEURO", ascending=False)


def main() -> None:
    przydzial, _ = wczytaj_podzial()
    df = wczytaj_rekordy()
    grupa = przypisz_grupy(df)
    assert set(grupa.index) == set(przydzial.index)

    robocze = przydzial.index[przydzial != FOLD_TESTOWY]
    etykieta = df.groupby(KOL_PACJENT)[KOL_ETYKIETA].max().loc[robocze]
    t = tabela_grup(grupa.loc[robocze], etykieta)
    # Wzorzec „choć raz” zależy od liczby rekordów: kto ma więcej rekordów, częściej ma wszystko.
    # Mediana liczby rekordów w grupie pokazuje, czy grupa wyrównuje też ten czynnik (#30).
    n_rek = df.groupby(KOL_PACJENT).size().loc[robocze]
    med = n_rek.groupby([grupa.loc[robocze], etykieta]).median().unstack().reindex(columns=[0, 1])
    t["mediana_rekordow_KOR"] = med[0].reindex(t.index)
    t["mediana_rekordow_NEURO"] = med[1].reindex(t.index)

    WYNIKI.mkdir(exist_ok=True)
    t.to_csv(WYNIKI / "grupy_brakow.csv")
    grupa.sort_index().to_frame().to_csv(WYNIKI / "grupy_brakow_pacjenci.csv")

    mieszane = t[t["mieszana"]]
    n_kor, n_neuro = int((etykieta == 0).sum()), int((etykieta == 1).sum())
    podsumowanie = {
        "kolejnosc_blokow_we_wzorcu": list(BLOKI),
        "regula": "blok wykonany = co najmniej jedna cecha bloku zmierzona w którymkolwiek rekordzie pacjenta",
        "min_pacjentow_kazdej_grupy_w_grupie_mieszanej": MIN_W_GRUPIE,
        "foldy_0_3": {"pacjenci_KOR": n_kor, "pacjenci_NEURO": n_neuro, "liczba_grup": int(len(t)),
                      "liczba_grup_mieszanych": int(len(mieszane)),
                      "NEURO_w_grupach_mieszanych": int(mieszane["NEURO"].sum()),
                      "udzial_NEURO_w_grupach_mieszanych": round(mieszane["NEURO"].sum() / n_neuro, 4),
                      "KOR_w_grupach_mieszanych": int(mieszane["KOR"].sum()),
                      "udzial_KOR_w_grupach_mieszanych": round(mieszane["KOR"].sum() / n_kor, 4),
                      "NEURO_w_grupach_bez_KOR": int(t.loc[t["KOR"] == 0, "NEURO"].sum())},
        "grupy_mieszane": {w: {"bloki": r["bloki_wykonane"], "KOR": int(r["KOR"]), "NEURO": int(r["NEURO"]),
                               "mediana_rekordow_KOR": float(r["mediana_rekordow_KOR"]),
                               "mediana_rekordow_NEURO": float(r["mediana_rekordow_NEURO"])}
                           for w, r in mieszane.iterrows()},
        "pacjenci_przypisani_wszystkie_foldy": int(len(grupa)),
    }
    (WYNIKI / "grupy_brakow.json").write_text(json.dumps(podsumowanie, ensure_ascii=False, indent=2),
                                              encoding="utf-8")

    f = podsumowanie["foldy_0_3"]
    print(f"Kolejność bloków we wzorcu: {', '.join(BLOKI)}")
    print(f"Foldy 0–3: {n_kor:,} KOR, {n_neuro:,} NEURO, {f['liczba_grup']} grup; "
          f"mieszanych (>= {MIN_W_GRUPIE} KOR i >= {MIN_W_GRUPIE} NEURO): {f['liczba_grup_mieszanych']}")
    print(f"  NEURO w grupach mieszanych: {f['NEURO_w_grupach_mieszanych']:,} ({f['udzial_NEURO_w_grupach_mieszanych']:.1%}); "
          f"KOR: {f['KOR_w_grupach_mieszanych']:,} ({f['udzial_KOR_w_grupach_mieszanych']:.1%}); "
          f"NEURO w grupach bez żadnego KOR: {f['NEURO_w_grupach_bez_KOR']}")
    with pd.option_context("display.width", 200, "display.max_colwidth", 90):
        print(mieszane[["KOR", "NEURO", "udzial_NEURO_w_grupie", "mediana_rekordow_KOR",
                        "mediana_rekordow_NEURO", "bloki_wykonane"]].to_string())
    print(f"\nPrzypisano {len(grupa):,} pacjentów (wszystkie foldy). Zapisano results/grupy_brakow*.")


if __name__ == "__main__":
    main()
