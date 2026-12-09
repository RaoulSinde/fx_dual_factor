"""Visual sanity-check report for raw and processed FX (FRED H.10) & interest-rate datasets.

Run directly from the project root:
    python3 -m tests.check_data
    python3 -m tests.check_data --refresh
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

# Ensure project root is on sys.path when executed as `python3 tests/check_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALL_RATE_CURRENCIES,
    BACKTEST_START_DATE,
    BIS_DAILY_RATE_AREAS,
    DAILY_RATE_LAG_BDAYS,
    FRED_DAILY_RATE_CODES,
    FRED_MONTHLY_LAG_MONTHS,
    FRED_SPOT_CODES,
    G10_CURRENCIES,
    INVERT_PAIRS,
    RATES_FALLBACK_RAW_PATH,
    RAW_DATA_DIR,
)
from src.data_loader import (
    build_and_save_dataset,
    download_raw_rates,
    download_raw_rates_monthly_fallback,
    download_raw_spot,
    load_processed_data,
    validate_data_freshness,
)


def print_header(title: str) -> None:
    """Print a formatted section header."""
    bar = "=" * 78
    print(f"\n{bar}\n  {title}\n{bar}")


def run_data_checks(force_refresh: bool = False) -> int:
    """Load (or refresh if --refresh) datasets and print quantitative sanity-check report."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    if force_refresh:
        spot_df, rates_df, vix_df = build_and_save_dataset(force_refresh=True)
    else:
        spot_df, rates_df, vix_df = load_processed_data(auto_build=False)

    checks_ok = True

    # 1. Date Range & Dimensions
    print_header("1. PLAGE DE DATES & DIMENSIONS (SPOT FRED H.10 + TAUX COURTS QUOTIDIENS FRED/BIS)")
    print(f"Spot FX (XXX/USD) : {spot_df.index.min().date()} -> {spot_df.index.max().date()} "
          f"({len(spot_df)} jours ouvrés, {spot_df.shape[1]} devises)")
    print(f"Taux courts (dec) : {rates_df.index.min().date()} -> {rates_df.index.max().date()} "
          f"({len(rates_df)} jours ouvrés, {rates_df.shape[1]} devises) [rates_short_term_decimal]")
    print(f"VIX (journalier)  : {vix_df.index.min().date()} -> {vix_df.index.max().date()} "
          f"({len(vix_df)} jours ouvrés)")
    print(f"Codes FRED Spot   : {FRED_SPOT_CODES}")
    print(f"Taux quot. FRED   : {FRED_DAILY_RATE_CODES} | BIS WS_CBPOL : {BIS_DAILY_RATE_AREAS}")
    print(f"Paires inversées  : {INVERT_PAIRS} (converties de USD/XXX -> XXX/USD)")

    # 1b. Raw Freshness & Internal Gap Audit (BEFORE .ffill())
    print_header("1b. FRAÎCHEUR ET TROUS INTERNES DES DONNÉES BRUTES (AVANT .ffill())")
    raw_spot = download_raw_spot(force_refresh=False)
    raw_rates = download_raw_rates(force_refresh=False)
    raw_rates_fb = download_raw_rates_monthly_fallback(force_refresh=False)
    freshness = validate_data_freshness(
        raw_spot=raw_spot,
        raw_rates=raw_rates,
        raw_rates_monthly_fallback=raw_rates_fb,
        strict=False,
    )
    print(f"Date de référence brute (as_of_date) : {freshness.as_of_date.date()}")
    print("Taux bruts (avant .ffill()) :")
    for ccy in ALL_RATE_CURRENCIES:
        inf = freshness.rates[ccy]
        last_str = inf.last_valid_date.strftime("%Y-%m-%d") if inf.last_valid_date else "NONE"
        status = "STALE" if inf.is_stale else "OK"
        print(
            f"  {ccy:4s} | last_raw={last_str} | retard={inf.trailing_stale_bdays:3d} j.o. "
            f"| max_trou_interne={inf.max_internal_gap_bdays:3d} j.o. | {status}"
        )
    if not freshness.is_healthy:
        checks_ok = False
    print(
        f"Statut global fraîcheur : {'OK (0 série périmée)' if freshness.is_healthy else 'ALERTE'}"
    )

    # 2. Missing Values After BACKTEST_START_DATE
    print_header(f"2. VALEURS MANQUANTES APRÈS {BACKTEST_START_DATE}")
    spot_post_start = spot_df.loc[BACKTEST_START_DATE:]
    rates_post_start = rates_df.loc[BACKTEST_START_DATE:]
    vix_post_start = vix_df.loc[BACKTEST_START_DATE:]

    missing_spot = spot_post_start.isna().sum()
    missing_rates = rates_post_start.isna().sum()
    missing_vix = int(vix_post_start["VIX"].isna().sum())

    print("Spot FX (NaN par devise) :")
    print(missing_spot.to_string())
    print(f"Total NaN Spot FX >= {BACKTEST_START_DATE} : {int(missing_spot.sum())}")

    print("\nTaux courts quotidiens (NaN par devise) :")
    print(missing_rates.to_string())
    print(f"Total NaN Taux >= {BACKTEST_START_DATE} : {int(missing_rates.sum())}")

    print(f"\nTotal NaN VIX >= {BACKTEST_START_DATE}     : {missing_vix}")
    if int(missing_spot.sum()) > 0 or int(missing_rates.sum()) > 0 or missing_vix > 0:
        checks_ok = False

    # 3. JPY/USD Cumulative Return 2022-2024 (Inversion Sanity Check)
    print_header("3. CONTRÔLE D'INVERSION — RENDEMENT CUMULÉ DU JPY/USD (2022–2024)")
    jpy_2022_2024 = spot_df.loc["2022-01-01":"2024-12-31", "JPY"].dropna()
    jpy_start_date = jpy_2022_2024.index[0].date()
    jpy_end_date = jpy_2022_2024.index[-1].date()
    jpy_start_px = float(jpy_2022_2024.iloc[0])
    jpy_end_px = float(jpy_2022_2024.iloc[-1])
    jpy_cum_ret = (jpy_end_px / jpy_start_px) - 1.0

    print(f"Période analysée       : {jpy_start_date} -> {jpy_end_date}")
    print(f"JPY/USD début (2022)   : {jpy_start_px:.6f}  (soit USD/JPY ≈ {1.0 / jpy_start_px:.2f})")
    print(f"JPY/USD fin   (2024)   : {jpy_end_px:.6f}  (soit USD/JPY ≈ {1.0 / jpy_end_px:.2f})")
    print(f"Rendement cumulé JPY   : {jpy_cum_ret:+.2%}")
    if jpy_cum_ret < -0.15:
        print("STATUT                 : OK (fortement négatif -> cohérent avec la dépréciation du Yen 2022-2024)")
    else:
        checks_ok = False
        print("STATUT                 : ALERTE (vérifier l'inversion USD/JPY -> JPY/USD !)")

    # 4. NOK/USD Check Around 2020-03-20 (Bad-Tick Elimination Verification)
    print_header("4. CONTRÔLE QUALITÉ FRED H.10 — MOUVEMENT NOK/USD LE 20 MARS 2020")
    nok_window = spot_df.loc["2020-03-17":"2020-03-25", "NOK"]
    nok_ret_window = spot_df["NOK"].pct_change().loc["2020-03-18":"2020-03-25"]
    for dt in nok_ret_window.index:
        px = float(nok_window.loc[dt])
        ret = float(nok_ret_window.loc[dt])
        print(f"  {dt.date()} | NOK/USD = {px:.6f} (USD/NOK = {1.0 / px:.4f}) | r_jour = {ret:+.2%}")
    nok_mar20_ret = float(nok_ret_window.loc["2020-03-20"])
    nok_ok = abs(nok_mar20_ret) < 0.15
    if not nok_ok:
        checks_ok = False
    print(f"STATUT BAD TICK NOK 2020-03-20 : {'OK (aucun spike aberrant)' if nok_ok else 'ALERTE'}")

    # Top 5 largest absolute daily Spot FX moves since 2001-01-01
    rets_post = spot_df.pct_change().loc[BACKTEST_START_DATE:]
    top5 = rets_post.abs().stack().sort_values(ascending=False).head(5)
    print(f"\nTop 5 plus forts mouvements journaliers absolus (toutes devises >= {BACKTEST_START_DATE}) :")
    for (dt, ccy), _ in top5.items():
        print(f"  {dt.date()} | {ccy}/USD | r_jour = {float(rets_post.loc[dt, ccy]):+.2%}")

    # 5. USD & EUR Short-Term Rates in 2024 (Decimal Conversion Sanity Check)
    print_header("5. NIVEAUX DES TAUX COURTS USD & EUR EN 2024 (FORMAT DÉCIMAL)")
    rates_2024 = rates_df.loc["2024-01-01":"2024-12-31", ["USD", "EUR"]]
    for ccy in ["USD", "EUR"]:
        s = rates_2024[ccy]
        print(
            f"{ccy} 2024 | min={s.min():.5f} ({s.min()*100:.2f}%) | "
            f"mean={s.mean():.5f} ({s.mean()*100:.2f}%) | "
            f"max={s.max():.5f} ({s.max()*100:.2f}%) | "
            f"fin 2024={s.iloc[-1]:.5f} ({s.iloc[-1]*100:.2f}%)"
        )

    # 6. Anti-Look-Ahead Lag Verification on Daily Rates (+1 bday) & Monthly BoJ Fallback (+2m)
    print_header(
        f"6. CONTRÔLE ANTI-LOOK-AHEAD (TAUX QUOTIDIENS +{DAILY_RATE_LAG_BDAYS}j OUVRÉ "
        f"& FALLBACK +{FRED_MONTHLY_LAG_MONTHS} MOIS)"
    )
    # Check daily lag on ECBDFR step change (e.g. 2024-06-12 ECB cut: 4.00% -> 3.75%)
    eur_raw_changes = raw_rates["EUR"].dropna().diff().abs() > 1e-6
    change_dates = raw_rates["EUR"].dropna().index[eur_raw_changes]
    bday_changes = [d for d in change_dates if d in rates_df.index and d >= pd.Timestamp("2024-01-01")]
    if bday_changes:
        chg_dt = bday_changes[0]
        next_bd = rates_df.index[rates_df.index.get_loc(chg_dt) + 1]
        raw_val = float(raw_rates.loc[chg_dt, "EUR"]) / 100.0
        proc_same_day = float(rates_df.loc[chg_dt, "EUR"])
        proc_next_day = float(rates_df.loc[next_bd, "EUR"])
        print(f"Changement brut EUR ({chg_dt.date()}) : {raw_val:.5f}")
        print(f"Taux traité EUR visible le {chg_dt.date()} (avant publication) : {proc_same_day:.5f}")
        print(f"Taux traité EUR visible le {next_bd.date()} (+1j ouvré)       : {proc_next_day:.5f}")
        daily_lag_ok = abs(proc_next_day - raw_val) < 1e-9 and abs(proc_same_day - raw_val) > 1e-6
        if not daily_lag_ok:
            checks_ok = False
        print(f"STATUT DÉCALAGE QUOTIDIEN (+{DAILY_RATE_LAG_BDAYS}j ouvré) : {'OK' if daily_lag_ok else 'ERREUR'}")

    # Check +2m monthly lag on JPY QE fallback on a date where rate actually changed
    if RATES_FALLBACK_RAW_PATH.exists():
        sample_m = pd.Timestamp("2016-03-01")  # BoJ NIRP fallback drop: 0.030% -> -0.003%
        visible_m = sample_m + pd.DateOffset(months=FRED_MONTHLY_LAG_MONTHS)
        raw_jpy_m = float(raw_rates_fb.loc[sample_m, "JPY"]) / 100.0
        vis_bd = rates_df.index[rates_df.index >= visible_m][0]
        prev_bd = rates_df.index[rates_df.index < visible_m][-1]
        proc_before = float(rates_df.loc[prev_bd, "JPY"])
        proc_on = float(rates_df.loc[vis_bd, "JPY"])
        fb_lag_ok = abs(proc_on - raw_jpy_m) < 1e-9 and abs(proc_before - raw_jpy_m) > 1e-6
        if not fb_lag_ok:
            checks_ok = False
        print(
            f"Fallback mensuel JPY brut {sample_m.date()} ({raw_jpy_m:.6f}) -> "
            f"avant={prev_bd.date()} ({proc_before:.6f}) | visible={vis_bd.date()} ({proc_on:.6f}) : "
            f"{'OK' if fb_lag_ok else 'ERREUR'}"
        )

    # 7. Latest Snapshot Across All G10 Currencies
    print_header("7. DERNIER SNAPSHOT DES DONNÉES TRAITÉES (XXX/USD & TAUX COURTS)")
    latest_date = spot_df.index[-1]
    snapshot = pd.DataFrame(
        {
            "Spot (XXX/USD)": spot_df.loc[latest_date, G10_CURRENCIES],
            "Short Rate (dec)": rates_df.loc[latest_date, G10_CURRENCIES],
            "Carry vs USD (dec)": rates_df.loc[latest_date, G10_CURRENCIES]
            - rates_df.loc[latest_date, "USD"],
        }
    )
    print(f"Date du dernier point : {latest_date.date()} (USD Short Rate = {rates_df.loc[latest_date, 'USD']:.5f})")
    print(snapshot.to_string(float_format=lambda x: f"{x:.6f}"))
    print()

    return 0 if checks_ok else 1


if __name__ == "__main__":
    refresh_flag = "--refresh" in sys.argv
    raise SystemExit(run_data_checks(force_refresh=refresh_flag))
