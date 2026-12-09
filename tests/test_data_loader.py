"""Unit tests for data_loader standardization, bounded forward-fill, freshness checks,
and graceful stale-currency exclusion in portfolio construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import (
    ALL_RATE_CURRENCIES,
    BACKTEST_START_DATE,
    G10_CURRENCIES,
    LEGACY_RATES_PROCESSED_PATH,
    RATES_FALLBACK_RAW_PATH,
    RATES_PROCESSED_PATH,
    RAW_DATA_DIR,
)
from src.data_loader import (
    align_to_business_days,
    apply_anti_lookahead_lag,
    apply_daily_rate_lag,
    convert_rates_to_decimal,
    invert_usd_base_pairs,
    load_processed_data,
    refresh_market_data_live,
    validate_data_freshness,
)
from src.portfolio import build_portfolio


def test_invert_usd_base_pairs_and_non_positive_guard():
    """Verify USD/XXX pairs are inverted (1/S), XXX/USD kept intact, and <= 0 masked to NaN."""
    dates = pd.bdate_range("2024-01-01", periods=3)
    raw = pd.DataFrame(
        {
            "EUR": [1.10, 1.20, -1.0],
            "JPY": [150.0, 0.0, 160.0],
            "CHF": [0.90, 0.80, 1.00],
        },
        index=dates,
    )
    std = invert_usd_base_pairs(raw)
    assert std.loc[dates[0], "EUR"] == pytest.approx(1.10)
    assert np.isnan(std.loc[dates[2], "EUR"])
    assert std.loc[dates[0], "JPY"] == pytest.approx(1.0 / 150.0)
    assert np.isnan(std.loc[dates[1], "JPY"])
    assert std.loc[dates[2], "JPY"] == pytest.approx(1.0 / 160.0)
    assert std.loc[dates[0], "CHF"] == pytest.approx(1.0 / 0.90)


def test_convert_rates_to_decimal_and_scale_guard():
    """Verify percent->decimal conversion and error on already-too-large values."""
    dates = pd.bdate_range("2024-01-01", periods=2)
    df = pd.DataFrame({"USD": [5.25, 4.75], "CHF": [-0.50, 0.0]}, index=dates)
    dec = convert_rates_to_decimal(df)
    assert dec.loc[dates[0], "USD"] == pytest.approx(0.0525)
    assert dec.loc[dates[0], "CHF"] == pytest.approx(-0.0050)

    bad = pd.DataFrame({"USD": [60.0, 5.0]}, index=dates)
    with pytest.raises(ValueError, match="> 50%"):
        convert_rates_to_decimal(bad)


def test_apply_daily_rate_lag_and_validation():
    """Daily rates must shift forward by >= 1 business day."""
    dates = pd.bdate_range("2024-01-01", periods=4)
    df = pd.DataFrame({"USD": [0.05, 0.05, 0.04, 0.04]}, index=dates)
    lagged = apply_daily_rate_lag(df, lag_bdays=1)
    assert np.isnan(lagged.iloc[0, 0])
    assert lagged.iloc[1, 0] == pytest.approx(0.05)
    assert lagged.iloc[2, 0] == pytest.approx(0.05)
    assert lagged.iloc[3, 0] == pytest.approx(0.04)

    with pytest.raises(ValueError):
        apply_daily_rate_lag(df, lag_bdays=0)


def test_apply_anti_lookahead_lag_two_months():
    """Monthly fallback series shifts forward by +2 months by default."""
    idx = pd.to_datetime(["2024-01-01", "2024-02-01"])
    df = pd.DataFrame({"JPY": [0.001, 0.002]}, index=idx)
    lagged = apply_anti_lookahead_lag(df)
    assert list(lagged.index) == list(pd.to_datetime(["2024-03-01", "2024-04-01"]))


def test_align_to_business_days_caps_ffill_and_forbids_bfill():
    """Bounded ffill fills <= max_ffill_days, masks older stale cells to NaN, and never bfills."""
    bidx = pd.bdate_range("2026-01-01", periods=30)
    # EUR only observed on day 5 (2026-01-08); days 0..4 have no prior data -> must stay NaN (no bfill!)
    raw = pd.DataFrame(
        {
            "USD": np.linspace(4.0, 4.2, len(bidx)),
            "EUR": [np.nan] * len(bidx),
        },
        index=bidx,
    )
    raw.iloc[5, raw.columns.get_loc("EUR")] = 2.0

    aligned = align_to_business_days(raw, bidx, max_ffill_days=10)
    # Days 0..4 before first observation must remain NaN (no bfill)
    assert aligned["EUR"].iloc[:5].isna().all()
    # Days 5..15 (age 0..10 bdays) must be filled with 2.0
    assert (aligned["EUR"].iloc[5:16] == 2.0).all()
    # Days 16..29 (age >= 11 bdays > 10) must become NaN rather than staying frozen
    assert aligned["EUR"].iloc[16:].isna().all()
    # USD is fresh throughout
    assert aligned["USD"].notna().all()


def test_validate_data_freshness_detects_stale_and_passes_fresh():
    """Freshness validator catches stale raw rates before ffill and raises when strict=True."""
    bidx = pd.bdate_range("2026-01-01", periods=40)
    raw_spot = pd.DataFrame(
        {ccy: np.ones(len(bidx)) for ccy in G10_CURRENCIES},
        index=bidx,
    )
    raw_rates = pd.DataFrame(
        {ccy: np.full(len(bidx), 3.0) for ccy in ALL_RATE_CURRENCIES},
        index=bidx,
    )

    rep_ok = validate_data_freshness(raw_spot, raw_rates, start_date="2026-01-01", strict=True)
    assert rep_ok.is_healthy
    assert rep_ok.stale_rate_currencies == []

    # Freeze EUR and GBP after day 10 (trailing stale = 29 bdays > 15)
    raw_rates.loc[bidx[11]:, "EUR"] = np.nan
    raw_rates.loc[bidx[11]:, "GBP"] = np.nan

    rep_bad = validate_data_freshness(raw_spot, raw_rates, start_date="2026-01-01", strict=False)
    assert not rep_bad.is_healthy
    assert set(rep_bad.stale_rate_currencies) == {"EUR", "GBP"}
    assert rep_bad.rates["EUR"].trailing_stale_bdays == 29

    with pytest.raises(ValueError, match="EUR"):
        validate_data_freshness(raw_spot, raw_rates, start_date="2026-01-01", strict=True)


@pytest.mark.parametrize("g10_method", ["risk_parity_dual", "continuous", "top_bottom"])
def test_stale_currency_excluded_gracefully_in_portfolio(g10_method: str):
    """When one currency's rate turns NaN after bounded ffill, it gets 0.0 weight while
    the remaining 8 currencies still produce valid, bounded portfolio weights.
    """
    rng = np.random.default_rng(123)
    bidx = pd.bdate_range("2024-01-01", periods=360)
    rets = rng.normal(0.0, 0.005, size=(len(bidx), len(G10_CURRENCIES)))
    spot = pd.DataFrame(np.exp(np.cumsum(rets, axis=0)), index=bidx, columns=G10_CURRENCIES)
    rates = pd.DataFrame(
        {ccy: 0.02 + 0.003 * i for i, ccy in enumerate(ALL_RATE_CURRENCIES)},
        index=bidx,
    )
    # Expire EUR rate for the final 25 business days
    rates.loc[bidx[-25]:, "EUR"] = np.nan

    port = build_portfolio(
        spot=spot,
        rates=rates,
        stage="stage_c",
        g10_method=g10_method,  # type: ignore[arg-type]
        rebalance_freq="weekly",
        rebalance_buffer=0.05,
    )
    last_w = port.weights.iloc[-1]
    assert last_w.notna().all()
    assert last_w["EUR"] == pytest.approx(0.0, abs=1e-12)
    assert float(last_w.abs().sum()) > 0.1
    assert float(last_w.abs().sum()) <= 4.0 + 1e-12


def test_local_raw_datasets_are_fresh_and_processed_complete():
    """Verify local raw datasets pass strict freshness before ffill and processed data has 0 NaNs."""
    raw_spot = pd.read_csv(RAW_DATA_DIR / "spot_raw.csv", index_col=0, parse_dates=True)
    raw_rates = pd.read_csv(RAW_DATA_DIR / "rates_raw.csv", index_col=0, parse_dates=True)
    raw_fb = (
        pd.read_csv(RATES_FALLBACK_RAW_PATH, index_col=0, parse_dates=True)
        if RATES_FALLBACK_RAW_PATH.exists()
        else None
    )
    report = validate_data_freshness(
        raw_spot=raw_spot,
        raw_rates=raw_rates,
        raw_rates_monthly_fallback=raw_fb,
        strict=True,
    )
    assert report.is_healthy

    spot_df, rates_df, vix_df = load_processed_data(auto_build=False)
    assert int(spot_df.loc[BACKTEST_START_DATE:].isna().sum().sum()) == 0
    assert int(rates_df.loc[BACKTEST_START_DATE:].isna().sum().sum()) == 0
    assert int(vix_df.loc[BACKTEST_START_DATE:].isna().sum().sum()) == 0


def test_processed_spot_fred_guards_bad_tick_nok_and_jpy_inversion():
    """Verify FRED H.10 processed data is free of Yahoo NOK 2020-03-20 bad tick
    and reflects 2022-2024 JPY/USD depreciation (< -15%) after USD/JPY inversion.
    """
    spot_df, _, _ = load_processed_data(auto_build=False)

    nok_ret_mar20 = float(spot_df["NOK"].pct_change().loc["2020-03-20"])
    assert abs(nok_ret_mar20) < 0.15, f"Unexpected NOK 2020-03-20 spike: {nok_ret_mar20:.2%}"

    jpy_22_24 = spot_df.loc["2022-01-01":"2024-12-31", "JPY"].dropna()
    jpy_cum = float(jpy_22_24.iloc[-1] / jpy_22_24.iloc[0] - 1.0)
    assert jpy_cum < -0.15, f"JPY/USD inversion check failed: cum_ret={jpy_cum:.2%}"


def test_rates_short_term_path_and_legacy_fallback(tmp_path, monkeypatch):
    """Verify `RATES_PROCESSED_PATH` uses `rates_short_term_decimal.parquet` and
    `load_processed_data(auto_build=False)` falls back to `LEGACY_RATES_PROCESSED_PATH`
    when only the legacy filename exists.
    """
    import src.data_loader as dl

    assert RATES_PROCESSED_PATH.name == "rates_short_term_decimal.parquet"
    assert LEGACY_RATES_PROCESSED_PATH.name == "rates_3m_decimal.parquet"

    bidx = pd.bdate_range("2024-01-01", periods=10)
    spot = pd.DataFrame({c: np.ones(10) for c in G10_CURRENCIES}, index=bidx)
    rates = pd.DataFrame({c: np.full(10, 0.03) for c in ALL_RATE_CURRENCIES}, index=bidx)
    vix = pd.DataFrame({"VIX": np.full(10, 15.0)}, index=bidx)

    spot_p = tmp_path / "spot_xxx_usd.parquet"
    new_rates_p = tmp_path / "rates_short_term_decimal.parquet"
    leg_rates_p = tmp_path / "rates_3m_decimal.parquet"
    vix_p = tmp_path / "vix_daily.parquet"

    spot.to_parquet(spot_p)
    rates.to_parquet(leg_rates_p)
    vix.to_parquet(vix_p)

    monkeypatch.setattr(dl, "SPOT_PROCESSED_PATH", spot_p)
    monkeypatch.setattr(dl, "RATES_PROCESSED_PATH", new_rates_p)
    monkeypatch.setattr(dl, "LEGACY_RATES_PROCESSED_PATH", leg_rates_p)
    monkeypatch.setattr(dl, "VIX_PROCESSED_PATH", vix_p)

    s_out, r_out, v_out = dl.load_processed_data(auto_build=False)
    assert list(s_out.columns) == G10_CURRENCIES
    assert list(r_out.columns) == ALL_RATE_CURRENCIES
    assert "VIX" in v_out.columns


def test_refresh_market_data_live_mocked_and_stale_fallback(tmp_path, monkeypatch):
    """Verify `refresh_market_data_live` updates tmp cache when fresh, and preserves
    existing cache intact when downloaded data fails freshness validation or raises.
    """
    import src.data_loader as dl

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()
    proc_dir.mkdir()

    bidx = pd.bdate_range("2000-09-01", "2024-06-28", freq="B")
    base_spot = pd.DataFrame(
        {c: np.full(len(bidx), 150.0 if c == "JPY" else 1.1) for c in G10_CURRENCIES},
        index=bidx,
    )
    base_rates = pd.DataFrame({c: np.full(len(bidx), 3.0) for c in ALL_RATE_CURRENCIES}, index=bidx)
    base_vix = pd.DataFrame({"VIX": np.full(len(bidx), 16.0)}, index=bidx)
    fb_idx = pd.date_range("2000-01-01", "2024-04-01", freq="MS")
    base_fb = pd.DataFrame({"JPY": np.full(len(fb_idx), 0.1)}, index=fb_idx)

    # Seed initial local cache in tmp_path
    base_spot.to_csv(raw_dir / "spot_raw.csv")
    base_rates.to_csv(raw_dir / "rates_raw.csv")
    base_fb.to_csv(raw_dir / "rates_jpy_fallback_monthly_raw.csv")
    base_vix.to_csv(raw_dir / "vix_raw.csv")

    monkeypatch.setattr(dl, "RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr(dl, "PROCESSED_DATA_DIR", proc_dir)
    monkeypatch.setattr(dl, "SPOT_PROCESSED_PATH", proc_dir / "spot_xxx_usd.parquet")
    monkeypatch.setattr(dl, "RATES_PROCESSED_PATH", proc_dir / "rates_short_term_decimal.parquet")
    monkeypatch.setattr(dl, "LEGACY_RATES_PROCESSED_PATH", proc_dir / "rates_3m_decimal.parquet")
    monkeypatch.setattr(dl, "VIX_PROCESSED_PATH", proc_dir / "vix_daily.parquet")
    monkeypatch.setattr(dl, "RATES_FALLBACK_RAW_PATH", raw_dir / "rates_jpy_fallback_monthly_raw.csv")

    dl.build_and_save_dataset(force_refresh=False)
    cached_spot_before = pd.read_parquet(dl.SPOT_PROCESSED_PATH)

    # Case 1: Fresh download succeeds -> updates tmp cache
    bidx_new = pd.bdate_range("2000-09-01", "2024-07-02", freq="B")
    new_spot = pd.DataFrame(
        {c: np.full(len(bidx_new), 150.0 if c == "JPY" else 1.1) for c in G10_CURRENCIES},
        index=bidx_new,
    )
    new_rates = pd.DataFrame({c: np.full(len(bidx_new), 3.25) for c in ALL_RATE_CURRENCIES}, index=bidx_new)
    new_vix = pd.DataFrame({"VIX": np.full(len(bidx_new), 17.0)}, index=bidx_new)

    monkeypatch.setattr(dl, "download_raw_spot", lambda force_refresh=False, **_kw: new_spot if force_refresh else base_spot)
    monkeypatch.setattr(dl, "download_raw_rates", lambda force_refresh=False, **_kw: new_rates if force_refresh else base_rates)
    monkeypatch.setattr(dl, "download_raw_rates_monthly_fallback", lambda force_refresh=False, **_kw: base_fb)
    monkeypatch.setattr(dl, "download_raw_vix", lambda force_refresh=False, **_kw: new_vix if force_refresh else base_vix)

    s_ref, r_ref, _, status = refresh_market_data_live(timeout_sec=2)
    assert status["validation"] == "ok"
    assert s_ref.index.max() == pd.Timestamp("2024-07-02")
    assert r_ref.iloc[-1]["USD"] == pytest.approx(0.0325)

    # Case 2: Stale rate download fails validation -> preserves cache intact
    stale_rates = new_rates.copy()
    stale_rates.loc[bidx_new[-30]:, "EUR"] = np.nan
    monkeypatch.setattr(dl, "download_raw_rates", lambda force_refresh=False, **_kw: stale_rates if force_refresh else new_rates)

    s_fb, _, _, status_bad = refresh_market_data_live(timeout_sec=2)
    assert status_bad["validation"].startswith("fallback_due_to_error:")
    assert s_fb.index.max() == pd.Timestamp("2024-07-02")
    assert len(cached_spot_before) < len(s_fb)


def test_check_data_readonly_and_discriminant_nonzero_exit(monkeypatch):
    """Verify `tests/check_data.py`:
    1) Calls `load_processed_data(auto_build=False)` without `build_and_save_dataset`
       when `force_refresh=False` (strictly read-only).
    2) Returns exit code 1 when the +2m BoJ fallback lag check fails.
    """
    import tests.check_data as cd

    auto_build_calls = []
    spot_real, rates_real, vix_real = load_processed_data(auto_build=False)

    def _spy_load(auto_build: bool = True):
        auto_build_calls.append(auto_build)
        return spot_real.copy(), rates_real.copy(), vix_real.copy()

    def _forbid_build(*_args, **_kwargs):
        raise AssertionError("build_and_save_dataset must not be called without --refresh")

    monkeypatch.setattr(cd, "load_processed_data", _spy_load)
    monkeypatch.setattr(cd, "build_and_save_dataset", _forbid_build)

    assert cd.run_data_checks(force_refresh=False) == 0
    assert auto_build_calls == [False]

    # Break +2m BoJ fallback lag on 2016-04-29 (make 2016-03-01 leak before +2m)
    rates_leaked = rates_real.copy()
    rates_leaked.loc["2016-04-29", "JPY"] = -0.000030

    monkeypatch.setattr(
        cd,
        "load_processed_data",
        lambda auto_build=False: (spot_real.copy(), rates_leaked, vix_real.copy()),
    )
    assert cd.run_data_checks(force_refresh=False) == 1
