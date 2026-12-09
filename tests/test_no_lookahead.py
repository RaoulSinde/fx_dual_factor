"""Rigorous pytest suite proving absence of look-ahead bias and mathematical
properties of the Carry & Momentum signal engine.

Run from project root:
    pytest -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import (
    BACKTEST_START_DATE,
    G10_CURRENCIES,
    RATES_FALLBACK_RAW_PATH,
    RAW_DATA_DIR,
    STAGE_A_CURRENCIES,
    STAGE_B_CURRENCIES,
    TRADING_DAYS_PER_YEAR,
)
from src.data_loader import load_processed_data, process_market_data
from src.signals import (
    compute_total_daily_returns,
    cross_sectional_zscore,
    generate_signals,
)

ATOL = 1e-12


def _assert_frames_equal_up_to(
    original: pd.DataFrame,
    shocked: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    label: str,
    atol: float = ATOL,
) -> None:
    """Assert two DataFrames match identically (including NaNs) for all dates <= cutoff."""
    orig_slice = original.loc[:cutoff_date]
    shock_slice = shocked.loc[:cutoff_date]

    assert orig_slice.index.equals(shock_slice.index), f"{label}: index mismatch <= {cutoff_date}"
    assert list(orig_slice.columns) == list(shock_slice.columns), f"{label}: columns mismatch"

    # NaN masks must match identically
    orig_na = orig_slice.isna().to_numpy()
    shock_na = shock_slice.isna().to_numpy()
    assert np.array_equal(orig_na, shock_na), f"{label}: NaN positions changed <= {cutoff_date}"

    # Finite values must agree within 1e-12
    valid = ~orig_na
    if valid.any():
        max_diff = float(
            np.max(np.abs(orig_slice.to_numpy()[valid] - shock_slice.to_numpy()[valid]))
        )
        assert max_diff <= atol, (
            f"LOOK-AHEAD BIAS DETECTED in {label}: max abs diff up to {cutoff_date.date()} "
            f"is {max_diff:.3e} (> {atol:.1e})"
        )


@pytest.fixture(scope="module")
def processed_market_data():
    """Load processed Spot FX, short-term rates, and VIX datasets once per test module."""
    return load_processed_data(auto_build=True)


def test_no_lookahead_cross_sectional_g10_shock_after_T(processed_market_data):
    """Shocking Spot (+50% to +90%) and FRED rates (+500 bps / +50%) from T+1 onward
    must leave ALL returns, raw signals, Z-scores, and combined signals strictly
    unchanged (within 1e-12) for every date <= T.
    """
    spot, rates, _ = processed_market_data

    # Choose cutoff T strictly inside the backtest window
    cutoff_T = pd.Timestamp("2022-06-30")
    assert cutoff_T in spot.index, "Cutoff date T must be a valid business day in spot index."

    future_mask = spot.index > cutoff_T
    assert future_mask.sum() > 200, "Need substantial future data after T for shock test."

    # Build shocked datasets from T+1 onward:
    # - Apply +50% base shock plus currency-specific multipliers so cross-sectional
    #   rankings and standard deviations are heavily distorted after T.
    spot_shocked = spot.copy()
    rates_shocked = rates.copy()

    for idx, ccy in enumerate(G10_CURRENCIES):
        multiplier = 1.50 + 0.05 * idx  # +50%, +55%, ..., +90%
        spot_shocked.loc[future_mask, ccy] *= multiplier
        rates_shocked.loc[future_mask, ccy] = (
            rates_shocked.loc[future_mask, ccy] * 1.50 + 0.05 * ((idx % 3) - 1)
        )
    rates_shocked.loc[future_mask, "USD"] = rates_shocked.loc[future_mask, "USD"] * 1.50 + 0.03

    orig = generate_signals(
        spot=spot,
        rates=rates,
        mode="cross_sectional",
        currencies=G10_CURRENCIES,
        momentum_lookback=126,
        alpha=0.5,
    )
    shocked = generate_signals(
        spot=spot_shocked,
        rates=rates_shocked,
        mode="cross_sectional",
        currencies=G10_CURRENCIES,
        momentum_lookback=126,
        alpha=0.5,
    )

    # 1. Verify strict invariance up to and including T (<= 1e-12)
    for field_name in (
        "spot_returns",
        "carry_returns",
        "total_returns",
        "raw_carry",
        "raw_momentum",
        "carry_signal",
        "momentum_signal",
        "combined_signal",
    ):
        _assert_frames_equal_up_to(
            getattr(orig, field_name),
            getattr(shocked, field_name),
            cutoff_date=cutoff_T,
            label=f"G10.{field_name}",
            atol=ATOL,
        )

    # 2. Sanity-check that the shock genuinely changed signals AFTER T (non-vacuous test)
    post_diff_carry = np.nanmax(
        np.abs(
            orig.carry_signal.loc[future_mask].to_numpy()
            - shocked.carry_signal.loc[future_mask].to_numpy()
        )
    )
    post_diff_mom = np.nanmax(
        np.abs(
            orig.momentum_signal.loc[future_mask].to_numpy()
            - shocked.momentum_signal.loc[future_mask].to_numpy()
        )
    )
    assert post_diff_carry > 0.1, "Post-T shock should materially alter Carry Z-scores."
    assert post_diff_mom > 0.1, "Post-T shock should materially alter Momentum Z-scores."


@pytest.mark.parametrize("currencies", [STAGE_A_CURRENCIES, STAGE_B_CURRENCIES])
def test_no_lookahead_time_series_stages_a_and_b(processed_market_data, currencies):
    """Shocking Spot (+50%) and rates from T+1 onward must not affect Time-Series
    signals for Stage A (EUR/USD) or Stage B (EUR/USD + JPY/USD) up to day T.
    """
    spot, rates, _ = processed_market_data
    cutoff_T = pd.Timestamp("2021-11-15")
    future_mask = spot.index > cutoff_T

    spot_shocked = spot.copy()
    rates_shocked = rates.copy()
    spot_shocked.loc[future_mask, :] *= 1.50
    rates_shocked.loc[future_mask, :] = rates_shocked.loc[future_mask, :] * 1.50 + 0.04

    orig = generate_signals(
        spot=spot,
        rates=rates,
        mode="time_series",
        currencies=currencies,
        momentum_lookback=126,
        alpha=0.5,
    )
    shocked = generate_signals(
        spot=spot_shocked,
        rates=rates_shocked,
        mode="time_series",
        currencies=currencies,
        momentum_lookback=126,
        alpha=0.5,
    )

    for field_name in (
        "total_returns",
        "raw_carry",
        "raw_momentum",
        "carry_signal",
        "momentum_signal",
        "combined_signal",
    ):
        _assert_frames_equal_up_to(
            getattr(orig, field_name),
            getattr(shocked, field_name),
            cutoff_date=cutoff_T,
            label=f"TS({','.join(currencies)}).{field_name}",
            atol=ATOL,
        )


def test_no_lookahead_end_to_end_from_raw_files():
    """End-to-end test from raw FRED H.10 Spot + raw daily FRED/BIS rates + monthly
    fallback CSVs through `process_market_data` and `generate_signals`: shocking raw
    data so future observations are only visible after T must produce identical
    processed data and signals up to T (<= 1e-12).
    """
    raw_spot = pd.read_csv(RAW_DATA_DIR / "spot_raw.csv", index_col=0, parse_dates=True)
    raw_rates = pd.read_csv(RAW_DATA_DIR / "rates_raw.csv", index_col=0, parse_dates=True)
    raw_rates_fb = (
        pd.read_csv(RATES_FALLBACK_RAW_PATH, index_col=0, parse_dates=True)
        if RATES_FALLBACK_RAW_PATH.exists()
        else None
    )

    cutoff_T = pd.Timestamp("2023-03-15")

    raw_spot_shocked = raw_spot.copy()
    raw_rates_shocked = raw_rates.copy()
    raw_rates_fb_shocked = raw_rates_fb.copy() if raw_rates_fb is not None else None

    # Shock raw spot strictly after T (+50%)
    raw_spot_shocked.loc[raw_spot_shocked.index > cutoff_T] *= 1.50
    # Shock raw daily rates at >= T: with +1 business day lag, T's raw rate is only
    # visible starting T+1, so shocking >= T must leave processed rates <= T untouched.
    raw_rates_shocked.loc[raw_rates_shocked.index >= cutoff_T] += 5.0
    # Shock monthly fallback observations dated >= 2023-02-01 (with +2m lag -> visible >= 2023-04-01 > T)
    if raw_rates_fb_shocked is not None:
        raw_rates_fb_shocked.loc[raw_rates_fb_shocked.index >= pd.Timestamp("2023-02-01")] += 5.0

    spot_orig, rates_orig, _ = process_market_data(
        raw_spot, raw_rates, raw_rates_monthly_fallback=raw_rates_fb, rates_frequency="daily"
    )
    spot_shock, rates_shock, _ = process_market_data(
        raw_spot_shocked,
        raw_rates_shocked,
        raw_rates_monthly_fallback=raw_rates_fb_shocked,
        rates_frequency="daily",
    )

    _assert_frames_equal_up_to(spot_orig, spot_shock, cutoff_T, "processed_spot", atol=ATOL)
    _assert_frames_equal_up_to(rates_orig, rates_shock, cutoff_T, "processed_rates", atol=ATOL)

    sig_orig = generate_signals(spot_orig, rates_orig, mode="cross_sectional", alpha=0.5)
    sig_shock = generate_signals(spot_shock, rates_shock, mode="cross_sectional", alpha=0.5)

    _assert_frames_equal_up_to(
        sig_orig.carry_signal, sig_shock.carry_signal, cutoff_T, "e2e_z_carry", atol=ATOL
    )
    _assert_frames_equal_up_to(
        sig_orig.momentum_signal, sig_shock.momentum_signal, cutoff_T, "e2e_z_momentum", atol=ATOL
    )
    _assert_frames_equal_up_to(
        sig_orig.combined_signal, sig_shock.combined_signal, cutoff_T, "e2e_combined", atol=ATOL
    )


def test_cross_sectional_zscores_sum_to_zero_daily(processed_market_data):
    """Cross-sectional Z-scores (Carry, Momentum, and Combined) must sum to 0
    horizontally on every single trading day in the backtest window, and remain
    bounded within [-3, +3].
    """
    spot, rates, _ = processed_market_data
    bundle = generate_signals(
        spot=spot,
        rates=rates,
        mode="cross_sectional",
        currencies=G10_CURRENCIES,
        momentum_lookback=126,
        alpha=0.5,
    )

    for name, df in [
        ("z_carry", bundle.carry_signal.loc[BACKTEST_START_DATE:]),
        ("z_momentum", bundle.momentum_signal.loc[BACKTEST_START_DATE:]),
        ("combined_signal", bundle.combined_signal.loc[BACKTEST_START_DATE:]),
    ]:
        assert not df.isna().any().any(), f"{name} contains NaNs after {BACKTEST_START_DATE}"

        daily_sums = df.sum(axis=1).to_numpy()
        max_abs_sum = float(np.max(np.abs(daily_sums)))
        assert max_abs_sum <= ATOL, (
            f"{name}: daily horizontal sum deviates from 0 (max |sum| = {max_abs_sum:.3e})"
        )

        # Verify clip bounds [-3, 3]
        assert float(df.min().min()) >= -3.0 - ATOL
        assert float(df.max().max()) <= 3.0 + ATOL


def test_cross_sectional_zscore_clipping_on_extreme_outlier():
    """Verify `.clip(-3, 3)` caps extreme outliers when N > 10 currencies."""
    dates = pd.bdate_range("2024-01-01", periods=3)
    # 20 currencies where one has an extreme spike -> raw Z > 4.0 before clipping
    data = np.zeros((3, 20), dtype=float)
    data[:, 0] = 100.0
    data[:, 1:] = 1.0
    df = pd.DataFrame(data, index=dates, columns=[f"C{i}" for i in range(20)])

    z = cross_sectional_zscore(df, clip_limit=3.0)
    assert np.allclose(z["C0"].to_numpy(), 3.0, atol=ATOL)
    assert float(z.max().max()) <= 3.0 + ATOL
    assert float(z.min().min()) >= -3.0 - ATOL


def test_time_series_signals_discrete_signs_and_blending(processed_market_data):
    """Verify Time-Series mode produces discrete {-1, 0, +1} factor signs and exact alpha blend."""
    spot, rates, _ = processed_market_data
    alpha = 0.6
    bundle = generate_signals(
        spot=spot,
        rates=rates,
        mode="time_series",
        currencies=STAGE_B_CURRENCIES,
        momentum_lookback=126,
        alpha=alpha,
    )

    carry_post = bundle.carry_signal.loc[BACKTEST_START_DATE:]
    mom_post = bundle.momentum_signal.loc[BACKTEST_START_DATE:]
    comb_post = bundle.combined_signal.loc[BACKTEST_START_DATE:]

    assert set(np.unique(carry_post.to_numpy())).issubset({-1.0, 0.0, 1.0})
    assert set(np.unique(mom_post.to_numpy())).issubset({-1.0, 0.0, 1.0})

    expected_combined = alpha * carry_post + (1.0 - alpha) * mom_post
    np.testing.assert_allclose(comb_post.to_numpy(), expected_combined.to_numpy(), atol=ATOL)


def test_total_daily_return_exact_formula():
    """Verify default ACT/365 total daily return:
    (S_t / S_{t-1} - 1) + (r_{i, t-1} - r_{USD, t-1}) * (dt_days / 365.0),
    including 3/365 over a weekend (Friday -> Monday) and 1/365 on weekdays.
    """
    # 2024-01-05 (Fri), 2024-01-08 (Mon, dt=3), 2024-01-09 (Tue, dt=1)
    dates = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09"])
    spot = pd.DataFrame({"EUR": [1.00, 1.02, 1.01]}, index=dates)
    rates = pd.DataFrame(
        {"USD": [0.05, 0.05, 0.06], "EUR": [0.03, 0.04, 0.04]},
        index=dates,
    )

    spot_ret, carry_ret, total_ret = compute_total_daily_returns(spot, rates, currencies=["EUR"])

    assert np.isnan(total_ret.iloc[0, 0])
    # Fri -> Mon: dt_days = 3 -> 3 / 365.0
    expected_mon = (1.02 / 1.00 - 1.0) + (0.03 - 0.05) * (3.0 / 365.0)
    # Mon -> Tue: dt_days = 1 -> 1 / 365.0
    expected_tue = (1.01 / 1.02 - 1.0) + (0.04 - 0.05) * (1.0 / 365.0)

    assert np.isclose(carry_ret.iloc[1, 0], (0.03 - 0.05) * (3.0 / 365.0), atol=ATOL)
    assert np.isclose(carry_ret.iloc[2, 0], (0.04 - 0.05) * (1.0 / 365.0), atol=ATOL)
    assert np.isclose(total_ret.iloc[1, 0], expected_mon, atol=ATOL)
    assert np.isclose(total_ret.iloc[2, 0], expected_tue, atol=ATOL)
    assert np.isclose(
        spot_ret.iloc[1, 0] + carry_ret.iloc[1, 0], total_ret.iloc[1, 0], atol=ATOL
    )


def test_total_daily_return_trading_252_legacy_day_count():
    """Verify legacy day_count='trading_252' uses 1 / 252 regardless of weekend gaps."""
    dates = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09"])
    spot = pd.DataFrame({"EUR": [1.00, 1.02, 1.01]}, index=dates)
    rates = pd.DataFrame(
        {"USD": [0.05, 0.05, 0.06], "EUR": [0.03, 0.04, 0.04]},
        index=dates,
    )

    spot_ret, carry_ret, total_ret = compute_total_daily_returns(
        spot, rates, currencies=["EUR"], day_count="trading_252"
    )

    expected_mon = (1.02 / 1.00 - 1.0) + (0.03 - 0.05) / TRADING_DAYS_PER_YEAR
    expected_tue = (1.01 / 1.02 - 1.0) + (0.04 - 0.05) / TRADING_DAYS_PER_YEAR

    assert np.isclose(carry_ret.iloc[1, 0], (0.03 - 0.05) / TRADING_DAYS_PER_YEAR, atol=ATOL)
    assert np.isclose(total_ret.iloc[1, 0], expected_mon, atol=ATOL)
    assert np.isclose(total_ret.iloc[2, 0], expected_tue, atol=ATOL)
    assert np.isclose(
        spot_ret.iloc[1, 0] + carry_ret.iloc[1, 0], total_ret.iloc[1, 0], atol=ATOL
    )


@pytest.mark.parametrize("g10_method", ["continuous", "top_bottom"])
@pytest.mark.parametrize("rebalance_freq", ["daily", "weekly", "monthly"])
@pytest.mark.parametrize("use_regime_filter", [False, True])
def test_no_lookahead_portfolio_and_backtester(
    processed_market_data,
    g10_method: str,
    rebalance_freq: str,
    use_regime_filter: bool,
):
    """Shocking Spot (+50%) and rates from T+1 onward must leave portfolio weights,
    leverage, regime state, and simulated daily net PnL strictly unchanged (<= 1e-12)
    up to day T across all G10 weighting, rebalancing, and regime filter modes.
    """
    from src.backtester import run_backtest_detailed
    from src.schemas import (
        BacktestRequest,
        G10PortfolioMethod,
        RebalanceFrequency,
        UniverseStage,
    )

    spot, rates, _ = processed_market_data
    cutoff_T = pd.Timestamp("2022-06-30")
    future_mask = spot.index > cutoff_T

    spot_shocked = spot.copy()
    rates_shocked = rates.copy()
    spot_shocked.loc[future_mask] *= 1.50
    rates_shocked.loc[future_mask] = rates_shocked.loc[future_mask] * 1.50 + 0.04

    req = BacktestRequest(
        stage=UniverseStage.STAGE_C,
        g10_method=G10PortfolioMethod(g10_method),
        rebalance_freq=RebalanceFrequency(rebalance_freq),
        use_regime_filter=use_regime_filter,
    )

    res_orig = run_backtest_detailed(req, spot=spot, rates=rates)
    res_shock = run_backtest_detailed(req, spot=spot_shocked, rates=rates_shocked)

    _assert_frames_equal_up_to(
        res_orig.strategy_sim.weights,
        res_shock.strategy_sim.weights,
        cutoff_date=cutoff_T,
        label=f"BT({g10_method},{rebalance_freq},reg={use_regime_filter}).weights",
        atol=ATOL,
    )

    pnl_diff = float(
        (
            res_orig.strategy_sim.net_pnl.loc[:cutoff_T]
            - res_shock.strategy_sim.net_pnl.loc[:cutoff_T]
        )
        .abs()
        .max()
    )
    assert pnl_diff <= ATOL, (
        f"LOOK-AHEAD BIAS in backtester net_pnl ({g10_method},{rebalance_freq},"
        f"reg={use_regime_filter}): max diff = {pnl_diff:.3e}"
    )


def test_rebalancing_freezes_weights_and_leverage_between_dates(processed_market_data):
    """Verify `apply_rebalancing` runs AFTER `apply_volatility_targeting`, keeping
    weights and gross leverage strictly constant between monthly rebalance dates,
    while preserving dollar-neutrality and leverage <= 4.0x.
    """
    from src.portfolio import build_portfolio

    spot, rates, _ = processed_market_data
    port = build_portfolio(
        spot=spot,
        rates=rates,
        stage="stage_c",
        g10_method="continuous",
        rebalance_freq="monthly",
        rebalance_buffer=0.0,
    )

    w_eval = port.weights.loc[BACKTEST_START_DATE:]
    lev_eval = port.leverage.loc[BACKTEST_START_DATE:]

    # Dollar-neutrality and leverage cap <= 4.0x every day
    assert float(w_eval.sum(axis=1).abs().max()) <= ATOL
    assert float(lev_eval.max()) <= 4.0 + ATOL

    # Non-rebalance days (not business month-end) must have zero weight & leverage change
    bme = pd.offsets.BMonthEnd()
    is_rebal = pd.Series([bme.is_on_offset(dt) for dt in w_eval.index], index=w_eval.index)
    non_rebal_days = (~is_rebal).iloc[1:]  # skip first row where diff is NaN

    max_non_rebal_w_change = float(w_eval.diff().iloc[1:].loc[non_rebal_days].abs().max().max())
    max_non_rebal_lev_change = float(lev_eval.diff().iloc[1:].loc[non_rebal_days].abs().max())

    assert max_non_rebal_w_change <= ATOL, (
        f"Weights drifted between monthly rebalance dates: {max_non_rebal_w_change:.3e}"
    )
    assert max_non_rebal_lev_change <= ATOL, (
        f"Leverage drifted between monthly rebalance dates: {max_non_rebal_lev_change:.3e}"
    )


@pytest.mark.parametrize("use_regime_filter", [False, True])
def test_no_lookahead_risk_parity_dual_with_buffer_and_regime(
    processed_market_data,
    use_regime_filter: bool,
):
    """Shocking Spot and FRED rates from T+1 onward must leave ALL signals, weights,
    leverage, and simulated net PnL of the upgraded `risk_parity_dual` engine
    (XS Carry + Multi-Horizon TSMOM + Inv-Vol + No-Trade Buffer) strictly invariant
    up to T (within 1e-12).
    """
    from src.backtester import run_backtest_detailed
    from src.schemas import BacktestRequest, G10PortfolioMethod, RebalanceFrequency, UniverseStage

    spot, rates, _ = processed_market_data
    cutoff_T = pd.Timestamp("2020-06-30")
    assert cutoff_T in spot.index

    future_mask = spot.index > cutoff_T
    spot_shocked = spot.copy()
    rates_shocked = rates.copy()
    for idx, ccy in enumerate(G10_CURRENCIES):
        spot_shocked.loc[future_mask, ccy] *= 1.45 + 0.06 * idx
        rates_shocked.loc[future_mask, ccy] = (
            rates_shocked.loc[future_mask, ccy] * 1.40 + 0.04 * ((idx % 3) - 1)
        )
    rates_shocked.loc[future_mask, "USD"] = rates_shocked.loc[future_mask, "USD"] * 1.40 + 0.02

    req = BacktestRequest(
        stage=UniverseStage.STAGE_C,
        g10_method=G10PortfolioMethod.RISK_PARITY_DUAL,
        alpha=0.70,
        rebalance_freq=RebalanceFrequency.MONTHLY,
        rebalance_buffer=0.05,
        use_regime_filter=use_regime_filter,
        start_date=BACKTEST_START_DATE,
    )

    res_orig = run_backtest_detailed(request=req, spot=spot, rates=rates)
    res_shock = run_backtest_detailed(request=req, spot=spot_shocked, rates=rates_shocked)

    _assert_frames_equal_up_to(
        res_orig.portfolio.signal_bundle.carry_signal,
        res_shock.portfolio.signal_bundle.carry_signal,
        cutoff_T,
        "risk_parity_dual.carry_signal",
    )
    _assert_frames_equal_up_to(
        res_orig.portfolio.signal_bundle.momentum_signal,
        res_shock.portfolio.signal_bundle.momentum_signal,
        cutoff_T,
        "risk_parity_dual.tsmom_signal",
    )
    _assert_frames_equal_up_to(
        res_orig.portfolio.weights,
        res_shock.portfolio.weights,
        cutoff_T,
        "risk_parity_dual.weights",
    )

    pnl_diff = float(
        (
            res_orig.strategy_sim.net_pnl.loc[:cutoff_T]
            - res_shock.strategy_sim.net_pnl.loc[:cutoff_T]
        )
        .abs()
        .max()
    )
    assert pnl_diff <= ATOL, (
        f"LOOK-AHEAD BIAS in risk_parity_dual net_pnl (regime={use_regime_filter}): {pnl_diff:.3e}"
    )


def test_risk_parity_dual_buffer_reduces_turnover_and_caps_leverage(processed_market_data):
    """Verify the causal no-trade buffer strictly reduces annual turnover while
    enforcing the 4.0x gross leverage cap on every day of the evaluation window.
    """
    from src.backtester import run_backtest_detailed
    from src.schemas import BacktestRequest, G10PortfolioMethod, RebalanceFrequency, UniverseStage

    spot, rates, _ = processed_market_data
    req_no_buf = BacktestRequest(
        stage=UniverseStage.STAGE_C,
        g10_method=G10PortfolioMethod.RISK_PARITY_DUAL,
        alpha=0.70,
        rebalance_freq=RebalanceFrequency.MONTHLY,
        rebalance_buffer=0.0,
        use_regime_filter=True,
        start_date=BACKTEST_START_DATE,
    )
    req_buf = BacktestRequest(
        stage=UniverseStage.STAGE_C,
        g10_method=G10PortfolioMethod.RISK_PARITY_DUAL,
        alpha=0.70,
        rebalance_freq=RebalanceFrequency.MONTHLY,
        rebalance_buffer=0.05,
        use_regime_filter=True,
        start_date=BACKTEST_START_DATE,
    )

    res_no_buf = run_backtest_detailed(request=req_no_buf, spot=spot, rates=rates)
    res_buf = run_backtest_detailed(request=req_buf, spot=spot, rates=rates)

    # Gross leverage strictly capped <= 4.0x even with buffer
    lev_eval = res_buf.portfolio.leverage.loc[BACKTEST_START_DATE:]
    assert float(lev_eval.max()) <= 4.0 + ATOL, f"Leverage cap breached: {lev_eval.max():.4f}"

    # No-trade buffer strictly reduces annual turnover
    assert res_buf.response.metrics_full.annual_turnover < res_no_buf.response.metrics_full.annual_turnover

    # Both 10-currency symmetric Carry (v2a) and TSMOM sleeves enable directional USD exposure
    net_exp_max = float(res_buf.strategy_sim.weights.sum(axis=1).abs().max())
    assert net_exp_max > 0.05, "Expected non-zero USD Dollar Factor exposure in risk_parity_dual mode."

    carry_net_exp_max = float(res_buf.carry_sim.weights.sum(axis=1).abs().max())
    assert carry_net_exp_max > 0.05, (
        "Expected non-zero USD exposure in 10-currency symmetric Carry sleeve (v2a)."
    )


def test_asymmetric_ewma94_vol_targeting_zero_lookahead(processed_market_data):
    """Prove bit-for-bit causality of default asymmetric vol targeting max(EWMA 0.94, 60d):
    truncating or violently corrupting future data after T_cut must leave all weights <= T_cut unchanged.
    """
    from src.portfolio import build_portfolio

    spot, rates, _ = processed_market_data
    cutoff_ts = pd.Timestamp("2020-03-20")

    res_full = build_portfolio(
        spot=spot,
        rates=rates,
        stage="stage_c",
        use_asymmetric_vol=True,
    )
    res_trunc = build_portfolio(
        spot=spot.loc[:cutoff_ts],
        rates=rates.loc[:cutoff_ts],
        stage="stage_c",
        use_asymmetric_vol=True,
    )

    spot_shock = spot.copy()
    rates_shock = rates.copy()
    spot_shock.loc[spot_shock.index > cutoff_ts] *= 6.0
    rates_shock.loc[rates_shock.index > cutoff_ts] += 0.25
    res_shock = build_portfolio(
        spot=spot_shock,
        rates=rates_shock,
        stage="stage_c",
        use_asymmetric_vol=True,
    )

    diff_trunc = float((res_trunc.weights - res_full.weights.loc[:cutoff_ts]).abs().max().max())
    diff_shock = float((res_shock.weights.loc[:cutoff_ts] - res_full.weights.loc[:cutoff_ts]).abs().max().max())

    assert diff_trunc <= ATOL, f"LOOK-AHEAD BIAS on truncation (EWMA94): {diff_trunc:.3e}"
    assert diff_shock <= ATOL, f"LOOK-AHEAD BIAS on future shock (EWMA94): {diff_shock:.3e}"


def _assert_series_equal_up_to(
    original: pd.Series,
    other: pd.Series,
    cutoff_date: pd.Timestamp,
    label: str,
    atol: float = ATOL,
) -> None:
    """Assert two Series match identically (including NaNs) for all dates <= cutoff."""
    orig_slice = original.loc[:cutoff_date]
    other_slice = other.loc[:cutoff_date]

    assert orig_slice.index.equals(other_slice.index), f"{label}: index mismatch <= {cutoff_date}"
    orig_na = orig_slice.isna().to_numpy()
    other_na = other_slice.isna().to_numpy()
    assert np.array_equal(orig_na, other_na), f"{label}: NaN positions changed <= {cutoff_date}"

    valid = ~orig_na
    if valid.any():
        max_diff = float(
            np.max(np.abs(orig_slice.to_numpy()[valid] - other_slice.to_numpy()[valid]))
        )
        assert max_diff <= atol, (
            f"LOOK-AHEAD BIAS DETECTED in {label}: max abs diff up to {cutoff_date.date()} "
            f"is {max_diff:.3e} (> {atol:.1e})"
        )


@pytest.fixture(scope="module")
def canonical_full_backtest(processed_market_data):
    """Run canonical default BacktestRequest once on full processed data."""
    from src.backtester import run_backtest_detailed
    from src.schemas import BacktestRequest

    spot, rates, vix = processed_market_data
    return run_backtest_detailed(BacktestRequest(), spot=spot, rates=rates, vix=vix)


@pytest.mark.parametrize(
    "cutoff_str",
    [
        "2008-06-30",  # Pre-GFC
        "2008-10-31",  # Peak GFC
        "2015-01-14",  # Day before SNB CHF de-peg
        "2018-12-31",  # Strict IS / OOS boundary
        "2020-03-20",  # COVID-19 shock
        "2024-08-05",  # Yen carry unwind
    ],
)
def test_no_lookahead_physical_truncation_full_pipeline(
    processed_market_data,
    canonical_full_backtest,
    cutoff_str: str,
):
    """Physical truncation at multiple pre/during/post-crisis & IS/OOS dates must leave
    the entire canonical pipeline (signals + vol + buffer + weights + leverage + PnL +
    equity + drawdown + IS metrics) identical within 1e-12 up to cutoff T.
    """
    from src.backtester import run_backtest_detailed
    from src.schemas import BacktestRequest

    spot, rates, vix = processed_market_data
    cutoff_T = pd.Timestamp(cutoff_str)
    assert cutoff_T in spot.index, f"Expected business day {cutoff_str} in spot index."

    res_full = canonical_full_backtest
    res_trunc = run_backtest_detailed(
        BacktestRequest(),
        spot=spot.loc[:cutoff_T].copy(),
        rates=rates.loc[:cutoff_T].copy(),
        vix=vix.loc[:cutoff_T].copy(),
    )

    for field_name in ("carry_signal", "momentum_signal", "combined_signal"):
        _assert_frames_equal_up_to(
            getattr(res_full.portfolio.signal_bundle, field_name),
            getattr(res_trunc.portfolio.signal_bundle, field_name),
            cutoff_T,
            f"trunc({cutoff_str}).signal_bundle.{field_name}",
        )

    for field_name in ("raw_weights", "vol_targeted_weights", "weights"):
        _assert_frames_equal_up_to(
            getattr(res_full.portfolio, field_name),
            getattr(res_trunc.portfolio, field_name),
            cutoff_T,
            f"trunc({cutoff_str}).portfolio.{field_name}",
        )

    for s_name in ("ex_ante_vol", "leverage", "vol_ratio"):
        _assert_series_equal_up_to(
            getattr(res_full.portfolio, s_name),
            getattr(res_trunc.portfolio, s_name),
            cutoff_T,
            f"trunc({cutoff_str}).portfolio.{s_name}",
        )

    for sim_s_name in ("net_pnl", "equity", "drawdown"):
        _assert_series_equal_up_to(
            getattr(res_full.strategy_sim, sim_s_name),
            getattr(res_trunc.strategy_sim, sim_s_name),
            cutoff_T,
            f"trunc({cutoff_str}).strategy_sim.{sim_s_name}",
        )

    if cutoff_str == "2018-12-31":
        m_full_is = res_full.response.metrics_in_sample
        m_trunc_is = res_trunc.response.metrics_in_sample
        assert m_full_is is not None and m_trunc_is is not None
        for metric_field in m_full_is.model_dump():
            v_full = getattr(m_full_is, metric_field)
            v_trunc = getattr(m_trunc_is, metric_field)
            assert v_trunc == pytest.approx(v_full, abs=ATOL), (
                f"IS metric '{metric_field}' drifted upon OOS truncation: {v_full} vs {v_trunc}"
            )


@pytest.mark.parametrize(
    "cutoff_str",
    [
        "2008-10-31",  # Peak GFC
        "2015-01-14",  # Pre-CHF de-peg
        "2018-12-31",  # IS / OOS boundary
        "2020-03-20",  # COVID-19 shock
        "2024-08-05",  # Yen carry unwind
    ],
)
def test_no_lookahead_canonical_future_corruption_multi_dates(
    processed_market_data,
    canonical_full_backtest,
    cutoff_str: str,
):
    """Arbitrarily corrupting Spot FX and short-term rates strictly after T (> T) must leave
    all canonical default signals, vol-targeted weights, buffered weights, leverage, PnL,
    equity, drawdown, and IS metrics invariant (<= 1e-12) up to T, while genuinely
    altering post-T weights (non-vacuous).
    """
    from src.backtester import run_backtest_detailed
    from src.schemas import BacktestRequest

    spot, rates, vix = processed_market_data
    cutoff_T = pd.Timestamp(cutoff_str)
    assert cutoff_T in spot.index

    future_mask = spot.index > cutoff_T
    assert future_mask.sum() > 100

    spot_shocked = spot.copy()
    rates_shocked = rates.copy()
    for idx, ccy in enumerate(G10_CURRENCIES):
        spot_shocked.loc[future_mask, ccy] *= 1.50 + 0.07 * idx
        rates_shocked.loc[future_mask, ccy] = (
            rates_shocked.loc[future_mask, ccy] * 1.45 + 0.05 * ((idx % 3) - 1)
        )
    rates_shocked.loc[future_mask, "USD"] = rates_shocked.loc[future_mask, "USD"] * 1.45 + 0.03

    res_orig = canonical_full_backtest
    res_shock = run_backtest_detailed(
        BacktestRequest(),
        spot=spot_shocked,
        rates=rates_shocked,
        vix=vix,
    )

    for field_name in ("carry_signal", "momentum_signal", "combined_signal"):
        _assert_frames_equal_up_to(
            getattr(res_orig.portfolio.signal_bundle, field_name),
            getattr(res_shock.portfolio.signal_bundle, field_name),
            cutoff_T,
            f"shock({cutoff_str}).signal_bundle.{field_name}",
        )

    for field_name in ("vol_targeted_weights", "weights"):
        _assert_frames_equal_up_to(
            getattr(res_orig.portfolio, field_name),
            getattr(res_shock.portfolio, field_name),
            cutoff_T,
            f"shock({cutoff_str}).portfolio.{field_name}",
        )

    for s_name in ("ex_ante_vol", "leverage"):
        _assert_series_equal_up_to(
            getattr(res_orig.portfolio, s_name),
            getattr(res_shock.portfolio, s_name),
            cutoff_T,
            f"shock({cutoff_str}).portfolio.{s_name}",
        )

    for sim_s_name in ("net_pnl", "equity", "drawdown"):
        _assert_series_equal_up_to(
            getattr(res_orig.strategy_sim, sim_s_name),
            getattr(res_shock.strategy_sim, sim_s_name),
            cutoff_T,
            f"shock({cutoff_str}).strategy_sim.{sim_s_name}",
        )

    if cutoff_T >= pd.Timestamp("2018-12-31"):
        m_orig_is = res_orig.response.metrics_in_sample
        m_shock_is = res_shock.response.metrics_in_sample
        assert m_orig_is is not None and m_shock_is is not None
        assert m_shock_is.sharpe_ratio == pytest.approx(m_orig_is.sharpe_ratio, abs=ATOL)
        assert m_shock_is.cagr_net == pytest.approx(m_orig_is.cagr_net, abs=ATOL)
        assert m_shock_is.max_drawdown == pytest.approx(m_orig_is.max_drawdown, abs=ATOL)

    post_w_diff = float(
        (
            res_orig.portfolio.weights.loc[future_mask]
            - res_shock.portfolio.weights.loc[future_mask]
        )
        .abs()
        .max()
        .max()
    )
    assert post_w_diff > 0.05, f"Post-T shock had negligible effect after {cutoff_str}: {post_w_diff}"





