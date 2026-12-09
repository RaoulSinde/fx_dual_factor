"""Unit tests for quantitative Tail Risk, Drawdown Anatomy, and Page 2 API endpoints."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import DEFAULT_MAX_LEVERAGE, IN_SAMPLE_END, VIX_PROCESSED_PATH
from src.tail_risk import (
    HISTORICAL_CRISIS_WINDOWS,
    compute_tail_risk_metrics,
    compute_vix_regime_breakdown,
    evaluate_crisis_windows,
    extract_top_drawdowns,
)


def test_tail_risk_metrics_ordering_and_cornish_fisher_left_skew():
    """Verify VaR/CVaR monotonicity, Cornish-Fisher penalty under negative skew/fat tails,
    and tail ratios < 1 for a left-skewed heavy-tailed return distribution.
    """
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2010-01-04", periods=3000)

    gauss_r = pd.Series(rng.normal(0.0002, 0.005, size=len(dates)), index=dates)
    m_g = compute_tail_risk_metrics(gauss_r)
    assert m_g.cvar_95 <= m_g.var_95
    assert m_g.cvar_99 <= m_g.var_99
    assert m_g.cvar_99 <= m_g.cvar_95
    assert m_g.worst_1d <= m_g.cvar_99

    skewed_arr = rng.normal(0.0, 0.004, size=len(dates))
    crash_idx = rng.choice(len(dates), size=180, replace=False)
    skewed_arr[crash_idx] = -0.025 - 0.015 * rng.random(size=180)
    skewed_r = pd.Series(skewed_arr, index=dates)

    m_s = compute_tail_risk_metrics(skewed_r)
    assert m_s.skewness < -1.0
    assert m_s.excess_kurtosis > 5.0
    assert m_s.cvar_95 <= m_s.var_95
    assert m_s.cvar_99 <= m_s.var_99
    assert m_s.cvar_99 <= m_s.cvar_95
    assert m_s.worst_1d <= m_s.cvar_99
    assert m_s.cf_var_99 < m_s.gauss_var_99
    assert m_s.cf_to_gauss_ratio > 1.0
    assert m_s.tail_ratio_95 < 1.0
    assert m_s.tail_ratio_99 < 1.0


def test_extract_top_drawdowns_and_ulcer_index_exact():
    """Verify exact drawdown episodes, recovery dates, duration, CDaR, and Ulcer Index."""
    dates = pd.bdate_range("2020-01-01", periods=8)
    r = pd.Series(
        [0.10, -0.10, -0.10, 1.10 / 0.891 - 1.0, 0.0, -0.05, -0.05, 0.0],
        index=dates,
    )
    top_dd = extract_top_drawdowns(r, top_n=5)
    assert len(top_dd) == 2

    ep1 = top_dd.iloc[0]
    assert np.isclose(ep1["Max_DD"], -0.19, atol=1e-10)
    assert ep1["Peak_Date"] == dates[0].strftime("%Y-%m-%d")
    assert ep1["Trough_Date"] == dates[2].strftime("%Y-%m-%d")
    assert ep1["Recovery_Date"] == dates[3].strftime("%Y-%m-%d")
    assert ep1["Peak_to_Trough_Days"] == 2
    assert ep1["Total_Duration_Days"] == 3

    ep2 = top_dd.iloc[1]
    assert np.isclose(ep2["Max_DD"], -0.0975, atol=1e-10)
    assert ep2["Recovery_Date"] == "Unrecovered"

    m = compute_tail_risk_metrics(r)
    assert np.isclose(m.max_drawdown, -0.19, atol=1e-10)
    assert m.max_dd_duration_days == 3
    assert m.cdar_95 <= m.max_drawdown + 1e-12
    expected_dd = np.array([0.0, -0.10, -0.19, 0.0, 0.0, -0.05, -0.0975, -0.0975])
    assert np.isclose(m.ulcer_index, float(np.sqrt(np.mean(expected_dd ** 2))), atol=1e-10)


def test_crisis_windows_and_vix_regimes():
    """Verify crisis window evaluation and VIX regime breakdown on processed VIX series."""
    vix_is = pd.read_parquet(VIX_PROCESSED_PATH).loc[: pd.Timestamp(IN_SAMPLE_END)]
    dates = vix_is.loc["2008-01-01":"2010-12-31"].index
    v_sub = vix_is.loc[dates, "VIX"]
    r_syn = pd.Series(np.where(v_sub >= 30.0, -0.002, 0.0005), index=dates)

    crises = evaluate_crisis_windows(
        r_syn,
        crisis_windows={"GFC": ("2008-07-01", "2009-03-31")},
    )
    assert len(crises) == 1
    assert crises.iloc[0]["Cum_Return"] < 0.0
    assert crises.iloc[0]["Worst_Day"] == pytest.approx(-0.002)

    vb = compute_vix_regime_breakdown(r_syn, v_sub)
    assert len(vb) == 4
    calm_row = vb.loc[vb["Regime"].str.startswith("VIX < 20")].iloc[0]
    stress_row = vb.loc[vb["Regime"].str.startswith("VIX >= 30")].iloc[0]
    assert calm_row["Ann_Return"] > 0.0
    assert stress_row["Ann_Return"] < 0.0


def test_app_page2_tail_risk_and_sharpe_matrix_endpoints():
    """Verify Page 2 FastAPI endpoints return populated Tail Risk and In-Sample Sharpe Matrix."""
    from app.main import STATIC_DIR, get_default_backtest, get_explorer_sharpe_matrix

    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "chart-exp-tail-bars" in html
    assert "chart-exp-tail-dd" in html
    assert "chart-exp-sharpe-matrix" in html

    bt = get_default_backtest()
    assert set(bt.tail_risk.keys()) == {"strategy", "carry_only", "momentum_only"}
    for key, bundle in bt.tail_risk.items():
        assert bundle.full is not None, f"Missing full tail risk for {key}"
        assert bundle.in_sample is not None, f"Missing IS tail risk for {key}"
        assert bundle.out_of_sample is not None, f"Missing OOS tail risk for {key}"
        assert bundle.full.cvar_99 <= bundle.full.var_99
        assert bundle.full.vix_stress_ann_ret is not None

    mat = get_explorer_sharpe_matrix()
    assert "lookback_vs_alpha" in mat and "method_vs_alpha" in mat

    m1 = mat["lookback_vs_alpha"]
    assert len(m1["sharpe"]) == 4 and len(m1["sharpe"][0]) == 7
    frozen_sh_1 = m1["sharpe"][m1["frozen_cell"]["row"]][m1["frozen_cell"]["col"]]
    assert np.isfinite(frozen_sh_1) and abs(frozen_sh_1 - bt.metrics_in_sample.sharpe_ratio) < 0.01

    m2 = mat["method_vs_alpha"]
    assert len(m2["sharpe"]) == 5 and len(m2["sharpe"][0]) == 6
    frozen_sh_2 = m2["sharpe"][m2["frozen_cell"]["row"]][m2["frozen_cell"]["col"]]
    assert np.isclose(frozen_sh_1, frozen_sh_2, atol=1e-6)


def test_canonical_strategy_multi_crisis_and_vix_regimes():
    """Evaluate the canonical default G10 strategy across all 6 historical crisis windows
    (IS + OOS) and all VIX regimes (<20, 20-30, >=30, Top 5% dVIX): verify zero NaN/Inf,
    leverage <= 4.0x, VaR/CVaR monotonicity, and populated diagnostics.
    """
    from src.backtester import run_backtest_detailed
    from src.data_loader import load_processed_data
    from src.schemas import BacktestRequest

    spot, rates, vix = load_processed_data(auto_build=False)
    res = run_backtest_detailed(
        BacktestRequest(),
        spot=spot,
        rates=rates,
        vix=vix,
        include_diagnostics=True,
    )

    net_pnl = res.strategy_sim.net_pnl
    equity = res.strategy_sim.equity
    drawdown = res.strategy_sim.drawdown
    leverage = res.portfolio.leverage.loc[net_pnl.index]

    assert np.isfinite(net_pnl.to_numpy()).all()
    assert np.isfinite(equity.to_numpy()).all()
    assert np.isfinite(drawdown.to_numpy()).all()
    assert float(leverage.max()) <= DEFAULT_MAX_LEVERAGE + 1e-12
    assert (equity > 0.0).all()

    # All 6 historical crises (GFC 2008, Euro 2011, CHF 2015, COVID 2020, Rates 2022, Yen 2024)
    crises_df = evaluate_crisis_windows(net_pnl, crisis_windows=HISTORICAL_CRISIS_WINDOWS)
    assert len(crises_df) == len(HISTORICAL_CRISIS_WINDOWS) == 6
    assert crises_df[["Cum_Return", "Max_DD", "Worst_Day"]].apply(np.isfinite).all().all()
    assert (crises_df["Max_DD"] <= 0.0).all()
    assert (crises_df["Worst_Day"] < 0.0).all()
    assert len(res.response.crisis_windows) == 6

    # VIX regime breakdown on real strategy returns
    vix_df = compute_vix_regime_breakdown(net_pnl, vix["VIX"])
    assert len(vix_df) == 4
    assert (vix_df["N_Days"] > 100).all()
    assert vix_df[["Ann_Return", "Ann_Vol", "Sharpe", "Mean_Daily_bps", "Worst_Day"]].apply(np.isfinite).all().all()
    assert len(res.response.vix_regimes) == 4

    # Tail risk monotonicity on IS, OOS, and Full
    strat_tr = res.response.tail_risk["strategy"]
    for period_tr in (strat_tr.full, strat_tr.in_sample, strat_tr.out_of_sample):
        assert period_tr is not None
        assert period_tr.cvar_99 <= period_tr.var_99 <= period_tr.var_95
        assert period_tr.cvar_95 <= period_tr.var_95
        assert period_tr.worst_1d <= period_tr.cvar_99
        assert period_tr.cdar_95 <= 0.0 and period_tr.max_drawdown <= 0.0
        assert period_tr.ulcer_index >= 0.0

    # EWMA ablation & statistical validation populated when include_diagnostics=True
    assert len(res.response.ewma_ablation) == 3
    assert res.response.statistical_validation is not None
    assert "48" in res.response.statistical_validation.dsr
    assert "100" in res.response.statistical_validation.dsr
