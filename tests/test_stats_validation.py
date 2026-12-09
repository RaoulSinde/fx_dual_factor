"""Unit tests for statistical inference utilities (Sharpe significance, JKM, bootstrap, DSR)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.stats_validation import (
    compare_sharpe_ratios,
    compute_deflated_sharpe_ratio,
    compute_sharpe_significance,
    summarize_period_validation,
)


def test_sharpe_significance_strong_signal_vs_white_noise():
    """Positive drift series yields significant t-stat; zero-mean noise stays non-significant."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2010-01-01", periods=2520)

    strong = pd.Series(rng.normal(0.0005, 0.005, size=len(idx)), index=idx)
    res_strong = compute_sharpe_significance(strong)
    assert res_strong.sharpe_ann > 1.0
    assert res_strong.t_stat_nonnorm > 3.0
    assert res_strong.p_value_nonnorm < 0.005
    assert res_strong.ci_95_low > 0.0

    noise = pd.Series(rng.normal(0.0, 0.005, size=len(idx)), index=idx)
    res_noise = compute_sharpe_significance(noise)
    assert abs(res_noise.t_stat_nonnorm) < 2.0
    assert res_noise.p_value_nonnorm > 0.05


def test_sharpe_significance_penalizes_negative_skew_and_fat_tails():
    """Negative skew + fat tails must widen non-normal SE and lower |t_nonnorm| vs |t_iid|."""
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2010-01-01", periods=2520)
    arr = rng.normal(0.0003, 0.004, size=len(idx))
    crash_idx = rng.choice(len(idx), size=60, replace=False)
    arr[crash_idx] = -0.025
    # Shift slightly so sample mean stays positive despite crashes
    arr = arr - arr.mean() + 0.00025
    s = pd.Series(arr, index=idx)

    res = compute_sharpe_significance(s)
    assert res.skewness < -1.0
    assert res.excess_kurtosis > 3.0
    assert res.se_sharpe_nonnorm > res.se_sharpe_iid
    assert res.t_stat_nonnorm < res.t_stat_iid


def test_compare_sharpe_ratios_symmetry_and_jkm_exactness():
    """Swapping A and B negates delta_sharpe, jkm_z_stat, and reverses bootstrap CI."""
    rng = np.random.default_rng(99)
    idx = pd.bdate_range("2015-01-01", periods=1000)
    common = rng.normal(0.0, 0.004, size=len(idx))
    ra = pd.Series(common + rng.normal(0.0003, 0.002, size=len(idx)), index=idx)
    rb = pd.Series(common + rng.normal(0.0000, 0.002, size=len(idx)), index=idx)

    ab = compare_sharpe_ratios(ra, rb, block_size=21, n_boot=500, seed=42)
    ba = compare_sharpe_ratios(rb, ra, block_size=21, n_boot=500, seed=42)

    assert ab.delta_sharpe == pytest.approx(-ba.delta_sharpe, abs=1e-12)
    assert ab.jkm_z_stat == pytest.approx(-ba.jkm_z_stat, abs=1e-12)
    assert ab.jkm_p_value == pytest.approx(ba.jkm_p_value, abs=1e-12)
    assert ab.boot_ci_95_low == pytest.approx(-ba.boot_ci_95_high, abs=1e-12)
    assert ab.boot_ci_95_high == pytest.approx(-ba.boot_ci_95_low, abs=1e-12)

    # Identical series -> zero difference, p=1.0
    self_cmp = compare_sharpe_ratios(ra, ra, block_size=21, n_boot=200, seed=42)
    assert self_cmp.delta_sharpe == pytest.approx(0.0, abs=1e-12)
    assert self_cmp.jkm_z_stat == pytest.approx(0.0, abs=1e-12)
    assert self_cmp.jkm_p_value == pytest.approx(1.0, abs=1e-12)


def test_compare_sharpe_ratios_bootstrap_reproducible():
    """Same seed produces identical bootstrap CI and P(dSR <= 0)."""
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2018-01-01", periods=600)
    ra = pd.Series(rng.normal(0.0002, 0.005, size=len(idx)), index=idx)
    rb = pd.Series(rng.normal(0.0001, 0.005, size=len(idx)), index=idx)

    r1 = compare_sharpe_ratios(ra, rb, block_size=21, n_boot=400, seed=123)
    r2 = compare_sharpe_ratios(ra, rb, block_size=21, n_boot=400, seed=123)
    assert r1 == r2


def test_deflated_sharpe_ratio_monotone_in_n_trials():
    """Increasing N trials increases expected max null SR* and lowers DSR probability."""
    rng = np.random.default_rng(21)
    idx = pd.bdate_range("2001-01-01", periods=4000)
    s = pd.Series(rng.normal(0.0002, 0.005, size=len(idx)), index=idx)

    dsr_10 = compute_deflated_sharpe_ratio(s, n_trials=10, sr_std_trials_ann=0.15)
    dsr_100 = compute_deflated_sharpe_ratio(s, n_trials=100, sr_std_trials_ann=0.15)

    assert dsr_100.expected_max_sr_null_ann > dsr_10.expected_max_sr_null_ann
    assert dsr_100.dsr_prob < dsr_10.dsr_prob
    assert 0.0 < dsr_100.dsr_prob < 1.0


def test_load_strict_in_sample_data_truncates_at_cutoff():
    """Strict IS loader must never retain any row past IN_SAMPLE_END."""
    from src.calibrate_is import load_strict_in_sample_data
    from src.config import IN_SAMPLE_END, OUT_OF_SAMPLE_START

    spot_is, rates_is = load_strict_in_sample_data()
    cutoff = pd.Timestamp(IN_SAMPLE_END)
    oos_start = pd.Timestamp(OUT_OF_SAMPLE_START)

    assert spot_is.index.max() <= cutoff
    assert rates_is.index.max() <= cutoff
    assert (spot_is.index >= oos_start).sum() == 0
    assert (rates_is.index >= oos_start).sum() == 0


def test_is_regime_audit_and_stability_invariant_to_oos_shock():
    """IS regime-filter audit and stability ranking must be 100% invariant to OOS shocks."""
    from src.calibrate_is import (
        run_is_regime_filter_audit,
        select_stable_in_sample_config,
    )
    from src.config import OUT_OF_SAMPLE_START, RATES_PROCESSED_PATH, SPOT_PROCESSED_PATH

    spot_full = pd.read_parquet(SPOT_PROCESSED_PATH)
    rates_full = pd.read_parquet(RATES_PROCESSED_PATH)

    spot_shocked = spot_full.copy()
    rates_shocked = rates_full.copy()
    oos_mask = spot_shocked.index >= pd.Timestamp(OUT_OF_SAMPLE_START)
    spot_shocked.loc[oos_mask] = spot_shocked.loc[oos_mask] * 5.0
    rates_shocked.loc[oos_mask] = rates_shocked.loc[oos_mask] + 0.50

    audit_base = run_is_regime_filter_audit(
        spot_is=spot_full, rates_is=rates_full, n_boot=300, seed=42
    )
    audit_shock = run_is_regime_filter_audit(
        spot_is=spot_shocked, rates_is=rates_shocked, n_boot=300, seed=42
    )

    assert audit_base["passes_is_robustness_gate"] is False
    assert audit_base["passes_is_robustness_gate"] == audit_shock["passes_is_robustness_gate"]
    assert audit_base["cmp_ex_gfc_is"].delta_sharpe == pytest.approx(
        audit_shock["cmp_ex_gfc_is"].delta_sharpe, abs=1e-12
    )
    assert audit_base["cmp_full_is"].jkm_p_value == pytest.approx(
        audit_shock["cmp_full_is"].jkm_p_value, abs=1e-12
    )
    assert audit_base["cmp_ex_gfc_is"].jkm_p_value > 0.50

    # Verify stability selector picks the highest cross-block consistency config
    mock_grid = pd.DataFrame(
        [
            {
                "g10_method": "risk_parity_dual",
                "alpha": 0.7,
                "buffer": 0.05,
                "use_regime_filter": True,
                "sharpe_is": 0.71,
                "sr_2001_2006": 1.74,
                "sr_2007_2012": 0.40,
                "sr_2013_2018": 0.04,
                "stability_score_6y": 0.28,
            },
            {
                "g10_method": "risk_parity_dual",
                "alpha": 0.6,
                "buffer": 0.05,
                "use_regime_filter": False,
                "sharpe_is": 0.62,
                "sr_2001_2006": 1.80,
                "sr_2007_2012": 0.11,
                "sr_2013_2018": 0.02,
                "stability_score_6y": 0.14,
            },
            {
                "g10_method": "risk_parity_dual",
                "alpha": 0.7,
                "buffer": 0.05,
                "use_regime_filter": False,
                "sharpe_is": 0.58,
                "sr_2001_2006": 1.75,
                "sr_2007_2012": 0.05,
                "sr_2013_2018": 0.01,
                "stability_score_6y": 0.11,
            },
        ]
    )
    stab_df, stable_cfg = select_stable_in_sample_config(mock_grid, exclude_regime_filter=True)
    assert len(stab_df) == 2
    assert stable_cfg["alpha"] == 0.6
    assert stable_cfg["use_regime_filter"] is False

    # Verify g10_method_filter restricts ranking to the selected architecture
    mock_with_cont = pd.concat(
        [
            mock_grid,
            pd.DataFrame(
                [
                    {
                        "g10_method": "continuous",
                        "alpha": 0.7,
                        "buffer": 0.0,
                        "use_regime_filter": False,
                        "sharpe_is": 0.54,
                        "sr_2001_2006": 1.99,
                        "sr_2007_2012": 0.99,
                        "sr_2013_2018": 0.99,
                        "stability_score_6y": 0.80,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    stab_rp, cfg_rp = select_stable_in_sample_config(
        mock_with_cont,
        exclude_regime_filter=True,
        g10_method_filter="risk_parity_dual",
    )
    assert (stab_rp["g10_method"] == "risk_parity_dual").all()
    assert cfg_rp["g10_method"] == "risk_parity_dual"
    assert cfg_rp["alpha"] == 0.6


def test_summarize_period_validation_nominal_and_short_slice_guard():
    """Verify `summarize_period_validation` computes IS/OOS/Full + DSR on full series
    and returns None (no ValueError) for slices shorter than max(25, block_size).
    """
    rng = np.random.default_rng(77)
    idx = pd.bdate_range("2016-01-01", "2021-12-31")
    rs = pd.Series(rng.normal(0.0003, 0.005, size=len(idx)), index=idx)
    rc = pd.Series(rng.normal(0.0002, 0.005, size=len(idx)), index=idx)
    rm = pd.Series(rng.normal(0.0001, 0.005, size=len(idx)), index=idx)

    val = summarize_period_validation(
        strategy_net=rs,
        carry_net=rc,
        momentum_net=rm,
        split_date="2019-01-01",
        trial_sharpes_is_ann=[0.2, 0.4, 0.5, 0.6, 0.7],
        n_trials_sensitivity=(48, 100),
        block_size=21,
        n_boot=200,
        seed=42,
    )
    assert val["in_sample"] is not None
    assert val["out_of_sample"] is not None
    assert val["full"] is not None
    assert set(val["dsr"].keys()) == {48, 100}
    assert 0.0 <= val["dsr"][48].dsr_prob <= 1.0

    # Short OOS slice (< 25 observations) must return None cleanly instead of raising
    idx_short = pd.bdate_range("2018-06-01", "2019-01-15")
    rs_s = pd.Series(rng.normal(0.0002, 0.005, size=len(idx_short)), index=idx_short)
    rc_s = pd.Series(rng.normal(0.0001, 0.005, size=len(idx_short)), index=idx_short)
    rm_s = pd.Series(rng.normal(0.0001, 0.005, size=len(idx_short)), index=idx_short)

    val_short = summarize_period_validation(
        strategy_net=rs_s,
        carry_net=rc_s,
        momentum_net=rm_s,
        split_date="2019-01-01",
        block_size=21,
        n_boot=200,
        seed=42,
    )
    assert val_short["in_sample"] is not None
    assert val_short["out_of_sample"] is None
    assert val_short["full"] is not None


def test_select_is_architecture_and_hierarchical_protocol_invariant_to_oos():
    """Verify Step 1 `select_is_architecture` selects `risk_parity_dual` strictly IS
    and remains invariant to OOS shocks; also verify Step 3 intra-architecture selection.
    """
    from src.calibrate_is import (
        run_in_sample_grid_search,
        select_is_architecture,
        select_stable_in_sample_config,
    )
    from src.config import DEFAULT_G10_METHOD, OUT_OF_SAMPLE_START
    from src.data_loader import load_processed_data

    spot_full, rates_full, _ = load_processed_data(auto_build=False)
    spot_shock = spot_full.copy()
    rates_shock = rates_full.copy()
    oos_mask = spot_shock.index >= pd.Timestamp(OUT_OF_SAMPLE_START)
    spot_shock.loc[oos_mask] *= 4.0
    rates_shock.loc[oos_mask] += 0.30

    arch_base, winner_base = select_is_architecture(spot_is=spot_full, rates_is=rates_full)
    arch_shock, winner_shock = select_is_architecture(spot_is=spot_shock, rates_is=rates_shock)

    assert winner_base == DEFAULT_G10_METHOD == "risk_parity_dual"
    assert winner_base == winner_shock
    assert arch_base["sharpe_is"].iloc[0] == pytest.approx(arch_shock["sharpe_is"].iloc[0], abs=1e-12)
    assert arch_base.loc[arch_base["g10_method"] == "risk_parity_dual", "sharpe_is"].iloc[0] > (
        arch_base.loc[arch_base["g10_method"] == "continuous", "sharpe_is"].iloc[0]
    )

    grid_df, _ = run_in_sample_grid_search(spot_is=spot_full, rates_is=rates_full)
    stab_df, stable_cfg = select_stable_in_sample_config(
        grid_df,
        exclude_regime_filter=True,
        g10_method_filter=DEFAULT_G10_METHOD,
    )
    assert len(stab_df) == 8
    assert stable_cfg["g10_method"] == "risk_parity_dual"
    assert stable_cfg["alpha"] == 0.6
    assert stable_cfg["rebalance_buffer"] == 0.05
    assert stable_cfg["use_regime_filter"] is False
