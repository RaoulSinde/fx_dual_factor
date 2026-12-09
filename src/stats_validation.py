"""Statistical validation utilities: Sharpe significance, Jobson-Korkie-Memmel,
stationary/moving-block bootstrap differences, and Deflated Sharpe Ratio (DSR).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.config import OUT_OF_SAMPLE_START, TRADING_DAYS_PER_YEAR
from src.signals import compute_annualization_params

EULER_MASCHERONI: float = 0.5772156649015329
_Z_975: float = 1.959963984540054


@dataclass(frozen=True)
class SharpeSignificanceResult:
    """Statistical significance diagnostics for a single return series' Sharpe ratio."""

    n_obs: int
    n_years: float
    sharpe_ann: float
    sharpe_daily: float
    skewness: float
    excess_kurtosis: float
    se_sharpe_iid: float
    se_sharpe_nonnorm: float
    t_stat_iid: float
    p_value_iid: float
    t_stat_nonnorm: float
    p_value_nonnorm: float
    ci_95_low: float
    ci_95_high: float


@dataclass(frozen=True)
class SharpeDifferenceResult:
    """Pairwise Sharpe difference test (Jobson-Korkie-Memmel + moving-block bootstrap)."""

    n_obs: int
    sharpe_a: float
    sharpe_b: float
    delta_sharpe: float
    corr_ab: float
    jkm_z_stat: float
    jkm_p_value: float
    boot_ci_95_low: float
    boot_ci_95_high: float
    boot_prob_le_zero: float
    block_size: int
    n_boot: int


@dataclass(frozen=True)
class DeflatedSharpeResult:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) for multiple testing."""

    n_obs: int
    n_trials: int
    sharpe_obs_ann: float
    expected_max_sr_null_ann: float
    sr_std_trials_ann: float
    dsr_z_stat: float
    dsr_prob: float


def _clean_returns(returns: pd.Series) -> np.ndarray:
    arr = returns.dropna().to_numpy(dtype=float)
    if len(arr) < 10:
        raise ValueError(f"Need at least 10 observations for statistical testing, got {len(arr)}.")
    return arr


def _nonnorm_daily_sharpe_se(arr: np.ndarray, sr_daily: float) -> Tuple[float, float, float]:
    """Return (se_daily_nonnorm, skewness, excess_kurtosis) per Lo (2002) / Bailey-LdP (2014)."""
    n = len(arr)
    sk = float(stats.skew(arr, bias=False)) if n > 2 else 0.0
    ku_raw = float(stats.kurtosis(arr, fisher=False, bias=False)) if n > 3 else 3.0
    ex_kurt = ku_raw - 3.0
    var_sr = (1.0 - sk * sr_daily + ((ku_raw - 1.0) / 4.0) * (sr_daily**2)) / float(n - 1)
    se_d = float(np.sqrt(max(var_sr, 1e-16)))
    return se_d, sk, ex_kurt


def compute_sharpe_significance(
    returns: pd.Series,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> SharpeSignificanceResult:
    """Compute IID and skewness/kurtosis-adjusted Sharpe ratio t-stats and 95% CI."""
    clean = returns.dropna()
    arr = _clean_returns(clean)
    n = len(arr)
    n_years, obs_per_year = compute_annualization_params(
        clean.index, fallback_trading_days=trading_days
    )

    mean_d = float(np.mean(arr))
    std_d = float(np.std(arr, ddof=1))
    sr_d = mean_d / std_d if std_d > 1e-12 else 0.0
    sqrt_td = float(np.sqrt(obs_per_year))
    sr_a = sr_d * sqrt_td

    se_d_iid = 1.0 / float(np.sqrt(n))
    t_iid = sr_d / se_d_iid
    p_iid = float(2.0 * (1.0 - stats.norm.cdf(abs(t_iid))))

    se_d_nn, sk, ex_kurt = _nonnorm_daily_sharpe_se(arr, sr_d)
    se_a_nn = se_d_nn * sqrt_td
    t_nn = sr_d / se_d_nn
    p_nn = float(2.0 * (1.0 - stats.norm.cdf(abs(t_nn))))

    ci_low = sr_a - _Z_975 * se_a_nn
    ci_high = sr_a + _Z_975 * se_a_nn

    return SharpeSignificanceResult(
        n_obs=n,
        n_years=n_years,
        sharpe_ann=sr_a,
        sharpe_daily=sr_d,
        skewness=sk,
        excess_kurtosis=ex_kurt,
        se_sharpe_iid=se_d_iid * sqrt_td,
        se_sharpe_nonnorm=se_a_nn,
        t_stat_iid=float(t_iid),
        p_value_iid=p_iid,
        t_stat_nonnorm=float(t_nn),
        p_value_nonnorm=p_nn,
        ci_95_low=float(ci_low),
        ci_95_high=float(ci_high),
    )


def compare_sharpe_ratios(
    returns_a: pd.Series,
    returns_b: pd.Series,
    trading_days: int = TRADING_DAYS_PER_YEAR,
    block_size: int = 21,
    n_boot: int = 5000,
    seed: int = 42,
) -> SharpeDifferenceResult:
    """Compare two return series via Jobson-Korkie-Memmel test and moving-block bootstrap."""
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}.")
    if n_boot < 100:
        raise ValueError(f"n_boot must be >= 100, got {n_boot}.")

    aligned = pd.concat(
        [returns_a.rename("a"), returns_b.rename("b")],
        axis=1,
    ).dropna()
    if len(aligned) < max(10, block_size):
        raise ValueError(
            f"Need at least max(10, block_size={block_size}) overlapping observations, "
            f"got {len(aligned)}."
        )

    ra = aligned["a"].to_numpy(dtype=float)
    rb = aligned["b"].to_numpy(dtype=float)
    n = len(ra)
    _, obs_per_year = compute_annualization_params(
        aligned.index, fallback_trading_days=trading_days
    )
    sqrt_td = float(np.sqrt(obs_per_year))

    std_a = float(np.std(ra, ddof=1))
    std_b = float(np.std(rb, ddof=1))
    sr_a_d = float(np.mean(ra)) / std_a if std_a > 1e-12 else 0.0
    sr_b_d = float(np.mean(rb)) / std_b if std_b > 1e-12 else 0.0
    sr_a_a = sr_a_d * sqrt_td
    sr_b_a = sr_b_d * sqrt_td
    delta_sr = sr_a_a - sr_b_a

    rho = float(np.corrcoef(ra, rb)[0, 1]) if (std_a > 1e-12 and std_b > 1e-12) else 0.0
    theta = (1.0 / float(n)) * (
        2.0 * (1.0 - rho) + 0.5 * (sr_a_d**2 + sr_b_d**2 - 2.0 * sr_a_d * sr_b_d * (rho**2))
    )
    if abs(sr_a_d - sr_b_d) < 1e-15:
        z_jkm = 0.0
    else:
        z_jkm = float((sr_a_d - sr_b_d) / np.sqrt(max(theta, 1e-16)))
    p_jkm = float(2.0 * (1.0 - stats.norm.cdf(abs(z_jkm))))

    # Moving-block bootstrap for Sharpe difference (vectorized NumPy)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / float(block_size)))
    max_start = n - block_size + 1
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(block_size, dtype=np.intp)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, n_blocks * block_size)[:, :n]
    sa = ra[idx]
    sb = rb[idx]
    sd_a = np.std(sa, axis=1, ddof=1)
    sd_b = np.std(sb, axis=1, ddof=1)
    mean_a = np.mean(sa, axis=1)
    mean_b = np.mean(sb, axis=1)
    safe_sd_a = np.where(sd_a > 1e-12, sd_a, 1.0)
    safe_sd_b = np.where(sd_b > 1e-12, sd_b, 1.0)
    sr_ab = np.where(sd_a > 1e-12, (mean_a / safe_sd_a) * sqrt_td, 0.0)
    sr_bb = np.where(sd_b > 1e-12, (mean_b / safe_sd_b) * sqrt_td, 0.0)
    diffs = sr_ab - sr_bb

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    prob_le_zero = float(np.mean(diffs <= 0.0))

    return SharpeDifferenceResult(
        n_obs=n,
        sharpe_a=sr_a_a,
        sharpe_b=sr_b_a,
        delta_sharpe=float(delta_sr),
        corr_ab=rho,
        jkm_z_stat=float(z_jkm),
        jkm_p_value=p_jkm,
        boot_ci_95_low=float(ci_low),
        boot_ci_95_high=float(ci_high),
        boot_prob_le_zero=prob_le_zero,
        block_size=block_size,
        n_boot=n_boot,
    )


def compute_deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    trial_sharpes_ann: Optional[Sequence[float]] = None,
    sr_std_trials_ann: Optional[float] = None,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> DeflatedSharpeResult:
    """Compute Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) under N trials."""
    if n_trials < 2:
        raise ValueError(f"n_trials must be >= 2, got {n_trials}.")

    clean = returns.dropna()
    arr = _clean_returns(clean)
    n = len(arr)
    _, obs_per_year = compute_annualization_params(
        clean.index, fallback_trading_days=trading_days
    )
    sqrt_td = float(np.sqrt(obs_per_year))

    if sr_std_trials_ann is None:
        if trial_sharpes_ann is None or len(trial_sharpes_ann) < 2:
            raise ValueError("Provide either `trial_sharpes_ann` (>=2 items) or `sr_std_trials_ann`.")
        sr_std_trials_ann = float(np.std(np.asarray(trial_sharpes_ann, dtype=float), ddof=1))

    if sr_std_trials_ann < 0.0:
        raise ValueError(f"sr_std_trials_ann must be >= 0, got {sr_std_trials_ann}.")

    std_d = float(np.std(arr, ddof=1))
    sr_obs_d = float(np.mean(arr)) / std_d if std_d > 1e-12 else 0.0
    sr_obs_ann = sr_obs_d * sqrt_td

    # Expected maximum of N standard normal draws (Extreme Value Theory approximation)
    e_max_z = (1.0 - EULER_MASCHERONI) * float(stats.norm.ppf(1.0 - 1.0 / float(n_trials))) + (
        EULER_MASCHERONI * float(stats.norm.ppf(1.0 - 1.0 / (float(n_trials) * np.e)))
    )
    sr_star_ann = float(sr_std_trials_ann) * e_max_z
    sr_star_d = sr_star_ann / sqrt_td

    se_d_nn, _, _ = _nonnorm_daily_sharpe_se(arr, sr_obs_d)
    dsr_z = float((sr_obs_d - sr_star_d) / se_d_nn)
    dsr_prob = float(stats.norm.cdf(dsr_z))

    return DeflatedSharpeResult(
        n_obs=n,
        n_trials=n_trials,
        sharpe_obs_ann=float(sr_obs_ann),
        expected_max_sr_null_ann=float(sr_star_ann),
        sr_std_trials_ann=float(sr_std_trials_ann),
        dsr_z_stat=dsr_z,
        dsr_prob=dsr_prob,
    )


def summarize_period_validation(
    strategy_net: pd.Series,
    carry_net: pd.Series,
    momentum_net: pd.Series,
    split_date: str = OUT_OF_SAMPLE_START,
    trial_sharpes_is_ann: Optional[Sequence[float]] = None,
    n_trials_sensitivity: Sequence[int] = (48, 100),
    block_size: int = 21,
    n_boot: int = 5000,
    seed: int = 42,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> Dict[str, Any]:
    """Compute complete statistical validation bundle across IS, OOS, Full, and DSR."""
    split_ts = pd.Timestamp(split_date)
    periods = {
        "in_sample": (strategy_net.index < split_ts),
        "out_of_sample": (strategy_net.index >= split_ts),
        "full": pd.Series(True, index=strategy_net.index),
    }

    min_obs = max(25, int(block_size))
    summary: Dict[str, Any] = {}
    for pname, mask in periods.items():
        rs = strategy_net.loc[mask].dropna()
        rc = carry_net.reindex(rs.index).dropna()
        rm = momentum_net.reindex(rs.index).dropna()
        common_rc = rs.index.intersection(rc.index)
        common_rm = rs.index.intersection(rm.index)
        if len(rs) < min_obs or len(common_rc) < min_obs or len(common_rm) < min_obs:
            summary[pname] = None
            continue
        summary[pname] = {
            "strategy_sig": compute_sharpe_significance(rs, trading_days=trading_days),
            "carry_sig": compute_sharpe_significance(rc, trading_days=trading_days),
            "momentum_sig": compute_sharpe_significance(rm, trading_days=trading_days),
            "vs_carry": compare_sharpe_ratios(
                rs, rc, trading_days=trading_days, block_size=block_size, n_boot=n_boot, seed=seed
            ),
            "vs_momentum": compare_sharpe_ratios(
                rs, rm, trading_days=trading_days, block_size=block_size, n_boot=n_boot, seed=seed
            ),
        }

    dsr_map: Dict[int, DeflatedSharpeResult] = {}
    if trial_sharpes_is_ann is not None and len(trial_sharpes_is_ann) >= 2:
        rs_is = strategy_net.loc[strategy_net.index < split_ts].dropna()
        if len(rs_is) >= min_obs:
            sr_std_is = float(np.std(np.asarray(trial_sharpes_is_ann, dtype=float), ddof=1))
            for n_tr in n_trials_sensitivity:
                dsr_map[int(n_tr)] = compute_deflated_sharpe_ratio(
                    returns=rs_is,
                    n_trials=int(n_tr),
                    sr_std_trials_ann=sr_std_is,
                    trading_days=trading_days,
                )
    summary["dsr"] = dsr_map
    return summary
