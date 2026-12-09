"""Portfolio construction, Volatility Targeting, Rebalancing, and Volatility Regime Filter.

Strict anti-look-ahead design:
- Every portfolio weight `w(t)` computed at close of day `t` uses EXCLUSIVELY
  returns and signals observed on or before date `t`.
- Rebalancing schedules (`daily`, `weekly` on Fridays, `monthly` on business
  month-ends) are pure calendar functions of date `t` (no future inspection)
  and use forward-fill (`.ffill()`) only.
- Volatility Targeting uses a strictly causal 60-day rolling covariance matrix
  ending on day `t`, targeting 8% annualized volatility with gross leverage capped
  at 4.0x.
- Relative volatility regime filter compares 20-day vs 252-day realized FX
  volatility (ratio > 1.5 -> reduces Carry weight `alpha` from base_alpha (default 0.60) to 0.20) with
  NO fixed volatility level thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_ALPHA,
    DEFAULT_EWMA_LAMBDA,
    DEFAULT_G10_METHOD,
    DEFAULT_MAX_LEVERAGE,
    DEFAULT_MOMENTUM_LOOKBACK,
    DEFAULT_MULTI_HORIZON_LOOKBACKS,
    DEFAULT_REBALANCE_BUFFER,
    DEFAULT_REBALANCE_FREQ,
    DEFAULT_REGIME_LONG_WINDOW,
    DEFAULT_REGIME_RATIO_THRESHOLD,
    DEFAULT_REGIME_SHORT_WINDOW,
    DEFAULT_REGIME_STRESS_ALPHA,
    DEFAULT_TC_BPS,
    DEFAULT_USE_ASYMMETRIC_VOL,
    DEFAULT_VOL_LOOKBACK,
    DEFAULT_VOL_TARGET,
    DEFAULT_ZSCORE_CLIP,
    G10_CURRENCIES,
    IN_SAMPLE_END,
    IN_SAMPLE_START,
    STAGE_A_CURRENCIES,
    STAGE_B_CURRENCIES,
    TRADING_DAYS_PER_YEAR,
)
from src.signals import (
    DayCountConvention,
    SignalBundle,
    SignalMode,
    causal_annualization_days,
    compute_g10_symmetric_carry_sleeve,
    compute_multi_horizon_tsmom_signal,
    compute_raw_carry_signal,
    compute_raw_momentum_signal,
    compute_rolling_annualized_vol,
    compute_total_daily_returns,
    cross_sectional_zscore,
    generate_signals,
)

G10Method = Literal["risk_parity_dual", "continuous", "top_bottom"]
RebalanceFreq = Literal["daily", "weekly", "monthly"]
StageName = Literal["stage_a", "stage_b", "stage_c"]


@dataclass(frozen=True)
class PortfolioResult:
    """Complete output of the portfolio construction stage."""

    stage: StageName
    g10_method: G10Method
    rebalance_freq: RebalanceFreq
    currencies: List[str]
    signal_bundle: SignalBundle
    combined_signal: pd.DataFrame
    raw_weights: pd.DataFrame
    vol_targeted_weights: pd.DataFrame
    weights: pd.DataFrame
    leverage: pd.Series
    ex_ante_vol: pd.Series
    vol_ratio: pd.Series
    regime_active: pd.Series
    alpha_series: pd.Series
    carry_sleeve_weights: Optional[pd.DataFrame] = None
    momentum_sleeve_weights: Optional[pd.DataFrame] = None
    final_ewma_cov: Optional[np.ndarray] = None
    final_ewma_n: Optional[np.ndarray] = None


def resolve_stage_currencies(
    stage: StageName,
    currencies: Optional[Sequence[str]] = None,
) -> Tuple[List[str], SignalMode]:
    """Resolve currency list and signal mode ('time_series' vs 'cross_sectional')."""
    if currencies is not None:
        ccys = list(currencies)
        mode: SignalMode = "cross_sectional" if len(ccys) >= 3 else "time_series"
        return ccys, mode

    if stage == "stage_a":
        return list(STAGE_A_CURRENCIES), "time_series"
    if stage == "stage_b":
        return list(STAGE_B_CURRENCIES), "time_series"
    if stage == "stage_c":
        return list(G10_CURRENCIES), "cross_sectional"

    raise ValueError(f"Unknown stage '{stage}'. Expected 'stage_a', 'stage_b', or 'stage_c'.")


def compute_volatility_regime(
    total_returns: pd.DataFrame,
    base_alpha: float = DEFAULT_ALPHA,
    use_regime_filter: bool = False,
    short_window: int = DEFAULT_REGIME_SHORT_WINDOW,
    long_window: int = DEFAULT_REGIME_LONG_WINDOW,
    ratio_threshold: float = DEFAULT_REGIME_RATIO_THRESHOLD,
    stress_alpha: float = DEFAULT_REGIME_STRESS_ALPHA,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Compute relative volatility regime indicator (vol_20d / vol_252d > 1.5).

    Strictly causal and scale-free (no fixed volatility level threshold):
        vol_ratio(t) = mean_i(std_20d(r_i, t)) / mean_i(std_252d(r_i, t))
    When `use_regime_filter=True` and `vol_ratio(t) > ratio_threshold`, Carry
    alpha is reduced to `min(base_alpha, stress_alpha)` (e.g. from base_alpha (default 0.60) to 0.20).

    Returns:
        Tuple of (vol_ratio, regime_active, alpha_series).
    """
    vol_short = total_returns.rolling(window=short_window, min_periods=short_window).std().mean(axis=1)
    vol_long = total_returns.rolling(window=long_window, min_periods=long_window).std().mean(axis=1)

    vol_ratio = (vol_short / vol_long.replace(0.0, np.nan)).rename("vol_ratio")
    regime_active = (vol_ratio > ratio_threshold).fillna(False).rename("regime_active")

    alpha_series = pd.Series(float(base_alpha), index=total_returns.index, name="alpha")
    if use_regime_filter:
        reduced_alpha = min(float(base_alpha), float(stress_alpha))
        alpha_series = alpha_series.where(~regime_active, reduced_alpha)

    return vol_ratio, regime_active, alpha_series


def compute_raw_weights(
    combined_signal: pd.DataFrame,
    mode: SignalMode,
    g10_method: G10Method = DEFAULT_G10_METHOD,
    top_n: int = 3,
) -> pd.DataFrame:
    """Convert combined factor signals into unscaled portfolio weights.

    - Time-Series mode (1 or 2 pairs):
        w_raw(t) = combined_signal(t) / N_pairs
    - Cross-Sectional G10 mode (`continuous`):
        Dollar-neutral weights scaled so sum(|w_i(t)|) = 2.0 (+1.0 Long / -1.0 Short).
    - Cross-Sectional G10 mode (`top_bottom`):
        Top 3 Long (+1/3 each) / Bottom 3 Short (-1/3 each), dollar-neutral, sum(|w|) = 2.0.
    """
    n_assets = combined_signal.shape[1]

    if mode == "time_series":
        return combined_signal / float(n_assets)

    if g10_method == "continuous":
        # Re-center horizontally to guarantee strict dollar-neutrality even after clipping
        valid_mask = combined_signal.notna()
        valid_count = valid_mask.sum(axis=1)
        enough_valid = valid_count >= 2

        centered = combined_signal.sub(combined_signal.mean(axis=1), axis=0)
        l1_norm = centered.abs().sum(axis=1)
        weights = (2.0 * centered).div(l1_norm.replace(0.0, np.nan), axis=0)

        # Valid rows with zero signal dispersion get 0.0 weight; NaN signal rows stay NaN
        zero_disp = enough_valid & (l1_norm == 0.0)
        if zero_disp.any():
            weights.loc[zero_disp] = 0.0

        # Excluded (stale/NaN) currencies on valid cross-sectional rows get 0.0;
        # rows with < 2 valid currencies remain all-NaN.
        weights = weights.where(valid_mask, 0.0)
        if (~enough_valid).any():
            weights.loc[~enough_valid] = np.nan
        return weights

    if g10_method == "top_bottom":
        k = min(top_n, n_assets // 2)
        if k < 1:
            raise ValueError(f"top_bottom requires at least 2 currencies, got {n_assets}.")

        values = combined_signal.to_numpy(dtype=float)
        n_rows, n_cols = values.shape
        out = np.full((n_rows, n_cols), np.nan, dtype=float)
        long_w = 1.0 / float(k)
        short_w = -1.0 / float(k)

        for i in range(n_rows):
            row = values[i]
            finite_idx = np.flatnonzero(~np.isnan(row))
            if len(finite_idx) < 2 * k:
                continue
            # Deterministic ascending sort over valid currencies: bottom k -> short, top k -> long
            order = np.argsort(row[finite_idx], kind="mergesort")
            w_row = np.zeros(n_cols, dtype=float)
            w_row[finite_idx[order[:k]]] = short_w
            w_row[finite_idx[order[-k:]]] = long_w
            out[i] = w_row

        return pd.DataFrame(out, index=combined_signal.index, columns=combined_signal.columns)

    raise ValueError(f"Unsupported g10_method '{g10_method}'. Use 'continuous' or 'top_bottom'.")


def compute_ewma_state(
    total_returns: pd.DataFrame,
    ewma_lambda: float = DEFAULT_EWMA_LAMBDA,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute final causal EWMA covariance state `(ewma_cov, ewma_n)` over `total_returns`."""
    r_arr = total_returns.to_numpy(dtype=float)
    n_rows, n_cols = r_arr.shape
    ewma_cov = np.zeros((n_cols, n_cols), dtype=float)
    ewma_n = np.zeros((n_cols, n_cols), dtype=int)
    one_minus_lam = 1.0 - float(ewma_lambda)

    for t in range(n_rows):
        r_row = r_arr[t]
        valid_r = ~np.isnan(r_row)
        if not valid_r.any():
            continue
        if valid_r.all():
            outer = np.outer(r_row, r_row)
            if ewma_n[0, 0] > 0 and (ewma_n > 0).all():
                ewma_cov = ewma_lambda * ewma_cov + one_minus_lam * outer
            else:
                init_mask = ewma_n == 0
                ewma_cov = np.where(init_mask, outer, ewma_lambda * ewma_cov + one_minus_lam * outer)
            ewma_n += 1
        else:
            idx_r = np.flatnonzero(valid_r)
            rv = r_row[idx_r]
            outer = np.outer(rv, rv)
            sub_ix = np.ix_(idx_r, idx_r)
            sub_n = ewma_n[sub_ix]
            ewma_cov[sub_ix] = np.where(
                sub_n == 0,
                outer,
                ewma_lambda * ewma_cov[sub_ix] + one_minus_lam * outer,
            )
            ewma_n[sub_ix] = sub_n + 1

    return ewma_cov, ewma_n


def apply_volatility_targeting_with_state(
    raw_weights: pd.DataFrame,
    total_returns: pd.DataFrame,
    vol_target: float = DEFAULT_VOL_TARGET,
    vol_lookback: int = DEFAULT_VOL_LOOKBACK,
    max_leverage: float = DEFAULT_MAX_LEVERAGE,
    trading_days: int = TRADING_DAYS_PER_YEAR,
    use_asymmetric_vol: bool = DEFAULT_USE_ASYMMETRIC_VOL,
    ewma_lambda: float = DEFAULT_EWMA_LAMBDA,
    initial_ewma_state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, np.ndarray, np.ndarray]:
    """Scale raw weights to target annualized volatility and return final EWMA state.

    Uses fixed causal annualization (`causal_annualization_days`, zero dependence on `index[-1]`).
    """
    if vol_target <= 0.0:
        raise ValueError(f"vol_target must be > 0, got {vol_target}.")
    if vol_lookback < 5:
        raise ValueError(f"vol_lookback must be >= 5, got {vol_lookback}.")
    if max_leverage <= 0.0:
        raise ValueError(f"max_leverage must be > 0, got {max_leverage}.")

    common_idx = raw_weights.index.intersection(total_returns.index)
    cols = list(raw_weights.columns)
    w_arr = raw_weights.loc[common_idx, cols].to_numpy(dtype=float)
    r_arr = total_returns.loc[common_idx, cols].to_numpy(dtype=float)

    n_rows, n_cols = w_arr.shape
    vt_arr = np.full((n_rows, n_cols), np.nan, dtype=float)
    gross_lev_arr = np.full(n_rows, np.nan, dtype=float)
    ex_ante_vol_arr = np.full(n_rows, np.nan, dtype=float)

    ann_factor = causal_annualization_days(common_idx, fallback_trading_days=trading_days)
    denom = float(vol_lookback - 1)
    min_active = 2 if n_cols >= 3 else 1

    r_nan = np.isnan(r_arr)
    w_nan = np.isnan(w_arr)
    row_r_has_nan = r_nan.any(axis=1)
    row_w_has_nan = w_nan.any(axis=1)

    # Identify rows >= vol_lookback - 1 where both weights and entire 60d return window are NaN-free
    all_ok = np.zeros(n_rows, dtype=bool)
    var_60_all = np.empty(0, dtype=float)
    if n_rows >= vol_lookback:
        nan_prefix = np.concatenate(([0], np.cumsum(row_r_has_nan.astype(np.intp))))
        win_nan_count = nan_prefix[vol_lookback:] - nan_prefix[:-vol_lookback]
        ok_after_warmup = (win_nan_count == 0) & (~row_w_has_nan[vol_lookback - 1 :])
        all_ok[vol_lookback - 1 :] = ok_after_warmup
        if ok_after_warmup.any():
            win_view = np.lib.stride_tricks.sliding_window_view(r_arr, vol_lookback, axis=0)
            win_ok = win_view[ok_after_warmup]  # shape: (T, n_cols, vol_lookback)
            centered_ok = win_ok - win_ok.mean(axis=2, keepdims=True)
            w_ok = w_arr[all_ok]
            proj_ok = np.einsum("ti,tik->tk", w_ok, centered_ok)
            var_60_all = np.sum(proj_ok * proj_ok, axis=1) / denom

    # Strictly causal forward EWMA covariance state (RiskMetrics lambda = 0.94)
    if initial_ewma_state is not None:
        init_cov, init_n = initial_ewma_state
        cov_arr = np.asarray(init_cov, dtype=float)
        n_arr = np.asarray(init_n, dtype=int)
        if cov_arr.shape != (n_cols, n_cols) or n_arr.shape != (n_cols, n_cols):
            raise ValueError(
                f"initial_ewma_state shapes must be ({n_cols}, {n_cols}), "
                f"got {cov_arr.shape} and {n_arr.shape}."
            )
        ewma_cov = cov_arr.copy()
        ewma_n = n_arr.copy()
    else:
        ewma_cov = np.zeros((n_cols, n_cols), dtype=float)
        ewma_n = np.zeros((n_cols, n_cols), dtype=int)
    ewma_warmup = 20
    one_minus_lam = 1.0 - float(ewma_lambda)
    ewma_all_init = bool((ewma_n > 0).all())
    ewma_all_warm = bool((ewma_n >= ewma_warmup).all())

    if use_asymmetric_vol:
        ok_pos = 0
        for t in range(n_rows):
            if not row_r_has_nan[t]:
                r_row = r_arr[t]
                outer = np.outer(r_row, r_row)
                if ewma_all_init:
                    ewma_cov = ewma_lambda * ewma_cov + one_minus_lam * outer
                else:
                    init_mask = ewma_n == 0
                    ewma_cov = np.where(init_mask, outer, ewma_lambda * ewma_cov + one_minus_lam * outer)
                    ewma_all_init = True
                ewma_n += 1
                if not ewma_all_warm:
                    ewma_all_warm = bool((ewma_n >= ewma_warmup).all())
            else:
                r_row = r_arr[t]
                valid_r = ~r_nan[t]
                if valid_r.any():
                    idx_r = np.flatnonzero(valid_r)
                    rv = r_row[idx_r]
                    outer = np.outer(rv, rv)
                    sub_ix = np.ix_(idx_r, idx_r)
                    sub_n = ewma_n[sub_ix]
                    ewma_cov[sub_ix] = np.where(
                        sub_n == 0,
                        outer,
                        ewma_lambda * ewma_cov[sub_ix] + one_minus_lam * outer,
                    )
                    ewma_n[sub_ix] = sub_n + 1
                    if not ewma_all_init:
                        ewma_all_init = bool((ewma_n > 0).all())
                    if not ewma_all_warm:
                        ewma_all_warm = bool((ewma_n >= ewma_warmup).all())

            if t < vol_lookback - 1:
                continue

            if all_ok[t]:
                w = w_arr[t]
                gross_raw = float(np.sum(np.abs(w)))
                var_p = float(var_60_all[ok_pos])
                ok_pos += 1
                if gross_raw <= 1e-12:
                    vt_arr[t] = 0.0
                    gross_lev_arr[t] = 0.0
                    ex_ante_vol_arr[t] = 0.0
                    continue
                if ewma_all_warm:
                    var_fast = float(w @ ewma_cov @ w)
                    if var_fast > var_p:
                        var_p = var_fast
                if var_p <= 1e-16:
                    vt_arr[t] = 0.0
                    gross_lev_arr[t] = 0.0
                    ex_ante_vol_arr[t] = 0.0
                    continue
                sigma_p = float(np.sqrt(var_p * ann_factor))
                eff_scalar = min(vol_target / sigma_p, max_leverage / gross_raw)
                w_scaled = w * eff_scalar
                vt_arr[t] = w_scaled
                gross_lev_arr[t] = gross_raw * eff_scalar
                ex_ante_vol_arr[t] = sigma_p * eff_scalar
                continue

            w = w_arr[t]
            window = r_arr[t - vol_lookback + 1 : t + 1]
            active_mask = (~w_nan[t]) & (~r_nan[t - vol_lookback + 1 : t + 1].any(axis=0))
            if int(np.sum(active_mask)) < min_active:
                continue

            w_act = w[active_mask]
            gross_raw = float(np.sum(np.abs(w_act)))
            if gross_raw <= 1e-12:
                vt_arr[t] = 0.0
                gross_lev_arr[t] = 0.0
                ex_ante_vol_arr[t] = 0.0
                continue

            win_act = window[:, active_mask]
            centered = win_act - win_act.mean(axis=0, keepdims=True)
            cov = (centered.T @ centered) / denom
            var_p = float(w_act @ cov @ w_act)

            act_idx = np.flatnonzero(active_mask)
            sub_ix = np.ix_(act_idx, act_idx)
            if (ewma_n[sub_ix] >= ewma_warmup).all():
                var_fast = float(w_act @ ewma_cov[sub_ix] @ w_act)
                if var_fast > var_p:
                    var_p = var_fast

            if var_p <= 1e-16:
                vt_arr[t] = 0.0
                gross_lev_arr[t] = 0.0
                ex_ante_vol_arr[t] = 0.0
                continue

            sigma_p = float(np.sqrt(var_p * ann_factor))
            eff_scalar = min(vol_target / sigma_p, max_leverage / gross_raw)
            w_scaled_act = w_act * eff_scalar
            vt_arr[t] = 0.0
            vt_arr[t, active_mask] = w_scaled_act
            gross_lev_arr[t] = gross_raw * eff_scalar
            ex_ante_vol_arr[t] = sigma_p * eff_scalar
    else:
        if all_ok.any():
            w_ok = w_arr[all_ok]
            gross_ok = np.sum(np.abs(w_ok), axis=1)
            scaled_ok = np.zeros_like(w_ok)
            lev_ok = np.zeros_like(gross_ok)
            vol_ok = np.zeros_like(gross_ok)
            active = (gross_ok > 1e-12) & (var_60_all > 1e-16)
            if active.any():
                sigma_ok = np.sqrt(var_60_all[active] * ann_factor)
                eff_ok = np.minimum(vol_target / sigma_ok, max_leverage / gross_ok[active])
                scaled_ok[active] = w_ok[active] * eff_ok[:, None]
                lev_ok[active] = gross_ok[active] * eff_ok
                vol_ok[active] = sigma_ok * eff_ok
            vt_arr[all_ok] = scaled_ok
            gross_lev_arr[all_ok] = lev_ok
            ex_ante_vol_arr[all_ok] = vol_ok

        partial_rows = np.flatnonzero((~all_ok) & (np.arange(n_rows) >= vol_lookback - 1))
        for t in partial_rows:
            w = w_arr[t]
            window = r_arr[t - vol_lookback + 1 : t + 1]
            active_mask = (~w_nan[t]) & (~r_nan[t - vol_lookback + 1 : t + 1].any(axis=0))
            if int(np.sum(active_mask)) < min_active:
                continue

            w_act = w[active_mask]
            gross_raw = float(np.sum(np.abs(w_act)))
            if gross_raw <= 1e-12:
                vt_arr[t] = 0.0
                gross_lev_arr[t] = 0.0
                ex_ante_vol_arr[t] = 0.0
                continue

            win_act = window[:, active_mask]
            centered = win_act - win_act.mean(axis=0, keepdims=True)
            cov = (centered.T @ centered) / denom
            var_p = float(w_act @ cov @ w_act)
            if var_p <= 1e-16:
                vt_arr[t] = 0.0
                gross_lev_arr[t] = 0.0
                ex_ante_vol_arr[t] = 0.0
                continue

            sigma_p = float(np.sqrt(var_p * ann_factor))
            eff_scalar = min(vol_target / sigma_p, max_leverage / gross_raw)
            w_scaled_act = w_act * eff_scalar
            vt_arr[t] = 0.0
            vt_arr[t, active_mask] = w_scaled_act
            gross_lev_arr[t] = gross_raw * eff_scalar
            ex_ante_vol_arr[t] = sigma_p * eff_scalar

    vt_weights = pd.DataFrame(vt_arr, index=common_idx, columns=cols)
    leverage_series = pd.Series(gross_lev_arr, index=common_idx, name="gross_leverage")
    ex_ante_vol_series = pd.Series(ex_ante_vol_arr, index=common_idx, name="ex_ante_vol")
    return vt_weights, leverage_series, ex_ante_vol_series, ewma_cov, ewma_n


def apply_volatility_targeting(
    raw_weights: pd.DataFrame,
    total_returns: pd.DataFrame,
    vol_target: float = DEFAULT_VOL_TARGET,
    vol_lookback: int = DEFAULT_VOL_LOOKBACK,
    max_leverage: float = DEFAULT_MAX_LEVERAGE,
    trading_days: int = TRADING_DAYS_PER_YEAR,
    use_asymmetric_vol: bool = DEFAULT_USE_ASYMMETRIC_VOL,
    ewma_lambda: float = DEFAULT_EWMA_LAMBDA,
    initial_ewma_state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Scale raw weights to target annualized volatility using strictly causal covariance."""
    vt_weights, leverage_series, ex_ante_vol_series, _, _ = apply_volatility_targeting_with_state(
        raw_weights=raw_weights,
        total_returns=total_returns,
        vol_target=vol_target,
        vol_lookback=vol_lookback,
        max_leverage=max_leverage,
        trading_days=trading_days,
        use_asymmetric_vol=use_asymmetric_vol,
        ewma_lambda=ewma_lambda,
        initial_ewma_state=initial_ewma_state,
    )
    return vt_weights, leverage_series, ex_ante_vol_series


def _get_rebalance_mask(index: pd.DatetimeIndex, freq: RebalanceFreq) -> pd.Series:
    """Return a strictly calendar-deterministic boolean mask of rebalance dates.

    Never inspects future rows of the DataFrame:
    - 'daily': every business day.
    - 'weekly': every Friday (dayofweek == 4).
    - 'monthly': every business month-end (BMonthEnd.is_on_offset).
    """
    if freq == "daily":
        return pd.Series(True, index=index)
    if freq == "weekly":
        return pd.Series(index.day_of_week == 4, index=index)
    if freq == "monthly":
        bme = pd.offsets.BMonthEnd()
        return pd.Series([bme.is_on_offset(dt) for dt in index], index=index)

    raise ValueError(f"Unsupported rebalance_freq '{freq}'. Use 'daily', 'weekly', or 'monthly'.")


def apply_no_trade_buffer(
    weights: pd.DataFrame,
    buffer: float = 0.0,
    max_leverage: Optional[float] = None,
    initial_weights: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Apply a strictly causal per-currency no-trade weight deadband.

    At each date `t`, a currency weight is only updated from `w_prev(i)` to
    `w_target(i, t)` if `|w_target(i, t) - w_prev(i)| >= buffer`.
    If `max_leverage` is provided and the resulting gross exposure exceeds it,
    the row is scaled down proportionally so `sum(|w(t)|) <= max_leverage`.
    When `initial_weights` is provided, the deadband starts from that state
    on the first valid row instead of resetting from `None`.
    """
    if buffer <= 0.0:
        return weights.copy()

    arr = weights.to_numpy(dtype=float)
    n_rows, n_cols = arr.shape
    out = np.full_like(arr, np.nan, dtype=float)
    prev: Optional[np.ndarray] = None
    if initial_weights is not None:
        init_arr = np.asarray(initial_weights, dtype=float)
        if init_arr.shape != (n_cols,):
            raise ValueError(
                f"initial_weights must have length {n_cols}, got shape {init_arr.shape}."
            )
        if not np.isnan(init_arr).any():
            prev = init_arr.copy()

    min_valid = 2 if n_cols >= 3 else 1
    nan_mask = np.isnan(arr)
    row_has_nan = nan_mask.any(axis=1)

    for i in range(n_rows):
        row = arr[i]
        if not row_has_nan[i]:
            if prev is None:
                updated = row.copy()
            else:
                updated = np.where(np.abs(row - prev) >= buffer, row, prev)
                if max_leverage is not None:
                    gross = float(np.sum(np.abs(updated)))
                    if gross > max_leverage and gross > 1e-12:
                        updated = updated * (max_leverage / gross)
        else:
            is_nan = nan_mask[i]
            if int(np.sum(~is_nan)) < min_valid:
                continue
            clean_row = np.where(is_nan, 0.0, row)
            if prev is None:
                updated = clean_row.copy()
            else:
                updated = np.where(np.abs(clean_row - prev) >= buffer, clean_row, prev)
                updated = np.where(is_nan, 0.0, updated)
                if max_leverage is not None:
                    gross = float(np.sum(np.abs(updated)))
                    if gross > max_leverage and gross > 1e-12:
                        updated = updated * (max_leverage / gross)
        prev = updated
        out[i] = prev

    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


def apply_rebalancing(
    weights: pd.DataFrame,
    freq: RebalanceFreq = DEFAULT_REBALANCE_FREQ,
    buffer: float = 0.0,
    max_leverage: Optional[float] = None,
    initial_weights: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Apply periodic rebalancing by holding target weights constant between rebalance dates.

    Uses `.ffill()` ONLY (never `.bfill()`). Optionally applies a strictly causal
    per-currency no-trade deadband (`buffer`) at each rebalance step.
    """
    if freq == "daily":
        rebalanced = weights.copy()
    else:
        rebal_mask = _get_rebalance_mask(weights.index, freq=freq)
        sampled = weights.where(rebal_mask, np.nan)
        rebalanced = sampled.ffill()

    if buffer > 0.0:
        rebalanced = apply_no_trade_buffer(
            rebalanced,
            buffer=buffer,
            max_leverage=max_leverage,
            initial_weights=initial_weights,
        )
    return rebalanced


def build_portfolio(
    spot: pd.DataFrame,
    rates: pd.DataFrame,
    stage: StageName = "stage_c",
    currencies: Optional[Sequence[str]] = None,
    g10_method: G10Method = DEFAULT_G10_METHOD,
    alpha: float = DEFAULT_ALPHA,
    momentum_lookback: int = DEFAULT_MOMENTUM_LOOKBACK,
    vol_target: float = DEFAULT_VOL_TARGET,
    vol_lookback: int = DEFAULT_VOL_LOOKBACK,
    max_leverage: float = DEFAULT_MAX_LEVERAGE,
    rebalance_freq: RebalanceFreq = DEFAULT_REBALANCE_FREQ,
    rebalance_buffer: float = DEFAULT_REBALANCE_BUFFER,
    use_regime_filter: bool = False,
    regime_vol_ratio_threshold: float = DEFAULT_REGIME_RATIO_THRESHOLD,
    regime_stress_alpha: float = DEFAULT_REGIME_STRESS_ALPHA,
    clip_limit: float = DEFAULT_ZSCORE_CLIP,
    apply_vol_target: bool = True,
    use_asymmetric_vol: bool = DEFAULT_USE_ASYMMETRIC_VOL,
    ewma_lambda: float = DEFAULT_EWMA_LAMBDA,
    multi_horizon_lookbacks: Optional[Sequence[int]] = None,
    initial_weights: Optional[Sequence[float]] = None,
    initial_ewma_state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    day_count: DayCountConvention = "act_365",
) -> PortfolioResult:
    """End-to-end strictly causal portfolio weight construction pipeline."""
    ccys, base_mode = resolve_stage_currencies(stage=stage, currencies=currencies)

    use_rp_dual = base_mode == "cross_sectional" and g10_method == "risk_parity_dual"
    signal_mode: SignalMode = "risk_parity_dual" if use_rp_dual else base_mode

    bundle = generate_signals(
        spot=spot,
        rates=rates,
        mode=signal_mode,
        currencies=ccys,
        momentum_lookback=momentum_lookback,
        alpha=alpha,
        clip_limit=clip_limit,
        vol_lookback=vol_lookback,
        multi_horizon_lookbacks=multi_horizon_lookbacks,
        day_count=day_count,
    )

    vol_ratio, regime_active, alpha_series = compute_volatility_regime(
        total_returns=bundle.total_returns,
        base_alpha=alpha,
        use_regime_filter=use_regime_filter,
        ratio_threshold=regime_vol_ratio_threshold,
        stress_alpha=regime_stress_alpha,
    )

    # Combine factor signals using dynamic (or constant) alpha_series
    combined_signal = (
        bundle.carry_signal.mul(alpha_series, axis=0)
        + bundle.momentum_signal.mul(1.0 - alpha_series, axis=0)
    )

    carry_sleeve_vt: Optional[pd.DataFrame] = None
    mom_sleeve_vt: Optional[pd.DataFrame] = None

    if use_rp_dual:
        # Steps 1-3: 10-Currency Symmetric Risk-Parity Carry Sleeve (incl. USD, 1/vol vs G10 basket)
        #            + 12M TSMOM Sleeve (Directional USD Dollar Factor, 1/vol)
        # Both sleeves are coherently allowed non-zero USD exposure and independently vol-targeted.
        vol_ann = compute_rolling_annualized_vol(
            total_returns=bundle.total_returns,
            vol_lookback=vol_lookback,
            trading_days=TRADING_DAYS_PER_YEAR,
        )
        inv_vol = 1.0 / vol_ann

        carry_raw_sleeve = compute_g10_symmetric_carry_sleeve(
            rates=rates,
            total_returns=bundle.total_returns,
            currencies=ccys,
            vol_lookback=vol_lookback,
            clip_limit=clip_limit,
            trading_days=TRADING_DAYS_PER_YEAR,
        )
        mom_raw_sleeve = bundle.momentum_signal * inv_vol

        if apply_vol_target:
            carry_sleeve_vt, _, _ = apply_volatility_targeting(
                raw_weights=carry_raw_sleeve,
                total_returns=bundle.total_returns,
                vol_target=vol_target,
                vol_lookback=vol_lookback,
                max_leverage=max_leverage,
                use_asymmetric_vol=use_asymmetric_vol,
                ewma_lambda=ewma_lambda,
                initial_ewma_state=initial_ewma_state,
            )
            mom_sleeve_vt, _, _ = apply_volatility_targeting(
                raw_weights=mom_raw_sleeve,
                total_returns=bundle.total_returns,
                vol_target=vol_target,
                vol_lookback=vol_lookback,
                max_leverage=max_leverage,
                use_asymmetric_vol=use_asymmetric_vol,
                ewma_lambda=ewma_lambda,
                initial_ewma_state=initial_ewma_state,
            )
        else:
            carry_sleeve_vt = carry_raw_sleeve
            mom_sleeve_vt = mom_raw_sleeve

        if float(alpha) >= 1.0 - 1e-12 and not use_regime_filter:
            raw_weights = carry_sleeve_vt.copy()
        elif float(alpha) <= 1e-12:
            raw_weights = mom_sleeve_vt.copy()
        else:
            raw_weights = (
                carry_sleeve_vt.mul(alpha_series, axis=0)
                + mom_sleeve_vt.mul(1.0 - alpha_series, axis=0)
            )
        if apply_vol_target:
            combined_signal = raw_weights.copy()
    else:
        raw_weights = compute_raw_weights(
            combined_signal=combined_signal,
            mode=base_mode,
            g10_method=g10_method,
        )

    final_ewma_cov: Optional[np.ndarray] = None
    final_ewma_n: Optional[np.ndarray] = None
    if apply_vol_target:
        vt_weights, leverage, ex_ante_vol, final_ewma_cov, final_ewma_n = (
            apply_volatility_targeting_with_state(
                raw_weights=raw_weights,
                total_returns=bundle.total_returns,
                vol_target=vol_target,
                vol_lookback=vol_lookback,
                max_leverage=max_leverage,
                use_asymmetric_vol=use_asymmetric_vol,
                ewma_lambda=ewma_lambda,
                initial_ewma_state=initial_ewma_state,
            )
        )
    else:
        vt_weights = raw_weights.copy()
        leverage = vt_weights.abs().sum(axis=1).rename("gross_leverage")
        ex_ante_vol = pd.Series(np.nan, index=vt_weights.index, name="ex_ante_vol")

    final_weights = apply_rebalancing(
        vt_weights,
        freq=rebalance_freq,
        buffer=rebalance_buffer,
        max_leverage=max_leverage if apply_vol_target else None,
        initial_weights=initial_weights,
    )
    # Recompute realized gross leverage after rebalancing hold
    final_leverage = final_weights.abs().sum(axis=1).where(final_weights.notna().all(axis=1), np.nan)
    final_leverage.name = "gross_leverage"

    return PortfolioResult(
        stage=stage,
        g10_method=g10_method,
        rebalance_freq=rebalance_freq,
        currencies=ccys,
        signal_bundle=bundle,
        combined_signal=combined_signal,
        raw_weights=raw_weights,
        vol_targeted_weights=vt_weights,
        weights=final_weights,
        leverage=final_leverage,
        ex_ante_vol=ex_ante_vol,
        vol_ratio=vol_ratio,
        regime_active=regime_active,
        alpha_series=alpha_series,
        carry_sleeve_weights=carry_sleeve_vt,
        momentum_sleeve_weights=mom_sleeve_vt,
        final_ewma_cov=final_ewma_cov,
        final_ewma_n=final_ewma_n,
    )


def precompute_covariance_tensors(
    total_returns: pd.DataFrame,
    vol_lookback: int = DEFAULT_VOL_LOOKBACK,
    ewma_lambda: float = DEFAULT_EWMA_LAMBDA,
) -> Dict[str, Any]:
    """Precompute causal rolling 60d and EWMA(0.94) covariance tensors once for fast grid evaluation."""
    r_arr = total_returns.to_numpy(dtype=float)
    n_rows, n_cols = r_arr.shape
    covs = np.full((n_rows, n_cols, n_cols), np.nan, dtype=float)
    covs_ewma = np.full((n_rows, n_cols, n_cols), np.nan, dtype=float)
    valid_cov = np.zeros(n_rows, dtype=bool)
    valid_ewma = np.zeros(n_rows, dtype=bool)

    denom = float(vol_lookback - 1)
    ewma_cov = np.zeros((n_cols, n_cols), dtype=float)
    ewma_n = np.zeros((n_cols, n_cols), dtype=int)
    ewma_warmup = 20
    one_minus_lam = 1.0 - float(ewma_lambda)

    for t in range(n_rows):
        row = r_arr[t]
        valid_r = ~np.isnan(row)
        if valid_r.any():
            if valid_r.all():
                outer = np.outer(row, row)
                if ewma_n[0, 0] > 0 and (ewma_n > 0).all():
                    ewma_cov = ewma_lambda * ewma_cov + one_minus_lam * outer
                else:
                    init_mask = ewma_n == 0
                    ewma_cov = np.where(
                        init_mask, outer, ewma_lambda * ewma_cov + one_minus_lam * outer
                    )
                ewma_n += 1
            else:
                idx_r = np.flatnonzero(valid_r)
                rv = row[idx_r]
                outer = np.outer(rv, rv)
                sub_ix = np.ix_(idx_r, idx_r)
                sub_n = ewma_n[sub_ix]
                ewma_cov[sub_ix] = np.where(
                    sub_n == 0,
                    outer,
                    ewma_lambda * ewma_cov[sub_ix] + one_minus_lam * outer,
                )
                ewma_n[sub_ix] = sub_n + 1

        if (ewma_n >= ewma_warmup).all():
            covs_ewma[t] = ewma_cov
            valid_ewma[t] = True

        if t >= vol_lookback - 1:
            win = r_arr[t - vol_lookback + 1 : t + 1]
            if not np.isnan(win).any():
                c_win = win - win.mean(axis=0, keepdims=True)
                covs[t] = (c_win.T @ c_win) / denom
                valid_cov[t] = True

    return {
        "index": total_returns.index,
        "columns": list(total_returns.columns),
        "r_arr": r_arr,
        "covs": covs,
        "covs_ewma": covs_ewma,
        "valid_cov": valid_cov,
        "valid_ewma": valid_ewma,
        "vol_lookback": int(vol_lookback),
        "ewma_lambda": float(ewma_lambda),
    }


def fast_vol_target_from_tensors(
    raw_weights: pd.DataFrame,
    tensors: Dict[str, Any],
    vol_target: float = DEFAULT_VOL_TARGET,
    max_leverage: float = DEFAULT_MAX_LEVERAGE,
    use_asymmetric_vol: bool = DEFAULT_USE_ASYMMETRIC_VOL,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Vectorized volatility targeting from precomputed covariance tensors.

    Matches `apply_volatility_targeting` exactly (including fixed causal annualization
    and partial `active_mask` fallback when some currencies contain NaNs).
    """
    w_arr = raw_weights.to_numpy(dtype=float)
    r_arr = tensors["r_arr"]
    covs = tensors["covs"]
    covs_ewma = tensors["covs_ewma"]
    valid_cov = tensors["valid_cov"]
    valid_ewma = tensors["valid_ewma"]
    vol_lookback = int(tensors["vol_lookback"])
    ewma_lambda = float(tensors["ewma_lambda"])

    n_rows, n_cols = w_arr.shape
    vt_arr = np.full_like(w_arr, np.nan, dtype=float)
    ann_factor = causal_annualization_days(raw_weights.index, fallback_trading_days=trading_days)
    min_active = 2 if n_cols >= 3 else 1

    # Fast vectorized path when all columns are finite in both weights and 60d window
    row_ok = valid_cov & (~np.isnan(w_arr).any(axis=1))
    if row_ok.any():
        w_ok = w_arr[row_ok]
        gross = np.sum(np.abs(w_ok), axis=1)
        var_p = np.einsum("ti,tij,tj->t", w_ok, covs[row_ok], w_ok)
        if use_asymmetric_vol:
            ewma_ok = valid_ewma[row_ok]
            if ewma_ok.any():
                var_fast = np.einsum(
                    "ti,tij,tj->t", w_ok[ewma_ok], covs_ewma[row_ok][ewma_ok], w_ok[ewma_ok]
                )
                var_p[ewma_ok] = np.maximum(var_p[ewma_ok], var_fast)

        scaled = np.zeros_like(w_ok)
        active = (gross > 1e-12) & (var_p > 1e-16)
        if active.any():
            sigma_p = np.sqrt(var_p[active] * ann_factor)
            eff_scalar = np.minimum(vol_target / sigma_p, max_leverage / gross[active])
            scaled[active] = w_ok[active] * eff_scalar[:, None]
        vt_arr[row_ok] = scaled

    # Exact fallback for rows with partial NaNs after warm-up (stale currency exclusion)
    partial_idx = np.flatnonzero((~row_ok) & (np.arange(n_rows) >= vol_lookback - 1))
    if len(partial_idx) > 0:
        has_any_valid_w = (~np.isnan(w_arr[partial_idx])).sum(axis=1) >= min_active
        if has_any_valid_w.any():
            vt_exact, _, _ = apply_volatility_targeting(
                raw_weights=raw_weights,
                total_returns=pd.DataFrame(r_arr, index=raw_weights.index, columns=raw_weights.columns),
                vol_target=vol_target,
                vol_lookback=vol_lookback,
                max_leverage=max_leverage,
                trading_days=trading_days,
                use_asymmetric_vol=use_asymmetric_vol,
                ewma_lambda=ewma_lambda,
            )
            return vt_exact

    return pd.DataFrame(vt_arr, index=raw_weights.index, columns=raw_weights.columns)


def compute_in_sample_sharpe_matrices(
    spot: pd.DataFrame,
    rates: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute strict In-Sample (2001-2018) Sharpe sensitivity matrices (4x7 and 5x6).

    Extracted from the web layer so all quantitative calculations reside in `src/`.
    """
    from src.backtester import compute_metrics, simulate_pnl

    cutoff_ts = pd.Timestamp(IN_SAMPLE_END)
    spot_is = spot.loc[:cutoff_ts, G10_CURRENCIES]
    rates_is = rates.loc[:cutoff_ts, ["USD"] + G10_CURRENCIES]

    spot_ret, carry_ret, total_ret = compute_total_daily_returns(
        spot=spot_is, rates=rates_is, currencies=G10_CURRENCIES
    )
    vol_ann = compute_rolling_annualized_vol(total_ret, vol_lookback=DEFAULT_VOL_LOOKBACK)
    inv_vol = 1.0 / vol_ann

    tensors = precompute_covariance_tensors(
        total_returns=total_ret,
        vol_lookback=DEFAULT_VOL_LOOKBACK,
        ewma_lambda=DEFAULT_EWMA_LAMBDA,
    )

    raw_carry = compute_raw_carry_signal(rates_is, G10_CURRENCIES)
    z_carry = cross_sectional_zscore(raw_carry)
    carry_raw_sleeve_10 = compute_g10_symmetric_carry_sleeve(
        rates=rates_is,
        total_returns=total_ret,
        currencies=G10_CURRENCIES,
        vol_lookback=DEFAULT_VOL_LOOKBACK,
    )
    carry_sleeve_vt = fast_vol_target_from_tensors(carry_raw_sleeve_10, tensors)

    tsmom_sleeve_cache: Dict[int, pd.DataFrame] = {}
    z_mom_cache: Dict[int, pd.DataFrame] = {}

    def _get_tsmom_sleeve(lb: int) -> pd.DataFrame:
        if lb not in tsmom_sleeve_cache:
            sig = compute_multi_horizon_tsmom_signal(
                spot=spot_is,
                rates=rates_is,
                currencies=G10_CURRENCIES,
                total_returns=total_ret,
                lookbacks=(lb,),
                vol_lookback=DEFAULT_VOL_LOOKBACK,
            )
            tsmom_sleeve_cache[lb] = fast_vol_target_from_tensors(sig * inv_vol, tensors)
        return tsmom_sleeve_cache[lb]

    def _get_z_mom(lb: int) -> pd.DataFrame:
        if lb not in z_mom_cache:
            raw_m = compute_raw_momentum_signal(
                spot=spot_is,
                rates=rates_is,
                currencies=G10_CURRENCIES,
                lookback=lb,
                use_total_return=True,
            )
            z_mom_cache[lb] = cross_sectional_zscore(raw_m)
        return z_mom_cache[lb]

    eval_cache: Dict[tuple, Dict[str, float]] = {}

    def _eval_cell(
        g10_method: str,
        lookback: int,
        alpha: float,
        rebal: str,
        buffer: float,
    ) -> Dict[str, float]:
        eff_lb = DEFAULT_MOMENTUM_LOOKBACK if alpha >= 1.0 - 1e-12 else lookback
        key = (g10_method, eff_lb, round(alpha, 4), rebal, round(buffer, 4))
        if key not in eval_cache:
            if g10_method == "risk_parity_dual":
                if alpha >= 1.0 - 1e-12:
                    raw_w = carry_sleeve_vt
                elif alpha <= 1e-12:
                    raw_w = _get_tsmom_sleeve(eff_lb)
                else:
                    raw_w = alpha * carry_sleeve_vt + (1.0 - alpha) * _get_tsmom_sleeve(eff_lb)
            else:
                comb = alpha * z_carry + (1.0 - alpha) * _get_z_mom(eff_lb)
                raw_w = compute_raw_weights(
                    combined_signal=comb,
                    mode="cross_sectional",
                    g10_method=g10_method,  # type: ignore[arg-type]
                )

            vt_w = fast_vol_target_from_tensors(raw_w, tensors)
            final_w = apply_rebalancing(
                vt_w,
                freq=rebal,  # type: ignore[arg-type]
                buffer=buffer,
                max_leverage=DEFAULT_MAX_LEVERAGE,
            )
            sim = simulate_pnl(
                name="grid_cell",
                weights=final_w,
                spot_returns=spot_ret,
                carry_returns=carry_ret,
                total_returns=total_ret,
                start_date=IN_SAMPLE_START,
                end_date=IN_SAMPLE_END,
                tc_bps=DEFAULT_TC_BPS,
            )
            m = compute_metrics(
                net_pnl=sim.net_pnl,
                gross_pnl=sim.gross_pnl,
                spot_pnl=sim.spot_pnl,
                carry_pnl=sim.carry_pnl,
                cost=sim.cost,
                turnover=sim.turnover,
            )
            eval_cache[key] = {
                "sharpe": round(float(m.sharpe_ratio), 3),
                "cagr_net": round(float(m.cagr_net), 4),
                "max_drawdown": round(float(m.max_drawdown), 4),
                "annual_turnover": round(float(m.annual_turnover), 2),
            }
        return eval_cache[key]

    # Matrix 1 (4x7): Momentum Horizon L x Carry Weight alpha
    lookbacks = [21, 63, 126, 252]
    lb_labels = [
        f"{lb}j ({ {21: '1M', 63: '3M', 126: '6M', 252: '12M'}[lb] })"
        + (" ★" if lb == DEFAULT_MOMENTUM_LOOKBACK else "")
        for lb in lookbacks
    ]
    alphas_1 = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 1.0]
    alpha_labels_1 = [
        ("0.0 (Tend.)" if a == 0.0 else "1.0 (Portage)" if a == 1.0 else f"{a:.1f}")
        + (" ★" if abs(a - DEFAULT_ALPHA) < 1e-9 else "")
        for a in alphas_1
    ]
    frozen_row_1 = lookbacks.index(DEFAULT_MOMENTUM_LOOKBACK)
    frozen_col_1 = next(i for i, a in enumerate(alphas_1) if abs(a - DEFAULT_ALPHA) < 1e-9)

    z1_sharpe, z1_cagr, z1_mdd, z1_to = [], [], [], []
    for lb in lookbacks:
        r_sh, r_cg, r_dd, r_to = [], [], [], []
        for a in alphas_1:
            cell = _eval_cell("risk_parity_dual", lb, a, DEFAULT_REBALANCE_FREQ, DEFAULT_REBALANCE_BUFFER)
            r_sh.append(cell["sharpe"])
            r_cg.append(cell["cagr_net"])
            r_dd.append(cell["max_drawdown"])
            r_to.append(cell["annual_turnover"])
        z1_sharpe.append(r_sh)
        z1_cagr.append(r_cg)
        z1_mdd.append(r_dd)
        z1_to.append(r_to)

    # Matrix 2 (5x6): Architecture & Rebalancing x Carry Weight alpha (L = 252j)
    arch_specs = [
        ("Risk-Parity Dual (Neutre au panier G10) · Hebdo (buf 0.05) ★", "risk_parity_dual", "weekly", 0.05),
        ("Risk-Parity Dual (Neutre au panier G10) · Mensuel (buf 0.05)", "risk_parity_dual", "monthly", 0.05),
        ("Risk-Parity Dual (Neutre au panier G10) · Hebdo (sans buf)", "risk_parity_dual", "weekly", 0.00),
        ("Top 3 / Bottom 3 (Neutre en USD) · Hebdo", "top_bottom", "weekly", 0.05),
        ("Z-Score Continu (Neutre en USD) · Hebdo", "continuous", "weekly", 0.05),
    ]
    alphas_2 = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    alpha_labels_2 = [
        f"{a:.1f}" + (" ★" if abs(a - DEFAULT_ALPHA) < 1e-9 else "")
        for a in alphas_2
    ]
    frozen_col_2 = next(i for i, a in enumerate(alphas_2) if abs(a - DEFAULT_ALPHA) < 1e-9)

    z2_sharpe, z2_cagr, z2_mdd, z2_to = [], [], [], []
    for _, method, rebal, buf in arch_specs:
        r_sh, r_cg, r_dd, r_to = [], [], [], []
        for a in alphas_2:
            cell = _eval_cell(method, DEFAULT_MOMENTUM_LOOKBACK, a, rebal, buf)
            r_sh.append(cell["sharpe"])
            r_cg.append(cell["cagr_net"])
            r_dd.append(cell["max_drawdown"])
            r_to.append(cell["annual_turnover"])
        z2_sharpe.append(r_sh)
        z2_cagr.append(r_cg)
        z2_mdd.append(r_dd)
        z2_to.append(r_to)

    return {
        "period": f"Calibration ({IN_SAMPLE_START} → {IN_SAMPLE_END})",
        "lookback_vs_alpha": {
            "title": "Sharpe In-Sample — Horizon Momentum L × Poids Portage α",
            "subtitle": "10 devises G10 (Neutre au panier G10) · Hebdomadaire · Buffer 0.05 · Vol 8 % · 2 bps",
            "x_labels": alpha_labels_1,
            "y_labels": lb_labels,
            "x_title": "Poids Portage α (et 1 - α sur Momentum)",
            "y_title": "Horizon Momentum L",
            "sharpe": z1_sharpe,
            "cagr_net": z1_cagr,
            "max_drawdown": z1_mdd,
            "annual_turnover": z1_to,
            "frozen_cell": {"row": frozen_row_1, "col": frozen_col_1},
        },
        "method_vs_alpha": {
            "title": "Sharpe In-Sample — Architecture G10 & Rebalancement × Poids Portage α",
            "subtitle": "Horizon Momentum L = 252j (12M) · Vol Cible 8 % · Coûts 2 bps",
            "x_labels": alpha_labels_2,
            "y_labels": [s[0] for s in arch_specs],
            "x_title": "Poids Portage α (et 1 - α sur Momentum)",
            "y_title": "Architecture & Rebalancement",
            "sharpe": z2_sharpe,
            "cagr_net": z2_cagr,
            "max_drawdown": z2_mdd,
            "annual_turnover": z2_to,
            "frozen_cell": {"row": 0, "col": frozen_col_2},
        },
    }
