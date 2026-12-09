"""Quantitative signal engine for the Dual-Factor FX Strategy (Carry & Momentum).

Strict anti-look-ahead design:
- All returns, raw signals, Time-Series signs, and Cross-Sectional Z-scores at
  date `t` depend EXCLUSIVELY on market data observed on or before date `t`.
- Daily total return for currency `i` on date `t` (holding from `t-1` to `t`, ACT/365 default):
      R_total(i, t) = (S(i, t) / S(i, t-1) - 1) + (r(i, t-1) - r(USD, t-1)) * dt_days(t) / 365
- Raw Carry signal at date `t`:
      Carry_raw(i, t) = r(i, t) - r(USD, t)
- Raw Momentum signal at date `t` (rolling window L, default 252 business days):
      Mom_raw(i, t) = TRI(i, t) / TRI(i, t - L) - 1
  where TRI is the cumulative total-return index built from R_total.
- Time-Series mode (1 or 2 pairs): discrete signs (+1 / -1), blended with `alpha`.
- Cross-Sectional mode (G10): horizontal daily Z-score (`axis=1`) clipped to [-3, 3],
  then blended with `alpha`:
      Combined(t) = alpha * Z_carry(t) + (1 - alpha) * Z_momentum(t)
- Risk-Parity Dual mode (G10): 10-currency symmetric Carry Z-score `z_carry_10[ccys]`
  and volatility-normalized 12M TSMOM `tanh(t_L)` in `SignalBundle`, while 1/vol
  risk-parity sleeve weights are constructed in `portfolio.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CALENDAR_DAYS_ACC_BASIS,
    CALENDAR_DAYS_PER_YEAR,
    DEFAULT_ALPHA,
    DEFAULT_MOMENTUM_LOOKBACK,
    DEFAULT_MULTI_HORIZON_LOOKBACKS,
    DEFAULT_VOL_LOOKBACK,
    DEFAULT_ZSCORE_CLIP,
    TRADING_DAYS_PER_YEAR,
    WEEKDAYS_PER_YEAR,
)

SignalMode = Literal["time_series", "cross_sectional", "risk_parity_dual"]
DayCountConvention = Literal["act_365", "trading_252"]


def causal_annualization_days(
    index: pd.Index,
    fallback_trading_days: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Return fixed causal annualization factor (zero dependence on `index[-1]`).

    Uses `WEEKDAYS_PER_YEAR` (~260.8929 weekdays/year on `freq="B"` calendars)
    for any `DatetimeIndex`, and `fallback_trading_days` (252) otherwise.
    """
    if isinstance(index, pd.DatetimeIndex):
        return float(WEEKDAYS_PER_YEAR)
    return float(fallback_trading_days)


def compute_annualization_params(
    index: pd.Index,
    fallback_trading_days: int = TRADING_DAYS_PER_YEAR,
) -> Tuple[float, float]:
    """Compute `(years, obs_per_year)` for ex-post reporting on contiguous slices.

    For contiguous `DatetimeIndex` slices spanning at least 30 calendar days,
    uses exact calendar years `(index[-1] - index[0]).days / 365.25` and
    `len(index) / years`. For shorter slices (< 30 calendar days) or non-date
    indices, falls back to `causal_annualization_days`.
    """
    n_obs = len(index)
    if isinstance(index, pd.DatetimeIndex) and n_obs >= 2:
        span_days = int((index[-1] - index[0]).days)
        if span_days >= 30:
            years = float(span_days) / float(CALENDAR_DAYS_PER_YEAR)
            obs_per_year = float(n_obs) / years
            return years, obs_per_year

    ann = causal_annualization_days(index, fallback_trading_days=fallback_trading_days)
    years = float(n_obs) / ann if n_obs > 0 else 0.0
    return years, ann


@dataclass(frozen=True)
class SignalBundle:
    """Container holding intermediate returns, raw signals, and final factor signals."""

    mode: SignalMode
    currencies: List[str]
    alpha: float
    momentum_lookback: int
    spot_returns: pd.DataFrame
    carry_returns: pd.DataFrame
    total_returns: pd.DataFrame
    raw_carry: pd.DataFrame
    raw_momentum: pd.DataFrame
    carry_signal: pd.DataFrame
    momentum_signal: pd.DataFrame
    combined_signal: pd.DataFrame


def _resolve_currencies(
    spot: pd.DataFrame,
    rates: pd.DataFrame,
    currencies: Optional[Sequence[str]] = None,
) -> List[str]:
    """Validate and return the ordered list of target FX currencies (excluding USD)."""
    if "USD" not in rates.columns:
        raise KeyError("Rates DataFrame must contain a 'USD' column as the base rate.")

    ccys = list(currencies) if currencies is not None else list(spot.columns)
    if not ccys:
        raise ValueError("Currency list cannot be empty.")

    missing_spot = [c for c in ccys if c not in spot.columns]
    missing_rates = [c for c in ccys if c not in rates.columns]
    if missing_spot:
        raise KeyError(f"Currencies missing from spot DataFrame: {missing_spot}")
    if missing_rates:
        raise KeyError(f"Currencies missing from rates DataFrame: {missing_rates}")

    return ccys


def compute_spot_returns(
    spot: pd.DataFrame,
    currencies: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Compute daily Spot FX percentage returns (S_t / S_{t-1} - 1).

    Strictly causal: depends only on dates t-1 and t.
    """
    cols = list(currencies) if currencies is not None else list(spot.columns)
    return spot[cols].pct_change(fill_method=None)


def compute_daily_carry_returns(
    rates: pd.DataFrame,
    currencies: Sequence[str],
    trading_days: int = TRADING_DAYS_PER_YEAR,
    day_count: DayCountConvention = "act_365",
) -> pd.DataFrame:
    """Compute daily accrued Carry return for holding period [t-1, t].

    Shifting the rate differential by 1 day aligns carry accrual with the holding
    period [t-1, t]: a position opened at close t-1 earns the interest differential
    known at t-1.

    Under `day_count="act_365"` (default) with a `DatetimeIndex`, accrues
    `(r_i(t-1) - r_USD(t-1)) * dt_days(t) / 365.0` where `dt_days` is strictly
    causal (`1` Tue-Fri, `3` Fri->Mon). Falls back to `/ trading_days` if
    `day_count="trading_252"` or if `rates.index` is not a `DatetimeIndex`.
    """
    if "USD" not in rates.columns:
        raise KeyError("Rates DataFrame must contain 'USD'.")
    if day_count not in ("act_365", "trading_252"):
        raise ValueError(f"Unsupported day_count '{day_count}'. Use 'act_365' or 'trading_252'.")

    rate_diff = rates[list(currencies)].sub(rates["USD"], axis=0)
    if day_count == "act_365" and isinstance(rates.index, pd.DatetimeIndex):
        dt_days = rates.index.to_series().diff().dt.days
        year_frac = dt_days.astype(float) / float(CALENDAR_DAYS_ACC_BASIS)
        return rate_diff.shift(1).mul(year_frac, axis=0)

    return rate_diff.shift(1) / float(trading_days)


def compute_total_daily_returns(
    spot: pd.DataFrame,
    rates: pd.DataFrame,
    currencies: Optional[Sequence[str]] = None,
    trading_days: int = TRADING_DAYS_PER_YEAR,
    day_count: DayCountConvention = "act_365",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute daily Spot, Carry, and Total returns for each currency vs USD.

    Returns:
        Tuple of (spot_returns, carry_returns, total_returns), each indexed by Date
        with columns equal to the selected currencies.
    """
    ccys = _resolve_currencies(spot, rates, currencies)
    common_index = spot.index.intersection(rates.index).sort_values()

    spot_aligned = spot.loc[common_index, ccys]
    rates_aligned = rates.loc[common_index, ["USD"] + ccys]

    spot_ret = compute_spot_returns(spot_aligned, ccys)
    carry_ret = compute_daily_carry_returns(
        rates_aligned,
        ccys,
        trading_days=trading_days,
        day_count=day_count,
    )
    total_ret = spot_ret + carry_ret

    return spot_ret, carry_ret, total_ret


def compute_raw_carry_signal(
    rates: pd.DataFrame,
    currencies: Sequence[str],
) -> pd.DataFrame:
    """Compute the raw Carry signal at date t: (r_i(t) - r_USD(t)).

    Note: daily short-term rates and monthly fallback series in `data_loader.py`
    already incorporate anti-look-ahead publication lags before alignment.
    """
    if "USD" not in rates.columns:
        raise KeyError("Rates DataFrame must contain 'USD'.")
    return rates[list(currencies)].sub(rates["USD"], axis=0)


def compute_raw_momentum_signal(
    spot: pd.DataFrame,
    rates: Optional[pd.DataFrame] = None,
    currencies: Optional[Sequence[str]] = None,
    lookback: int = DEFAULT_MOMENTUM_LOOKBACK,
    use_total_return: bool = True,
    trading_days: int = TRADING_DAYS_PER_YEAR,
    day_count: DayCountConvention = "act_365",
) -> pd.DataFrame:
    """Compute raw Momentum over a rolling lookback window `lookback` (default 252d).

    When `use_total_return=True` (and `rates` is provided), momentum is the
    compounded L-day total return (Spot + Carry):
        Mom(i, t) = TRI(i, t) / TRI(i, t - L) - 1
    Otherwise, pure Spot price momentum `S(i, t) / S(i, t - L) - 1` is computed.
    """
    if lookback < 1:
        raise ValueError(f"Momentum lookback must be >= 1, got {lookback}.")

    if use_total_return and rates is not None:
        _, _, total_ret = compute_total_daily_returns(
            spot=spot,
            rates=rates,
            currencies=currencies,
            trading_days=trading_days,
            day_count=day_count,
        )
        tri = (1.0 + total_ret.fillna(0.0)).cumprod()
        raw_mom = (tri / tri.shift(lookback)) - 1.0
        # Require a full window of valid daily returns so warm-up dates remain NaN
        valid_counts = total_ret.notna().rolling(window=lookback, min_periods=lookback).sum()
        raw_mom = raw_mom.where(valid_counts == lookback, np.nan)
        return raw_mom

    cols = list(currencies) if currencies is not None else list(spot.columns)
    return (spot[cols] / spot[cols].shift(lookback)) - 1.0


def compute_rolling_annualized_vol(
    total_returns: pd.DataFrame,
    vol_lookback: int = DEFAULT_VOL_LOOKBACK,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Compute strictly causal per-currency annualized rolling volatility."""
    if vol_lookback < 5:
        raise ValueError(f"vol_lookback must be >= 5, got {vol_lookback}.")
    ann_days = causal_annualization_days(total_returns.index, fallback_trading_days=trading_days)
    vol = total_returns.rolling(window=vol_lookback, min_periods=vol_lookback).std(ddof=1) * np.sqrt(
        ann_days
    )
    return vol.replace(0.0, np.nan)


def compute_multi_horizon_tsmom_signal(
    spot: pd.DataFrame,
    rates: pd.DataFrame,
    currencies: Sequence[str],
    total_returns: Optional[pd.DataFrame] = None,
    lookbacks: Sequence[int] = DEFAULT_MULTI_HORIZON_LOOKBACKS,
    vol_lookback: int = DEFAULT_VOL_LOOKBACK,
    trading_days: int = TRADING_DAYS_PER_YEAR,
    day_count: DayCountConvention = "act_365",
) -> pd.DataFrame:
    """Compute Multi-Horizon Time-Series Momentum (TSMOM, Moskowitz-Ooi-Pedersen 2012).

    For each lookback horizon L in `lookbacks` (default 252d = 12M):
        t_L(i, t) = R_total_L(i, t) / (vol_i(t) * sqrt(L / ann_days))
    Then average across horizons and bound smoothly with tanh:
        s_tsmom(i, t) = tanh(mean_L(t_L(i, t)))

    Strictly causal: every term at date t uses only prices and rates <= t.
    """
    if not lookbacks:
        raise ValueError("lookbacks cannot be empty.")

    if total_returns is None:
        _, _, total_returns = compute_total_daily_returns(
            spot=spot,
            rates=rates,
            currencies=currencies,
            trading_days=trading_days,
            day_count=day_count,
        )

    ann_days = causal_annualization_days(total_returns.index, fallback_trading_days=trading_days)
    vol_ann = compute_rolling_annualized_vol(
        total_returns=total_returns,
        vol_lookback=vol_lookback,
        trading_days=trading_days,
    )

    t_stats: List[pd.DataFrame] = []
    for lb in lookbacks:
        raw_m = compute_raw_momentum_signal(
            spot=spot,
            rates=rates,
            currencies=currencies,
            lookback=int(lb),
            use_total_return=True,
            trading_days=trading_days,
            day_count=day_count,
        )
        horizon_vol = vol_ann * np.sqrt(float(lb) / ann_days)
        t_stats.append(raw_m / horizon_vol)

    avg_t = sum(t_stats) / float(len(t_stats))
    return np.tanh(avg_t)


def compute_time_series_signals(
    raw_carry: pd.DataFrame,
    raw_momentum: pd.DataFrame,
    alpha: float = DEFAULT_ALPHA,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Time-Series discrete directional signals (+1 / -1) for 1 or 2 pairs.

    Args:
        raw_carry: Raw carry differential DataFrame.
        raw_momentum: Raw L-day momentum DataFrame.
        alpha: Blending weight in [0, 1] on Carry (1 - alpha on Momentum).

    Returns:
        Tuple of (ts_carry, ts_momentum, combined_signal).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")

    ts_carry = np.sign(raw_carry)
    ts_momentum = np.sign(raw_momentum)
    combined = alpha * ts_carry + (1.0 - alpha) * ts_momentum
    return ts_carry, ts_momentum, combined


def cross_sectional_zscore(
    df: pd.DataFrame,
    clip_limit: float = DEFAULT_ZSCORE_CLIP,
) -> pd.DataFrame:
    """Standardize a DataFrame horizontally (axis=1) day by day via Z-score.

    For each date t:
        z(i, t) = clip((x(i, t) - mean_t) / std_t, -clip_limit, +clip_limit)

    Edge cases:
    - If a row has constant finite values (std == 0), its Z-scores are set to 0.0.
    - Rows with fewer than 2 non-NaN observations remain NaN.
    - Strictly horizontal (axis=1): zero temporal interaction across dates.
    """
    if df.shape[1] < 2:
        raise ValueError(
            f"Cross-sectional Z-score requires at least 2 currencies, got {df.shape[1]}."
        )
    if clip_limit <= 0.0:
        raise ValueError(f"clip_limit must be > 0, got {clip_limit}.")

    row_mean = df.mean(axis=1)
    row_std = df.std(axis=1, ddof=1)

    # Avoid division by zero on constant rows
    safe_std = row_std.replace(0.0, np.nan)
    z = df.sub(row_mean, axis=0).div(safe_std, axis=0)

    # For valid constant rows (std == 0 and at least 2 non-NaN values), set Z = 0.0
    constant_rows = (row_std == 0.0) & (df.notna().sum(axis=1) >= 2)
    if constant_rows.any():
        z.loc[constant_rows] = z.loc[constant_rows].where(df.loc[constant_rows].isna(), 0.0)

    return z.clip(lower=-clip_limit, upper=clip_limit)


def compute_cross_sectional_signals(
    raw_carry: pd.DataFrame,
    raw_momentum: pd.DataFrame,
    alpha: float = DEFAULT_ALPHA,
    clip_limit: float = DEFAULT_ZSCORE_CLIP,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Cross-Sectional Z-scored Carry, Momentum, and blended signals (G10).

    Args:
        raw_carry: Raw carry differential DataFrame across currencies.
        raw_momentum: Raw momentum DataFrame across currencies.
        alpha: Blending weight in [0, 1] on Carry Z-score (1 - alpha on Momentum Z-score).
        clip_limit: Symmetric clipping bound applied to each factor Z-score (default 3.0).

    Returns:
        Tuple of (z_carry, z_momentum, combined_signal).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")

    z_carry = cross_sectional_zscore(raw_carry, clip_limit=clip_limit)
    z_momentum = cross_sectional_zscore(raw_momentum, clip_limit=clip_limit)
    combined = alpha * z_carry + (1.0 - alpha) * z_momentum
    return z_carry, z_momentum, combined


def compute_g10_symmetric_carry_sleeve(
    rates: pd.DataFrame,
    total_returns: pd.DataFrame,
    currencies: Sequence[str],
    vol_lookback: int = DEFAULT_VOL_LOOKBACK,
    clip_limit: float = DEFAULT_ZSCORE_CLIP,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Build 10-currency symmetric G10 Carry sleeve (including USD) expressed in 9 XXX/USD pairs.

    Ranks all 10 G10 currencies (USD + 9 foreign) horizontally via clipped Z-score,
    scales each currency by inverse 60d volatility against the 10-currency equal-weighted
    basket (so USD has a well-defined symmetric volatility), and centers across all 10
    currencies so sum(w_1..10) == 0 (hence w_USD = -sum(w_1..9)). Dropping USD yields
    the exact 9 XXX/USD pair weights. Strictly causal (G10-basket neutral, not USD-neutral).
    """
    ccys = list(currencies)
    ccys_10 = ["USD"] + ccys

    r10_vs_usd = total_returns[ccys].copy()
    r10_vs_usd.insert(0, "USD", 0.0)
    r10_basket = r10_vs_usd.sub(r10_vs_usd.mean(axis=1), axis=0)

    vol10 = compute_rolling_annualized_vol(
        total_returns=r10_basket,
        vol_lookback=vol_lookback,
        trading_days=trading_days,
    )
    rates10 = rates.loc[total_returns.index, ccys_10]
    z_carry_10 = cross_sectional_zscore(rates10, clip_limit=clip_limit)

    carry10_inv = z_carry_10 / vol10
    carry10_centered = carry10_inv.sub(carry10_inv.mean(axis=1), axis=0)
    return carry10_centered[ccys]


def generate_signals(
    spot: pd.DataFrame,
    rates: pd.DataFrame,
    mode: SignalMode = "cross_sectional",
    currencies: Optional[Sequence[str]] = None,
    momentum_lookback: int = DEFAULT_MOMENTUM_LOOKBACK,
    alpha: float = DEFAULT_ALPHA,
    clip_limit: float = DEFAULT_ZSCORE_CLIP,
    use_total_return_momentum: bool = True,
    trading_days: int = TRADING_DAYS_PER_YEAR,
    vol_lookback: int = DEFAULT_VOL_LOOKBACK,
    multi_horizon_lookbacks: Optional[Sequence[int]] = None,
    day_count: DayCountConvention = "act_365",
) -> SignalBundle:
    """End-to-end strictly causal signal generation pipeline.

    Args:
        spot: Processed Spot FX prices in XXX/USD convention.
        rates: Processed short-term / policy interest rates in decimal (including 'USD').
        mode: 'time_series' (1-2 pairs), 'cross_sectional' (G10 Z-score), or
              'risk_parity_dual' (10-ccy G10-basket-neutral Carry + TSMOM 12M).
        currencies: Subset of currencies to use (defaults to all columns in `spot`).
        momentum_lookback: Rolling window L in business days (default 252).
        alpha: Weight on Carry factor in [0, 1] (Momentum gets 1 - alpha).
        clip_limit: Symmetric Z-score clip limit for cross-sectional mode (default 3.0).
        use_total_return_momentum: If True, compute momentum on total return (Spot + Carry).
        trading_days: Fallback trading days per year when `day_count="trading_252"`.
        vol_lookback: Rolling volatility window used by 'risk_parity_dual' TSMOM.
        multi_horizon_lookbacks: Horizons for Multi-Horizon TSMOM (default (252,)).
        day_count: Carry accrual convention ('act_365' default or 'trading_252').

    Returns:
        SignalBundle with daily returns, raw signals, and final factor signals.
    """
    if mode not in ("time_series", "cross_sectional", "risk_parity_dual"):
        raise ValueError(
            f"Unsupported signal mode '{mode}'. "
            "Use 'time_series', 'cross_sectional', or 'risk_parity_dual'."
        )

    ccys = _resolve_currencies(spot, rates, currencies)
    common_index = spot.index.intersection(rates.index).sort_values()

    spot_sub = spot.loc[common_index, ccys]
    rates_sub = rates.loc[common_index, ["USD"] + ccys]

    spot_ret, carry_ret, total_ret = compute_total_daily_returns(
        spot=spot_sub,
        rates=rates_sub,
        currencies=ccys,
        trading_days=trading_days,
        day_count=day_count,
    )

    raw_carry = compute_raw_carry_signal(rates_sub, ccys)
    raw_momentum = compute_raw_momentum_signal(
        spot=spot_sub,
        rates=rates_sub,
        currencies=ccys,
        lookback=momentum_lookback,
        use_total_return=use_total_return_momentum,
        trading_days=trading_days,
        day_count=day_count,
    )

    if mode == "time_series":
        carry_sig, mom_sig, combined_sig = compute_time_series_signals(
            raw_carry=raw_carry,
            raw_momentum=raw_momentum,
            alpha=alpha,
        )
    elif mode == "risk_parity_dual":
        horizons = (
            tuple(multi_horizon_lookbacks)
            if multi_horizon_lookbacks is not None
            else (int(momentum_lookback),)
        )
        # 10-currency symmetric Carry Z-score (includes USD alongside the 9 foreign G10 currencies)
        z_carry_10 = cross_sectional_zscore(rates_sub[["USD"] + ccys], clip_limit=clip_limit)
        carry_sig = z_carry_10[ccys]
        mom_sig = compute_multi_horizon_tsmom_signal(
            spot=spot_sub,
            rates=rates_sub,
            currencies=ccys,
            total_returns=total_ret,
            lookbacks=horizons,
            vol_lookback=vol_lookback,
            trading_days=trading_days,
            day_count=day_count,
        )
        combined_sig = alpha * carry_sig + (1.0 - alpha) * mom_sig
    else:
        carry_sig, mom_sig, combined_sig = compute_cross_sectional_signals(
            raw_carry=raw_carry,
            raw_momentum=raw_momentum,
            alpha=alpha,
            clip_limit=clip_limit,
        )

    return SignalBundle(
        mode=mode,
        currencies=ccys,
        alpha=alpha,
        momentum_lookback=momentum_lookback,
        spot_returns=spot_ret,
        carry_returns=carry_ret,
        total_returns=total_ret,
        raw_carry=raw_carry,
        raw_momentum=raw_momentum,
        carry_signal=carry_sig,
        momentum_signal=mom_sig,
        combined_signal=combined_sig,
    )
