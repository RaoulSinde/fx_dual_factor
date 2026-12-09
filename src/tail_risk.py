"""Quantitative Tail Risk, Drawdown Anatomy, Crisis Stress Tests, and VIX Regime Diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import TRADING_DAYS_PER_YEAR
from src.signals import causal_annualization_days

# Canonical In-Sample historical FX stress windows (2001-2018)
IN_SAMPLE_CRISIS_WINDOWS: Dict[str, Tuple[str, str]] = {
    "GFC / Débouclage Carry": ("2008-07-01", "2009-03-31"),
    "Crise Dette Euro": ("2011-05-01", "2012-07-31"),
    "Dé-peg BNS Franc Suisse": ("2015-01-12", "2015-01-30"),
    "Choc Chine / Commodities": ("2015-08-01", "2016-02-29"),
    "Référendum Brexit": ("2016-06-20", "2016-07-15"),
}

# Full-sample historical FX crisis & regime windows (IS + OOS)
HISTORICAL_CRISIS_WINDOWS: Dict[str, Tuple[str, str]] = {
    "GFC / Débouclage Carry (2008)": ("2008-07-01", "2009-03-31"),
    "Crise Dette Euro (2011–2012)": ("2011-05-01", "2012-07-31"),
    "Dé-peg BNS Franc Suisse (2015)": ("2015-01-12", "2015-01-30"),
    "Choc COVID-19 (2020)": ("2020-02-15", "2020-04-30"),
    "Cycle Hausses de Taux (2022–2023)": ("2022-01-01", "2023-12-31"),
    "Débouclage Yen & Volatilité (2024)": ("2024-07-01", "2024-09-30"),
}


@dataclass(frozen=True)
class TailRiskMetrics:
    """Comprehensive tail-risk, higher-moment, drawdown, and crisis-protection metrics."""

    skewness: float
    excess_kurtosis: float
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    gauss_var_99: float
    cf_var_99: float
    cf_to_gauss_ratio: float
    tail_ratio_95: float
    tail_ratio_99: float
    worst_1d: float
    worst_21d: float
    max_drawdown: float
    cdar_95: float
    ulcer_index: float
    max_dd_duration_days: int
    carry_crash_mean_ret: Optional[float] = None
    carry_crash_corr: Optional[float] = None
    vix_stress_ann_ret: Optional[float] = None
    vix_spike_mean_ret: Optional[float] = None


def _to_clean_series(s: Union[pd.Series, pd.DataFrame]) -> pd.Series:
    """Coerce a Series or 1-column DataFrame into a finite float Series."""
    if isinstance(s, pd.DataFrame):
        if s.shape[1] != 1:
            raise ValueError(f"Expected 1-column DataFrame, got {s.shape[1]} columns.")
        s = s.iloc[:, 0]
    return s.dropna().astype(float)


def _max_dd_duration_days(dd: pd.Series) -> int:
    """Compute longest contiguous underwater spell (dd < 0) in trading days."""
    max_dur = 0
    cur_dur = 0
    for val in dd.to_numpy(dtype=float):
        if val < -1e-12:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
        else:
            cur_dur = 0
    return int(max_dur)


def compute_tail_risk_metrics(
    net_pnl: pd.Series,
    carry_net_pnl: Optional[pd.Series] = None,
    vix_series: Optional[Union[pd.Series, pd.DataFrame]] = None,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> TailRiskMetrics:
    """Compute tail-risk, Cornish-Fisher VaR, CVaR, drawdown anatomy, and crisis protection."""
    r = net_pnl.dropna().astype(float)
    if len(r) < 5:
        raise ValueError(f"Need at least 5 observations for tail risk metrics, got {len(r)}.")

    arr = r.to_numpy(dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    skew = float(r.skew()) if np.isfinite(r.skew()) else 0.0
    kurt = float(r.kurt()) if np.isfinite(r.kurt()) else 0.0  # pandas .kurt() is excess kurtosis

    var_95 = float(np.quantile(arr, 0.05))
    var_99 = float(np.quantile(arr, 0.01))
    cvar_95 = float(np.mean(arr[arr <= var_95]))
    cvar_99 = float(np.mean(arr[arr <= var_99]))

    z_99 = float(norm.ppf(0.01))  # ~ -2.326348
    gauss_var_99 = float(mean + std * z_99)

    z_cf = (
        z_99
        + ((z_99 ** 2 - 1.0) / 6.0) * skew
        + ((z_99 ** 3 - 3.0 * z_99) / 24.0) * kurt
        - ((2.0 * z_99 ** 3 - 5.0 * z_99) / 36.0) * (skew ** 2)
    )
    cf_var_99 = float(mean + std * z_cf)
    cf_to_gauss_ratio = (
        float(cf_var_99 / gauss_var_99) if abs(gauss_var_99) > 1e-12 else 1.0
    )

    p95 = float(np.quantile(arr, 0.95))
    p99 = float(np.quantile(arr, 0.99))
    tail_ratio_95 = float(abs(p95 / var_95)) if abs(var_95) > 1e-12 else float("nan")
    tail_ratio_99 = float(abs(p99 / var_99)) if abs(var_99) > 1e-12 else float("nan")

    worst_1d = float(np.min(arr))
    if len(r) >= 21:
        worst_21d = float(np.expm1(np.log1p(r).rolling(21).sum()).min())
    else:
        worst_21d = float((1.0 + r).prod() - 1.0)

    eq = (1.0 + r).cumprod()
    dd = (eq / eq.cummax()) - 1.0
    max_drawdown = float(dd.min())
    dd_arr = dd.to_numpy(dtype=float)
    dd_q05 = float(np.quantile(dd_arr, 0.05))
    cdar_95 = float(np.mean(dd_arr[dd_arr <= dd_q05]))
    ulcer_index = float(np.sqrt(np.mean(dd_arr ** 2)))
    max_dd_dur = _max_dd_duration_days(dd)

    carry_crash_mean_ret: Optional[float] = None
    carry_crash_corr: Optional[float] = None
    if carry_net_pnl is not None:
        common = r.index.intersection(carry_net_pnl.dropna().index)
        if len(common) >= 20:
            r_c = r.loc[common]
            c_c = carry_net_pnl.loc[common].astype(float)
            c_q05 = float(np.quantile(c_c.to_numpy(dtype=float), 0.05))
            crash_mask = c_c <= c_q05
            if int(crash_mask.sum()) >= 2:
                r_crash = r_c.loc[crash_mask]
                c_crash = c_c.loc[crash_mask]
                carry_crash_mean_ret = float(r_crash.mean())
                if r_crash.std(ddof=1) > 1e-12 and c_crash.std(ddof=1) > 1e-12:
                    raw_corr = float(r_crash.corr(c_crash))
                    if np.isfinite(raw_corr):
                        carry_crash_corr = raw_corr

    vix_stress_ann_ret: Optional[float] = None
    vix_spike_mean_ret: Optional[float] = None
    ann_days = causal_annualization_days(r.index, fallback_trading_days=trading_days)
    if vix_series is not None:
        v_clean = _to_clean_series(vix_series)
        common_v = r.index.intersection(v_clean.index)
        if len(common_v) >= 20:
            r_v = r.loc[common_v]
            v_v = v_clean.loc[common_v]
            stress_mask = v_v >= 30.0
            if int(stress_mask.sum()) >= 2:
                vix_stress_ann_ret = float(r_v.loc[stress_mask].mean() * ann_days)

            dvix = v_v.diff().dropna()
            if len(dvix) >= 20:
                q95_dv = float(np.quantile(dvix.to_numpy(dtype=float), 0.95))
                spike_idx = dvix.index[dvix >= q95_dv]
                if len(spike_idx) >= 2:
                    vix_spike_mean_ret = float(r_v.loc[spike_idx].mean())

    return TailRiskMetrics(
        skewness=skew,
        excess_kurtosis=kurt,
        var_95=var_95,
        var_99=var_99,
        cvar_95=cvar_95,
        cvar_99=cvar_99,
        gauss_var_99=gauss_var_99,
        cf_var_99=cf_var_99,
        cf_to_gauss_ratio=cf_to_gauss_ratio,
        tail_ratio_95=tail_ratio_95,
        tail_ratio_99=tail_ratio_99,
        worst_1d=worst_1d,
        worst_21d=worst_21d,
        max_drawdown=max_drawdown,
        cdar_95=cdar_95,
        ulcer_index=ulcer_index,
        max_dd_duration_days=max_dd_dur,
        carry_crash_mean_ret=carry_crash_mean_ret,
        carry_crash_corr=carry_crash_corr,
        vix_stress_ann_ret=vix_stress_ann_ret,
        vix_spike_mean_ret=vix_spike_mean_ret,
    )


def extract_top_drawdowns(net_pnl: pd.Series, top_n: int = 5) -> pd.DataFrame:
    """Extract the `top_n` deepest distinct drawdown episodes from a daily return series."""
    r = net_pnl.dropna().astype(float)
    cols = [
        "Peak_Date",
        "Trough_Date",
        "Recovery_Date",
        "Max_DD",
        "Peak_to_Trough_Days",
        "Total_Duration_Days",
    ]
    if r.empty:
        return pd.DataFrame(columns=cols)

    eq = (1.0 + r).cumprod()
    dd = (eq / eq.cummax()) - 1.0
    dates = dd.index
    dd_vals = dd.to_numpy(dtype=float)

    episodes: List[Dict[str, object]] = []
    in_dd = False
    peak_i = 0
    trough_i = 0
    min_dd = 0.0

    for i, val in enumerate(dd_vals):
        if val < -1e-12:
            if not in_dd:
                in_dd = True
                peak_i = max(0, i - 1)
                trough_i = i
                min_dd = float(val)
            elif val < min_dd:
                min_dd = float(val)
                trough_i = i
        else:
            if in_dd:
                episodes.append(
                    {
                        "Peak_Date": dates[peak_i].strftime("%Y-%m-%d"),
                        "Trough_Date": dates[trough_i].strftime("%Y-%m-%d"),
                        "Recovery_Date": dates[i].strftime("%Y-%m-%d"),
                        "Max_DD": min_dd,
                        "Peak_to_Trough_Days": int(trough_i - peak_i),
                        "Total_Duration_Days": int(i - peak_i),
                    }
                )
                in_dd = False

    if in_dd:
        last_i = len(dd_vals) - 1
        episodes.append(
            {
                "Peak_Date": dates[peak_i].strftime("%Y-%m-%d"),
                "Trough_Date": dates[trough_i].strftime("%Y-%m-%d"),
                "Recovery_Date": "Unrecovered",
                "Max_DD": min_dd,
                "Peak_to_Trough_Days": int(trough_i - peak_i),
                "Total_Duration_Days": int(last_i - peak_i),
            }
        )

    if not episodes:
        return pd.DataFrame(columns=cols)

    out = (
        pd.DataFrame(episodes)
        .sort_values(by="Max_DD", ascending=True)
        .head(top_n)
        .reset_index(drop=True)
    )
    out.index = out.index + 1
    out.index.name = "Rank"
    return out


def evaluate_crisis_windows(
    net_pnl: pd.Series,
    crisis_windows: Dict[str, Tuple[str, str]] = IN_SAMPLE_CRISIS_WINDOWS,
) -> pd.DataFrame:
    """Evaluate cumulative return, max drawdown, and worst day across historical crisis windows."""
    r = net_pnl.dropna().astype(float)
    rows: List[Dict[str, object]] = []
    for name, (start_s, end_s) in crisis_windows.items():
        sub = r.loc[pd.Timestamp(start_s) : pd.Timestamp(end_s)]
        if sub.empty:
            continue
        eq = (1.0 + sub).cumprod()
        dd = (eq / eq.cummax()) - 1.0
        worst_idx = sub.idxmin()
        rows.append(
            {
                "Crisis": name,
                "Start": start_s,
                "End": end_s,
                "N_Days": int(len(sub)),
                "Cum_Return": float(eq.iloc[-1] - 1.0),
                "Max_DD": float(dd.min()),
                "Worst_Day": float(sub.loc[worst_idx]),
                "Worst_Day_Date": worst_idx.strftime("%Y-%m-%d"),
            }
        )
    return pd.DataFrame(rows)


def compute_vix_regime_breakdown(
    net_pnl: pd.Series,
    vix_series: Union[pd.Series, pd.DataFrame],
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Break down strategy performance across VIX level regimes and Top 5% dVIX shocks."""
    r = net_pnl.dropna().astype(float)
    v = _to_clean_series(vix_series)
    common = r.index.intersection(v.index)
    r = r.loc[common]
    v = v.loc[common]
    dv = v.diff()
    q95_dv = float(np.nanquantile(dv.to_numpy(dtype=float), 0.95))

    regimes = [
        ("VIX < 20 (Calme)", v < 20.0),
        ("20 <= VIX < 30 (Modéré)", (v >= 20.0) & (v < 30.0)),
        ("VIX >= 30 (Stress)", v >= 30.0),
        ("Top 5% dVIX (Choc Risk-Off)", dv >= q95_dv),
    ]

    ann_days = causal_annualization_days(r.index, fallback_trading_days=trading_days)
    rows: List[Dict[str, object]] = []
    for label, mask in regimes:
        sub = r.loc[mask.fillna(False)]
        n = int(len(sub))
        if n < 2:
            rows.append(
                {
                    "Regime": label,
                    "N_Days": n,
                    "Ann_Return": 0.0,
                    "Ann_Vol": 0.0,
                    "Sharpe": 0.0,
                    "Mean_Daily_bps": 0.0,
                    "Worst_Day": float(sub.min()) if n > 0 else 0.0,
                }
            )
            continue

        mean_d = float(sub.mean())
        std_d = float(sub.std(ddof=1))
        ann_ret = mean_d * ann_days
        ann_vol = std_d * float(np.sqrt(ann_days))
        sharpe = (mean_d / std_d) * float(np.sqrt(ann_days)) if std_d > 1e-12 else 0.0
        rows.append(
            {
                "Regime": label,
                "N_Days": n,
                "Ann_Return": ann_ret,
                "Ann_Vol": ann_vol,
                "Sharpe": sharpe,
                "Mean_Daily_bps": mean_d * 10_000.0,
                "Worst_Day": float(sub.min()),
            }
        )
    return pd.DataFrame(rows)
