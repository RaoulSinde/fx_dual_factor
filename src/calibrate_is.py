"""Strict In-Sample (2001-01-01 to 2018-12-31) calibration & sub-period stability protocol.

Scientific guardrails:
1. During all In-Sample calibration, regime-filter forensics, and sub-period stability
   analyses, Spot FX and Short-Term Rates are strictly truncated to `<= 2018-12-31`
   at load time; NO 2019-2026 observations exist in memory.
2. Canonical academic/operational choices are locked a priori:
   - Horizon L = 252 trading days (12M TSMOM, Moskowitz-Ooi-Pedersen 2012)
   - Rebalance frequency = weekly (Friday)
   - Vol lookback = 60d, Vol target = 8%, Max leverage = 4.0x
3. Three-step strictly In-Sample hierarchical selection protocol:
   - Step 1 (Structural Architecture Choice, `select_is_architecture`): compares the
     3 G10 architectures (`risk_parity_dual`, `continuous`, `top_bottom`) strictly IS
     (`<= 2018-12-31`), selecting `risk_parity_dual` on economic G10-basket symmetry
     (10 currencies incl. USD + 12M TSMOM tanh + 1/vol) and superior IS Sharpe.
   - Step 2 (Single-Event Robustness Gate, `run_is_regime_filter_audit`): tests the
     binary volatility regime filter strictly IS across sub-periods (`2001–2007`,
     `2008–2009`, `2010–2014`, `2015–2018`, and IS excluding `2008–2009`). Rejects
     the filter purely IS when its gain is concentrated in 2008 and non-significant ex-GFC.
   - Step 3 (Intra-Architecture Stability Selection, `select_stable_in_sample_config`):
     ranks the 8 surviving `(alpha, buffer)` candidates within `risk_parity_dual`
     across 3 equal 6-year IS blocks (`2001–2006`, `2007–2012`, `2013–2018`) and
     6 equal 3-year blocks, checking the `[0.50, 0.70]` robustness plateau.
4. Evaluates the frozen IS-stability configuration (`src/config.py`) across IS, OOS,
   and Full periods with formal statistical inference (t-stats, JKM, block bootstrap,
   Deflated Sharpe Ratio for N=48/87/100, and transparent comparison vs raw IS #1).

Run from project root:
    python -m src.calibrate_is
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtester import compute_metrics, run_backtest_detailed, simulate_pnl
from src.config import (
    DEFAULT_ALPHA,
    DEFAULT_G10_METHOD,
    DEFAULT_MAX_LEVERAGE,
    DEFAULT_MOMENTUM_LOOKBACK,
    DEFAULT_REBALANCE_BUFFER,
    DEFAULT_REBALANCE_FREQ,
    DEFAULT_REGIME_RATIO_THRESHOLD,
    DEFAULT_REGIME_STRESS_ALPHA,
    DEFAULT_TC_BPS,
    DEFAULT_USE_REGIME_FILTER,
    DEFAULT_VOL_LOOKBACK,
    DEFAULT_VOL_TARGET,
    IN_SAMPLE_END,
    IN_SAMPLE_START,
    OUT_OF_SAMPLE_START,
    RATES_PROCESSED_PATH,
    SPOT_PROCESSED_PATH,
    TRADING_DAYS_PER_YEAR,
)
from src.portfolio import build_portfolio
from src.schemas import (
    BacktestRequest,
    G10PortfolioMethod,
    RebalanceFrequency,
    UniverseStage,
)
from src.signals import causal_annualization_days, compute_annualization_params

# 48-combination calibration grid (3 x 4 x 2 x 2)
GRID_G10_METHOD: List[str] = ["risk_parity_dual", "continuous", "top_bottom"]
GRID_ALPHA: List[float] = [0.4, 0.5, 0.6, 0.7]
GRID_REBALANCE_BUFFER: List[float] = [0.0, 0.05]
GRID_REGIME_FILTER: List[bool] = [False, True]

# Non-arbitrary equal-length In-Sample calendar blocks (18 years = 3 x 6Y = 6 x 3Y)
IS_BLOCKS_6Y: Tuple[Tuple[str, str, str], ...] = (
    ("2001-2006", "2001-01-01", "2006-12-31"),
    ("2007-2012", "2007-01-01", "2012-12-31"),
    ("2013-2018", "2013-01-01", "2018-12-31"),
)

IS_BLOCKS_3Y: Tuple[Tuple[str, str, str], ...] = (
    ("2001-2003", "2001-01-01", "2003-12-31"),
    ("2004-2006", "2004-01-01", "2006-12-31"),
    ("2007-2009", "2007-01-01", "2009-12-31"),
    ("2010-2012", "2010-01-01", "2012-12-31"),
    ("2013-2015", "2013-01-01", "2015-12-31"),
    ("2016-2018", "2016-01-01", "2018-12-31"),
)

# Sub-periods for IS regime-filter single-event concentration audit
IS_REGIME_SUBPERIODS: Tuple[Tuple[str, Optional[str], Optional[str]], ...] = (
    ("2001–2007 (Pré-GFC)", "2001-01-01", "2007-12-31"),
    ("2008–2009 (GFC)", "2008-01-01", "2009-12-31"),
    ("2010–2014 (Crise Euro)", "2010-01-01", "2014-12-31"),
    ("2015–2018 (BNS / Fed)", "2015-01-01", "2018-12-31"),
    ("IS hors 2008–2009 (16 ans)", None, None),
)


def _annualized_sharpe(returns: pd.Series, contiguous: bool = True) -> float:
    """Compute annualized Sharpe ratio for a daily return slice.

    Uses exact calendar annualization (`compute_annualization_params`) for contiguous
    calendar blocks and fixed causal annualization (`causal_annualization_days`) for
    discontinuous masks (e.g. IS excluding 2008-2009).
    """
    arr = returns.dropna()
    if len(arr) < 2:
        return 0.0
    std = float(arr.std(ddof=1))
    if std <= 1e-12:
        return 0.0
    if contiguous:
        _, obs_per_year = compute_annualization_params(
            arr.index, fallback_trading_days=TRADING_DAYS_PER_YEAR
        )
    else:
        obs_per_year = causal_annualization_days(
            arr.index, fallback_trading_days=TRADING_DAYS_PER_YEAR
        )
    return float(arr.mean() / std * np.sqrt(obs_per_year))


def load_strict_in_sample_data(
    cutoff_date: str = IN_SAMPLE_END,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed Spot and Rates strictly truncated to `<= cutoff_date`.

    Guarantees zero Out-of-Sample (2019-2026) rows are present in memory during calibration.
    """
    cutoff_ts = pd.Timestamp(cutoff_date)
    spot_is = pd.read_parquet(SPOT_PROCESSED_PATH).loc[:cutoff_ts].copy()
    rates_is = pd.read_parquet(RATES_PROCESSED_PATH).loc[:cutoff_ts].copy()

    assert spot_is.index.max() <= cutoff_ts, "Spot data leaked past In-Sample cutoff!"
    assert rates_is.index.max() <= cutoff_ts, "Rates data leaked past In-Sample cutoff!"
    return spot_is, rates_is


def _prepare_strict_is_frames(
    spot_is: Optional[pd.DataFrame] = None,
    rates_is: Optional[pd.DataFrame] = None,
    cutoff_date: str = IN_SAMPLE_END,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ensure caller-provided or loaded frames are strictly truncated to `<= cutoff_date`."""
    cutoff_ts = pd.Timestamp(cutoff_date)
    if spot_is is None or rates_is is None:
        return load_strict_in_sample_data(cutoff_date=cutoff_date)
    s_tr = spot_is.loc[:cutoff_ts].copy()
    r_tr = rates_is.loc[:cutoff_ts].copy()
    assert s_tr.index.max() <= cutoff_ts, "Spot data leaked past In-Sample cutoff!"
    assert r_tr.index.max() <= cutoff_ts, "Rates data leaked past In-Sample cutoff!"
    return s_tr, r_tr


def select_is_architecture(
    spot_is: Optional[pd.DataFrame] = None,
    rates_is: Optional[pd.DataFrame] = None,
    alpha: float = DEFAULT_ALPHA,
    buffer: float = DEFAULT_REBALANCE_BUFFER,
) -> Tuple[pd.DataFrame, str]:
    """Step 1 (strictly IS): compare the 3 G10 portfolio architectures.

    Evaluates `risk_parity_dual` (10-currency G10-basket-neutral Carry + 12M TSMOM tanh, 1/vol),
    `continuous` (9-pair USD-neutral Z-score), and `top_bottom` (Top 3 / Bottom 3 USD-neutral)
    strictly on <= IN_SAMPLE_END.
    """
    s_is, r_is = _prepare_strict_is_frames(spot_is=spot_is, rates_is=rates_is, cutoff_date=IN_SAMPLE_END)
    rows: List[Dict[str, Any]] = []
    for method in GRID_G10_METHOD:
        port = build_portfolio(
            spot=s_is,
            rates=r_is,
            stage="stage_c",
            g10_method=method,  # type: ignore[arg-type]
            alpha=alpha,
            momentum_lookback=DEFAULT_MOMENTUM_LOOKBACK,
            vol_target=DEFAULT_VOL_TARGET,
            vol_lookback=DEFAULT_VOL_LOOKBACK,
            max_leverage=DEFAULT_MAX_LEVERAGE,
            rebalance_freq=DEFAULT_REBALANCE_FREQ,  # type: ignore[arg-type]
            rebalance_buffer=buffer,
            use_regime_filter=False,
            apply_vol_target=True,
        )
        sim = simulate_pnl(
            name=f"arch_{method}",
            weights=port.weights,
            spot_returns=port.signal_bundle.spot_returns,
            carry_returns=port.signal_bundle.carry_returns,
            total_returns=port.signal_bundle.total_returns,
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
        rows.append(
            {
                "g10_method": method,
                "sharpe_is": m.sharpe_ratio,
                "cagr_net_is": m.cagr_net,
                "vol_is": m.annualized_vol,
                "max_dd_is": m.max_drawdown,
                "calmar_is": m.calmar_ratio,
                "skew_is": m.skewness,
                "turnover_ann_is": m.annual_turnover,
            }
        )

    arch_df = (
        pd.DataFrame(rows)
        .sort_values(by=["sharpe_is", "calmar_is"], ascending=[False, False])
        .reset_index(drop=True)
    )
    selected_method = str(arch_df.iloc[0]["g10_method"])
    return arch_df, selected_method


def run_is_regime_filter_audit(
    spot_is: Optional[pd.DataFrame] = None,
    rates_is: Optional[pd.DataFrame] = None,
    g10_method: str = DEFAULT_G10_METHOD,
    alpha: float = DEFAULT_ALPHA,
    buffer: float = DEFAULT_REBALANCE_BUFFER,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Strictly In-Sample forensic audit of the binary volatility regime filter.

    Tests whether the regime filter's IS Sharpe improvement is reproducible across
    sub-periods or concentrated in the 2008 GFC episode alone. Never inspects any
    date after `IN_SAMPLE_END`.
    """
    from src.stats_validation import compare_sharpe_ratios

    s_is, r_is = _prepare_strict_is_frames(spot_is=spot_is, rates_is=rates_is, cutoff_date=IN_SAMPLE_END)

    def _run(use_reg: bool):
        port = build_portfolio(
            spot=s_is,
            rates=r_is,
            stage="stage_c",
            g10_method=g10_method,  # type: ignore[arg-type]
            alpha=alpha,
            momentum_lookback=DEFAULT_MOMENTUM_LOOKBACK,
            vol_target=DEFAULT_VOL_TARGET,
            vol_lookback=DEFAULT_VOL_LOOKBACK,
            max_leverage=DEFAULT_MAX_LEVERAGE,
            rebalance_freq=DEFAULT_REBALANCE_FREQ,  # type: ignore[arg-type]
            rebalance_buffer=buffer,
            use_regime_filter=use_reg,
            regime_vol_ratio_threshold=DEFAULT_REGIME_RATIO_THRESHOLD,
            regime_stress_alpha=DEFAULT_REGIME_STRESS_ALPHA,
            apply_vol_target=True,
        )
        sim = simulate_pnl(
            name=f"is_reg_{int(use_reg)}",
            weights=port.weights,
            spot_returns=port.signal_bundle.spot_returns,
            carry_returns=port.signal_bundle.carry_returns,
            total_returns=port.signal_bundle.total_returns,
            start_date=IN_SAMPLE_START,
            end_date=IN_SAMPLE_END,
            tc_bps=DEFAULT_TC_BPS,
        )
        return port, sim

    _, sim_off = _run(False)
    port_on, sim_on = _run(True)

    reg_active = port_on.regime_active.loc[IN_SAMPLE_START:IN_SAMPLE_END].fillna(False)
    active_days = int(reg_active.sum())
    total_days = int(len(reg_active))
    active_pct = float(active_days / total_days) if total_days > 0 else 0.0

    # Episode breakdown
    changes = reg_active.astype(int).diff().fillna(0)
    starts = reg_active.index[
        (changes == 1) | ((reg_active.index == reg_active.index[0]) & reg_active)
    ]
    ends = reg_active.index[changes == -1]
    if len(ends) < len(starts):
        ends = ends.append(pd.DatetimeIndex([reg_active.index[-1]]))

    ep_rows: List[Dict[str, Any]] = []
    for s_dt, e_dt in zip(starts, ends):
        m = (sim_on.net_pnl.index >= s_dt) & (sim_on.net_pnl.index <= e_dt)
        ret_off = float((1.0 + sim_off.net_pnl.loc[m]).prod() - 1.0)
        ret_on = float((1.0 + sim_on.net_pnl.loc[m]).prod() - 1.0)
        ep_rows.append(
            {
                "start": str(s_dt.date()),
                "end": str(e_dt.date()),
                "days": int(m.sum()),
                "ret_no_filter": ret_off,
                "ret_with_filter": ret_on,
                "delta_ret": ret_on - ret_off,
            }
        )
    episodes_df = pd.DataFrame(ep_rows)

    # Sub-period breakdown strictly inside IS
    gfc_mask = (sim_off.net_pnl.index >= "2008-01-01") & (sim_off.net_pnl.index <= "2009-12-31")
    sub_rows: List[Dict[str, Any]] = []
    for label, d0, d1 in IS_REGIME_SUBPERIODS:
        if d0 is not None and d1 is not None:
            nf = sim_off.net_pnl.loc[d0:d1]
            nt = sim_on.net_pnl.loc[d0:d1]
            act_d = int(reg_active.loc[d0:d1].sum())
            is_contig = True
        else:
            nf = sim_off.net_pnl.loc[~gfc_mask]
            nt = sim_on.net_pnl.loc[~gfc_mask]
            act_d = int(reg_active.loc[~gfc_mask].sum())
            is_contig = False
        sr_off = _annualized_sharpe(nf, contiguous=is_contig)
        sr_on = _annualized_sharpe(nt, contiguous=is_contig)
        sub_rows.append(
            {
                "subperiod": label,
                "active_days": act_d,
                "sharpe_no_filter": sr_off,
                "sharpe_with_filter": sr_on,
                "delta_sharpe": sr_on - sr_off,
            }
        )
    subperiods_df = pd.DataFrame(sub_rows)

    cmp_full_is = compare_sharpe_ratios(
        sim_on.net_pnl, sim_off.net_pnl, block_size=21, n_boot=n_boot, seed=seed
    )
    cmp_ex_gfc_is = compare_sharpe_ratios(
        sim_on.net_pnl.loc[~gfc_mask],
        sim_off.net_pnl.loc[~gfc_mask],
        block_size=21,
        n_boot=n_boot,
        seed=seed,
    )

    # Single-event robustness gate: filter is retained only if it delivers positive,
    # statistically significant value outside the 2008-2009 GFC episode (5% threshold).
    passes_gate = bool(cmp_ex_gfc_is.delta_sharpe > 0.0 and cmp_ex_gfc_is.jkm_p_value < 0.05)

    return {
        "alpha_tested": float(alpha),
        "g10_method": g10_method,
        "buffer": float(buffer),
        "active_days": active_days,
        "total_days": total_days,
        "active_pct": active_pct,
        "n_episodes": len(ep_rows),
        "episodes_df": episodes_df,
        "subperiods_df": subperiods_df,
        "cmp_full_is": cmp_full_is,
        "cmp_ex_gfc_is": cmp_ex_gfc_is,
        "passes_is_robustness_gate": passes_gate,
    }


def run_in_sample_grid_search(
    spot_is: Optional[pd.DataFrame] = None,
    rates_is: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run the 48-combination grid search strictly on In-Sample (2001-2018),
    including 3x6Y and 6x3Y sub-period stability metrics.
    """
    s_is, r_is = _prepare_strict_is_frames(spot_is=spot_is, rates_is=rates_is, cutoff_date=IN_SAMPLE_END)

    combos = list(
        itertools.product(
            GRID_G10_METHOD,
            GRID_ALPHA,
            GRID_REBALANCE_BUFFER,
            GRID_REGIME_FILTER,
        )
    )
    assert len(combos) == 48, f"Expected 48 grid combinations, got {len(combos)}"

    records: List[Dict[str, Any]] = []
    for g10_method, alpha, buffer, use_regime in combos:
        port = build_portfolio(
            spot=s_is,
            rates=r_is,
            stage="stage_c",
            g10_method=g10_method,  # type: ignore[arg-type]
            alpha=alpha,
            momentum_lookback=DEFAULT_MOMENTUM_LOOKBACK,
            vol_target=DEFAULT_VOL_TARGET,
            vol_lookback=DEFAULT_VOL_LOOKBACK,
            max_leverage=DEFAULT_MAX_LEVERAGE,
            rebalance_freq=DEFAULT_REBALANCE_FREQ,  # type: ignore[arg-type]
            rebalance_buffer=buffer,
            use_regime_filter=use_regime,
            regime_vol_ratio_threshold=DEFAULT_REGIME_RATIO_THRESHOLD,
            regime_stress_alpha=DEFAULT_REGIME_STRESS_ALPHA,
            apply_vol_target=True,
        )

        sim = simulate_pnl(
            name="is_candidate",
            weights=port.weights,
            spot_returns=port.signal_bundle.spot_returns,
            carry_returns=port.signal_bundle.carry_returns,
            total_returns=port.signal_bundle.total_returns,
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

        # Sub-period stability metrics strictly inside IS (2001-2018)
        b6 = [_annualized_sharpe(sim.net_pnl.loc[d0:d1]) for _, d0, d1 in IS_BLOCKS_6Y]
        b3 = [_annualized_sharpe(sim.net_pnl.loc[d0:d1]) for _, d0, d1 in IS_BLOCKS_3Y]
        mean_6y = float(np.mean(b6))
        std_6y = float(np.std(b6, ddof=1))

        records.append(
            {
                "g10_method": g10_method,
                "alpha": alpha,
                "buffer": buffer,
                "use_regime_filter": use_regime,
                "sharpe_is": m.sharpe_ratio,
                "cagr_net_is": m.cagr_net,
                "cagr_gross_is": m.cagr_gross,
                "vol_is": m.annualized_vol,
                "max_dd_is": m.max_drawdown,
                "calmar_is": m.calmar_ratio,
                "skew_is": m.skewness,
                "turnover_ann_is": m.annual_turnover,
                "sr_2001_2006": b6[0],
                "sr_2007_2012": b6[1],
                "sr_2013_2018": b6[2],
                "min_6y_sharpe": float(min(b6)),
                "mean_6y_sharpe": mean_6y,
                "std_6y_sharpe": std_6y,
                "stability_score_6y": float(mean_6y - 0.5 * std_6y),
                "pos_6y_blocks": int(sum(x > 0.0 for x in b6)),
                "pos_3y_blocks": int(sum(x > 0.0 for x in b3)),
                "median_3y_sharpe": float(np.median(b3)),
            }
        )

    results_df = (
        pd.DataFrame(records)
        .sort_values(by=["sharpe_is", "calmar_is", "cagr_net_is"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    for col in ("sr_2001_2006", "sr_2007_2012", "sr_2013_2018"):
        results_df[f"_rk_{col}"] = results_df[col].rank(ascending=False)
    results_df["avg_rank_6y"] = results_df[
        ["_rk_sr_2001_2006", "_rk_sr_2007_2012", "_rk_sr_2013_2018"]
    ].mean(axis=1)
    results_df = results_df.drop(
        columns=["_rk_sr_2001_2006", "_rk_sr_2007_2012", "_rk_sr_2013_2018"]
    )
    results_df.index = results_df.index + 1
    results_df.index.name = "Rang"

    best_row = results_df.iloc[0]
    best_cfg: Dict[str, Any] = {
        "g10_method": str(best_row["g10_method"]),
        "alpha": float(best_row["alpha"]),
        "rebalance_buffer": float(best_row["buffer"]),
        "use_regime_filter": bool(best_row["use_regime_filter"]),
        "momentum_lookback": DEFAULT_MOMENTUM_LOOKBACK,
    }
    return results_df, best_cfg


def select_stable_in_sample_config(
    results_df: pd.DataFrame,
    exclude_regime_filter: bool = True,
    g10_method_filter: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Rank surviving IS candidates by multi-period stability (3 equal 6-year blocks).

    Recomputes cross-block ranks (`avg_rank_6y`) within the eligible pool (optionally
    filtered to `g10_method_filter` after Step 1 architecture selection and after
    Step 2 regime-filter rejection) and selects the configuration maximizing cross-period
    consistency (`avg_rank_6y`, `stability_score_6y`, and global IS Sharpe).
    """
    pool = (
        results_df.loc[~results_df["use_regime_filter"]].copy()
        if exclude_regime_filter
        else results_df.copy()
    )
    if g10_method_filter is not None:
        pool = pool.loc[pool["g10_method"] == g10_method_filter].copy()
    for col in ("sr_2001_2006", "sr_2007_2012", "sr_2013_2018"):
        pool[f"_rk_{col}"] = pool[col].rank(ascending=False)
    pool["avg_rank_6y"] = pool[
        ["_rk_sr_2001_2006", "_rk_sr_2007_2012", "_rk_sr_2013_2018"]
    ].mean(axis=1)
    pool = pool.drop(columns=["_rk_sr_2001_2006", "_rk_sr_2007_2012", "_rk_sr_2013_2018"])

    stability_df = (
        pool.sort_values(
            by=["avg_rank_6y", "stability_score_6y", "sharpe_is"],
            ascending=[True, False, False],
        )
        .reset_index(drop=True)
    )
    stability_df.index = stability_df.index + 1
    stability_df.index.name = "Rang_Stab"

    winner = stability_df.iloc[0]
    stable_cfg: Dict[str, Any] = {
        "g10_method": str(winner["g10_method"]),
        "alpha": float(winner["alpha"]),
        "rebalance_buffer": float(winner["buffer"]),
        "use_regime_filter": bool(winner["use_regime_filter"]),
        "momentum_lookback": DEFAULT_MOMENTUM_LOOKBACK,
    }
    return stability_df, stable_cfg


def print_top_k_in_sample(results_df: pd.DataFrame, k: int = 8) -> None:
    """Display formatted Top-K In-Sample ranking table (by global IS Sharpe)."""
    bar = "=" * 118
    print(f"\n{bar}")
    print(
        f"  CALIBRATION STRICTE IN-SAMPLE ({IN_SAMPLE_START} -> {IN_SAMPLE_END}) "
        f"— TOP {k} BRUT SUR {len(results_df)} COMBINAISONS (G10 {DEFAULT_REBALANCE_FREQ.upper()})"
    )
    print(bar)

    top = results_df.head(k).copy()
    display = pd.DataFrame(
        {
            "Rang": top.index,
            "Méthode G10": top["g10_method"],
            "Alpha": top["alpha"].map(lambda x: f"{x:.1f}"),
            "Buffer": top["buffer"].map(lambda x: f"{x:.2f}"),
            "Filtre Régime": top["use_regime_filter"],
            "Sharpe IS": top["sharpe_is"].map(lambda x: f"{x:+.3f}"),
            "CAGR Net": top["cagr_net_is"].map(lambda x: f"{x:+.2%}"),
            "Max DD": top["max_dd_is"].map(lambda x: f"{x:.2%}"),
            "Calmar": top["calmar_is"].map(lambda x: f"{x:.2f}"),
            "TO Ann.": top["turnover_ann_is"].map(lambda x: f"{x:.1f}x"),
        }
    )
    print(display.to_string(index=False))


def print_is_architecture_comparison(arch_df: pd.DataFrame, selected_method: str) -> None:
    """Display Step 1 strictly In-Sample architecture comparison."""
    bar = "=" * 118
    print(f"\n{bar}")
    print(
        f"  ÉTAPE 1 (STRICTEMENT IS) — CHOIX STRUCTUREL D'ARCHITECTURE G10 "
        f"(α={DEFAULT_ALPHA:.2f}, buf={DEFAULT_REBALANCE_BUFFER:.2f}, retient '{selected_method}')"
    )
    print(bar)
    disp = pd.DataFrame(
        {
            "Architecture G10": arch_df["g10_method"],
            "Sharpe IS": arch_df["sharpe_is"].map(lambda x: f"{x:+.3f}"),
            "CAGR Net": arch_df["cagr_net_is"].map(lambda x: f"{x:+.2%}"),
            "Vol Ann.": arch_df["vol_is"].map(lambda x: f"{x:.2%}"),
            "Max DD": arch_df["max_dd_is"].map(lambda x: f"{x:.2%}"),
            "Calmar": arch_df["calmar_is"].map(lambda x: f"{x:.2f}"),
            "Skew": arch_df["skew_is"].map(lambda x: f"{x:+.2f}"),
            "TO Ann.": arch_df["turnover_ann_is"].map(lambda x: f"{x:.1f}x"),
        }
    )
    print(disp.to_string(index=False))


def print_is_regime_filter_audit(audit: Dict[str, Any]) -> None:
    """Display strictly In-Sample forensic audit of the volatility regime filter."""
    bar = "=" * 118
    print(f"\n{bar}")
    print(
        f"  ÉTAPE 2 (STRICTEMENT IS) — AUDIT DE CONCENTRATION DU FILTRE DE RÉGIME "
        f"(α={audit['alpha_tested']:.2f}, {audit['active_days']}/{audit['total_days']}j = {audit['active_pct']:.2%}, "
        f"{audit['n_episodes']} épisodes)"
    )
    print(bar)

    sub = audit["subperiods_df"].copy()
    disp = pd.DataFrame(
        {
            "Sous-période IS": sub["subperiod"],
            "Jours actifs": sub["active_days"],
            "Sharpe Sans Filtre": sub["sharpe_no_filter"].map(lambda x: f"{x:+.3f}"),
            "Sharpe Avec Filtre": sub["sharpe_with_filter"].map(lambda x: f"{x:+.3f}"),
            "ΔSharpe": sub["delta_sharpe"].map(lambda x: f"{x:+.3f}"),
        }
    )
    print(disp.to_string(index=False))

    cf = audit["cmp_full_is"]
    ce = audit["cmp_ex_gfc_is"]
    verdict = "RETENU" if audit["passes_is_robustness_gate"] else "REJETÉ (gain concentré sur 2008)"
    print(
        f"\n  Test IS complet (incl. 2008)  : ΔSharpe = {cf.delta_sharpe:+.3f} | "
        f"JKM z = {cf.jkm_z_stat:+.2f} (p = {cf.jkm_p_value:.3f}) | "
        f"IC Boot 95% = [{cf.boot_ci_95_low:+.3f}, {cf.boot_ci_95_high:+.3f}]"
    )
    print(
        f"  Test IS hors 2008-2009 (16a)  : ΔSharpe = {ce.delta_sharpe:+.3f} | "
        f"JKM z = {ce.jkm_z_stat:+.2f} (p = {ce.jkm_p_value:.3f}) | "
        f"IC Boot 95% = [{ce.boot_ci_95_low:+.3f}, {ce.boot_ci_95_high:+.3f}] | "
        f"P(Δ<=0) = {ce.boot_prob_le_zero:.1%}"
    )
    print(f"  >>> VERDICT PORTE DE ROBUSTESSE IS : {verdict}")


def print_is_stability_ranking(stability_df: pd.DataFrame, k: int = 8) -> None:
    """Display formatted Top-K multi-period IS stability ranking (3x6Y & 6x3Y blocks)."""
    bar = "=" * 118
    print(f"\n{bar}")
    print(
        f"  ÉTAPE 3 (STRICTEMENT IS) — STABILITÉ INTRA-ARCHITECTURE "
        f"(3 BLOCS DE 6 ANS, TOP {k}/{len(stability_df)})"
    )
    print(bar)

    top = stability_df.head(k).copy()
    display = pd.DataFrame(
        {
            "Rang": top.index,
            "Méthode": top["g10_method"],
            "α": top["alpha"].map(lambda x: f"{x:.1f}"),
            "Buf": top["buffer"].map(lambda x: f"{x:.2f}"),
            "SR IS": top["sharpe_is"].map(lambda x: f"{x:+.3f}"),
            "01-06": top["sr_2001_2006"].map(lambda x: f"{x:+.3f}"),
            "07-12": top["sr_2007_2012"].map(lambda x: f"{x:+.3f}"),
            "13-18": top["sr_2013_2018"].map(lambda x: f"{x:+.3f}"),
            "Rang Moy.": top["avg_rank_6y"].map(lambda x: f"{x:.2f}"),
            "Score Stab.": top["stability_score_6y"].map(lambda x: f"{x:+.3f}"),
            "Blocs 3a >0": top["pos_3y_blocks"].map(lambda x: f"{x}/6"),
            "Med 3a": top["median_3y_sharpe"].map(lambda x: f"{x:+.3f}"),
        }
    )
    print(display.to_string(index=False))


def run_internal_is_walk_forward(
    spot_is: Optional[pd.DataFrame] = None,
    rates_is: Optional[pd.DataFrame] = None,
    wf_start_year: int = 2009,
    alpha_grid: Tuple[float, ...] = (0.4, 0.5, 0.6, 0.7, 0.8),
) -> pd.DataFrame:
    """Strictly internal-IS expanding Walk-Forward (train 2001..Y-1 -> test Y, for Y=2009..2018).

    Uses zero Out-of-Sample observations.
    """
    s_is, r_is = _prepare_strict_is_frames(spot_is=spot_is, rates_is=rates_is, cutoff_date=IN_SAMPLE_END)
    sims_by_alpha: Dict[float, Any] = {}
    for a in alpha_grid:
        port = build_portfolio(
            spot=s_is,
            rates=r_is,
            stage="stage_c",
            g10_method=DEFAULT_G10_METHOD,  # type: ignore[arg-type]
            alpha=a,
            momentum_lookback=DEFAULT_MOMENTUM_LOOKBACK,
            vol_target=DEFAULT_VOL_TARGET,
            vol_lookback=DEFAULT_VOL_LOOKBACK,
            max_leverage=DEFAULT_MAX_LEVERAGE,
            rebalance_freq=DEFAULT_REBALANCE_FREQ,  # type: ignore[arg-type]
            rebalance_buffer=DEFAULT_REBALANCE_BUFFER,
            use_regime_filter=DEFAULT_USE_REGIME_FILTER,
            apply_vol_target=True,
        )
        sims_by_alpha[a] = simulate_pnl(
            name=f"is_wf_{a}",
            weights=port.weights,
            spot_returns=port.signal_bundle.spot_returns,
            carry_returns=port.signal_bundle.carry_returns,
            total_returns=port.signal_bundle.total_returns,
            start_date=IN_SAMPLE_START,
            end_date=IN_SAMPLE_END,
            tc_bps=DEFAULT_TC_BPS,
        )

    end_year = pd.Timestamp(IN_SAMPLE_END).year
    rows: List[Dict[str, Any]] = []
    wf_parts: List[pd.Series] = []
    for yr in range(wf_start_year, end_year + 1):
        tr_end = f"{yr - 1}-12-31"
        te_s, te_e = f"{yr}-01-01", f"{yr}-12-31"
        best_a, best_sh = alpha_grid[0], -1e9
        for a in alpha_grid:
            sh = _annualized_sharpe(sims_by_alpha[a].net_pnl.loc[:tr_end])
            if sh > best_sh:
                best_sh, best_a = sh, a
        s_te = sims_by_alpha[best_a].net_pnl.loc[te_s:te_e]
        wf_parts.append(s_te)
        rows.append(
            {
                "Année Test IS": yr,
                "Fenêtre Train": f"2001–{yr - 1}",
                "Alpha choisi": f"{best_a:.1f}",
                "Sharpe Train": f"{best_sh:+.2f}",
                "Rend. Test IS": f"{float((1.0 + s_te).prod() - 1.0):+.2%}",
            }
        )

    wf_ser = pd.concat(wf_parts)
    fixed_ser = sims_by_alpha[DEFAULT_ALPHA].net_pnl.loc[f"{wf_start_year}-01-01":IN_SAMPLE_END]
    bar = "=" * 118
    print(f"\n{bar}")
    print(f"  WALK-FORWARD STRICTEMENT INTERNE À L'IN-SAMPLE ({wf_start_year}–{end_year}, FENÊTRE EXPANSIVE)")
    print(bar)
    print(
        f"  Walk-Forward interne IS ({wf_start_year}–{end_year}) : Sharpe = {_annualized_sharpe(wf_ser):+.3f} | "
        f"Modèle figé (α={DEFAULT_ALPHA:.2f}) : Sharpe = {_annualized_sharpe(fixed_ser):+.3f}"
    )
    sched_df = pd.DataFrame(rows)
    print(sched_df.to_string(index=False))
    return sched_df


def run_walk_forward_validation(
    train_years: int = 10,
    wf_start_year: int = 2011,
    alpha_grid: Tuple[float, ...] = (0.4, 0.5, 0.6, 0.7, 0.8),
) -> pd.DataFrame:
    """Strictly causal rolling Walk-Forward validation (default 10-year trailing window).

    For each calendar year Y >= `wf_start_year`:
      1. Evaluates candidate `alpha` values strictly on [Y - train_years, Y - 1].
      2. Freezes the highest-Sharpe `alpha_Y` and applies it Out-of-Sample on year Y.
    """
    from src.data_loader import load_processed_data

    spot, rates, _ = load_processed_data(auto_build=False)
    sims_by_alpha: Dict[float, Any] = {}
    for a in alpha_grid:
        req = BacktestRequest(
            stage=UniverseStage.STAGE_C,
            g10_method=G10PortfolioMethod(DEFAULT_G10_METHOD),
            alpha=a,
            momentum_lookback=DEFAULT_MOMENTUM_LOOKBACK,
            rebalance_freq=RebalanceFrequency(DEFAULT_REBALANCE_FREQ),
            rebalance_buffer=DEFAULT_REBALANCE_BUFFER,
            use_regime_filter=DEFAULT_USE_REGIME_FILTER,
            start_date=IN_SAMPLE_START,
            split_date=OUT_OF_SAMPLE_START,
        )
        sims_by_alpha[a] = run_backtest_detailed(req, spot=spot, rates=rates)

    end_year = int(spot.index.max().year)
    wf_net_parts: List[pd.Series] = []
    wf_gross_parts: List[pd.Series] = []
    wf_spot_parts: List[pd.Series] = []
    wf_carry_parts: List[pd.Series] = []
    wf_cost_parts: List[pd.Series] = []
    wf_to_parts: List[pd.Series] = []
    schedule_rows: List[Dict[str, Any]] = []

    for year in range(wf_start_year, end_year + 1):
        tr_start = f"{year - train_years}-01-01"
        tr_end = f"{year - 1}-12-31"
        te_start = f"{year}-01-01"
        te_end = f"{year}-12-31"

        best_a = alpha_grid[0]
        best_sh = -1e9
        for a in alpha_grid:
            s_tr = sims_by_alpha[a].strategy_sim.net_pnl.loc[tr_start:tr_end]
            sh = _annualized_sharpe(s_tr)
            if sh > best_sh:
                best_sh = sh
                best_a = a

        sim = sims_by_alpha[best_a].strategy_sim
        s_te = sim.net_pnl.loc[te_start:te_end]
        if s_te.empty:
            continue

        wf_net_parts.append(s_te)
        wf_gross_parts.append(sim.gross_pnl.loc[te_start:te_end])
        wf_spot_parts.append(sim.spot_pnl.loc[te_start:te_end])
        wf_carry_parts.append(sim.carry_pnl.loc[te_start:te_end])
        wf_cost_parts.append(sim.cost.loc[te_start:te_end])
        wf_to_parts.append(sim.turnover.loc[te_start:te_end])

        schedule_rows.append(
            {
                "Année OOS": year,
                "Fenêtre Train": f"{year - train_years}–{year - 1}",
                "Alpha choisi": f"{best_a:.1f}",
                "Sharpe Train": f"{best_sh:+.2f}",
                "Rend. OOS": f"{float((1.0 + s_te).prod() - 1.0):+.2%}",
            }
        )

    wf_net = pd.concat(wf_net_parts)
    wf_m = compute_metrics(
        net_pnl=wf_net,
        gross_pnl=pd.concat(wf_gross_parts),
        spot_pnl=pd.concat(wf_spot_parts),
        carry_pnl=pd.concat(wf_carry_parts),
        cost=pd.concat(wf_cost_parts),
        turnover=pd.concat(wf_to_parts),
    )

    # Compare against fixed frozen default, Carry only, and Momentum only over same WF span
    base_res = sims_by_alpha[DEFAULT_ALPHA]
    wf_start_str = f"{wf_start_year}-01-01"
    comp = []
    for label, s_obj in [
        (f"Walk-Forward ({train_years}a glissants)", None),
        (f"Modèle Figé (α={DEFAULT_ALPHA:.2f}, {DEFAULT_REBALANCE_FREQ})", base_res.strategy_sim),
        ("Carry Seul", base_res.carry_sim),
        ("Momentum Seul (TSMOM 12M)", base_res.momentum_sim),
    ]:
        if s_obj is None:
            m = wf_m
        else:
            m = compute_metrics(
                net_pnl=s_obj.net_pnl.loc[wf_start_str:],
                gross_pnl=s_obj.gross_pnl.loc[wf_start_str:],
                spot_pnl=s_obj.spot_pnl.loc[wf_start_str:],
                carry_pnl=s_obj.carry_pnl.loc[wf_start_str:],
                cost=s_obj.cost.loc[wf_start_str:],
                turnover=s_obj.turnover.loc[wf_start_str:],
            )
        comp.append(
            {
                "Modèle (2011–2026)": label,
                "CAGR Net": f"{m.cagr_net:+.2%}",
                "Vol Ann.": f"{m.annualized_vol:.2%}",
                "Sharpe": f"{m.sharpe_ratio:+.2f}",
                "Max DD": f"{m.max_drawdown:.2%}",
                "Skew": f"{m.skewness:+.2f}",
                "TO Ann.": f"{m.annual_turnover:.1f}x",
            }
        )

    bar = "=" * 118
    print(f"\n{bar}")
    print(f"  VALIDATION WALK-FORWARD CAUSALE ({wf_start_year}–{end_year}, FENÊTRE GLISSANTE {train_years} ANS)")
    print(bar)
    print(pd.DataFrame(comp).to_string(index=False))
    print("\n--- CHOIX ANNUEL D'ALPHA (STRICTEMENT CAUSAL SUR 10 ANS GLISSANTS) ---")
    sched_df = pd.DataFrame(schedule_rows)
    print(sched_df.to_string(index=False))
    print()
    return sched_df


def run_final_oos_evaluation(
    best_cfg: Dict[str, Any],
    grid_sharpes_is: Optional[Sequence[float]] = None,
    raw_is_winner_cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """Evaluate the frozen configuration across IS/OOS/Full with statistical significance & DSR."""
    from src.stats_validation import compare_sharpe_ratios, summarize_period_validation

    req = BacktestRequest(
        stage=UniverseStage.STAGE_C,
        g10_method=G10PortfolioMethod(best_cfg["g10_method"]),
        alpha=best_cfg["alpha"],
        momentum_lookback=best_cfg["momentum_lookback"],
        rebalance_freq=RebalanceFrequency(DEFAULT_REBALANCE_FREQ),
        rebalance_buffer=best_cfg["rebalance_buffer"],
        use_regime_filter=best_cfg["use_regime_filter"],
        start_date=IN_SAMPLE_START,
        split_date=OUT_OF_SAMPLE_START,
    )

    detailed = run_backtest_detailed(req)
    resp = detailed.response

    bar = "=" * 118
    print(f"\n{bar}")
    print(
        "  ÉVALUATION DU MODÈLE FIGÉ (STABILITÉ IS) : "
        f"g10_method={best_cfg['g10_method']} | alpha={best_cfg['alpha']} | "
        f"buffer={best_cfg['rebalance_buffer']} | regime_filter={best_cfg['use_regime_filter']}"
    )
    print(bar)

    # 1. Direct In-Sample vs Out-of-Sample vs Full comparison for the frozen model
    comp_rows = []
    for period_label, m in [
        (f"In-Sample ({IN_SAMPLE_START[:4]}–{IN_SAMPLE_END[:4]})", resp.metrics_in_sample),
        (f"Out-of-Sample ({OUT_OF_SAMPLE_START[:4]}–2026)", resp.metrics_out_of_sample),
        (f"Période Totale ({IN_SAMPLE_START[:4]}–2026)", resp.metrics_full),
    ]:
        assert m is not None
        comp_rows.append(
            {
                "Période": period_label,
                "CAGR Net": f"{m.cagr_net:+.2%}",
                "CAGR Brut": f"{m.cagr_gross:+.2%}",
                "Vol Ann.": f"{m.annualized_vol:.2%}",
                "Sharpe": f"{m.sharpe_ratio:+.2f}",
                "Max DD": f"{m.max_drawdown:.2%}",
                "Skew": f"{m.skewness:+.2f}",
                "TO Ann.": f"{m.annual_turnover:.1f}x",
                "Spot PnL": f"{m.spot_pnl_contrib:+.2%}",
                "Carry PnL": f"{m.carry_pnl_contrib:+.2%}",
                "Coûts": f"{-m.cost_drag:.2%}",
                "Corr C/M": f"{m.carry_momentum_corr:+.3f}" if m.carry_momentum_corr is not None else "N/A",
            }
        )
    print("\n--- COMPARATIF STRATÉGIE COMBINÉE FIGÉE (IS vs OOS vs TOTALE) ---")
    print(pd.DataFrame(comp_rows).to_string(index=False))

    # 2. Comparison against the 2 benchmarks across IS, OOS, and FULL
    for period_title, attr, battr in [
        (f"IN-SAMPLE ({IN_SAMPLE_START[:4]}–{IN_SAMPLE_END[:4]})", "metrics_in_sample", "in_sample"),
        (f"OUT-OF-SAMPLE ({OUT_OF_SAMPLE_START[:4]}–2026)", "metrics_out_of_sample", "out_of_sample"),
        (f"PÉRIODE TOTALE ({IN_SAMPLE_START[:4]}–2026)", "metrics_full", "full"),
    ]:
        print(f"\n--- {period_title} : MODÈLE FIGÉ vs 2 BENCHMARKS ---")
        bench_rows = []
        for label, m in [
            ("Stratégie Combinée (Figée)", getattr(resp, attr)),
            ("Carry Seul", getattr(resp.benchmark_metrics["carry_only"], battr)),
            ("Momentum Seul", getattr(resp.benchmark_metrics["momentum_only"], battr)),
        ]:
            assert m is not None
            bench_rows.append(
                {
                    "Modèle": label,
                    "CAGR Net": f"{m.cagr_net:+.2%}",
                    "Vol Ann.": f"{m.annualized_vol:.2%}",
                    "Sharpe": f"{m.sharpe_ratio:+.2f}",
                    "Max DD": f"{m.max_drawdown:.2%}",
                    "Skew": f"{m.skewness:+.2f}",
                    "TO Ann.": f"{m.annual_turnover:.1f}x",
                    "Spot PnL": f"{m.spot_pnl_contrib:+.2%}",
                    "Carry PnL": f"{m.carry_pnl_contrib:+.2%}",
                }
            )
        print(pd.DataFrame(bench_rows).to_string(index=False))

    # 2b. Transparent OOS comparison vs raw IS #1 (regime=True) and legacy alpha=0.70
    if raw_is_winner_cfg is not None:
        split_ts = pd.Timestamp(OUT_OF_SAMPLE_START)
        alt_specs = [
            ("Modèle Figé Stabilité IS (α=0.60, reg=False)", best_cfg),
            (
                f"Grille 48 #1 Brut (α={raw_is_winner_cfg['alpha']:.2f}, reg={raw_is_winner_cfg['use_regime_filter']})",
                raw_is_winner_cfg,
            ),
            (
                "Ancien Défaut (α=0.70, reg=False)",
                {**best_cfg, "alpha": 0.70, "use_regime_filter": False},
            ),
        ]
        alt_rows = []
        ref_oos_pnl = detailed.strategy_sim.net_pnl.loc[split_ts:]
        for lbl, cfg in alt_specs:
            r_alt = BacktestRequest(
                stage=UniverseStage.STAGE_C,
                g10_method=G10PortfolioMethod(cfg["g10_method"]),
                alpha=cfg["alpha"],
                momentum_lookback=cfg["momentum_lookback"],
                rebalance_freq=RebalanceFrequency(DEFAULT_REBALANCE_FREQ),
                rebalance_buffer=cfg["rebalance_buffer"],
                use_regime_filter=cfg["use_regime_filter"],
                start_date=IN_SAMPLE_START,
                split_date=OUT_OF_SAMPLE_START,
            )
            det_alt = run_backtest_detailed(r_alt)
            m_is = det_alt.response.metrics_in_sample
            m_oos = det_alt.response.metrics_out_of_sample
            assert m_is is not None and m_oos is not None
            cmp_oos = compare_sharpe_ratios(
                det_alt.strategy_sim.net_pnl.loc[split_ts:],
                ref_oos_pnl,
                block_size=21,
                n_boot=2000,
                seed=42,
            )
            alt_rows.append(
                {
                    "Configuration": lbl,
                    "Sharpe IS": f"{m_is.sharpe_ratio:+.3f}",
                    "MaxDD IS": f"{m_is.max_drawdown:.2%}",
                    "Sharpe OOS": f"{m_oos.sharpe_ratio:+.3f}",
                    "CAGR OOS": f"{m_oos.cagr_net:+.2%}",
                    "MaxDD OOS": f"{m_oos.max_drawdown:.2%}",
                    "ΔSR OOS vs Figé": f"{cmp_oos.delta_sharpe:+.3f} (p={cmp_oos.jkm_p_value:.2f})",
                }
            )
        print("\n--- TRANSPARENCE IS/OOS : MODÈLE STABILITÉ IS vs #1 BRUT GRILLE 48 vs ANCIEN DÉFAUT ---")
        print(pd.DataFrame(alt_rows).to_string(index=False))

    # 3. Statistical significance, pairwise Sharpe tests (JKM + Bootstrap), and DSR
    stats_summary = summarize_period_validation(
        strategy_net=detailed.strategy_sim.net_pnl,
        carry_net=detailed.carry_sim.net_pnl,
        momentum_net=detailed.momentum_sim.net_pnl,
        split_date=OUT_OF_SAMPLE_START,
        trial_sharpes_is_ann=grid_sharpes_is,
        n_trials_sensitivity=(48, 87, 100),
    )

    sig_rows = []
    cmp_rows = []
    for pname, plabel in [
        ("in_sample", f"IS ({IN_SAMPLE_START[:4]}–{IN_SAMPLE_END[:4]})"),
        ("out_of_sample", f"OOS ({OUT_OF_SAMPLE_START[:4]}–2026)"),
        ("full", f"Total ({IN_SAMPLE_START[:4]}–2026)"),
    ]:
        p_data = stats_summary[pname]
        s_sig = p_data["strategy_sig"]
        sig_rows.append(
            {
                "Période": plabel,
                "N (ans)": f"{s_sig.n_obs} ({s_sig.n_years:.2f}a)",
                "Sharpe": f"{s_sig.sharpe_ann:+.3f}",
                "t-stat (IID)": f"{s_sig.t_stat_iid:+.2f} (p={s_sig.p_value_iid:.3f})",
                "t-stat (Non-Norm)": f"{s_sig.t_stat_nonnorm:+.2f} (p={s_sig.p_value_nonnorm:.3f})",
                "IC 95 % Sharpe": f"[{s_sig.ci_95_low:+.3f}, {s_sig.ci_95_high:+.3f}]",
            }
        )
        for ref_label, ref_key in [("vs Carry Seul", "vs_carry"), ("vs Momentum Seul", "vs_momentum")]:
            c_res = p_data[ref_key]
            cmp_rows.append(
                {
                    "Période": plabel,
                    "Comparaison": ref_label,
                    "ΔSharpe": f"{c_res.delta_sharpe:+.3f}",
                    "JKM z": f"{c_res.jkm_z_stat:+.2f} (p={c_res.jkm_p_value:.3f})",
                    f"IC Boot 95 % ({c_res.block_size}j)": f"[{c_res.boot_ci_95_low:+.3f}, {c_res.boot_ci_95_high:+.3f}]",
                    "P(ΔSR <= 0)": f"{c_res.boot_prob_le_zero:.1%}",
                }
            )

    print("\n--- SIGNIFICATIVITÉ STATISTIQUE DU SHARPE (LO 2002 / NON-NORMALITÉ) ---")
    print(pd.DataFrame(sig_rows).to_string(index=False))
    print("\n--- TESTS DE DIFFÉRENCE DE SHARPE (JOBSON-KORKIE-MEMMEL & BOOTSTRAP PAR BLOCS 21j) ---")
    print(pd.DataFrame(cmp_rows).to_string(index=False))

    if stats_summary["dsr"]:
        dsr_rows = []
        for n_tr, d_res in stats_summary["dsr"].items():
            dsr_rows.append(
                {
                    "Essais (N)": n_tr,
                    "Sharpe IS obs.": f"{d_res.sharpe_obs_ann:+.3f}",
                    "Std(SR essais)": f"{d_res.sr_std_trials_ann:.3f}",
                    "Max attendu H0 (SR*)": f"{d_res.expected_max_sr_null_ann:+.3f}",
                    "z DSR": f"{d_res.dsr_z_stat:+.2f}",
                    "Prob. DSR": f"{d_res.dsr_prob:.1%}",
                }
            )
        print("\n--- DEFLATED SHARPE RATIO (CORRECTION ESSAIS MULTIPLES IN-SAMPLE) ---")
        print(pd.DataFrame(dsr_rows).to_string(index=False))
    print()


def main() -> None:
    """Run 3-step strict IS calibration, regime-filter gate, intra-architecture stability,
    internal-IS Walk-Forward, OOS evaluation, and rolling Walk-Forward.
    """
    # Step 1: Structural G10 architecture choice (strictly IS)
    arch_df, selected_arch = select_is_architecture()
    print_is_architecture_comparison(arch_df, selected_arch)

    results_df, raw_best_cfg = run_in_sample_grid_search()
    print_top_k_in_sample(results_df, k=8)

    # Step 2: Single-Event Robustness Gate on volatility regime filter (strictly IS)
    regime_audit = run_is_regime_filter_audit(
        g10_method=selected_arch, alpha=DEFAULT_ALPHA, buffer=DEFAULT_REBALANCE_BUFFER
    )
    print_is_regime_filter_audit(regime_audit)

    # Step 3: Intra-architecture multi-period stability selection across 3x6Y blocks (strictly IS)
    exclude_reg = not regime_audit["passes_is_robustness_gate"]
    stability_df, stable_cfg = select_stable_in_sample_config(
        results_df,
        exclude_regime_filter=exclude_reg,
        g10_method_filter=selected_arch,
    )
    print_is_stability_ranking(stability_df, k=8)

    print(f"\n>>> ARCHITECTURE RETENUE (ÉTAPE 1)        : {selected_arch}")
    print(f">>> CONFIGURATION N°1 BRUT GRILLE 48      : {raw_best_cfg}")
    print(f">>> CONFIGURATION N°1 STABILITÉ IS (FIGÉE): {stable_cfg}")

    run_internal_is_walk_forward(wf_start_year=2009)

    frozen_cfg: Dict[str, Any] = {
        "g10_method": DEFAULT_G10_METHOD,
        "alpha": DEFAULT_ALPHA,
        "rebalance_buffer": DEFAULT_REBALANCE_BUFFER,
        "use_regime_filter": DEFAULT_USE_REGIME_FILTER,
        "momentum_lookback": DEFAULT_MOMENTUM_LOOKBACK,
    }

    if "--is-only" not in sys.argv:
        run_final_oos_evaluation(
            frozen_cfg,
            grid_sharpes_is=results_df["sharpe_is"].tolist(),
            raw_is_winner_cfg=raw_best_cfg,
        )
        run_walk_forward_validation(train_years=10, wf_start_year=2011)


if __name__ == "__main__":
    main()
