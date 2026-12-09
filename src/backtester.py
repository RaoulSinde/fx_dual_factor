"""Backtesting engine with strict execution lag (.shift(1)), PnL decomposition,
transaction costs, benchmarks, and In-Sample / Out-of-Sample metrics.

Strict anti-look-ahead contract:
- Portfolio weights decided at close of day `t` are shifted forward by 1 day
  before multiplying by day `t+1` returns:
      executed_weights = weights.shift(1)
      gross_pnl = (executed_weights * total_returns).sum(axis=1)
- Transaction costs are charged on daily one-way notional turnover:
      turnover = executed_weights.diff().abs().sum(axis=1)
      net_pnl = gross_pnl - (tc_bps / 10_000) * turnover
- Systematic computation of 3 curves:
      1. Combined Strategy (Carry + Momentum)
      2. Carry Only (alpha = 1.0)
      3. Momentum Only (alpha = 0.0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_EWMA_LAMBDA,
    DEFAULT_MAX_LEVERAGE,
    DEFAULT_TC_BPS,
    DEFAULT_VOL_LOOKBACK,
    DEFAULT_VOL_TARGET,
    G10_CURRENCIES,
    IN_SAMPLE_END,
    IN_SAMPLE_START,
    TRADING_DAYS_PER_YEAR,
)
from src.data_loader import load_processed_data
from src.portfolio import (
    PortfolioResult,
    apply_rebalancing,
    build_portfolio,
    compute_volatility_regime,
    fast_vol_target_from_tensors,
    precompute_covariance_tensors,
    compute_raw_weights,
)
from src.schemas import (
    BacktestRequest,
    BacktestResponse,
    CrisisWindowPerformance,
    CurrencyWeightSnapshot,
    DeflatedSharpeSummary,
    EquityCurvePoint,
    EwmaAblationPeriod,
    FactorCorrelation,
    PerformanceMetrics,
    PeriodMetricsBundle,
    PeriodStatisticalValidation,
    PeriodTailRiskBundle,
    SharpeDifferenceSummary,
    SharpeSignificanceSummary,
    StatisticalValidationBundle,
    TailRiskSummary,
    TopDrawdownEpisode,
    VixRegimeRow,
)
from src.signals import (
    compute_annualization_params,
    compute_g10_symmetric_carry_sleeve,
    compute_multi_horizon_tsmom_signal,
    compute_raw_carry_signal,
    compute_raw_momentum_signal,
    compute_rolling_annualized_vol,
    compute_total_daily_returns,
    cross_sectional_zscore,
)
from src.stats_validation import summarize_period_validation
from src.tail_risk import (
    HISTORICAL_CRISIS_WINDOWS,
    compute_tail_risk_metrics,
    compute_vix_regime_breakdown,
    evaluate_crisis_windows,
    extract_top_drawdowns,
)


@dataclass(frozen=True)
class CurveSimulation:
    """Daily simulation time series for a single strategy or benchmark."""

    name: str
    weights: pd.DataFrame
    executed_weights: pd.DataFrame
    spot_pnl: pd.Series
    carry_pnl: pd.Series
    gross_pnl: pd.Series
    turnover: pd.Series
    cost: pd.Series
    net_pnl: pd.Series
    equity: pd.Series
    drawdown: pd.Series


@dataclass(frozen=True)
class DetailedBacktestResult:
    """Holds both the API-ready Pydantic response and raw pandas objects for analysis/audit."""

    response: BacktestResponse
    portfolio: PortfolioResult
    strategy_sim: CurveSimulation
    carry_sim: CurveSimulation
    momentum_sim: CurveSimulation


def simulate_pnl(
    name: str,
    weights: pd.DataFrame,
    spot_returns: pd.DataFrame,
    carry_returns: pd.DataFrame,
    total_returns: pd.DataFrame,
    start_date: str,
    end_date: Optional[str] = None,
    tc_bps: float = DEFAULT_TC_BPS,
) -> CurveSimulation:
    """Simulate daily net/gross PnL, Spot vs Carry attribution, and transaction costs.

    Enforces mandatory `.shift(1)` on `weights` BEFORE multiplying by daily returns.
    """
    common_idx = weights.index.intersection(total_returns.index).sort_values()
    cols = list(weights.columns)

    w = weights.loc[common_idx, cols]
    r_spot = spot_returns.loc[common_idx, cols]
    r_carry = carry_returns.loc[common_idx, cols]
    r_total = total_returns.loc[common_idx, cols]

    # Mandatory 1-day execution lag: weights decided at close t-1 earn returns on day t
    w_exec = w.shift(1)

    spot_pnl_full = (w_exec * r_spot).sum(axis=1, min_count=1)
    carry_pnl_full = (w_exec * r_carry).sum(axis=1, min_count=1)
    gross_pnl_full = (w_exec * r_total).sum(axis=1, min_count=1)

    # One-way daily notional turnover associated with the position entering day t
    turnover_full = w_exec.diff().abs().sum(axis=1, min_count=1).fillna(0.0)
    cost_full = turnover_full * (float(tc_bps) / 10_000.0)
    net_pnl_full = gross_pnl_full - cost_full

    # Slice to requested evaluation window [start_date, end_date]
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) if end_date is not None else common_idx.max()
    mask = (common_idx >= start_ts) & (common_idx <= end_ts)

    w_eval = w.loc[mask].fillna(0.0)
    w_exec_eval = w_exec.loc[mask].fillna(0.0)
    spot_pnl = spot_pnl_full.loc[mask].fillna(0.0).rename("spot_pnl")
    carry_pnl = carry_pnl_full.loc[mask].fillna(0.0).rename("carry_pnl")
    gross_pnl = gross_pnl_full.loc[mask].fillna(0.0).rename("gross_pnl")
    turnover = turnover_full.loc[mask].fillna(0.0).rename("turnover")
    cost = cost_full.loc[mask].fillna(0.0).rename("cost")
    net_pnl = net_pnl_full.loc[mask].fillna(0.0).rename("net_pnl")

    equity = (1.0 + net_pnl).cumprod().rename("equity")
    running_max = equity.cummax()
    drawdown = ((equity / running_max) - 1.0).rename("drawdown")

    return CurveSimulation(
        name=name,
        weights=w_eval,
        executed_weights=w_exec_eval,
        spot_pnl=spot_pnl,
        carry_pnl=carry_pnl,
        gross_pnl=gross_pnl,
        turnover=turnover,
        cost=cost,
        net_pnl=net_pnl,
        equity=equity,
        drawdown=drawdown,
    )


def _safe_float(val: float, default: float = 0.0) -> float:
    """Convert numpy/pandas scalar to finite Python float."""
    if val is None or not np.isfinite(val):
        return default
    return float(val)


def compute_metrics(
    net_pnl: pd.Series,
    gross_pnl: pd.Series,
    spot_pnl: pd.Series,
    carry_pnl: pd.Series,
    cost: pd.Series,
    turnover: pd.Series,
    carry_factor_net: Optional[pd.Series] = None,
    momentum_factor_net: Optional[pd.Series] = None,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> PerformanceMetrics:
    """Compute standardized quantitative performance metrics for a given return slice."""
    n_days = len(net_pnl)
    if n_days < 2:
        return PerformanceMetrics(
            total_return=0.0,
            cagr_net=0.0,
            cagr_gross=0.0,
            annualized_vol=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown=0.0,
            calmar_ratio=0.0,
            skewness=0.0,
            hit_rate=0.0,
            avg_daily_turnover=0.0,
            annual_turnover=0.0,
            spot_pnl_contrib=0.0,
            carry_pnl_contrib=0.0,
            cost_drag=0.0,
            carry_momentum_corr=None,
        )

    cum_net = float((1.0 + net_pnl).prod())
    cum_gross = float((1.0 + gross_pnl).prod())
    total_return = cum_net - 1.0

    years, obs_per_year = compute_annualization_params(
        net_pnl.index, fallback_trading_days=trading_days
    )
    cagr_net = (cum_net ** (1.0 / years) - 1.0) if cum_net > 0.0 and years > 0.0 else -1.0
    cagr_gross = (cum_gross ** (1.0 / years) - 1.0) if cum_gross > 0.0 and years > 0.0 else -1.0

    daily_mean = float(net_pnl.mean())
    daily_std = float(net_pnl.std(ddof=1))
    sqrt_obs = float(np.sqrt(obs_per_year))
    ann_vol = daily_std * sqrt_obs
    sharpe = (daily_mean / daily_std) * sqrt_obs if daily_std > 1e-12 else 0.0

    downside = np.minimum(net_pnl.to_numpy(dtype=float), 0.0)
    downside_rms = float(np.sqrt(np.mean(downside ** 2)))
    sortino = (daily_mean / downside_rms) * sqrt_obs if downside_rms > 1e-12 else 0.0

    eq = (1.0 + net_pnl).cumprod()
    dd = (eq / eq.cummax()) - 1.0
    max_dd = float(dd.min())
    calmar = cagr_net / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0

    skewness = _safe_float(float(net_pnl.skew()), default=0.0)
    hit_rate = float((net_pnl > 0.0).mean())

    avg_daily_to = float(turnover.mean())
    annual_to = avg_daily_to * float(obs_per_year)

    corr_val: Optional[float] = None
    if carry_factor_net is not None and momentum_factor_net is not None:
        c_slice = carry_factor_net.reindex(net_pnl.index)
        m_slice = momentum_factor_net.reindex(net_pnl.index)
        if c_slice.std(ddof=1) > 1e-12 and m_slice.std(ddof=1) > 1e-12:
            raw_corr = float(c_slice.corr(m_slice))
            corr_val = _safe_float(raw_corr) if np.isfinite(raw_corr) else None

    return PerformanceMetrics(
        total_return=_safe_float(total_return),
        cagr_net=_safe_float(cagr_net),
        cagr_gross=_safe_float(cagr_gross),
        annualized_vol=_safe_float(ann_vol),
        sharpe_ratio=_safe_float(sharpe),
        sortino_ratio=_safe_float(sortino),
        max_drawdown=_safe_float(max_dd),
        calmar_ratio=_safe_float(calmar),
        skewness=_safe_float(skewness),
        hit_rate=_safe_float(hit_rate),
        avg_daily_turnover=_safe_float(avg_daily_to),
        annual_turnover=_safe_float(annual_to),
        spot_pnl_contrib=_safe_float(float(spot_pnl.sum())),
        carry_pnl_contrib=_safe_float(float(carry_pnl.sum())),
        cost_drag=_safe_float(float(cost.sum())),
        carry_momentum_corr=corr_val,
    )


def _compute_period_bundle(
    sim: CurveSimulation,
    split_date: Optional[str],
    carry_factor_net: Optional[pd.Series] = None,
    momentum_factor_net: Optional[pd.Series] = None,
) -> PeriodMetricsBundle:
    """Compute Full, In-Sample (< split_date), and Out-of-Sample (>= split_date) metrics."""
    full_metrics = compute_metrics(
        net_pnl=sim.net_pnl,
        gross_pnl=sim.gross_pnl,
        spot_pnl=sim.spot_pnl,
        carry_pnl=sim.carry_pnl,
        cost=sim.cost,
        turnover=sim.turnover,
        carry_factor_net=carry_factor_net,
        momentum_factor_net=momentum_factor_net,
    )

    is_metrics: Optional[PerformanceMetrics] = None
    oos_metrics: Optional[PerformanceMetrics] = None

    if split_date is not None:
        split_ts = pd.Timestamp(split_date)
        is_mask = sim.net_pnl.index < split_ts
        oos_mask = sim.net_pnl.index >= split_ts

        if int(is_mask.sum()) >= 2:
            is_metrics = compute_metrics(
                net_pnl=sim.net_pnl.loc[is_mask],
                gross_pnl=sim.gross_pnl.loc[is_mask],
                spot_pnl=sim.spot_pnl.loc[is_mask],
                carry_pnl=sim.carry_pnl.loc[is_mask],
                cost=sim.cost.loc[is_mask],
                turnover=sim.turnover.loc[is_mask],
                carry_factor_net=carry_factor_net,
                momentum_factor_net=momentum_factor_net,
            )

        if int(oos_mask.sum()) >= 2:
            oos_metrics = compute_metrics(
                net_pnl=sim.net_pnl.loc[oos_mask],
                gross_pnl=sim.gross_pnl.loc[oos_mask],
                spot_pnl=sim.spot_pnl.loc[oos_mask],
                carry_pnl=sim.carry_pnl.loc[oos_mask],
                cost=sim.cost.loc[oos_mask],
                turnover=sim.turnover.loc[oos_mask],
                carry_factor_net=carry_factor_net,
                momentum_factor_net=momentum_factor_net,
            )

    return PeriodMetricsBundle(
        full=full_metrics,
        in_sample=is_metrics,
        out_of_sample=oos_metrics,
    )


def _to_tail_summary(
    net_pnl: pd.Series,
    carry_factor_net: Optional[pd.Series] = None,
    vix_series: Optional[pd.Series] = None,
) -> Optional[TailRiskSummary]:
    """Convert raw `TailRiskMetrics` dataclass to validated Pydantic `TailRiskSummary`."""
    if len(net_pnl.dropna()) < 5:
        return None
    tm = compute_tail_risk_metrics(
        net_pnl=net_pnl,
        carry_net_pnl=carry_factor_net,
        vix_series=vix_series,
    )
    return TailRiskSummary(
        skewness=_safe_float(tm.skewness),
        excess_kurtosis=_safe_float(tm.excess_kurtosis),
        var_95=_safe_float(tm.var_95),
        var_99=_safe_float(tm.var_99),
        cvar_95=_safe_float(tm.cvar_95),
        cvar_99=_safe_float(tm.cvar_99),
        cf_var_99=_safe_float(tm.cf_var_99),
        cf_to_gauss_ratio=_safe_float(tm.cf_to_gauss_ratio, default=1.0),
        tail_ratio_95=_safe_float(tm.tail_ratio_95, default=1.0),
        worst_1d=_safe_float(tm.worst_1d),
        worst_21d=_safe_float(tm.worst_21d),
        max_drawdown=_safe_float(tm.max_drawdown),
        cdar_95=_safe_float(tm.cdar_95),
        ulcer_index=_safe_float(tm.ulcer_index),
        max_dd_duration_days=int(tm.max_dd_duration_days),
        carry_crash_mean_ret=(
            _safe_float(tm.carry_crash_mean_ret) if tm.carry_crash_mean_ret is not None else None
        ),
        vix_stress_ann_ret=(
            _safe_float(tm.vix_stress_ann_ret) if tm.vix_stress_ann_ret is not None else None
        ),
    )


def _compute_tail_risk_bundle(
    sim: CurveSimulation,
    split_date: Optional[str],
    carry_factor_net: Optional[pd.Series] = None,
    vix_series: Optional[pd.Series] = None,
) -> Optional[PeriodTailRiskBundle]:
    """Compute Full, In-Sample, and Out-of-Sample Tail Risk summaries for a curve."""
    full_tr = _to_tail_summary(sim.net_pnl, carry_factor_net, vix_series)
    if full_tr is None:
        return None

    is_tr: Optional[TailRiskSummary] = None
    oos_tr: Optional[TailRiskSummary] = None
    if split_date is not None:
        split_ts = pd.Timestamp(split_date)
        is_mask = sim.net_pnl.index < split_ts
        oos_mask = sim.net_pnl.index >= split_ts
        if int(is_mask.sum()) >= 5:
            is_tr = _to_tail_summary(sim.net_pnl.loc[is_mask], carry_factor_net, vix_series)
        if int(oos_mask.sum()) >= 5:
            oos_tr = _to_tail_summary(sim.net_pnl.loc[oos_mask], carry_factor_net, vix_series)

    return PeriodTailRiskBundle(full=full_tr, in_sample=is_tr, out_of_sample=oos_tr)


def _compute_is_trial_sharpes_fast(
    spot: pd.DataFrame,
    rates: pd.DataFrame,
    req: BacktestRequest,
) -> List[float]:
    """Fast vectorized evaluation of the 48 IS calibration trials for DSR calculation."""
    cutoff_ts = pd.Timestamp(IN_SAMPLE_END)
    spot_is = spot.loc[:cutoff_ts, G10_CURRENCIES]
    rates_is = rates.loc[:cutoff_ts, ["USD"] + G10_CURRENCIES]
    if len(spot_is.loc[IN_SAMPLE_START:]) < 60:
        return []

    spot_ret, carry_ret, total_ret = compute_total_daily_returns(
        spot=spot_is, rates=rates_is, currencies=G10_CURRENCIES
    )
    vol_ann = compute_rolling_annualized_vol(total_ret, vol_lookback=req.vol_lookback)
    inv_vol = 1.0 / vol_ann
    tensors = precompute_covariance_tensors(
        total_returns=total_ret,
        vol_lookback=req.vol_lookback,
        ewma_lambda=DEFAULT_EWMA_LAMBDA,
    )

    raw_carry = compute_raw_carry_signal(rates_is, G10_CURRENCIES)
    z_carry = cross_sectional_zscore(raw_carry)
    raw_mom = compute_raw_momentum_signal(
        spot=spot_is,
        rates=rates_is,
        currencies=G10_CURRENCIES,
        lookback=req.momentum_lookback,
        use_total_return=True,
    )
    z_mom = cross_sectional_zscore(raw_mom)

    carry_sleeve_vt = fast_vol_target_from_tensors(
        compute_g10_symmetric_carry_sleeve(
            rates=rates_is,
            total_returns=total_ret,
            currencies=G10_CURRENCIES,
            vol_lookback=req.vol_lookback,
        ),
        tensors,
        vol_target=req.vol_target,
        max_leverage=req.max_leverage,
        use_asymmetric_vol=req.use_asymmetric_vol,
    )
    tsmom_sig = compute_multi_horizon_tsmom_signal(
        spot=spot_is,
        rates=rates_is,
        currencies=G10_CURRENCIES,
        total_returns=total_ret,
        lookbacks=(req.momentum_lookback,),
        vol_lookback=req.vol_lookback,
    )
    mom_sleeve_vt = fast_vol_target_from_tensors(
        tsmom_sig * inv_vol,
        tensors,
        vol_target=req.vol_target,
        max_leverage=req.max_leverage,
        use_asymmetric_vol=req.use_asymmetric_vol,
    )

    sharpes: List[float] = []
    for use_reg in (False, True):
        for alpha in (0.4, 0.5, 0.6, 0.7):
            _, _, alpha_series = compute_volatility_regime(
                total_returns=total_ret,
                base_alpha=alpha,
                use_regime_filter=use_reg,
                ratio_threshold=req.regime_vol_ratio_threshold,
                stress_alpha=req.regime_stress_alpha,
            )
            for method in ("risk_parity_dual", "continuous", "top_bottom"):
                if method == "risk_parity_dual":
                    raw_w = carry_sleeve_vt.mul(alpha_series, axis=0) + mom_sleeve_vt.mul(
                        1.0 - alpha_series, axis=0
                    )
                else:
                    comb = z_carry.mul(alpha_series, axis=0) + z_mom.mul(1.0 - alpha_series, axis=0)
                    raw_w = compute_raw_weights(
                        combined_signal=comb,
                        mode="cross_sectional",
                        g10_method=method,  # type: ignore[arg-type]
                    )
                vt_w = fast_vol_target_from_tensors(
                    raw_w,
                    tensors,
                    vol_target=req.vol_target,
                    max_leverage=req.max_leverage,
                    use_asymmetric_vol=req.use_asymmetric_vol,
                )
                for buf in (0.0, 0.05):
                    final_w = apply_rebalancing(
                        vt_w,
                        freq=req.rebalance_freq.value,  # type: ignore[arg-type]
                        buffer=buf,
                        max_leverage=req.max_leverage,
                    )
                    sim = simulate_pnl(
                        name="dsr_trial",
                        weights=final_w,
                        spot_returns=spot_ret,
                        carry_returns=carry_ret,
                        total_returns=total_ret,
                        start_date=IN_SAMPLE_START,
                        end_date=IN_SAMPLE_END,
                        tc_bps=req.transaction_cost_bps,
                    )
                    m = compute_metrics(
                        net_pnl=sim.net_pnl,
                        gross_pnl=sim.gross_pnl,
                        spot_pnl=sim.spot_pnl,
                        carry_pnl=sim.carry_pnl,
                        cost=sim.cost,
                        turnover=sim.turnover,
                    )
                    sharpes.append(float(m.sharpe_ratio))
    return sharpes


def compute_ewma_ablation_summary(
    spot: pd.DataFrame,
    rates: pd.DataFrame,
    vix: Optional[pd.DataFrame] = None,
    request: Optional[BacktestRequest] = None,
    strategy_sim_on: Optional[CurveSimulation] = None,
) -> List[EwmaAblationPeriod]:
    """Compare `use_asymmetric_vol=True` (max EWMA 0.94, 60d) vs `False` (60d only) across IS, OOS, and Full."""
    base_req = request if request is not None else BacktestRequest()
    req_on = base_req.model_copy(update={"use_asymmetric_vol": True})
    req_off = base_req.model_copy(update={"use_asymmetric_vol": False})

    def _simulate_strategy_only(cfg: BacktestRequest) -> CurveSimulation:
        port = build_portfolio(
            spot=spot,
            rates=rates,
            stage=cfg.stage.value,  # type: ignore[arg-type]
            currencies=cfg.currencies,
            g10_method=cfg.g10_method.value,  # type: ignore[arg-type]
            alpha=cfg.alpha,
            momentum_lookback=cfg.momentum_lookback,
            vol_target=cfg.vol_target,
            vol_lookback=cfg.vol_lookback,
            max_leverage=cfg.max_leverage,
            rebalance_freq=cfg.rebalance_freq.value,  # type: ignore[arg-type]
            rebalance_buffer=cfg.rebalance_buffer,
            use_regime_filter=cfg.use_regime_filter,
            regime_vol_ratio_threshold=cfg.regime_vol_ratio_threshold,
            regime_stress_alpha=cfg.regime_stress_alpha,
            apply_vol_target=True,
            use_asymmetric_vol=cfg.use_asymmetric_vol,
        )
        bnd = port.signal_bundle
        return simulate_pnl(
            name="strategy",
            weights=port.weights,
            spot_returns=bnd.spot_returns,
            carry_returns=bnd.carry_returns,
            total_returns=bnd.total_returns,
            start_date=cfg.start_date,
            end_date=cfg.end_date,
            tc_bps=cfg.transaction_cost_bps,
        )

    s_on = strategy_sim_on if strategy_sim_on is not None else _simulate_strategy_only(req_on)
    s_off = _simulate_strategy_only(req_off)

    period_specs: List[Tuple[str, pd.Series]] = []
    if req_on.split_date is not None:
        split_ts = pd.Timestamp(req_on.split_date)
        is_mask = s_on.net_pnl.index < split_ts
        oos_mask = s_on.net_pnl.index >= split_ts
        if int(is_mask.sum()) >= 5:
            period_specs.append(("Calibration (IS)", is_mask))
        if int(oos_mask.sum()) >= 5:
            period_specs.append(("Hors-échantillon (OOS)", oos_mask))
    period_specs.append(("Période Totale", pd.Series(True, index=s_on.net_pnl.index)))

    rows: List[EwmaAblationPeriod] = []
    for label, mask in period_specs:
        m_on = compute_metrics(
            net_pnl=s_on.net_pnl.loc[mask],
            gross_pnl=s_on.gross_pnl.loc[mask],
            spot_pnl=s_on.spot_pnl.loc[mask],
            carry_pnl=s_on.carry_pnl.loc[mask],
            cost=s_on.cost.loc[mask],
            turnover=s_on.turnover.loc[mask],
        )
        m_off = compute_metrics(
            net_pnl=s_off.net_pnl.loc[mask],
            gross_pnl=s_off.gross_pnl.loc[mask],
            spot_pnl=s_off.spot_pnl.loc[mask],
            carry_pnl=s_off.carry_pnl.loc[mask],
            cost=s_off.cost.loc[mask],
            turnover=s_off.turnover.loc[mask],
        )
        tm_on = compute_tail_risk_metrics(s_on.net_pnl.loc[mask])
        tm_off = compute_tail_risk_metrics(s_off.net_pnl.loc[mask])
        d_on = int(tm_on.max_dd_duration_days)
        d_off = int(tm_off.max_dd_duration_days)
        ratio = round(float(d_off) / float(d_on), 4) if d_on > 0 else 1.0
        rows.append(
            EwmaAblationPeriod(
                period=label,
                with_ewma_sharpe=_safe_float(m_on.sharpe_ratio),
                without_ewma_sharpe=_safe_float(m_off.sharpe_ratio),
                with_ewma_cagr=_safe_float(m_on.cagr_net),
                without_ewma_cagr=_safe_float(m_off.cagr_net),
                with_ewma_max_dd=_safe_float(m_on.max_drawdown),
                without_ewma_max_dd=_safe_float(m_off.max_drawdown),
                with_ewma_max_dd_days=d_on,
                without_ewma_max_dd_days=d_off,
                dd_duration_ratio=ratio,
            )
        )
    return rows


def _to_validation_bundle(
    stats_dict: Dict[str, Any],
) -> StatisticalValidationBundle:
    """Convert raw `summarize_period_validation` dict into Pydantic `StatisticalValidationBundle`."""

    def _sig(obj: Any) -> SharpeSignificanceSummary:
        return SharpeSignificanceSummary(
            n_obs=int(obj.n_obs),
            n_years=_safe_float(obj.n_years),
            sharpe_ann=_safe_float(obj.sharpe_ann),
            sharpe_daily=_safe_float(obj.sharpe_daily),
            skewness=_safe_float(obj.skewness),
            excess_kurtosis=_safe_float(obj.excess_kurtosis),
            se_sharpe_iid=_safe_float(obj.se_sharpe_iid),
            se_sharpe_nonnorm=_safe_float(obj.se_sharpe_nonnorm),
            t_stat_iid=_safe_float(obj.t_stat_iid),
            p_value_iid=_safe_float(obj.p_value_iid, 1.0),
            t_stat_nonnorm=_safe_float(obj.t_stat_nonnorm),
            p_value_nonnorm=_safe_float(obj.p_value_nonnorm, 1.0),
            ci_95_low=_safe_float(obj.ci_95_low),
            ci_95_high=_safe_float(obj.ci_95_high),
        )

    def _diff(obj: Any) -> SharpeDifferenceSummary:
        return SharpeDifferenceSummary(
            n_obs=int(obj.n_obs),
            sharpe_a=_safe_float(obj.sharpe_a),
            sharpe_b=_safe_float(obj.sharpe_b),
            delta_sharpe=_safe_float(obj.delta_sharpe),
            corr_ab=_safe_float(obj.corr_ab),
            jkm_z_stat=_safe_float(obj.jkm_z_stat),
            jkm_p_value=_safe_float(obj.jkm_p_value, 1.0),
            boot_ci_95_low=_safe_float(obj.boot_ci_95_low),
            boot_ci_95_high=_safe_float(obj.boot_ci_95_high),
            boot_prob_le_zero=_safe_float(obj.boot_prob_le_zero, 0.5),
            block_size=int(obj.block_size),
            n_boot=int(obj.n_boot),
        )

    def _period(p: Optional[Dict[str, Any]]) -> Optional[PeriodStatisticalValidation]:
        if p is None:
            return None
        return PeriodStatisticalValidation(
            strategy_sig=_sig(p["strategy_sig"]),
            carry_sig=_sig(p["carry_sig"]),
            momentum_sig=_sig(p["momentum_sig"]),
            vs_carry=_diff(p["vs_carry"]),
            vs_momentum=_diff(p["vs_momentum"]),
        )

    dsr_out: Dict[str, DeflatedSharpeSummary] = {}
    for k, d in (stats_dict.get("dsr") or {}).items():
        dsr_out[str(k)] = DeflatedSharpeSummary(
            n_obs=int(d.n_obs),
            n_trials=int(d.n_trials),
            sharpe_obs_ann=_safe_float(d.sharpe_obs_ann),
            expected_max_sr_null_ann=_safe_float(d.expected_max_sr_null_ann),
            sr_std_trials_ann=_safe_float(d.sr_std_trials_ann),
            dsr_z_stat=_safe_float(d.dsr_z_stat),
            dsr_prob=_safe_float(d.dsr_prob),
        )

    return StatisticalValidationBundle(
        in_sample=_period(stats_dict.get("in_sample")),
        out_of_sample=_period(stats_dict.get("out_of_sample")),
        full=_period(stats_dict.get("full")),
        dsr=dsr_out,
    )


def run_backtest_detailed(
    request: Optional[BacktestRequest] = None,
    spot: Optional[pd.DataFrame] = None,
    rates: Optional[pd.DataFrame] = None,
    vix: Optional[pd.DataFrame] = None,
    include_diagnostics: bool = False,
) -> DetailedBacktestResult:
    """Run full backtest (Combined Strategy + Carry Only + Momentum Only)
    and return both the Pydantic `BacktestResponse` and raw simulation DataFrames.
    """
    req = request if request is not None else BacktestRequest()

    if spot is None or rates is None:
        loaded_spot, loaded_rates, loaded_vix = load_processed_data(auto_build=True)
        spot = loaded_spot if spot is None else spot
        rates = loaded_rates if rates is None else rates
        vix = loaded_vix if vix is None else vix

    stage_str = req.stage.value
    g10_method_str = req.g10_method.value
    rebal_str = req.rebalance_freq.value

    # 1. Combined Dual-Factor Strategy
    portfolio = build_portfolio(
        spot=spot,
        rates=rates,
        stage=stage_str,  # type: ignore[arg-type]
        currencies=req.currencies,
        g10_method=g10_method_str,  # type: ignore[arg-type]
        alpha=req.alpha,
        momentum_lookback=req.momentum_lookback,
        vol_target=req.vol_target,
        vol_lookback=req.vol_lookback,
        max_leverage=req.max_leverage,
        rebalance_freq=rebal_str,  # type: ignore[arg-type]
        rebalance_buffer=req.rebalance_buffer,
        use_regime_filter=req.use_regime_filter,
        regime_vol_ratio_threshold=req.regime_vol_ratio_threshold,
        regime_stress_alpha=req.regime_stress_alpha,
        apply_vol_target=True,
        use_asymmetric_vol=req.use_asymmetric_vol,
    )

    ccys = portfolio.currencies
    bundle = portfolio.signal_bundle

    # 2. Benchmark: Carry Only (alpha = 1.0, same risk & rebalance framework)
    carry_portfolio = build_portfolio(
        spot=spot,
        rates=rates,
        stage=stage_str,  # type: ignore[arg-type]
        currencies=ccys,
        g10_method=g10_method_str,  # type: ignore[arg-type]
        alpha=1.0,
        momentum_lookback=req.momentum_lookback,
        vol_target=req.vol_target,
        vol_lookback=req.vol_lookback,
        max_leverage=req.max_leverage,
        rebalance_freq=rebal_str,  # type: ignore[arg-type]
        rebalance_buffer=req.rebalance_buffer,
        use_regime_filter=False,
        apply_vol_target=True,
        use_asymmetric_vol=req.use_asymmetric_vol,
    )

    # 3. Benchmark: Momentum Only (alpha = 0.0, same risk & rebalance framework)
    momentum_portfolio = build_portfolio(
        spot=spot,
        rates=rates,
        stage=stage_str,  # type: ignore[arg-type]
        currencies=ccys,
        g10_method=g10_method_str,  # type: ignore[arg-type]
        alpha=0.0,
        momentum_lookback=req.momentum_lookback,
        vol_target=req.vol_target,
        vol_lookback=req.vol_lookback,
        max_leverage=req.max_leverage,
        rebalance_freq=rebal_str,  # type: ignore[arg-type]
        rebalance_buffer=req.rebalance_buffer,
        use_regime_filter=False,
        apply_vol_target=True,
        use_asymmetric_vol=req.use_asymmetric_vol,
    )

    # Simulate PnL for all 3 curves with mandatory .shift(1)
    common_sim_kwargs = dict(
        spot_returns=bundle.spot_returns,
        carry_returns=bundle.carry_returns,
        total_returns=bundle.total_returns,
        start_date=req.start_date,
        end_date=req.end_date,
        tc_bps=req.transaction_cost_bps,
    )

    strategy_sim = simulate_pnl("strategy", portfolio.weights, **common_sim_kwargs)
    carry_sim = simulate_pnl("carry_only", carry_portfolio.weights, **common_sim_kwargs)
    momentum_sim = simulate_pnl("momentum_only", momentum_portfolio.weights, **common_sim_kwargs)

    # Compute Full / In-Sample / Out-of-Sample metrics for all 3 curves
    strat_bundle = _compute_period_bundle(
        strategy_sim,
        split_date=req.split_date,
        carry_factor_net=carry_sim.net_pnl,
        momentum_factor_net=momentum_sim.net_pnl,
    )
    carry_bundle = _compute_period_bundle(
        carry_sim,
        split_date=req.split_date,
        carry_factor_net=carry_sim.net_pnl,
        momentum_factor_net=momentum_sim.net_pnl,
    )
    mom_bundle = _compute_period_bundle(
        momentum_sim,
        split_date=req.split_date,
        carry_factor_net=carry_sim.net_pnl,
        momentum_factor_net=momentum_sim.net_pnl,
    )

    # Rolling 126-day Carry vs Momentum return correlation
    rolling_corr_series = carry_sim.net_pnl.rolling(window=126, min_periods=60).corr(
        momentum_sim.net_pnl
    )
    factor_correlation = FactorCorrelation(
        full_corr=strat_bundle.full.carry_momentum_corr,
        in_sample_corr=strat_bundle.in_sample.carry_momentum_corr if strat_bundle.in_sample else None,
        out_of_sample_corr=(
            strat_bundle.out_of_sample.carry_momentum_corr if strat_bundle.out_of_sample else None
        ),
        rolling_dates=[dt.strftime("%Y-%m-%d") for dt in rolling_corr_series.index],
        rolling_corr=[
            round(float(v), 4) if np.isfinite(v) else None for v in rolling_corr_series.to_numpy()
        ],
    )

    # Build cumulative attribution & equity curve payload
    eval_idx = strategy_sim.equity.index
    spot_cum = strategy_sim.spot_pnl.cumsum()
    carry_cum = strategy_sim.carry_pnl.cumsum()
    regime_eval = portfolio.regime_active.reindex(eval_idx).fillna(False)
    vol_ratio_eval = portfolio.vol_ratio.reindex(eval_idx)
    lev_eval = portfolio.leverage.reindex(eval_idx)

    eval_dates = eval_idx.strftime("%Y-%m-%d")
    strat_eq_arr = strategy_sim.equity.to_numpy(dtype=float)
    strat_dd_arr = strategy_sim.drawdown.to_numpy(dtype=float)
    carry_eq_arr = carry_sim.equity.to_numpy(dtype=float)
    mom_eq_arr = momentum_sim.equity.to_numpy(dtype=float)
    spot_cum_arr = spot_cum.to_numpy(dtype=float)
    carry_cum_arr = carry_cum.to_numpy(dtype=float)
    regime_arr = regime_eval.to_numpy(dtype=bool)
    vr_arr = vol_ratio_eval.to_numpy(dtype=float)
    lv_arr = lev_eval.to_numpy(dtype=float)

    equity_curve: List[EquityCurvePoint] = [
        EquityCurvePoint(
            date=d_str,
            strategy=round(float(s_eq), 6),
            drawdown=round(float(s_dd), 6),
            carry_only=round(float(c_eq), 6),
            momentum_only=round(float(m_eq), 6),
            spot_cum_pnl=round(float(sp_c), 6),
            carry_cum_pnl=round(float(ca_c), 6),
            regime_active=bool(reg),
            vol_ratio=round(float(vr), 4) if np.isfinite(vr) else None,
            leverage=round(float(lv), 4) if np.isfinite(lv) else None,
        )
        for d_str, s_eq, s_dd, c_eq, m_eq, sp_c, ca_c, reg, vr, lv in zip(
            eval_dates,
            strat_eq_arr,
            strat_dd_arr,
            carry_eq_arr,
            mom_eq_arr,
            spot_cum_arr,
            carry_cum_arr,
            regime_arr,
            vr_arr,
            lv_arr,
        )
    ]

    # Latest portfolio weights & weekly sampled weights history (for frontend visualization)
    latest_row = strategy_sim.weights.iloc[-1]
    latest_weights: Dict[str, float] = {
        ccy: round(float(latest_row[ccy]), 6) for ccy in ccys
    }

    # Sample weights history on Fridays (plus latest date) to keep JSON payload lightweight
    history_mask = (strategy_sim.weights.index.day_of_week == 4) | (
        strategy_sim.weights.index == strategy_sim.weights.index[-1]
    )
    sampled_w = strategy_sim.weights.loc[history_mask]
    sampled_dates = sampled_w.index.strftime("%Y-%m-%d")
    sampled_vals = sampled_w.to_numpy(dtype=float)
    weights_history = [
        CurrencyWeightSnapshot(
            date=d_str,
            weights={ccy: round(float(val), 6) for ccy, val in zip(ccys, row_vals)},
        )
        for d_str, row_vals in zip(sampled_dates, sampled_vals)
    ]

    # Compute Tail Risk bundles for all 3 curves
    vix_col = vix["VIX"] if (vix is not None and "VIX" in vix.columns) else None
    tail_risk_map: Dict[str, PeriodTailRiskBundle] = {}
    for key, sim_obj in [
        ("strategy", strategy_sim),
        ("carry_only", carry_sim),
        ("momentum_only", momentum_sim),
    ]:
        tb = _compute_tail_risk_bundle(
            sim=sim_obj,
            split_date=req.split_date,
            carry_factor_net=carry_sim.net_pnl,
            vix_series=vix_col,
        )
        if tb is not None:
            tail_risk_map[key] = tb

    # Always populate lightweight structural tail diagnostics (crises, top drawdowns, VIX regimes)
    crisis_windows_list: List[CrisisWindowPerformance] = []
    cw_strat = evaluate_crisis_windows(strategy_sim.net_pnl, crisis_windows=HISTORICAL_CRISIS_WINDOWS)
    if not cw_strat.empty:
        cw_carry = evaluate_crisis_windows(
            carry_sim.net_pnl, crisis_windows=HISTORICAL_CRISIS_WINDOWS
        ).set_index("Crisis")
        cw_mom = evaluate_crisis_windows(
            momentum_sim.net_pnl, crisis_windows=HISTORICAL_CRISIS_WINDOWS
        ).set_index("Crisis")
        for _, row in cw_strat.iterrows():
            cname = str(row["Crisis"])
            c_row = cw_carry.loc[cname] if cname in cw_carry.index else None
            m_row = cw_mom.loc[cname] if cname in cw_mom.index else None
            crisis_windows_list.append(
                CrisisWindowPerformance(
                    crisis=cname,
                    start=str(row["Start"]),
                    end=str(row["End"]),
                    n_days=int(row["N_Days"]),
                    strategy_cum_return=_safe_float(float(row["Cum_Return"])),
                    strategy_max_dd=_safe_float(float(row["Max_DD"])),
                    strategy_worst_day=_safe_float(float(row["Worst_Day"])),
                    carry_cum_return=_safe_float(float(c_row["Cum_Return"])) if c_row is not None else 0.0,
                    carry_max_dd=_safe_float(float(c_row["Max_DD"])) if c_row is not None else 0.0,
                    momentum_cum_return=_safe_float(float(m_row["Cum_Return"])) if m_row is not None else 0.0,
                    momentum_max_dd=_safe_float(float(m_row["Max_DD"])) if m_row is not None else 0.0,
                )
            )

    top_dd_df = extract_top_drawdowns(strategy_sim.net_pnl, top_n=5)
    top_drawdowns_list: List[TopDrawdownEpisode] = []
    if not top_dd_df.empty:
        for rank_idx, row in top_dd_df.iterrows():
            rec_raw = str(row["Recovery_Date"])
            rec_label = "Non recouvré" if rec_raw == "Unrecovered" else rec_raw
            top_drawdowns_list.append(
                TopDrawdownEpisode(
                    rank=int(rank_idx),
                    peak_date=str(row["Peak_Date"]),
                    trough_date=str(row["Trough_Date"]),
                    recovery_date=rec_label,
                    max_dd=_safe_float(float(row["Max_DD"])),
                    peak_to_trough_days=int(row["Peak_to_Trough_Days"]),
                    total_duration_days=int(row["Total_Duration_Days"]),
                )
            )

    vix_regimes_list: List[VixRegimeRow] = []
    if vix_col is not None and len(strategy_sim.net_pnl.index.intersection(vix_col.dropna().index)) >= 5:
        vix_df_bd = compute_vix_regime_breakdown(strategy_sim.net_pnl, vix_col)
        for _, row in vix_df_bd.iterrows():
            vix_regimes_list.append(
                VixRegimeRow(
                    regime=str(row["Regime"]),
                    n_days=int(row["N_Days"]),
                    ann_return=_safe_float(float(row["Ann_Return"])),
                    ann_vol=_safe_float(float(row["Ann_Vol"])),
                    sharpe=_safe_float(float(row["Sharpe"])),
                    mean_daily_bps=_safe_float(float(row["Mean_Daily_bps"])),
                    worst_day=_safe_float(float(row["Worst_Day"])),
                )
            )

    stat_val_bundle: Optional[StatisticalValidationBundle] = None
    ewma_ablation_list: List[EwmaAblationPeriod] = []
    if include_diagnostics:
        trial_sharpes = _compute_is_trial_sharpes_fast(spot=spot, rates=rates, req=req)
        raw_stats = summarize_period_validation(
            strategy_net=strategy_sim.net_pnl,
            carry_net=carry_sim.net_pnl,
            momentum_net=momentum_sim.net_pnl,
            split_date=req.split_date or IN_SAMPLE_END,
            trial_sharpes_is_ann=trial_sharpes if len(trial_sharpes) >= 2 else None,
            n_trials_sensitivity=(48, 100),
            block_size=21,
            n_boot=2000,
            seed=42,
        )
        stat_val_bundle = _to_validation_bundle(raw_stats)
        ewma_ablation_list = compute_ewma_ablation_summary(
            spot=spot,
            rates=rates,
            vix=vix,
            request=req,
            strategy_sim_on=strategy_sim if req.use_asymmetric_vol else None,
        )

    response = BacktestResponse(
        config=req,
        currencies_used=ccys,
        metrics_full=strat_bundle.full,
        metrics_in_sample=strat_bundle.in_sample,
        metrics_out_of_sample=strat_bundle.out_of_sample,
        benchmark_metrics={
            "carry_only": carry_bundle,
            "momentum_only": mom_bundle,
        },
        tail_risk=tail_risk_map,
        equity_curve=equity_curve,
        latest_weights=latest_weights,
        weights_history=weights_history,
        factor_correlation=factor_correlation,
        statistical_validation=stat_val_bundle,
        crisis_windows=crisis_windows_list,
        top_drawdowns=top_drawdowns_list,
        vix_regimes=vix_regimes_list,
        ewma_ablation=ewma_ablation_list,
    )

    return DetailedBacktestResult(
        response=response,
        portfolio=portfolio,
        strategy_sim=strategy_sim,
        carry_sim=carry_sim,
        momentum_sim=momentum_sim,
    )


def run_backtest(
    request: Optional[BacktestRequest] = None,
    spot: Optional[pd.DataFrame] = None,
    rates: Optional[pd.DataFrame] = None,
    vix: Optional[pd.DataFrame] = None,
    include_diagnostics: bool = False,
) -> BacktestResponse:
    """Public API entry point returning a validated Pydantic `BacktestResponse`."""
    return run_backtest_detailed(
        request=request,
        spot=spot,
        rates=rates,
        vix=vix,
        include_diagnostics=include_diagnostics,
    ).response
