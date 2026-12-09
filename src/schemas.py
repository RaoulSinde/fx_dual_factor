"""Pydantic schemas defining the JSON API contract for FastAPI."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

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
    DEFAULT_USE_ASYMMETRIC_VOL,
    DEFAULT_USE_REGIME_FILTER,
    DEFAULT_VOL_LOOKBACK,
    DEFAULT_VOL_TARGET,
    IN_SAMPLE_START,
    OUT_OF_SAMPLE_START,
)


class UniverseStage(str, Enum):
    """Progressive modeling stages (1 pair -> 2 pairs -> G10)."""

    STAGE_A = "stage_a"  # 1 pair (EUR/USD)
    STAGE_B = "stage_b"  # 2 pairs (EUR/USD + JPY/USD)
    STAGE_C = "stage_c"  # Full G10 portfolio (9 currencies vs USD)


class G10PortfolioMethod(str, Enum):
    """Portfolio weighting scheme for the G10 portfolio."""

    RISK_PARITY_DUAL = "risk_parity_dual"  # XS Risk-Parity Carry + Multi-Horizon TSMOM (Dollar Factor)
    CONTINUOUS = "continuous"              # Legacy dollar-neutral continuous Z-score weights (sum |w| = 2.0)
    TOP_BOTTOM = "top_bottom"              # Legacy Top 3 Long (+1/3) / Bottom 3 Short (-1/3)


class RebalanceFrequency(str, Enum):
    """Supported portfolio rebalancing frequencies."""

    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


class BacktestRequest(BaseModel):
    """Input parameters for running a backtest via the API."""

    stage: UniverseStage = Field(
        default=UniverseStage.STAGE_C,
        description="Progressive stage: stage_a (EUR/USD), stage_b (2 pairs), stage_c (G10).",
    )
    g10_method: G10PortfolioMethod = Field(
        default=G10PortfolioMethod(DEFAULT_G10_METHOD),
        description="G10 weighting scheme: 'risk_parity_dual' (default), 'top_bottom', or 'continuous'.",
    )
    currencies: Optional[List[str]] = Field(
        default=None,
        description="Optional explicit subset of currencies (e.g. ['EUR', 'JPY']). Overrides stage default.",
    )
    start_date: str = Field(default=IN_SAMPLE_START, description="Backtest start date (YYYY-MM-DD).")
    end_date: Optional[str] = Field(default=None, description="Backtest end date (YYYY-MM-DD). None = latest.")
    split_date: Optional[str] = Field(
        default=OUT_OF_SAMPLE_START,
        description="Out-of-Sample start date (In-Sample: start..split-1d, Out-of-Sample: split..end).",
    )
    alpha: float = Field(
        default=DEFAULT_ALPHA,
        ge=0.0,
        le=1.0,
        description="Weight on Carry factor (Momentum receives 1 - alpha). Default 0.60 (plateau robuste IS).",
    )
    momentum_lookback: int = Field(
        default=DEFAULT_MOMENTUM_LOOKBACK,
        ge=5,
        le=252,
        description="Momentum lookback window L in trading days (used for Stage A/B and legacy G10).",
    )
    vol_target: float = Field(
        default=DEFAULT_VOL_TARGET,
        gt=0.0,
        le=0.50,
        description="Annualized target portfolio volatility (default 8%).",
    )
    vol_lookback: int = Field(
        default=DEFAULT_VOL_LOOKBACK,
        ge=10,
        le=252,
        description="Rolling volatility estimation window in trading days (default 60d).",
    )
    max_leverage: float = Field(
        default=DEFAULT_MAX_LEVERAGE,
        gt=0.0,
        le=10.0,
        description="Maximum gross portfolio leverage cap (default 4.0x).",
    )
    transaction_cost_bps: float = Field(
        default=DEFAULT_TC_BPS,
        ge=0.0,
        le=50.0,
        description="One-way transaction cost in basis points (default 2 bps).",
    )
    rebalance_freq: RebalanceFrequency = Field(
        default=RebalanceFrequency(DEFAULT_REBALANCE_FREQ),
        description="Portfolio rebalancing frequency: daily, weekly (default), or monthly.",
    )
    rebalance_buffer: float = Field(
        default=DEFAULT_REBALANCE_BUFFER,
        ge=0.0,
        le=0.50,
        description="Causal per-currency no-trade weight deadband (default 0.05).",
    )
    use_asymmetric_vol: bool = Field(
        default=DEFAULT_USE_ASYMMETRIC_VOL,
        description="Use asymmetric RiskMetrics vol brake: max(EWMA lambda=0.94, 60d cov). Default True.",
    )
    use_regime_filter: bool = Field(
        default=DEFAULT_USE_REGIME_FILTER,
        description="Enable relative volatility regime filter (vol 20d / vol 252d > 1.5 -> alpha=0.2).",
    )
    regime_vol_ratio_threshold: float = Field(
        default=DEFAULT_REGIME_RATIO_THRESHOLD,
        gt=0.5,
        le=5.0,
        description="Relative volatility ratio (20d / 252d) threshold for stress regime.",
    )
    regime_stress_alpha: float = Field(
        default=DEFAULT_REGIME_STRESS_ALPHA,
        ge=0.0,
        le=1.0,
        description="Reduced Carry alpha used when stress volatility regime is active.",
    )


class PerformanceMetrics(BaseModel):
    """Standardized quantitative performance metrics."""

    total_return: float
    cagr_net: float
    cagr_gross: float
    annualized_vol: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    skewness: float
    hit_rate: float
    avg_daily_turnover: float
    annual_turnover: float
    spot_pnl_contrib: float = 0.0
    carry_pnl_contrib: float = 0.0
    cost_drag: float = 0.0
    carry_momentum_corr: Optional[float] = None


class PeriodMetricsBundle(BaseModel):
    """Performance metrics split across Full, In-Sample, and Out-of-Sample periods."""

    full: PerformanceMetrics
    in_sample: Optional[PerformanceMetrics] = None
    out_of_sample: Optional[PerformanceMetrics] = None


class TailRiskSummary(BaseModel):
    """Tail risk, higher-moment, drawdown anatomy, and stress metrics."""

    skewness: float
    excess_kurtosis: float
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    cf_var_99: float
    cf_to_gauss_ratio: float
    tail_ratio_95: float
    worst_1d: float
    worst_21d: float
    max_drawdown: float
    cdar_95: float
    ulcer_index: float
    max_dd_duration_days: int
    carry_crash_mean_ret: Optional[float] = None
    vix_stress_ann_ret: Optional[float] = None


class PeriodTailRiskBundle(BaseModel):
    """Tail risk metrics split across Full, In-Sample, and Out-of-Sample periods."""

    full: TailRiskSummary
    in_sample: Optional[TailRiskSummary] = None
    out_of_sample: Optional[TailRiskSummary] = None


class EquityCurvePoint(BaseModel):
    """Single timestamp entry on the cumulative equity curves."""

    date: str
    strategy: float
    drawdown: float
    carry_only: Optional[float] = None
    momentum_only: Optional[float] = None
    spot_cum_pnl: Optional[float] = None
    carry_cum_pnl: Optional[float] = None
    regime_active: Optional[bool] = None
    vol_ratio: Optional[float] = None
    leverage: Optional[float] = None


class CurrencyWeightSnapshot(BaseModel):
    """Portfolio weights across currencies at a given date."""

    date: str
    weights: Dict[str, float]


class FactorCorrelation(BaseModel):
    """Decorrelation diagnostics between Carry and Momentum factors."""

    full_corr: Optional[float] = None
    in_sample_corr: Optional[float] = None
    out_of_sample_corr: Optional[float] = None
    rolling_dates: List[str] = Field(default_factory=list)
    rolling_corr: List[Optional[float]] = Field(default_factory=list)


class SharpeSignificanceSummary(BaseModel):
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


class SharpeDifferenceSummary(BaseModel):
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


class DeflatedSharpeSummary(BaseModel):
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) under N trials."""

    n_obs: int
    n_trials: int
    sharpe_obs_ann: float
    expected_max_sr_null_ann: float
    sr_std_trials_ann: float
    dsr_z_stat: float
    dsr_prob: float


class PeriodStatisticalValidation(BaseModel):
    """Statistical validation bundle for one evaluation period (IS, OOS, or Full)."""

    strategy_sig: SharpeSignificanceSummary
    carry_sig: SharpeSignificanceSummary
    momentum_sig: SharpeSignificanceSummary
    vs_carry: SharpeDifferenceSummary
    vs_momentum: SharpeDifferenceSummary


class StatisticalValidationBundle(BaseModel):
    """Complete statistical validation across IS, OOS, Full, and DSR."""

    in_sample: Optional[PeriodStatisticalValidation] = None
    out_of_sample: Optional[PeriodStatisticalValidation] = None
    full: Optional[PeriodStatisticalValidation] = None
    dsr: Dict[str, DeflatedSharpeSummary] = Field(default_factory=dict)


class CrisisWindowPerformance(BaseModel):
    """Strategy vs single-factor performance over a historical crisis window."""

    crisis: str
    start: str
    end: str
    n_days: int
    strategy_cum_return: float
    strategy_max_dd: float
    strategy_worst_day: float
    carry_cum_return: float
    carry_max_dd: float
    momentum_cum_return: float
    momentum_max_dd: float


class TopDrawdownEpisode(BaseModel):
    """Single drawdown episode with peak, trough, recovery, and duration."""

    rank: int
    peak_date: str
    trough_date: str
    recovery_date: str
    max_dd: float
    peak_to_trough_days: int
    total_duration_days: int


class VixRegimeRow(BaseModel):
    """Strategy breakdown across a VIX regime or shock bucket."""

    regime: str
    n_days: int
    ann_return: float
    ann_vol: float
    sharpe: float
    mean_daily_bps: float
    worst_day: float


class EwmaAblationPeriod(BaseModel):
    """Comparison of `use_asymmetric_vol=True` (max EWMA 0.94, 60d) vs `False` (60d only)."""

    period: str
    with_ewma_sharpe: float
    without_ewma_sharpe: float
    with_ewma_cagr: float
    without_ewma_cagr: float
    with_ewma_max_dd: float
    without_ewma_max_dd: float
    with_ewma_max_dd_days: int
    without_ewma_max_dd_days: int
    dd_duration_ratio: float


class BacktestResponse(BaseModel):
    """Complete JSON payload returned by the backtest endpoint."""

    config: BacktestRequest
    currencies_used: List[str]
    metrics_full: PerformanceMetrics
    metrics_in_sample: Optional[PerformanceMetrics] = None
    metrics_out_of_sample: Optional[PerformanceMetrics] = None
    benchmark_metrics: Dict[str, PeriodMetricsBundle] = Field(default_factory=dict)
    tail_risk: Dict[str, PeriodTailRiskBundle] = Field(default_factory=dict)
    equity_curve: List[EquityCurvePoint]
    latest_weights: Dict[str, float]
    weights_history: List[CurrencyWeightSnapshot] = Field(default_factory=list)
    factor_correlation: Optional[FactorCorrelation] = None
    statistical_validation: Optional[StatisticalValidationBundle] = None
    crisis_windows: List[CrisisWindowPerformance] = Field(default_factory=list)
    top_drawdowns: List[TopDrawdownEpisode] = Field(default_factory=list)
    vix_regimes: List[VixRegimeRow] = Field(default_factory=list)
    ewma_ablation: List[EwmaAblationPeriod] = Field(default_factory=list)


class PaperTradingRecord(BaseModel):
    """Single live-vs-backtest audit entry for a currency on a given date."""

    date: str
    currency: str
    live_weight: float
    backtest_weight: float
    weight_diff: float
    match: bool


class PaperTradingAuditResponse(BaseModel):
    """Audit summary comparing live paper trading log against backtest."""

    n_days: int
    max_abs_diff: float
    tolerance: float
    all_match: bool
    records: List[PaperTradingRecord]
    n_distinct_rebalances: int = 0
    spec_min_days: int = 5
    spec_compliant: bool = False
    causality_max_abs_diff: Optional[float] = None
    causality_all_match: Optional[bool] = None
    source_reconciliation_max_abs_diff: Optional[float] = None
    reconciliation_note: Optional[str] = None
