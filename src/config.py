"""Global configuration for the Dual-Factor FX Strategy (Carry & Momentum)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
PAPER_TRADING_LOG_PATH: Path = DATA_DIR / "paper_trading_log.csv"
PAPER_VINTAGE_DIR: Path = DATA_DIR / "paper_vintages"
PAPER_SPEC_MIN_DAYS: int = 5

# Processed dataset file paths
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
DEFAULT_DAILY_WEIGHTS_OUTPUT_PATH: Path = OUTPUTS_DIR / "portfolio_weights_daily.csv"
DEFAULT_TODAY_WEIGHTS_OUTPUT_PATH: Path = OUTPUTS_DIR / "poids_cibles_du_jour.csv"

SPOT_PROCESSED_PATH: Path = PROCESSED_DATA_DIR / "spot_xxx_usd.parquet"
# Short-term interest rates in decimal (daily policy/overnight rates)
RATES_PROCESSED_PATH: Path = PROCESSED_DATA_DIR / "rates_short_term_decimal.parquet"
LEGACY_RATES_PROCESSED_PATH: Path = PROCESSED_DATA_DIR / "rates_3m_decimal.parquet"
VIX_PROCESSED_PATH: Path = PROCESSED_DATA_DIR / "vix_daily.parquet"
RATES_FALLBACK_RAW_PATH: Path = RAW_DATA_DIR / "rates_jpy_fallback_monthly_raw.csv"

# ---------------------------------------------------------------------------
# Universe & Market Data Tickers
# ---------------------------------------------------------------------------
# All 9 G10 currencies traded against USD (all normalized to XXX/USD)
G10_CURRENCIES: List[str] = [
    "EUR",
    "GBP",
    "AUD",
    "NZD",
    "JPY",
    "CHF",
    "CAD",
    "SEK",
    "NOK",
]

# Progressive modeling stages (1 pair -> 2 pairs -> G10)
STAGE_A_CURRENCIES: List[str] = ["EUR"]
STAGE_B_CURRENCIES: List[str] = ["EUR", "JPY"]
STAGE_C_CURRENCIES: List[str] = G10_CURRENCIES.copy()

# FRED H.10 Official Daily Spot FX Series (historical backtest source — zero bad ticks)
# EUR/GBP/AUD/NZD are quoted directly in XXX/USD; JPY/CHF/CAD/SEK/NOK are USD/XXX.
FRED_SPOT_CODES: Dict[str, str] = {
    "EUR": "DEXUSEU",
    "GBP": "DEXUSUK",
    "AUD": "DEXUSAL",
    "NZD": "DEXUSNZ",
    "JPY": "DEXJPUS",
    "CHF": "DEXSZUS",
    "CAD": "DEXCAUS",
    "SEK": "DEXSDUS",
    "NOK": "DEXNOUS",
}

# Yahoo Finance Spot FX tickers (reserved strictly for latest live days in Paper Trading)
FX_TICKERS: Dict[str, str] = {
    "EUR": "EURUSD=X",
    "GBP": "GBPUSD=X",
    "AUD": "AUDUSD=X",
    "NZD": "NZDUSD=X",
    "JPY": "USDJPY=X",
    "CHF": "USDCHF=X",
    "CAD": "USDCAD=X",
    "SEK": "USDSEK=X",
    "NOK": "USDNOK=X",
}

# Pairs quoted as USD/XXX (on both FRED H.10 and Yahoo Finance) that MUST be inverted
# (1 / price) so that every column is standardized in XXX/USD convention.
INVERT_PAIRS: List[str] = ["JPY", "CHF", "CAD", "SEK", "NOK"]

# Volatility / Risk-off regime indicator
VIX_TICKER: str = "^VIX"

# FRED CSV public endpoint
FRED_BASE_URL: str = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

# BIS Central Bank Policy Rates SDMX CSV endpoint (daily series)
BIS_CBPOL_BASE_URL: str = (
    "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/"
    "D.{areas}?format=csvfile&detail=dataonly&c[TIME_PERIOD]=ge:1999-01-01"
)

# Daily short-term / overnight interest rates from FRED (reported in percent, e.g. 3.89)
# - USD: DFF (Effective Federal Funds Rate, daily since 1954)
# - EUR: ECBDFR (ECB Deposit Facility Rate, daily since 1999-01-01, captures negative rates)
# - GBP: IUDSOIA (BoE SONIA daily overnight rate since 1997-01-02)
FRED_DAILY_RATE_CODES: Dict[str, str] = {
    "USD": "DFF",
    "EUR": "ECBDFR",
    "GBP": "IUDSOIA",
}

# Daily central bank policy rates from BIS WS_CBPOL (reported in percent)
BIS_DAILY_RATE_AREAS: Dict[str, str] = {
    "AUD": "AU",
    "NZD": "NZ",
    "JPY": "JP",
    "CHF": "CH",
    "CAD": "CA",
    "SEK": "SE",
    "NOK": "NO",
}

ALL_RATE_CURRENCIES: List[str] = ["USD"] + list(G10_CURRENCIES)

# Monthly FRED fallback series used strictly where daily BoJ policy target was suspended
# during QE regimes (2001-03-19 -> 2006-03-08 and 2013-04-04 -> 2016-09-20).
FRED_RATE_FALLBACK_MONTHLY_CODES: Dict[str, str] = {
    "JPY": "IRSTCI01JPM156N",
}

# Anti-look-ahead publication lags & bounded forward-fill / freshness guardrails
DAILY_RATE_LAG_BDAYS: int = 1
FRED_MONTHLY_LAG_MONTHS: int = 2
MAX_FFILL_BDAYS_SPOT: int = 5
MAX_FFILL_BDAYS_RATES_DAILY: int = 10
MAX_FFILL_BDAYS_RATES_MONTHLY: int = 65
MAX_STALE_RATE_BDAYS: int = 15

# ---------------------------------------------------------------------------
# Date Ranges (Data Download & In-Sample / Out-of-Sample Split)
# ---------------------------------------------------------------------------
DATA_START_DATE: str = "1999-09-01"       # Full G10 + EUR + CHF coverage (warm-up before 2000-01-01)
BACKTEST_START_DATE: str = "2001-01-01"   # Full 252d warm-up ready from 1999-09-01
IN_SAMPLE_START: str = "2001-01-01"
IN_SAMPLE_END: str = "2018-12-31"         # 18-year In-Sample (Dot-com, GFC, Euro crisis, CHF peg, Fed hikes)
OUT_OF_SAMPLE_START: str = "2019-01-01"   # 8-year Out-of-Sample (COVID 2020, ZIRP 2021, 2022-2026 rate cycle)
OUT_OF_SAMPLE_END: Optional[str] = None   # None = latest available business day

# ---------------------------------------------------------------------------
# Calendar Conventions & Default Quantitative Strategy Parameters
# ---------------------------------------------------------------------------
TRADING_DAYS_PER_YEAR: int = 252
WEEKDAYS_PER_YEAR: float = 365.25 * 5.0 / 7.0
CALENDAR_DAYS_ACC_BASIS: float = 365.0
CALENDAR_DAYS_PER_YEAR: float = 365.25
DEFAULT_ALPHA: float = 0.60               # Risk-budget weight on Carry sleeve (0.40 on 12M TSMOM sleeve; IS stability)
DEFAULT_MOMENTUM_LOOKBACK: int = 252      # Canonical 12M TSMOM horizon locked a priori (Moskowitz-Ooi-Pedersen 2012)
DEFAULT_MULTI_HORIZON_LOOKBACKS: tuple[int, ...] = (252,)  # Single 12M horizon locked a priori for parsimony
DEFAULT_ZSCORE_CLIP: float = 3.0          # Cross-sectional Z-score clip [-3, +3]
DEFAULT_VOL_TARGET: float = 0.08          # 8% annualized target volatility
DEFAULT_VOL_LOOKBACK: int = 60            # 60 trading days rolling covariance window (slow baseline)
DEFAULT_USE_ASYMMETRIC_VOL: bool = True   # Asymmetric RiskMetrics brake: sigma_eff = max(sigma_EWMA94, sigma_60d)
DEFAULT_EWMA_LAMBDA: float = 0.94         # Canonical RiskMetrics decay factor (half-life ~11 trading days, zero tuning)
DEFAULT_MAX_LEVERAGE: float = 4.0         # Gross exposure cap (4.0x)
DEFAULT_REBALANCE_FREQ: str = "weekly"    # Weekly Friday rebalance (operational convention locked a priori)
DEFAULT_REBALANCE_BUFFER: float = 0.05    # Causal per-currency deadband (#1 IS 3x6Y stability rank)
DEFAULT_G10_METHOD: str = "risk_parity_dual"  # 'risk_parity_dual' (XS Carry + 12M TSMOM), 'top_bottom', 'continuous'
DEFAULT_TC_BPS: float = 2.0               # 2 bps one-way transaction cost

# Legacy / deprecated binary regime filter constants (kept strictly for backward compatibility with historical audit scripts)
DEFAULT_USE_REGIME_FILTER: bool = False
DEFAULT_REGIME_SHORT_WINDOW: int = 20
DEFAULT_REGIME_LONG_WINDOW: int = 252
DEFAULT_REGIME_RATIO_THRESHOLD: float = 1.5
DEFAULT_REGIME_STRESS_ALPHA: float = 0.20
