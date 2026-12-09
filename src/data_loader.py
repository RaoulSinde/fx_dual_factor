"""Data ingestion, standardization, anti-look-ahead alignment, and persistence.

Strict guardrails enforced in this module:
1. Historical daily Spot FX series are downloaded from Federal Reserve H.10
   official releases on FRED (eliminating Yahoo Finance holiday/bad-tick glitches):
   - Kept as XXX/USD: EUR (DEXUSEU), GBP (DEXUSUK), AUD (DEXUSAL), NZD (DEXUSNZ).
   - Inverted via (1 / S) from USD/XXX -> XXX/USD:
     JPY (DEXJPUS), CHF (DEXSZUS), CAD (DEXCAUS), SEK (DEXSDUS), NOK (DEXNOUS).
   Yahoo Finance (`download_latest_spot_yfinance`) is reserved strictly for
   fetching the latest live days during Paper Trading.
2. Short-term interest rates use daily official series:
   - FRED daily overnight/policy rates: USD (DFF), EUR (ECBDFR), GBP (IUDSOIA).
   - BIS `WS_CBPOL` daily policy rates: AUD, NZD, JPY, CHF, CAD, SEK, NOK.
   - Causal monthly fallback (`IRSTCI01JPM156N`, lagged +2 months) strictly for
     Japan's two historical BoJ QE rate-target suspensions (2001-2006, 2013-2016).
   All rates are converted from percentage to decimal ONCE (`rate / 100.0`).
3. Anti-look-ahead publication lags are enforced BEFORE alignment/use:
   - Daily interest rates: +1 business day (`DAILY_RATE_LAG_BDAYS`).
   - Monthly fallback/OECD series: +2 months (`FRED_MONTHLY_LAG_MONTHS`).
4. Business-day alignment uses bounded `.ffill()` ONLY (`max_ffill_days`).
   `.bfill()` is strictly forbidden. Raw freshness is validated before `.ffill()`.
"""

from __future__ import annotations

import io
import logging
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from src.config import (
    ALL_RATE_CURRENCIES,
    BACKTEST_START_DATE,
    BIS_CBPOL_BASE_URL,
    BIS_DAILY_RATE_AREAS,
    DAILY_RATE_LAG_BDAYS,
    DATA_START_DATE,
    FRED_BASE_URL,
    FRED_DAILY_RATE_CODES,
    FRED_MONTHLY_LAG_MONTHS,
    FRED_RATE_FALLBACK_MONTHLY_CODES,
    FRED_SPOT_CODES,
    FX_TICKERS,
    G10_CURRENCIES,
    INVERT_PAIRS,
    LEGACY_RATES_PROCESSED_PATH,
    MAX_FFILL_BDAYS_RATES_DAILY,
    MAX_FFILL_BDAYS_RATES_MONTHLY,
    MAX_FFILL_BDAYS_SPOT,
    MAX_STALE_RATE_BDAYS,
    PROCESSED_DATA_DIR,
    RATES_FALLBACK_RAW_PATH,
    RATES_PROCESSED_PATH,
    RAW_DATA_DIR,
    SPOT_PROCESSED_PATH,
    VIX_PROCESSED_PATH,
    VIX_TICKER,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SeriesFreshnessInfo:
    """Raw freshness diagnostics for a single currency series prior to forward-fill."""

    currency: str
    last_valid_date: Optional[pd.Timestamp]
    trailing_stale_bdays: int
    max_internal_gap_bdays: int
    is_stale: bool


@dataclass(frozen=True)
class DataFreshnessReport:
    """Aggregate raw data freshness report across Spot FX and Interest Rate series."""

    as_of_date: pd.Timestamp
    spot: Dict[str, SeriesFreshnessInfo]
    rates: Dict[str, SeriesFreshnessInfo]
    stale_spot_currencies: List[str]
    stale_rate_currencies: List[str]
    is_healthy: bool


def _ensure_directories() -> None:
    """Ensure raw and processed data directories exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


def _normalize_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a DataFrame's index to timezone-naive midnight DatetimeIndex."""
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "Date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _fetch_fred_csv_series(
    series_id: str,
    column_name: str,
    timeout_sec: int = 30,
) -> pd.Series:
    """Download a single FRED series from its public CSV endpoint.

    Handles FRED missing value markers ('.' and '') cleanly as NaN.
    """
    url = FRED_BASE_URL.format(series_id=series_id)
    req_timeout = (min(2.5, float(timeout_sec)), float(timeout_sec))
    resp = requests.get(url, timeout=req_timeout)
    resp.raise_for_status()

    df_raw = pd.read_csv(
        io.StringIO(resp.text),
        index_col=0,
        parse_dates=True,
        na_values=[".", ""],
    )
    series = pd.to_numeric(df_raw.iloc[:, 0], errors="coerce").rename(column_name)
    return series


def download_raw_spot(
    start_date: str = DATA_START_DATE,
    end_date: Optional[str] = None,
    force_refresh: bool = False,
    timeout_sec: int = 30,
    save_to_disk: bool = True,
) -> pd.DataFrame:
    """Download historical daily Spot FX series from FRED H.10 and cache locally.

    Returns a DataFrame indexed by Date with columns named by 3-letter currency
    codes (EUR, GBP, ..., NOK), still in FRED H.10's raw quote convention
    (EUR/GBP/AUD/NZD as XXX/USD; JPY/CHF/CAD/SEK/NOK as USD/XXX).
    """
    _ensure_directories()
    raw_path: Path = RAW_DATA_DIR / "spot_raw.csv"

    if raw_path.exists() and not force_refresh:
        logger.info("Loading cached raw FRED H.10 Spot FX data from %s", raw_path)
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        return _normalize_datetime_index(df)

    series_list = []
    for ccy in G10_CURRENCIES:
        fred_code = FRED_SPOT_CODES[ccy]
        logger.info("Downloading FRED H.10 Spot FX for %s (%s)...", ccy, fred_code)
        s = _fetch_fred_csv_series(series_id=fred_code, column_name=ccy, timeout_sec=timeout_sec)
        series_list.append(s)

    spot_raw = pd.concat(series_list, axis=1)
    spot_raw = _normalize_datetime_index(spot_raw).astype(float)

    # Keep a small buffer prior to start_date so initial ffill on start_date has a valid prior quote
    buffer_start = pd.Timestamp(start_date) - pd.Timedelta(days=30)
    spot_raw = spot_raw.loc[spot_raw.index >= buffer_start]
    if end_date is not None:
        spot_raw = spot_raw.loc[spot_raw.index <= pd.Timestamp(end_date)]

    spot_raw = spot_raw[G10_CURRENCIES]
    if save_to_disk:
        spot_raw.to_csv(raw_path)
        logger.info("Saved raw FRED H.10 Spot FX cache to %s (%d rows).", raw_path, len(spot_raw))
    return spot_raw


def download_latest_spot_yfinance(
    start_date: str,
    end_date: Optional[str] = None,
    timeout_sec: int = 8,
) -> pd.DataFrame:
    """Download recent daily Spot FX closes from Yahoo Finance (XXX/USD standardized).

    Reserved strictly for bridging the latest live days during Paper Trading
    (since FRED H.10 publishes with a ~3–5 business day lag).
    """
    eff_timeout = max(0.5, min(float(timeout_sec), 2.0))
    if getattr(yf.download, "__module__", "").startswith("yfinance"):
        try:
            with socket.create_connection(("query1.finance.yahoo.com", 443), timeout=eff_timeout):
                pass
        except OSError as exc:
            raise ConnectionError(f"Yahoo Finance unreachable (offline): {exc}") from exc

    tickers = [FX_TICKERS[ccy] for ccy in G10_CURRENCIES]
    ticker_to_ccy: Dict[str, str] = {FX_TICKERS[ccy]: ccy for ccy in G10_CURRENCIES}

    raw = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
        timeout=max(1, min(int(timeout_sec), 4)),
    )
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned an empty DataFrame for live Spot FX tickers.")

    if isinstance(raw.columns, pd.MultiIndex):
        close_df = raw["Close"].copy()
    else:
        close_df = raw[["Close"]].copy()
        close_df.columns = tickers

    close_df = close_df.rename(columns=ticker_to_ccy)
    close_df = close_df[[ccy for ccy in G10_CURRENCIES if ccy in close_df.columns]]
    close_df = _normalize_datetime_index(close_df).astype(float)
    return invert_usd_base_pairs(close_df)


def download_raw_vix(
    start_date: str = DATA_START_DATE,
    end_date: Optional[str] = None,
    force_refresh: bool = False,
    timeout_sec: int = 15,
    save_to_disk: bool = True,
) -> pd.DataFrame:
    """Download raw daily VIX close levels from Yahoo Finance and cache locally."""
    _ensure_directories()
    raw_path: Path = RAW_DATA_DIR / "vix_raw.csv"

    if raw_path.exists() and not force_refresh:
        logger.info("Loading cached raw VIX data from %s", raw_path)
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        return _normalize_datetime_index(df)

    logger.info("Downloading VIX (%s) from Yahoo Finance...", VIX_TICKER)
    raw = yf.download(
        tickers=VIX_TICKER,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=True,
        progress=False,
        timeout=timeout_sec,
    )

    if raw.empty:
        raise RuntimeError("Yahoo Finance returned an empty DataFrame for VIX.")

    if isinstance(raw.columns, pd.MultiIndex):
        vix_series = raw["Close"].iloc[:, 0]
    else:
        vix_series = raw["Close"]

    vix_df = vix_series.to_frame(name="VIX")
    vix_df = _normalize_datetime_index(vix_df).astype(float)

    if save_to_disk:
        vix_df.to_csv(raw_path)
        logger.info("Saved raw VIX cache to %s (%d rows).", raw_path, len(vix_df))
    return vix_df


def _fetch_bis_cbpol_daily(
    area_map: Dict[str, str],
    timeout_sec: int = 45,
) -> pd.DataFrame:
    """Download daily central bank policy rates from BIS SDMX WS_CBPOL API."""
    if not area_map:
        return pd.DataFrame()

    areas = "+".join(area_map.values())
    url = BIS_CBPOL_BASE_URL.format(areas=areas)
    req_timeout = (min(2.5, float(timeout_sec)), float(timeout_sec))
    resp = requests.get(url, timeout=req_timeout)
    resp.raise_for_status()

    df_bis = pd.read_csv(io.StringIO(resp.text))
    required_cols = {"TIME_PERIOD", "REF_AREA", "OBS_VALUE"}
    if not required_cols.issubset(df_bis.columns):
        raise ValueError(
            f"Unexpected BIS WS_CBPOL CSV schema: expected {sorted(required_cols)}, "
            f"got {list(df_bis.columns)}"
        )

    piv = df_bis.pivot_table(
        index="TIME_PERIOD",
        columns="REF_AREA",
        values="OBS_VALUE",
        aggfunc="last",
    )
    area_to_ccy = {area: ccy for ccy, area in area_map.items()}
    piv = piv.rename(columns=area_to_ccy)
    piv = _normalize_datetime_index(piv)
    for col in piv.columns:
        piv[col] = pd.to_numeric(piv[col], errors="coerce")
    return piv[[ccy for ccy in area_map if ccy in piv.columns]].astype(float)


def download_raw_rates(
    force_refresh: bool = False,
    timeout_sec: int = 45,
    save_to_disk: bool = True,
) -> pd.DataFrame:
    """Download raw daily short-term interest rates from FRED and BIS WS_CBPOL.

    Values are stored in raw percentage units (e.g. 3.89 for 3.89%) in data/raw/rates_raw.csv.
    Conversion to decimal happens strictly once in `process_market_data`.
    """
    _ensure_directories()
    raw_path: Path = RAW_DATA_DIR / "rates_raw.csv"

    if raw_path.exists() and not force_refresh:
        logger.info("Loading cached raw daily rates from %s", raw_path)
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        return _normalize_datetime_index(df)

    fred_parts = []
    for ccy, fred_code in FRED_DAILY_RATE_CODES.items():
        logger.info("Downloading FRED daily rate for %s (%s)...", ccy, fred_code)
        s = _fetch_fred_csv_series(series_id=fred_code, column_name=ccy, timeout_sec=timeout_sec)
        fred_parts.append(s)
    fred_df = pd.concat(fred_parts, axis=1)

    logger.info(
        "Downloading BIS WS_CBPOL daily policy rates for %s...",
        list(BIS_DAILY_RATE_AREAS.keys()),
    )
    bis_df = _fetch_bis_cbpol_daily(BIS_DAILY_RATE_AREAS, timeout_sec=timeout_sec)

    rates_raw = pd.concat([fred_df, bis_df], axis=1)
    rates_raw = _normalize_datetime_index(rates_raw).astype(float)
    rates_raw = rates_raw.loc[rates_raw.index >= pd.Timestamp("1999-01-01")]
    rates_raw = rates_raw[ALL_RATE_CURRENCIES]

    if save_to_disk:
        rates_raw.to_csv(raw_path)
        logger.info("Saved raw daily rates cache to %s (%d rows).", raw_path, len(rates_raw))
    return rates_raw


def download_raw_rates_monthly_fallback(
    force_refresh: bool = False,
    timeout_sec: int = 30,
    save_to_disk: bool = True,
) -> pd.DataFrame:
    """Download monthly FRED fallback rate series (used strictly for BoJ QE target gaps)."""
    _ensure_directories()
    raw_path: Path = RATES_FALLBACK_RAW_PATH

    if raw_path.exists() and not force_refresh:
        logger.info("Loading cached raw monthly fallback rates from %s", raw_path)
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        return _normalize_datetime_index(df)

    parts = []
    for ccy, fred_code in FRED_RATE_FALLBACK_MONTHLY_CODES.items():
        logger.info("Downloading FRED monthly fallback rate for %s (%s)...", ccy, fred_code)
        s = _fetch_fred_csv_series(series_id=fred_code, column_name=ccy, timeout_sec=timeout_sec)
        parts.append(s)

    fb_raw = pd.concat(parts, axis=1) if parts else pd.DataFrame()
    fb_raw = _normalize_datetime_index(fb_raw).astype(float)
    if save_to_disk:
        fb_raw.to_csv(raw_path)
        logger.info("Saved raw monthly fallback rates cache to %s (%d rows).", raw_path, len(fb_raw))
    return fb_raw


def invert_usd_base_pairs(raw_spot: pd.DataFrame) -> pd.DataFrame:
    """Standardize all FX spot columns to XXX/USD convention.

    Pairs listed in INVERT_PAIRS (JPY, CHF, CAD, SEK, NOK) are quoted as USD/XXX
    on FRED H.10 (and Yahoo Finance) and are inverted via `1.0 / price`.
    """
    spot = raw_spot.copy()
    # Guard against corrupted non-positive prices prior to inversion
    spot = spot.where(spot > 0.0, np.nan)

    for ccy in INVERT_PAIRS:
        if ccy in spot.columns:
            spot[ccy] = 1.0 / spot[ccy]

    return spot


def convert_rates_to_decimal(raw_rates_percent: pd.DataFrame) -> pd.DataFrame:
    """Convert raw FRED percentage interest rates to decimal ONCE (rate / 100.0)."""
    rates_dec = raw_rates_percent.astype(float) / 100.0

    # Sanity check to guard against accidental double-division or unscaled data
    max_abs = np.nanmax(np.abs(rates_dec.to_numpy()))
    if max_abs > 0.50:
        raise ValueError(
            f"Converted rates have max absolute value {max_abs:.4f} (> 50%). "
            "Check FRED units."
        )
    return rates_dec


def apply_daily_rate_lag(
    daily_rates: pd.DataFrame,
    lag_bdays: int = DAILY_RATE_LAG_BDAYS,
) -> pd.DataFrame:
    """Shift business-day aligned daily rates forward by `lag_bdays` (>= 1).

    Overnight and daily policy benchmarks (e.g. EFFR/DFF, SONIA, BIS policy updates)
    for date `t` are published after market close or at `t+1`, so shifting by +1
    business day guarantees day `t`'s rate is never visible on day `t`.
    """
    if lag_bdays < 1:
        raise ValueError("Anti-look-ahead lag_bdays for daily rate series must be >= 1.")
    return daily_rates.shift(lag_bdays)


def apply_anti_lookahead_lag(
    monthly_rates: pd.DataFrame,
    lag_months: int = FRED_MONTHLY_LAG_MONTHS,
) -> pd.DataFrame:
    """Shift monthly FRED observations forward by `lag_months` before daily alignment.

    OECD monthly rates stamped `YYYY-MM-01` represent the average rate over month M
    and are released with a multi-week publication delay. Shifting forward by
    `pd.DateOffset(months=lag_months)` (default +2 months) ensures monthly rates
    are never visible prior to realistic public availability.
    """
    if lag_months < 1:
        raise ValueError("Anti-look-ahead lag_months for monthly FRED series must be >= 1.")

    lagged = monthly_rates.copy()
    lagged.index = lagged.index + pd.DateOffset(months=lag_months)
    lagged.index.name = "Date"
    return lagged.sort_index()


def align_to_business_days(
    df: pd.DataFrame,
    bday_index: pd.DatetimeIndex,
    max_ffill_days: Optional[int] = None,
) -> pd.DataFrame:
    """Align a DataFrame onto a target business-day calendar using bounded `.ffill()` ONLY.

    If `max_ffill_days` is provided, any forward-filled cell whose latest valid source
    observation is older than `max_ffill_days` business days is masked back to `NaN`
    instead of freezing stale data indefinitely.
    IMPORTANT: `.bfill()` is strictly forbidden to prevent backward information leakage.
    """
    if max_ffill_days is not None and max_ffill_days < 0:
        raise ValueError(f"max_ffill_days must be >= 0, got {max_ffill_days}.")

    # Include all historical rows prior to bday_index[0] so ffill carries the latest
    # known prior observation into the start of bday_index without ever looking forward.
    combined_index = df.index.union(bday_index).sort_values()
    reindexed = df.reindex(combined_index)
    aligned_bday = reindexed.ffill().reindex(bday_index)

    if max_ffill_days is None or aligned_bday.empty:
        return aligned_bday

    obs_dates = pd.Series(combined_index, index=combined_index)
    target_days_all = bday_index.to_numpy(dtype="datetime64[D]")

    for col in aligned_bday.columns:
        last_valid_ts = obs_dates.where(reindexed[col].notna()).ffill().reindex(bday_index)
        valid_mask = last_valid_ts.notna().to_numpy() & aligned_bday[col].notna().to_numpy()
        if not valid_mask.any():
            continue
        lv_days = last_valid_ts.to_numpy()[valid_mask].astype("datetime64[D]")
        age_bdays = np.busday_count(lv_days, target_days_all[valid_mask])
        stale_positions = np.flatnonzero(valid_mask)[age_bdays > max_ffill_days]
        if len(stale_positions) > 0:
            aligned_bday.iloc[stale_positions, aligned_bday.columns.get_loc(col)] = np.nan

    return aligned_bday


def _compute_series_freshness(
    series: pd.Series,
    currency: str,
    as_of_date: pd.Timestamp,
    start_date: pd.Timestamp,
    max_stale_bdays: int,
    fallback_series: Optional[pd.Series] = None,
) -> SeriesFreshnessInfo:
    """Compute raw trailing staleness and internal gap metrics before forward-fill."""
    valid = series.dropna()
    if valid.empty:
        return SeriesFreshnessInfo(
            currency=currency,
            last_valid_date=None,
            trailing_stale_bdays=10**6,
            max_internal_gap_bdays=10**6,
            is_stale=True,
        )

    last_dt = pd.Timestamp(valid.index.max()).normalize()
    as_of_norm = pd.Timestamp(as_of_date).normalize()
    trailing_bdays = max(
        0,
        int(
            np.busday_count(
                np.datetime64(last_dt.date()),
                np.datetime64(as_of_norm.date()),
            )
        ),
    )

    # Compute largest internal gap (in business days) within [start_date, last_dt]
    in_window = valid.loc[valid.index >= start_date]
    max_gap_bdays = 0
    if len(in_window) >= 2:
        obs_days = in_window.index.to_numpy(dtype="datetime64[D]")
        raw_gaps = np.busday_count(obs_days[:-1], obs_days[1:])
        max_gap_bdays = int(np.max(raw_gaps)) if len(raw_gaps) > 0 else 0

    if fallback_series is not None and max_gap_bdays > max_stale_bdays:
        # Evaluate residual gap after causal (+2m lagged) monthly fallback coverage
        bidx = pd.bdate_range(start=start_date, end=last_dt, freq="B")
        raw_al = align_to_business_days(
            series.to_frame(name=currency),
            bidx,
            max_ffill_days=MAX_FFILL_BDAYS_RATES_DAILY,
        )[currency]
        fb_df = apply_anti_lookahead_lag(
            fallback_series.to_frame(name=currency),
            lag_months=FRED_MONTHLY_LAG_MONTHS,
        )
        fb_al = align_to_business_days(fb_df, bidx, max_ffill_days=MAX_FFILL_BDAYS_RATES_MONTHLY)[currency]
        covered = raw_al.combine_first(fb_al).dropna()
        if len(covered) >= 2:
            cov_days = covered.index.to_numpy(dtype="datetime64[D]")
            res_gaps = np.busday_count(cov_days[:-1], cov_days[1:])
            residual_gap = int(np.max(res_gaps)) if len(res_gaps) > 0 else 0
        else:
            residual_gap = max_gap_bdays
        logger.info(
            "Currency %s raw internal gap (%d bdays) covered by monthly fallback (residual max gap: %d bdays).",
            currency,
            max_gap_bdays,
            residual_gap,
        )
        max_gap_bdays = residual_gap

    is_stale = trailing_bdays > max_stale_bdays
    return SeriesFreshnessInfo(
        currency=currency,
        last_valid_date=last_dt,
        trailing_stale_bdays=trailing_bdays,
        max_internal_gap_bdays=max_gap_bdays,
        is_stale=is_stale,
    )


def validate_data_freshness(
    raw_spot: pd.DataFrame,
    raw_rates: pd.DataFrame,
    raw_rates_monthly_fallback: Optional[pd.DataFrame] = None,
    start_date: str = BACKTEST_START_DATE,
    max_spot_stale_bdays: int = MAX_FFILL_BDAYS_SPOT,
    max_rate_stale_bdays: int = MAX_STALE_RATE_BDAYS,
    strict: bool = False,
) -> DataFreshnessReport:
    """Validate raw Spot FX and Interest Rate freshness BEFORE any `.ffill()`.

    Raises `ValueError` when `strict=True` and any required currency is missing
    or stale beyond `max_spot_stale_bdays` / `max_rate_stale_bdays`.
    """
    valid_spot_rows = raw_spot.dropna(how="all")
    if valid_spot_rows.empty:
        raise ValueError("raw_spot contains no valid observations.")

    as_of_date = pd.Timestamp(valid_spot_rows.index.max()).normalize()
    start_ts = pd.Timestamp(start_date)

    spot_info: Dict[str, SeriesFreshnessInfo] = {}
    stale_spot: List[str] = []
    for ccy in G10_CURRENCIES:
        s = raw_spot[ccy] if ccy in raw_spot.columns else pd.Series(dtype=float)
        info = _compute_series_freshness(
            series=s,
            currency=ccy,
            as_of_date=as_of_date,
            start_date=start_ts,
            max_stale_bdays=max_spot_stale_bdays,
        )
        spot_info[ccy] = info
        if info.is_stale:
            stale_spot.append(ccy)

    rates_info: Dict[str, SeriesFreshnessInfo] = {}
    stale_rates: List[str] = []
    for ccy in ALL_RATE_CURRENCIES:
        s = raw_rates[ccy] if ccy in raw_rates.columns else pd.Series(dtype=float)
        fb_s = (
            raw_rates_monthly_fallback[ccy]
            if (raw_rates_monthly_fallback is not None and ccy in raw_rates_monthly_fallback.columns)
            else None
        )
        info = _compute_series_freshness(
            series=s,
            currency=ccy,
            as_of_date=as_of_date,
            start_date=start_ts,
            max_stale_bdays=max_rate_stale_bdays,
            fallback_series=fb_s,
        )
        rates_info[ccy] = info
        if info.is_stale:
            stale_rates.append(ccy)

    is_healthy = (len(stale_spot) == 0) and (len(stale_rates) == 0)
    report = DataFreshnessReport(
        as_of_date=as_of_date,
        spot=spot_info,
        rates=rates_info,
        stale_spot_currencies=stale_spot,
        stale_rate_currencies=stale_rates,
        is_healthy=is_healthy,
    )

    if not is_healthy:
        details = []
        for ccy in stale_spot:
            inf = spot_info[ccy]
            dt_str = inf.last_valid_date.strftime("%Y-%m-%d") if inf.last_valid_date else "NONE"
            details.append(f"Spot {ccy}: last={dt_str} ({inf.trailing_stale_bdays} bdays stale)")
        for ccy in stale_rates:
            inf = rates_info[ccy]
            dt_str = inf.last_valid_date.strftime("%Y-%m-%d") if inf.last_valid_date else "NONE"
            details.append(f"Rate {ccy}: last={dt_str} ({inf.trailing_stale_bdays} bdays stale)")
        msg = f"Data freshness check failed as of {as_of_date.date()}: " + "; ".join(details)
        if strict:
            raise ValueError(msg)
        logger.warning(msg)

    return report


def process_market_data(
    raw_spot: pd.DataFrame,
    raw_rates: pd.DataFrame,
    raw_vix: Optional[pd.DataFrame] = None,
    start_date: str = DATA_START_DATE,
    raw_rates_monthly_fallback: Optional[pd.DataFrame] = None,
    rates_frequency: Literal["daily", "monthly"] = "daily",
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Run the complete standardization & anti-look-ahead alignment pipeline.

    Steps:
    1. Invert USD/XXX pairs to XXX/USD.
    2. Convert rates from percent to decimal ONCE.
    3. Apply causal publication lag BEFORE exposing values to the backtest:
       - 'daily' mode: bounded ffill (`MAX_FFILL_BDAYS_RATES_DAILY`), then +1 business day lag
         (`DAILY_RATE_LAG_BDAYS`), plus causal +2-month lagged monthly fallback for any
         structural QE target gaps (e.g. BoJ 2001-2006 / 2013-2016).
       - 'monthly' mode: +2-month lag (`FRED_MONTHLY_LAG_MONTHS`), then bounded ffill.
    4. Align Spot and VIX onto a common business-day index using bounded `.ffill()` ONLY.
    """
    spot_std = invert_usd_base_pairs(raw_spot)
    rates_dec = convert_rates_to_decimal(raw_rates)

    # Target calendar spans from start_date to the latest observed Spot FX date
    end_date = spot_std.dropna(how="all").index.max()
    bday_index = pd.bdate_range(start=pd.Timestamp(start_date), end=end_date, freq="B")
    bday_index.name = "Date"

    spot_aligned = align_to_business_days(
        spot_std,
        bday_index,
        max_ffill_days=MAX_FFILL_BDAYS_SPOT,
    )

    if rates_frequency == "daily":
        warmup_start = pd.Timestamp(start_date) - pd.tseries.offsets.BDay(
            max(DAILY_RATE_LAG_BDAYS + 5, 10)
        )
        warmup_bday_index = pd.bdate_range(start=warmup_start, end=end_date, freq="B")
        warmup_bday_index.name = "Date"

        rates_warmup = align_to_business_days(
            rates_dec,
            warmup_bday_index,
            max_ffill_days=MAX_FFILL_BDAYS_RATES_DAILY,
        )
        rates_lagged = apply_daily_rate_lag(rates_warmup, lag_bdays=DAILY_RATE_LAG_BDAYS)

        if raw_rates_monthly_fallback is not None and not raw_rates_monthly_fallback.empty:
            fb_dec = convert_rates_to_decimal(raw_rates_monthly_fallback)
            fb_lagged = apply_anti_lookahead_lag(fb_dec, lag_months=FRED_MONTHLY_LAG_MONTHS)
            fb_aligned = align_to_business_days(
                fb_lagged,
                warmup_bday_index,
                max_ffill_days=MAX_FFILL_BDAYS_RATES_MONTHLY,
            )
            for col in fb_aligned.columns:
                if col in rates_lagged.columns:
                    rates_lagged[col] = rates_lagged[col].combine_first(fb_aligned[col])

        rates_aligned = rates_lagged.reindex(bday_index)
    elif rates_frequency == "monthly":
        rates_lagged = apply_anti_lookahead_lag(rates_dec, lag_months=FRED_MONTHLY_LAG_MONTHS)
        rates_aligned = align_to_business_days(
            rates_lagged,
            bday_index,
            max_ffill_days=MAX_FFILL_BDAYS_RATES_MONTHLY,
        )
    else:
        raise ValueError(f"Unsupported rates_frequency '{rates_frequency}'. Use 'daily' or 'monthly'.")

    vix_aligned: Optional[pd.DataFrame] = None
    if raw_vix is not None:
        vix_aligned = align_to_business_days(
            raw_vix,
            bday_index,
            max_ffill_days=MAX_FFILL_BDAYS_SPOT,
        )

    return spot_aligned, rates_aligned, vix_aligned


def _persist_processed_datasets(
    spot_df: pd.DataFrame,
    rates_df: pd.DataFrame,
    vix_df: pd.DataFrame,
) -> None:
    """Write processed Parquet + CSV files and remove obsolete legacy `rates_3m_decimal.*` files."""
    _ensure_directories()
    spot_df.to_parquet(SPOT_PROCESSED_PATH)
    rates_df.to_parquet(RATES_PROCESSED_PATH)
    vix_df.to_parquet(VIX_PROCESSED_PATH)

    spot_df.to_csv(PROCESSED_DATA_DIR / "spot_xxx_usd.csv")
    rates_df.to_csv(PROCESSED_DATA_DIR / "rates_short_term_decimal.csv")
    vix_df.to_csv(PROCESSED_DATA_DIR / "vix_daily.csv")

    for legacy_path in (
        LEGACY_RATES_PROCESSED_PATH,
        PROCESSED_DATA_DIR / "rates_3m_decimal.csv",
    ):
        if legacy_path.exists():
            legacy_path.unlink()


def build_and_save_dataset(
    force_refresh: bool = False,
    strict_freshness: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download raw data (FRED H.10 Spot + Daily Rates + Monthly BoJ Fallback + VIX),
    validate raw freshness, process, and persist."""
    _ensure_directories()

    raw_spot = download_raw_spot(force_refresh=force_refresh)
    raw_rates = download_raw_rates(force_refresh=force_refresh)
    raw_rates_fb = download_raw_rates_monthly_fallback(force_refresh=force_refresh)
    raw_vix = download_raw_vix(force_refresh=force_refresh)

    validate_data_freshness(
        raw_spot=raw_spot,
        raw_rates=raw_rates,
        raw_rates_monthly_fallback=raw_rates_fb,
        strict=strict_freshness,
    )

    spot_df, rates_df, vix_df = process_market_data(
        raw_spot=raw_spot,
        raw_rates=raw_rates,
        raw_vix=raw_vix,
        raw_rates_monthly_fallback=raw_rates_fb,
        rates_frequency="daily",
    )
    assert vix_df is not None

    _persist_processed_datasets(spot_df, rates_df, vix_df)

    logger.info(
        "Saved processed datasets to %s (range %s to %s, %d business days).",
        PROCESSED_DATA_DIR,
        spot_df.index.min().strftime("%Y-%m-%d"),
        spot_df.index.max().strftime("%Y-%m-%d"),
        len(spot_df),
    )
    return spot_df, rates_df, vix_df


def refresh_market_data_live(
    timeout_sec: int = 8,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Safely attempt incremental live refresh of FRED H.10 Spot, FRED/BIS daily rates,
    BoJ monthly fallback, and VIX with short timeout.

    Validates raw freshness (`strict=True`) BEFORE updating `data/raw/` or `data/processed/`.
    If any download fails or fails freshness validation, preserves local cache intact and
    returns the cached processed dataset alongside per-source status strings.
    """
    _ensure_directories()
    status: Dict[str, str] = {}

    # 1. Spot FRED H.10
    try:
        cand_spot = download_raw_spot(
            force_refresh=True, timeout_sec=timeout_sec, save_to_disk=False
        )
        status["spot_fred"] = "refreshed"
    except (requests.RequestException, OSError, TimeoutError) as exc:
        logger.warning(
            "Live refresh of FRED H.10 spot failed due to network error (%s); short-circuiting to local cache.",
            exc,
        )
        status["spot_fred"] = "cached_fallback"
        status["rates_daily"] = "cached_fallback"
        status["rates_fallback"] = "cached_fallback"
        status["vix"] = "cached_fallback"
        status["validation"] = "cached_only"
        spot_df, rates_df, vix_df = load_processed_data(auto_build=True)
        return spot_df, rates_df, vix_df, status
    except Exception as exc:
        logger.warning("Live refresh of FRED H.10 spot failed (%s); keeping local cache.", exc)
        cand_spot = download_raw_spot(force_refresh=False)
        status["spot_fred"] = "cached_fallback"

    # 2. Daily short-term rates (FRED + BIS)
    try:
        cand_rates = download_raw_rates(
            force_refresh=True, timeout_sec=timeout_sec, save_to_disk=False
        )
        status["rates_daily"] = "refreshed"
    except Exception as exc:
        logger.warning("Live refresh of FRED/BIS daily rates failed (%s); keeping local cache.", exc)
        cand_rates = download_raw_rates(force_refresh=False)
        status["rates_daily"] = "cached_fallback"

    # 3. Monthly BoJ fallback
    try:
        cand_fb = download_raw_rates_monthly_fallback(
            force_refresh=True, timeout_sec=timeout_sec, save_to_disk=False
        )
        status["rates_fallback"] = "refreshed"
    except Exception as exc:
        logger.warning("Live refresh of monthly BoJ fallback failed (%s); keeping local cache.", exc)
        cand_fb = download_raw_rates_monthly_fallback(force_refresh=False)
        status["rates_fallback"] = "cached_fallback"

    # 4. VIX
    try:
        cand_vix = download_raw_vix(
            force_refresh=True, timeout_sec=timeout_sec, save_to_disk=False
        )
        status["vix"] = "refreshed"
    except Exception as exc:
        logger.warning("Live refresh of VIX failed (%s); keeping local cache.", exc)
        cand_vix = download_raw_vix(force_refresh=False)
        status["vix"] = "cached_fallback"

    any_refreshed = any(v == "refreshed" for v in status.values())
    if not any_refreshed:
        spot_df, rates_df, vix_df = load_processed_data(auto_build=True)
        status["validation"] = "cached_only"
        return spot_df, rates_df, vix_df, status

    try:
        validate_data_freshness(
            raw_spot=cand_spot,
            raw_rates=cand_rates,
            raw_rates_monthly_fallback=cand_fb,
            strict=True,
        )
        spot_df, rates_df, vix_df = process_market_data(
            raw_spot=cand_spot,
            raw_rates=cand_rates,
            raw_vix=cand_vix,
            raw_rates_monthly_fallback=cand_fb,
            rates_frequency="daily",
        )
        assert vix_df is not None

        # Only persist raw + processed files once freshness validation succeeds
        if status["spot_fred"] == "refreshed":
            cand_spot.to_csv(RAW_DATA_DIR / "spot_raw.csv")
        if status["rates_daily"] == "refreshed":
            cand_rates.to_csv(RAW_DATA_DIR / "rates_raw.csv")
        if status["rates_fallback"] == "refreshed":
            cand_fb.to_csv(RATES_FALLBACK_RAW_PATH)
        if status["vix"] == "refreshed":
            cand_vix.to_csv(RAW_DATA_DIR / "vix_raw.csv")
        _persist_processed_datasets(spot_df, rates_df, vix_df)
        status["validation"] = "ok"
        return spot_df, rates_df, vix_df, status
    except Exception as exc:
        logger.warning(
            "Refreshed dataset failed freshness/processing validation (%s); preserving local cache.",
            exc,
        )
        status["validation"] = f"fallback_due_to_error: {exc}"
        spot_df, rates_df, vix_df = load_processed_data(auto_build=True)
        return spot_df, rates_df, vix_df, status


def load_processed_data(
    auto_build: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed Spot FX, short-term Rates, and VIX from data/processed/."""
    rates_path = RATES_PROCESSED_PATH
    if not rates_path.exists() and not auto_build and LEGACY_RATES_PROCESSED_PATH.exists():
        rates_path = LEGACY_RATES_PROCESSED_PATH

    all_exist = (
        SPOT_PROCESSED_PATH.exists()
        and rates_path.exists()
        and VIX_PROCESSED_PATH.exists()
    )
    if not all_exist:
        if auto_build:
            return build_and_save_dataset(force_refresh=False)
        raise FileNotFoundError(
            f"Processed datasets missing in {PROCESSED_DATA_DIR}. "
            "Run build_and_save_dataset() first."
        )

    spot_df = pd.read_parquet(SPOT_PROCESSED_PATH)
    rates_df = pd.read_parquet(rates_path)
    vix_df = pd.read_parquet(VIX_PROCESSED_PATH)
    return spot_df, rates_df, vix_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_and_save_dataset(force_refresh=True)
