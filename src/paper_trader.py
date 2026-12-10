"""Live Paper Trading signal recorder and Live-vs-Backtest anti-look-ahead auditor.

Strict operational guardrails:
1. Official Close Only: Any candle fetched from Yahoo Finance with
   `index.date >= today_utc` is strictly discarded so an incomplete intraday
   bar is NEVER used or logged.
2. Frozen In-Sample Calibrated Config: Uses the exact frozen parameters from
   `src/config.py` (G10, L=252, alpha=0.60, risk_parity_dual, weekly, buffer=0.05,
   Vol Target 8%, 60d vol window, 4.0x leverage cap, regime_filter=False).
3. Idempotent Atomic Logging & Vintage Persistence: `record_daily_signal(dry_run=False)`
   writes one row per `signal_date` atomically to `data/paper_trading_log.csv` and
   persists the exact data vintage + buffer state (`prev_weights`) in
   `data/paper_vintages/`. When `dry_run=True`, NO files are created or modified.
4. Non-Tautological Audit: `audit_live_vs_backtest(tolerance=1e-6)` separates:
   - Causality audit: replays frozen data vintage extended with strictly future
     bars (`> signal_date`) using persisted buffer state (`prev_weights`),
     proving future bars never alter past weights (`< tolerance`).
   - Source reconciliation: compares logged weights against the latest current
     dataset (diagnosing FRED H.10 noon vs Yahoo close revisions separately).

CLI usage:
    python3 -m src.paper_trader --dry-run   # Compute & display today's closed signal without writing
    python3 -m src.paper_trader --record    # Record official closed signal to data/paper_trading_log.csv
    python3 -m src.paper_trader --audit     # Audit live log vs replayed backtest (< 1e-6)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_ALPHA,
    DEFAULT_EWMA_LAMBDA,
    DEFAULT_G10_METHOD,
    DEFAULT_MAX_LEVERAGE,
    DEFAULT_MOMENTUM_LOOKBACK,
    DEFAULT_REBALANCE_BUFFER,
    DEFAULT_REBALANCE_FREQ,
    DEFAULT_REGIME_RATIO_THRESHOLD,
    DEFAULT_REGIME_STRESS_ALPHA,
    DEFAULT_USE_ASYMMETRIC_VOL,
    DEFAULT_USE_REGIME_FILTER,
    DEFAULT_VOL_LOOKBACK,
    DEFAULT_VOL_TARGET,
    G10_CURRENCIES,
    MAX_FFILL_BDAYS_SPOT,
    MAX_STALE_RATE_BDAYS,
    PAPER_SPEC_MIN_DAYS,
    PAPER_TRADING_LOG_PATH,
    PAPER_VINTAGE_DIR,
    RAW_DATA_DIR,
)
from src.data_loader import (
    align_to_business_days,
    download_latest_spot_yfinance,
    load_processed_data,
    refresh_market_data_live,
)
from src.portfolio import PortfolioResult, build_portfolio, compute_ewma_state
from src.schemas import PaperTradingAuditResponse, PaperTradingRecord

logger = logging.getLogger(__name__)

# Persistent cache of closed Yahoo Finance tail bars used strictly after FRED H.10's last date
PAPER_SPOT_TAIL_PATH: Path = RAW_DATA_DIR / "paper_spot_tail.csv"

# Short-lived in-memory TTL cache (60s) to avoid back-to-back Yahoo Finance rate limits
_YF_TAIL_CACHE: Dict[str, Any] = {"key": None, "ts": 0.0, "df": None}
_YF_TAIL_TTL_SECONDS: float = 60.0

LOG_COLUMNS: List[str] = [
    "signal_date",
    "rebalance_date",
    "logged_at_utc",
    "spot_source",
    "data_vintage_hash",
    "gross_leverage",
    "vol_ratio",
    "regime_active",
] + list(G10_CURRENCIES)

_VINTAGE_WINDOW_BDAYS: int = 1200


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to CSV atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.stem}_",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _latest_rebalance_date(
    sig_ts: pd.Timestamp,
    freq: str = DEFAULT_REBALANCE_FREQ,
) -> str:
    """Return the latest scheduled rebalance date <= `sig_ts` as YYYY-MM-DD."""
    ts = pd.Timestamp(sig_ts).normalize()
    if freq == "daily":
        return ts.strftime("%Y-%m-%d")
    if freq == "weekly":
        days_since_fri = (ts.day_of_week - 4) % 7
        return (ts - pd.Timedelta(days=days_since_fri)).strftime("%Y-%m-%d")
    if freq == "monthly":
        bme = pd.offsets.BMonthEnd()
        return bme.rollback(ts).strftime("%Y-%m-%d")
    raise ValueError(f"Unsupported rebalance_freq '{freq}'.")


def _locked_rebalance_weights(
    log_path: Path,
    rebalance_date_str: str,
) -> Optional[Dict[str, Any]]:
    """Return the locked Friday weights for `rebalance_date_str`, if already logged.

    The first logged row of a rebalance week is the authoritative Friday decision.
    Later rows of the same week must carry those weights forward unchanged, even if
    the data source was revised in the meantime: a revision must never look like a
    mid-week rebalance. Returns None when no row exists yet for that rebalance date.
    """
    if not log_path.exists() or log_path.stat().st_size == 0:
        return None
    try:
        existing = pd.read_csv(log_path)
    except Exception:
        return None
    if existing.empty or "rebalance_date" not in existing.columns:
        return None
    same_week = existing[existing["rebalance_date"].astype(str) == rebalance_date_str]
    if same_week.empty:
        return None
    first = same_week.sort_values("signal_date").iloc[0]
    return {
        "signal_date": str(first["signal_date"]),
        "gross_leverage": float(first["gross_leverage"]),
        "weights": {ccy: float(first[ccy]) for ccy in G10_CURRENCIES},
    }


def _compute_vintage_hash(spot_slice: pd.DataFrame, rates_slice: pd.DataFrame) -> str:
    """Compute deterministic SHA-256 prefix over the exact input data vintage."""
    h = hashlib.sha256()
    h.update(spot_slice.round(10).to_csv().encode("utf-8"))
    h.update(b"|")
    h.update(rates_slice.round(10).to_csv().encode("utf-8"))
    return h.hexdigest()[:16]


def get_utc_today() -> date:
    """Return current UTC calendar date."""
    return datetime.now(timezone.utc).date()


def filter_official_closed_bars(
    df: pd.DataFrame,
    today_utc: Optional[date] = None,
) -> pd.DataFrame:
    """Strictly discard any bar dated on or after `today_utc` (intraday guardrail).

    Guarantees `result.index.date < today_utc` for every remaining row.
    """
    cutoff_day = today_utc if today_utc is not None else get_utc_today()
    if df.empty:
        return df.copy()
    mask = pd.Index(df.index.date) < cutoff_day
    return df.loc[mask].copy()


def build_live_dataset(
    save_tail: bool = False,
    today_utc: Optional[date] = None,
    force_refresh: bool = False,
    timeout_sec: int = 8,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Assemble full historical FRED H.10 dataset + officially closed Yahoo Finance tail.

    Offline by default (`force_refresh=False`): reads local processed data
    (FRED H.10 Spot + Taux courts quotidiens FRED/BIS) and cached `paper_spot_tail.csv`
    without making any blocking network call.

    When `force_refresh=True`, attempts incremental live refresh of FRED H.10 Spot,
    Taux courts quotidiens FRED/BIS, VIX, and officially closed Yahoo Finance bars
    (`index.date < today_utc`), falling back cleanly to local cache on failure.

    Returns:
        Tuple of (spot_live, rates_live, tail_source_label).
    """
    cutoff_day = today_utc if today_utc is not None else get_utc_today()
    refresh_status: Dict[str, str] = {}
    if force_refresh:
        hist_spot, hist_rates, _, refresh_status = refresh_market_data_live(timeout_sec=timeout_sec)
    else:
        hist_spot, hist_rates, _ = load_processed_data(auto_build=True)

    hist_spot = hist_spot[G10_CURRENCIES].copy()
    fred_last_date: pd.Timestamp = hist_spot.index.max()

    # Load any previously persisted closed tail bars (kept immutable for audit consistency)
    existing_tail = pd.DataFrame(columns=G10_CURRENCIES, dtype=float)
    if PAPER_SPOT_TAIL_PATH.exists():
        loaded_tail = pd.read_csv(PAPER_SPOT_TAIL_PATH, index_col=0, parse_dates=True)
        loaded_tail.index = pd.to_datetime(loaded_tail.index).normalize()
        loaded_tail = filter_official_closed_bars(loaded_tail, today_utc=cutoff_day)
        existing_tail = loaded_tail.loc[loaded_tail.index > fred_last_date, G10_CURRENCIES]

    yf_tail = pd.DataFrame(columns=G10_CURRENCIES, dtype=float)
    tail_source = "FRED_H10+CACHED_TAIL" if not existing_tail.empty else "FRED_H10_ONLY"

    network_unavailable = force_refresh and refresh_status.get("validation") == "cached_only"
    if force_refresh and not network_unavailable:
        # Fetch latest closed candles from Yahoo Finance (with 60s in-memory TTL cache)
        yf_start = (fred_last_date - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        cache_key = (cutoff_day.isoformat(), yf_start)
        now_ts = datetime.now(timezone.utc).timestamp()

        try:
            if (
                _YF_TAIL_CACHE["key"] == cache_key
                and _YF_TAIL_CACHE["df"] is not None
                and (now_ts - float(_YF_TAIL_CACHE["ts"])) < _YF_TAIL_TTL_SECONDS
            ):
                yf_tail = _YF_TAIL_CACHE["df"].copy()
            else:
                yf_raw = download_latest_spot_yfinance(
                    start_date=yf_start, timeout_sec=timeout_sec
                )
                yf_closed = filter_official_closed_bars(yf_raw, today_utc=cutoff_day)
                yf_tail = yf_closed.loc[
                    yf_closed.index > fred_last_date, G10_CURRENCIES
                ].dropna(how="any")
                if not yf_tail.empty:
                    _YF_TAIL_CACHE["key"] = cache_key
                    _YF_TAIL_CACHE["ts"] = now_ts
                    _YF_TAIL_CACHE["df"] = yf_tail.copy()

            if not yf_tail.empty:
                tail_source = "FRED_H10+YFINANCE_CLOSED"
        except Exception as exc:
            logger.warning(
                "Unable to fetch Yahoo Finance tail (%s); using FRED H.10 + cached tail.",
                exc,
            )
            tail_source = "FRED_H10+CACHED_TAIL" if not existing_tail.empty else "FRED_H10_ONLY"
    elif network_unavailable:
        logger.warning(
            "Network unavailable during live refresh (cached_only); skipping Yahoo Finance tail fetch."
        )

    # Combine tail: existing persisted closed bars take precedence over newly downloaded ones
    if not existing_tail.empty and not yf_tail.empty:
        new_dates = yf_tail.index.difference(existing_tail.index)
        merged_tail = pd.concat([existing_tail, yf_tail.loc[new_dates]]).sort_index()
    elif not existing_tail.empty:
        merged_tail = existing_tail.sort_index()
    else:
        merged_tail = yf_tail.sort_index()

    if save_tail and not merged_tail.empty:
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        merged_tail.index.name = "Date"
        merged_tail.to_csv(PAPER_SPOT_TAIL_PATH)

    # Concatenate historical FRED H.10 + closed live tail
    if not merged_tail.empty:
        spot_combined = pd.concat([hist_spot, merged_tail]).sort_index()
        spot_combined = spot_combined[~spot_combined.index.duplicated(keep="first")]
        end_date = spot_combined.index.max()
    else:
        spot_combined = hist_spot
        end_date = fred_last_date

    # Safety assertion: latest date must be strictly prior to today_utc
    assert end_date.date() < cutoff_day, (
        f"Intraday guardrail violation: latest bar {end_date.date()} >= UTC today {cutoff_day}"
    )

    bday_index = pd.bdate_range(start=hist_spot.index.min(), end=end_date, freq="B")
    bday_index.name = "Date"

    spot_live = align_to_business_days(
        spot_combined,
        bday_index,
        max_ffill_days=MAX_FFILL_BDAYS_SPOT,
    )
    rates_live = align_to_business_days(
        hist_rates,
        bday_index,
        max_ffill_days=MAX_STALE_RATE_BDAYS,
    )
    if not rates_live.empty and rates_live.iloc[-1].isna().any():
        stale_cols = [c for c in rates_live.columns if pd.isna(rates_live.iloc[-1][c])]
        logger.warning(
            "Stale rate(s) detected on latest live date %s (>%d bdays): %s",
            rates_live.index[-1].date(),
            MAX_STALE_RATE_BDAYS,
            stale_cols,
        )
    return spot_live, rates_live, tail_source


def _run_frozen_portfolio(
    spot: pd.DataFrame,
    rates: pd.DataFrame,
    initial_weights: Optional[Sequence[float]] = None,
    initial_ewma_state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> PortfolioResult:
    """Run the exact frozen In-Sample calibrated G10 model from `src/config.py`."""
    return build_portfolio(
        spot=spot,
        rates=rates,
        stage="stage_c",
        currencies=G10_CURRENCIES,
        g10_method=DEFAULT_G10_METHOD,  # type: ignore[arg-type]
        alpha=DEFAULT_ALPHA,
        momentum_lookback=DEFAULT_MOMENTUM_LOOKBACK,
        vol_target=DEFAULT_VOL_TARGET,
        vol_lookback=DEFAULT_VOL_LOOKBACK,
        max_leverage=DEFAULT_MAX_LEVERAGE,
        rebalance_freq=DEFAULT_REBALANCE_FREQ,  # type: ignore[arg-type]
        rebalance_buffer=DEFAULT_REBALANCE_BUFFER,
        use_regime_filter=DEFAULT_USE_REGIME_FILTER,
        regime_vol_ratio_threshold=DEFAULT_REGIME_RATIO_THRESHOLD,
        regime_stress_alpha=DEFAULT_REGIME_STRESS_ALPHA,
        apply_vol_target=True,
        use_asymmetric_vol=DEFAULT_USE_ASYMMETRIC_VOL,
        ewma_lambda=DEFAULT_EWMA_LAMBDA,
        initial_weights=initial_weights,
        initial_ewma_state=initial_ewma_state,
    )


def _save_vintage_snapshot(
    signal_ts: pd.Timestamp,
    spot_live: pd.DataFrame,
    rates_live: pd.DataFrame,
    portfolio: PortfolioResult,
    tail_source: str,
    vintage_hash: str,
    vintage_dir: Path,
) -> None:
    """Persist trailing data vintage + buffer state (`prev_weights`) + pre-window EWMA state."""
    vintage_dir.mkdir(parents=True, exist_ok=True)
    sig_date_str = signal_ts.strftime("%Y-%m-%d")

    spot_w = spot_live.loc[:signal_ts, G10_CURRENCIES].iloc[-_VINTAGE_WINDOW_BDAYS:].copy()
    rates_w = rates_live.loc[:signal_ts].iloc[-_VINTAGE_WINDOW_BDAYS:].copy()

    # Pre-window exact EWMA state so replaying `spot_w` matches full history (< 1e-12)
    ewma_cov_list: Optional[List[List[float]]] = None
    ewma_n_list: Optional[List[List[int]]] = None
    first_w_ts = spot_w.index[0]
    total_ret_full = portfolio.signal_bundle.total_returns
    if first_w_ts > total_ret_full.index[0]:
        pre_ret = total_ret_full.loc[total_ret_full.index < first_w_ts]
        ewma_cov, ewma_n = compute_ewma_state(pre_ret, ewma_lambda=DEFAULT_EWMA_LAMBDA)
        ewma_cov_list = ewma_cov.tolist()
        ewma_n_list = ewma_n.tolist()
        init_ewma: Optional[Tuple[np.ndarray, np.ndarray]] = (ewma_cov, ewma_n)
    else:
        init_ewma = None

    # Determine the buffer state right before the first active rebalance in the vintage window
    prev_weights: Optional[List[float]] = None
    probe = _run_frozen_portfolio(
        spot=spot_w,
        rates=rates_w,
        initial_weights=None,
        initial_ewma_state=init_ewma,
    )
    valid_idx = probe.weights.dropna(how="any").index
    if len(valid_idx) > 0:
        first_active_ts = valid_idx[0]
        prior_full = portfolio.weights.loc[:first_active_ts, G10_CURRENCIES].iloc[:-1].dropna(how="any")
        if not prior_full.empty:
            prev_weights = [float(prior_full.iloc[-1][c]) for c in G10_CURRENCIES]

    spot_w.to_parquet(vintage_dir / f"spot_{sig_date_str}.parquet")
    rates_w.to_parquet(vintage_dir / f"rates_{sig_date_str}.parquet")
    state_payload = {
        "signal_date": sig_date_str,
        "rebalance_date": _latest_rebalance_date(signal_ts),
        "data_vintage_hash": vintage_hash,
        "spot_source": tail_source,
        "rates_source": "Taux courts quotidiens FRED/BIS",
        "currencies": list(G10_CURRENCIES),
        "prev_weights": prev_weights,
        "ewma_cov": ewma_cov_list,
        "ewma_n": ewma_n_list,
    }
    (vintage_dir / f"state_{sig_date_str}.json").write_text(
        json.dumps(state_payload, indent=2),
        encoding="utf-8",
    )


def _format_signal_report(
    portfolio: PortfolioResult,
    spot_live: pd.DataFrame,
    rates_live: pd.DataFrame,
    tail_source: str,
    today_utc: date,
    dry_run: bool,
    weights_override: Optional[Dict[str, float]] = None,
    leverage_override: Optional[float] = None,
    lock_info: Optional[str] = None,
) -> str:
    """Format a clear terminal report in French of the latest officially closed G10 signal."""
    signal_ts: pd.Timestamp = portfolio.weights.index[-1]
    weights = portfolio.weights.loc[signal_ts]
    carry_sig = portfolio.signal_bundle.carry_signal.loc[signal_ts]
    mom_sig = portfolio.signal_bundle.momentum_signal.loc[signal_ts]
    comb_sig = portfolio.signal_bundle.combined_signal.loc[signal_ts]
    raw_carry = portfolio.signal_bundle.raw_carry.loc[signal_ts]
    raw_mom = portfolio.signal_bundle.raw_momentum.loc[signal_ts]
    carry_w = (
        portfolio.carry_sleeve_weights.loc[signal_ts]
        if portfolio.carry_sleeve_weights is not None
        else None
    )
    mom_w = (
        portfolio.momentum_sleeve_weights.loc[signal_ts]
        if portfolio.momentum_sleeve_weights is not None
        else None
    )
    gross_lev = float(portfolio.leverage.loc[signal_ts])
    if weights_override is not None:
        weights = pd.Series(
            {ccy: float(weights_override[ccy]) for ccy in G10_CURRENCIES}
        )
    if leverage_override is not None:
        gross_lev = float(leverage_override)
    net_exp = float(weights.sum())
    vol_ratio = float(portfolio.vol_ratio.loc[signal_ts])
    regime_active = bool(portfolio.regime_active.loc[signal_ts])

    bar = "=" * 108
    mode_tag = "DRY-RUN (AUCUNE ÉCRITURE CSV)" if dry_run else f"ENREGISTRÉ -> {PAPER_TRADING_LOG_PATH}"
    lines = [
        f"\n{bar}",
        f"  PAPER TRADING G10 — SIGNAL QUOTIDIEN OFFICIEL [{mode_tag}]",
        bar,
        f"  Date UTC courante       : {today_utc.isoformat()}",
        f"  Dernière clôture retenue: {signal_ts.strftime('%Y-%m-%d')}  (garde-fou < {today_utc.isoformat()} : OK)",
        f"  Source Spot / Taux      : {tail_source} | Taux courts quotidiens FRED/BIS",
    ]
    if lock_info is not None:
        lines.append(f"  {lock_info}")
    lines += [
        f"  Config figée (config.py): G10 (Neutre au panier G10) | L={DEFAULT_MOMENTUM_LOOKBACK}j | alpha={DEFAULT_ALPHA} | "
        f"{DEFAULT_G10_METHOD} | rebal={DEFAULT_REBALANCE_FREQ} (buf={DEFAULT_REBALANCE_BUFFER}) | "
        f"VolTarget={DEFAULT_VOL_TARGET:.0%} ({DEFAULT_VOL_LOOKBACK}j, cap {DEFAULT_MAX_LEVERAGE:.1f}x)",
        f"  Levier brut (sum |w|)   : {gross_lev:.4f}x  |  Exposition nette USD (sum w) : {net_exp:+.2e}",
        f"  Ratio Vol (20j / 252j)  : {vol_ratio:.3f}  |  Régime stress (>1.5)         : {regime_active}",
        "-" * 108,
    ]

    rows = []
    for ccy in G10_CURRENCIES:
        w = float(weights[ccy])
        side = "LONG" if w > 1e-9 else ("SHORT" if w < -1e-9 else "NEUTRE")
        row_dict: Dict[str, Any] = {
            "Devise": ccy,
            "Spot (XXX/USD)": f"{float(spot_live.loc[signal_ts, ccy]):.6f}",
            "Portage Brut": f"{float(raw_carry[ccy]):+.2%}",
            "Tend. 252j": f"{float(raw_mom[ccy]):+.2%}",
            "Sig. Carry": f"{float(carry_sig[ccy]):+.3f}",
            "Sig. Mom": f"{float(mom_sig[ccy]):+.3f}",
            "Sig. Comb": f"{float(comb_sig[ccy]):+.3f}",
        }
        if carry_w is not None and mom_w is not None:
            row_dict["Poche Carry"] = f"{float(carry_w[ccy]):+.2%}"
            row_dict["Poche Mom"] = f"{float(mom_w[ccy]):+.2%}"
        row_dict["Position"] = side
        row_dict["Poids Cible"] = f"{w:+.4%}"
        rows.append(row_dict)

    table_df = pd.DataFrame(rows).sort_values(
        by="Devise",
        key=lambda s: [float(weights[c]) for c in s],
        ascending=False,
    )
    lines.append(table_df.to_string(index=False))
    lines.append(bar + "\n")
    return "\n".join(lines)


def record_daily_signal(
    dry_run: bool = False,
    log_path: Path = PAPER_TRADING_LOG_PATH,
    today_utc: Optional[date] = None,
    vintage_dir: Optional[Path] = PAPER_VINTAGE_DIR,
    spot_live: Optional[pd.DataFrame] = None,
    rates_live: Optional[pd.DataFrame] = None,
    tail_source: Optional[str] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Compute target G10 weights using frozen config and optionally append to CSV log.

    Args:
        dry_run: If True, computes and prints the official closed-day signal without
            writing to `data/paper_trading_log.csv`, `paper_spot_tail.csv`, or `vintage_dir`.
        log_path: Destination CSV path (default `data/paper_trading_log.csv`).
        today_utc: Optional UTC date override (defaults to current UTC date).
        vintage_dir: Directory where data vintages and buffer states are persisted.
        spot_live: Optional pre-built live Spot DataFrame (used in hermetic tests).
        rates_live: Optional pre-built live Rates DataFrame (used in hermetic tests).
        tail_source: Optional source label override paired with injected DataFrames.
        force_refresh: If True, attempts live download before falling back to local cache.

    Returns:
        Dictionary containing the computed signal metadata and target weights.
    """
    cutoff_day = today_utc if today_utc is not None else get_utc_today()
    if spot_live is None or rates_live is None:
        spot_live, rates_live, built_source = build_live_dataset(
            save_tail=not dry_run,
            today_utc=cutoff_day,
            force_refresh=force_refresh,
        )
        eff_source = tail_source or built_source
    else:
        assert spot_live.index.max().date() < cutoff_day, (
            f"Intraday guardrail violation: latest bar {spot_live.index.max().date()} >= {cutoff_day}"
        )
        eff_source = tail_source or "INJECTED_TEST_DATA"

    portfolio = _run_frozen_portfolio(spot=spot_live, rates=rates_live)
    signal_ts: pd.Timestamp = portfolio.weights.index[-1]
    signal_date_str = signal_ts.strftime("%Y-%m-%d")
    rebalance_date_str = _latest_rebalance_date(signal_ts)
    vintage_hash = _compute_vintage_hash(
        spot_live.loc[:signal_ts, G10_CURRENCIES].iloc[-_VINTAGE_WINDOW_BDAYS:],
        rates_live.loc[:signal_ts].iloc[-_VINTAGE_WINDOW_BDAYS:],
    )

    weights_row = portfolio.weights.loc[signal_ts]
    gross_lev = float(portfolio.leverage.loc[signal_ts])
    vol_ratio = float(portfolio.vol_ratio.loc[signal_ts])
    regime_active = bool(portfolio.regime_active.loc[signal_ts])

    record: Dict[str, Any] = {
        "signal_date": signal_date_str,
        "rebalance_date": rebalance_date_str,
        "logged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "spot_source": eff_source,
        "data_vintage_hash": vintage_hash,
        "gross_leverage": round(gross_lev, 10),
        "vol_ratio": round(vol_ratio, 6) if np.isfinite(vol_ratio) else np.nan,
        "regime_active": regime_active,
    }
    for ccy in G10_CURRENCIES:
        record[ccy] = float(weights_row[ccy])

    # Verrouillage du vendredi : si un rebalancement a déjà été enregistré pour
    # cette semaine, les poids de ce vendredi sont figés. Une révision de source
    # (FRED H.10, clôture Yahoo) ne doit jamais produire un rebalancement en semaine.
    lock = _locked_rebalance_weights(log_path, rebalance_date_str)
    locked = bool(lock is not None and lock["signal_date"] != signal_date_str)
    lock_info: Optional[str] = None
    if locked:
        assert lock is not None
        for ccy in G10_CURRENCIES:
            record[ccy] = lock["weights"][ccy]
        record["gross_leverage"] = round(lock["gross_leverage"], 10)
        lock_info = (
            f"Poids VERROUILLÉS sur le rebalancement du {rebalance_date_str} "
            f"(signal {lock['signal_date']}) : aucun rebalancement en semaine, "
            f"même après révision de source."
        )
        logger.info(lock_info)

    print(
        _format_signal_report(
            portfolio=portfolio,
            spot_live=spot_live,
            rates_live=rates_live,
            tail_source=eff_source,
            today_utc=cutoff_day,
            dry_run=dry_run,
            weights_override={ccy: record[ccy] for ccy in G10_CURRENCIES} if locked else None,
            leverage_override=record["gross_leverage"] if locked else None,
            lock_info=lock_info,
        )
    )

    if not dry_run:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        new_row_df = pd.DataFrame([record])[LOG_COLUMNS]
        already_exists = False
        if log_path.exists() and log_path.stat().st_size > 0:
            existing = pd.read_csv(log_path)
            if signal_date_str in existing["signal_date"].astype(str).values:
                already_exists = True
                logger.info(
                    "Signal for %s already exists in %s; keeping original logged entry.",
                    signal_date_str,
                    log_path,
                )
            else:
                for col in LOG_COLUMNS:
                    if col not in existing.columns:
                        existing[col] = np.nan
                updated = pd.concat([existing[LOG_COLUMNS], new_row_df], ignore_index=True)
                updated = updated.sort_values("signal_date").reset_index(drop=True)
                _atomic_write_csv(updated, log_path)
                logger.info("Appended signal for %s to %s.", signal_date_str, log_path)
        else:
            _atomic_write_csv(new_row_df, log_path)
            logger.info("Created %s with initial signal for %s.", log_path, signal_date_str)

        # Une ligne verrouillée n'est pas une nouvelle décision : pas de nouvelle
        # vintage (la vintage du vendredi couvre le verrouillage).
        if not already_exists and not locked and vintage_dir is not None:
            _save_vintage_snapshot(
                signal_ts=signal_ts,
                spot_live=spot_live,
                rates_live=rates_live,
                portfolio=portfolio,
                tail_source=eff_source,
                vintage_hash=vintage_hash,
                vintage_dir=vintage_dir,
            )

    return record


def audit_live_vs_backtest(
    log_path: Path = PAPER_TRADING_LOG_PATH,
    tolerance: float = 1e-6,
    today_utc: Optional[date] = None,
    vintage_dir: Optional[Path] = PAPER_VINTAGE_DIR,
    spot_live: Optional[pd.DataFrame] = None,
    rates_live: Optional[pd.DataFrame] = None,
) -> PaperTradingAuditResponse:
    """Audit logged live decisions with two distinct checks:

    1. Source reconciliation (`source_reconciliation_max_abs_diff`, `records`): compares
       logged weights against a replay on the latest current dataset.
    2. Causality / non-look-ahead audit (`causality_max_abs_diff`, `causality_all_match`):
       for each entry with a saved vintage snapshot, appends strictly future bars
       (`> signal_date`) from the current dataset and replays with the saved buffer
       state (`prev_weights`) to prove future bars do not alter historical decisions.
    """
    if not log_path.exists() or log_path.stat().st_size == 0:
        return PaperTradingAuditResponse(
            n_days=0,
            max_abs_diff=0.0,
            tolerance=tolerance,
            all_match=True,
            records=[],
            n_distinct_rebalances=0,
            spec_min_days=PAPER_SPEC_MIN_DAYS,
            spec_compliant=False,
            causality_max_abs_diff=None,
            causality_all_match=None,
            source_reconciliation_max_abs_diff=0.0,
            reconciliation_note="Aucun enregistrement dans paper_trading_log.csv.",
        )

    log_df = pd.read_csv(log_path)
    if log_df.empty:
        return PaperTradingAuditResponse(
            n_days=0,
            max_abs_diff=0.0,
            tolerance=tolerance,
            all_match=True,
            records=[],
            n_distinct_rebalances=0,
            spec_min_days=PAPER_SPEC_MIN_DAYS,
            spec_compliant=False,
            causality_max_abs_diff=None,
            causality_all_match=None,
            source_reconciliation_max_abs_diff=0.0,
            reconciliation_note="Journal vide.",
        )

    if spot_live is None or rates_live is None:
        spot_live, rates_live, _ = build_live_dataset(save_tail=False, today_utc=today_utc)

    portfolio = _run_frozen_portfolio(spot=spot_live, rates=rates_live)

    audit_records: List[PaperTradingRecord] = []
    max_abs_diff = 0.0
    all_match = True
    rebalance_dates_seen = set()
    first_row_by_rebalance: Dict[str, Any] = {}
    n_locked = 0
    n_lock_violations = 0
    locked_replay_gap = 0.0

    causality_diffs: List[float] = []

    log_df = log_df.sort_values("signal_date").reset_index(drop=True)
    for _, row in log_df.iterrows():
        sig_date_str = str(row["signal_date"])
        sig_ts = pd.Timestamp(sig_date_str)

        if "rebalance_date" in log_df.columns and pd.notna(row.get("rebalance_date")):
            rb_str = str(row["rebalance_date"])
        else:
            rb_str = _latest_rebalance_date(sig_ts)
        rebalance_dates_seen.add(rb_str)

        # Ligne reportée en semaine : elle doit être identique à la première ligne
        # de sa semaine de rebalancement (verrouillage du vendredi), pas au rejeu
        # courant — une révision de source ne doit pas la faire bouger.
        is_carry_forward = rb_str in first_row_by_rebalance
        lock_ref = first_row_by_rebalance.get(rb_str)
        if not is_carry_forward:
            first_row_by_rebalance[rb_str] = row

        if sig_ts not in portfolio.weights.index:
            raise KeyError(
                f"Logged signal_date {sig_date_str} not found in replayed backtest index "
                f"({portfolio.weights.index.min().date()} .. {portfolio.weights.index.max().date()})."
            )

        bt_row = portfolio.weights.loc[sig_ts]
        if is_carry_forward:
            assert lock_ref is not None
            lock_diff = max(
                abs(float(row[c]) - float(lock_ref[c])) for c in G10_CURRENCIES
            )
            locked_replay_gap = max(
                locked_replay_gap,
                max(abs(float(row[c]) - float(bt_row[c])) for c in G10_CURRENCIES),
            )
            if lock_diff <= 1e-9:
                n_locked += 1
                for ccy in G10_CURRENCIES:
                    audit_records.append(
                        PaperTradingRecord(
                            date=sig_date_str,
                            currency=ccy,
                            live_weight=round(float(row[ccy]), 8),
                            backtest_weight=round(float(lock_ref[ccy]), 8),
                            weight_diff=0.0,
                            match=True,
                        )
                    )
                # Pas de volet causalité : une ligne verrouillée n'est pas une
                # nouvelle décision, sa vintage est celle du vendredi.
                continue
            n_lock_violations += 1
        for ccy in G10_CURRENCIES:
            live_w = float(row[ccy])
            bt_w = float(bt_row[ccy])
            diff = live_w - bt_w
            abs_diff = abs(diff)
            is_match = abs_diff < tolerance

            if abs_diff > max_abs_diff:
                max_abs_diff = abs_diff
            if not is_match:
                all_match = False

            audit_records.append(
                PaperTradingRecord(
                    date=sig_date_str,
                    currency=ccy,
                    live_weight=round(live_w, 8),
                    backtest_weight=round(bt_w, 8),
                    weight_diff=diff,
                    match=is_match,
                )
            )

        # Volet 2: Causality audit on saved frozen vintage + strictly future bars (> sig_ts)
        if vintage_dir is not None:
            state_path = vintage_dir / f"state_{sig_date_str}.json"
            spot_v_path = vintage_dir / f"spot_{sig_date_str}.parquet"
            rates_v_path = vintage_dir / f"rates_{sig_date_str}.parquet"
            if state_path.exists() and spot_v_path.exists() and rates_v_path.exists():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                spot_v = pd.read_parquet(spot_v_path)
                rates_v = pd.read_parquet(rates_v_path)
                spot_fut = spot_live.loc[spot_live.index > sig_ts, G10_CURRENCIES]
                rates_fut = rates_live.loc[rates_live.index > sig_ts, rates_v.columns]
                spot_ext = pd.concat([spot_v, spot_fut]).sort_index()
                spot_ext = spot_ext[~spot_ext.index.duplicated(keep="first")]
                rates_ext = pd.concat([rates_v, rates_fut]).sort_index()
                rates_ext = rates_ext[~rates_ext.index.duplicated(keep="first")]

                init_ewma_state: Optional[Tuple[np.ndarray, np.ndarray]] = None
                if state.get("ewma_cov") is not None and state.get("ewma_n") is not None:
                    init_ewma_state = (
                        np.asarray(state["ewma_cov"], dtype=float),
                        np.asarray(state["ewma_n"], dtype=int),
                    )

                p_caus = _run_frozen_portfolio(
                    spot=spot_ext,
                    rates=rates_ext,
                    initial_weights=state.get("prev_weights"),
                    initial_ewma_state=init_ewma_state,
                )
                c_row = p_caus.weights.loc[sig_ts]
                row_c_diff = max(abs(float(row[c]) - float(c_row[c])) for c in G10_CURRENCIES)
                causality_diffs.append(row_c_diff)

    n_days = int(log_df["signal_date"].nunique())
    n_distinct_rebalances = len(rebalance_dates_seen)
    caus_max = float(max(causality_diffs)) if causality_diffs else None
    caus_ok = bool(caus_max < tolerance) if caus_max is not None else None

    notes: List[str] = []
    if n_locked > 0:
        notes.append(
            f"{n_locked} ligne(s) reportée(s) en semaine, poids verrouillés sur le "
            f"rebalancement du vendredi (aucun rebalancement en semaine) ; écart max "
            f"vs rejeu courant {locked_replay_gap:.2e} (révision de source, attendu)."
        )
    if n_lock_violations > 0:
        notes.append(
            f"ALERTE VERROUILLAGE : {n_lock_violations} ligne(s) en semaine ont des "
            f"poids différents du rebalancement du vendredi enregistré."
        )
        all_match = False
    if caus_ok is True and not all_match:
        notes.append(
            f"Aucun biais temporel détecté (causalité vintage+futur={caus_max:.2e} < {tolerance:.1e}) ; "
            f"l'écart sur le dataset courant ({max_abs_diff:.2e}) provient d'une révision/remplacement de source "
            f"(ex. FRED H.10 noon remplaçant la clôture Yahoo ou mise à jour des taux)."
        )
    elif caus_ok is True:
        notes.append(
            f"Audit causalité sur {len(causality_diffs)} vintage(s) figée(s) étendue(s) par le futur : OK ({caus_max:.2e})."
        )
    elif caus_ok is False:
        notes.append(
            f"ALERTE CAUSALITÉ : écart {caus_max:.2e} >= {tolerance:.1e} après ajout de barres futures."
        )
    else:
        notes.append("Aucune vintage figée disponible pour l'audit causalité ; réconciliation sur dataset courant uniquement.")

    if n_days < PAPER_SPEC_MIN_DAYS or n_distinct_rebalances < 2:
        notes.append(
            f"Progression SPEC : {n_days}/{PAPER_SPEC_MIN_DAYS} jours enregistrés, "
            f"{n_distinct_rebalances} rebalancement(s) distinct(s) (cible >= 2)."
        )

    spec_compliant = (
        (n_days >= PAPER_SPEC_MIN_DAYS)
        and (n_distinct_rebalances >= 2)
        and bool(all_match if caus_ok is None else caus_ok)
    )

    return PaperTradingAuditResponse(
        n_days=n_days,
        max_abs_diff=float(max_abs_diff),
        tolerance=float(tolerance),
        all_match=all_match,
        records=audit_records,
        n_distinct_rebalances=n_distinct_rebalances,
        spec_min_days=PAPER_SPEC_MIN_DAYS,
        spec_compliant=spec_compliant,
        causality_max_abs_diff=caus_max,
        causality_all_match=caus_ok,
        source_reconciliation_max_abs_diff=float(max_abs_diff),
        reconciliation_note=" ".join(notes),
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dual-Factor FX G10 Paper Trading Recorder & Auditor"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and print today's official closed signal without writing CSV.",
    )
    group.add_argument(
        "--record",
        action="store_true",
        help="Compute and append today's official closed signal to data/paper_trading_log.csv.",
    )
    group.add_argument(
        "--audit",
        action="store_true",
        help="Compare data/paper_trading_log.csv against replayed backtest (tol < 1e-6).",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = _build_arg_parser().parse_args()

    if args.audit:
        res = audit_live_vs_backtest()
        print("\n" + "=" * 78)
        print("  AUDIT LIVE PAPER TRADING vs BACKTEST REJOUÉ")
        print("=" * 78)
        print(f"  Jours audités         : {res.n_days} (cible SPEC >= {res.spec_min_days}) | "
              f"Rebalancements distincts : {res.n_distinct_rebalances}")
        if res.causality_max_abs_diff is not None:
            print(f"  Audit causalité (vint): {res.causality_max_abs_diff:.3e} "
                  f"({'OK' if res.causality_all_match else 'ÉCART'})")
        print(f"  Réconciliation source : {res.max_abs_diff:.3e} (tolérance < {res.tolerance:.1e})")
        print(f"  Statut réconciliation : {'OK (MATCH EXACT)' if res.all_match else 'ÉCART SOURCE'}")
        print(f"  Conformité SPEC (>=5j): {'OUI' if res.spec_compliant else 'EN COURS'}")
        if res.reconciliation_note:
            print(f"  Diagnostic            : {res.reconciliation_note}")
        print("=" * 78 + "\n")
    elif args.record:
        record_daily_signal(dry_run=False)
    else:
        # Default safe mode: dry_run=True
        record_daily_signal(dry_run=True)


if __name__ == "__main__":
    main()
