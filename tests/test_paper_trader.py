"""Unit tests for paper_trader guardrails, atomic idempotent logging,
buffer state persistence, causality vs source-revision audit, and SPEC tracking.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ALL_RATE_CURRENCIES, DEFAULT_EWMA_LAMBDA, G10_CURRENCIES, PAPER_TRADING_LOG_PATH
from src.paper_trader import (
    _run_frozen_portfolio,
    audit_live_vs_backtest,
    build_live_dataset,
    filter_official_closed_bars,
    main as paper_trader_main,
    record_daily_signal,
)
from src.portfolio import compute_ewma_state


def _make_synthetic_market(n_days: int = 500, end_date: str = "2026-12-03", seed: int = 17):
    """Create a deterministic synthetic G10 Spot + Rates dataset ending on `end_date`."""
    rng = np.random.default_rng(seed)
    bidx = pd.bdate_range(end=pd.Timestamp(end_date), periods=n_days)
    rets = rng.normal(0.0, 0.0055, size=(n_days, len(G10_CURRENCIES)))
    spot = pd.DataFrame(np.exp(np.cumsum(rets, axis=0)), index=bidx, columns=G10_CURRENCIES)
    rates = pd.DataFrame(
        {ccy: 0.015 + 0.004 * i for i, ccy in enumerate(ALL_RATE_CURRENCIES)},
        index=bidx,
    )
    return spot, rates


def test_filter_official_closed_bars_enforces_intraday_guardrail():
    """Bars on or after `today_utc` must be strictly discarded."""
    idx = pd.to_datetime(["2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05"])
    df = pd.DataFrame({"EUR": [1.08, 1.09, 1.10, 1.11]}, index=idx)
    filtered = filter_official_closed_bars(df, today_utc=date(2026, 12, 4))
    assert list(filtered.index.strftime("%Y-%m-%d")) == ["2026-12-02", "2026-12-03"]
    assert all(dt < date(2026, 12, 4) for dt in filtered.index.date)


def test_record_daily_signal_dry_run_and_idempotence(tmp_path: Path):
    """dry_run writes nothing; repeated --record for same date stays idempotent."""
    spot, rates = _make_synthetic_market(n_days=480, end_date="2026-12-03")
    log_path = tmp_path / "paper_log.csv"
    vintage_dir = tmp_path / "vintages"
    cutoff = date(2026, 12, 4)

    rec_dry = record_daily_signal(
        dry_run=True,
        log_path=log_path,
        today_utc=cutoff,
        vintage_dir=vintage_dir,
        spot_live=spot,
        rates_live=rates,
    )
    assert rec_dry["signal_date"] == "2026-12-03"
    assert not log_path.exists()
    assert not vintage_dir.exists()

    rec1 = record_daily_signal(
        dry_run=False,
        log_path=log_path,
        today_utc=cutoff,
        vintage_dir=vintage_dir,
        spot_live=spot,
        rates_live=rates,
    )
    rec2 = record_daily_signal(
        dry_run=False,
        log_path=log_path,
        today_utc=cutoff,
        vintage_dir=vintage_dir,
        spot_live=spot,
        rates_live=rates,
    )
    df_log = pd.read_csv(log_path)
    assert len(df_log) == 1
    assert df_log.iloc[0]["signal_date"] == "2026-12-03"
    assert df_log.iloc[0]["data_vintage_hash"] == rec1["data_vintage_hash"]
    assert rec2["data_vintage_hash"] == rec1["data_vintage_hash"]
    assert (vintage_dir / "state_2026-12-03.json").exists()
    assert (vintage_dir / "spot_2026-12-03.parquet").exists()
    assert (vintage_dir / "rates_2026-12-03.parquet").exists()


def test_buffer_initial_weights_matches_full_history():
    """Running trailing 400d with saved `prev_weights` and `initial_ewma_state` matches
    full-history replay (< 1e-12) across the entire active trajectory.
    """
    spot, rates = _make_synthetic_market(n_days=650, end_date="2026-12-03")
    p_full = _run_frozen_portfolio(spot=spot, rates=rates)

    spot_w = spot.iloc[-400:]
    rates_w = rates.iloc[-400:]
    first_w_ts = spot_w.index[0]
    pre_ret = p_full.signal_bundle.total_returns.loc[:first_w_ts]
    ewma_cov, ewma_n = compute_ewma_state(pre_ret, ewma_lambda=DEFAULT_EWMA_LAMBDA)

    probe = _run_frozen_portfolio(
        spot=spot_w,
        rates=rates_w,
        initial_ewma_state=(ewma_cov, ewma_n),
    )
    first_active_ts = probe.weights.dropna(how="any").index[0]
    prior_row = p_full.weights.loc[:first_active_ts, G10_CURRENCIES].iloc[:-1].dropna(how="any").iloc[-1]
    prev_w = [float(prior_row[c]) for c in G10_CURRENCIES]

    p_sub = _run_frozen_portfolio(
        spot=spot_w,
        rates=rates_w,
        initial_weights=prev_w,
        initial_ewma_state=(ewma_cov, ewma_n),
    )
    sub_active = p_sub.weights.loc[first_active_ts:]
    full_active = p_full.weights.loc[first_active_ts:]
    max_diff = float((full_active - sub_active).abs().max().max())
    assert max_diff < 1e-12, f"Truncated replay with EWMA+buffer state drifted by {max_diff:.3e}"


def test_audit_separates_causality_from_source_revision(tmp_path: Path):
    """Future bars must pass causality (< 1e-12), while retroactive FRED-vs-Yahoo source
    revision on earlier bars is flagged strictly under source reconciliation, not causality.
    """
    spot_full, rates_full = _make_synthetic_market(n_days=500, end_date="2026-12-10")
    t0 = pd.Timestamp("2026-12-03")
    log_path = tmp_path / "paper_log.csv"
    vintage_dir = tmp_path / "vintages"

    record_daily_signal(
        dry_run=False,
        log_path=log_path,
        today_utc=date(2026, 12, 4),
        vintage_dir=vintage_dir,
        spot_live=spot_full.loc[:t0],
        rates_live=rates_full.loc[:t0],
        tail_source="FRED_H10+YFINANCE_CLOSED",
    )

    # Simulate later future days (Dec 4..Dec 10) + retroactive source revision covering Friday Nov 27
    # (large enough to exceed the 5% no-trade deadband)
    spot_revised = spot_full.copy()
    spot_revised.loc["2026-11-25":"2026-12-03", "EUR"] *= 1.15
    spot_revised.loc["2026-11-25":"2026-12-03", "JPY"] *= 0.85

    audit = audit_live_vs_backtest(
        log_path=log_path,
        tolerance=1e-6,
        today_utc=date(2026, 12, 11),
        vintage_dir=vintage_dir,
        spot_live=spot_revised,
        rates_live=rates_full,
    )
    assert audit.n_days == 1
    assert audit.causality_all_match is True
    assert audit.causality_max_abs_diff is not None
    assert audit.causality_max_abs_diff < 1e-12
    assert audit.all_match is False
    assert audit.source_reconciliation_max_abs_diff is not None
    assert audit.source_reconciliation_max_abs_diff > 1e-4
    assert audit.reconciliation_note is not None
    assert "Aucun biais temporel" in audit.reconciliation_note


def test_audit_tracks_distinct_rebalances_and_spec_compliance(tmp_path: Path):
    """5+ logged days spanning >= 2 Fridays with valid causality satisfy `spec_compliant`."""
    spot_full, rates_full = _make_synthetic_market(n_days=500, end_date="2026-12-11")
    log_path = tmp_path / "paper_log.csv"
    vintage_dir = tmp_path / "vintages"

    # Log 5 business days across two distinct Friday rebalances (Nov 27 & Dec 4)
    signal_days = ["2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"]
    for d_str in signal_days:
        ts = pd.Timestamp(d_str)
        record_daily_signal(
            dry_run=False,
            log_path=log_path,
            today_utc=(ts + pd.Timedelta(days=1)).date(),
            vintage_dir=vintage_dir,
            spot_live=spot_full.loc[:ts],
            rates_live=rates_full.loc[:ts],
        )

    audit = audit_live_vs_backtest(
        log_path=log_path,
        tolerance=1e-6,
        today_utc=date(2026, 12, 12),
        vintage_dir=vintage_dir,
        spot_live=spot_full,
        rates_live=rates_full,
    )
    assert audit.n_days == 5
    assert audit.n_distinct_rebalances == 2
    assert audit.causality_all_match is True
    assert audit.all_match is True
    assert audit.spec_compliant is True


def test_friday_weights_locked_against_midweek_source_revision(tmp_path: Path):
    """A source revision after Friday must not move mid-week weights (bug du 9 déc. 2026).

    Record Friday 2026-12-04, then revise the Dec 4 spot (révision FRED H.10) and
    record Wednesday 2026-12-08 : the Wednesday row must carry Friday's locked
    weights, its rebalance_date stays 2026-12-04, no new vintage is saved, and the
    audit still passes causality (locked rows are lock-checked, not replay-checked).
    """
    spot_full, rates_full = _make_synthetic_market(n_days=500, end_date="2026-12-08")
    log_path = tmp_path / "paper_log.csv"
    vintage_dir = tmp_path / "vintages"

    fri = record_daily_signal(
        dry_run=False,
        log_path=log_path,
        today_utc=date(2026, 12, 5),
        vintage_dir=vintage_dir,
        spot_live=spot_full.loc[:"2026-12-04"],
        rates_live=rates_full.loc[:"2026-12-04"],
        tail_source="FRED_H10_ONLY",
    )
    assert fri["signal_date"] == "2026-12-04"
    assert fri["rebalance_date"] == "2026-12-04"

    # Révision rétroactive FRED des barres du vendredi (assez forte pour déplacer la cible).
    spot_revised = spot_full.copy()
    spot_revised.loc["2026-11-25":"2026-12-04", "EUR"] *= 1.15
    spot_revised.loc["2026-11-25":"2026-12-04", "JPY"] *= 0.85

    # Garde-fou : sans le verrouillage, la cible recalculée du vendredi BOUGERAIT.
    pf_revised = _run_frozen_portfolio(spot_revised, rates_full)
    moved = max(
        abs(float(pf_revised.weights.loc["2026-12-04", c]) - float(fri[c]))
        for c in G10_CURRENCIES
    )
    assert moved > 1e-4, "revision too small to move Friday target; test is vacuous"

    wed = record_daily_signal(
        dry_run=False,
        log_path=log_path,
        today_utc=date(2026, 12, 9),
        vintage_dir=vintage_dir,
        spot_live=spot_revised,
        rates_live=rates_full,
        tail_source="FRED_H10_ONLY",
    )
    assert wed["signal_date"] == "2026-12-08"
    assert wed["rebalance_date"] == "2026-12-04"
    for ccy in G10_CURRENCIES:
        assert wed[ccy] == fri[ccy], f"{ccy} moved mid-week: {fri[ccy]} -> {wed[ccy]}"
    assert wed["gross_leverage"] == fri["gross_leverage"]
    assert not (vintage_dir / "state_2026-12-08.json").exists()

    df_log = pd.read_csv(log_path)
    assert len(df_log) == 2

    audit = audit_live_vs_backtest(
        log_path=log_path,
        tolerance=1e-6,
        today_utc=date(2026, 12, 10),
        vintage_dir=vintage_dir,
        spot_live=spot_revised,
        rates_live=rates_full,
    )
    assert audit.causality_all_match is True
    wed_records = [r for r in audit.records if r.date == "2026-12-08"]
    assert wed_records and all(r.match for r in wed_records)
    assert "verrouill" in (audit.reconciliation_note or "")


def test_build_live_dataset_offline_makes_no_network_calls(monkeypatch):
    """Offline mode (`force_refresh=False`) must never call yfinance or live refresh."""
    import src.paper_trader as pt

    def _boom(*_args, **_kwargs):
        raise AssertionError("Unexpected network call in offline mode!")

    monkeypatch.setattr(pt, "download_latest_spot_yfinance", _boom)
    monkeypatch.setattr(pt, "refresh_market_data_live", _boom)

    cutoff = date(2026, 12, 6)
    spot_live, rates_live, source = build_live_dataset(
        save_tail=False,
        today_utc=cutoff,
        force_refresh=False,
    )
    assert not spot_live.empty and not rates_live.empty
    assert spot_live.index.max().date() < cutoff
    assert int(spot_live.loc["2001-01-01":].isna().sum().sum()) == 0
    assert int(rates_live.loc["2001-01-01":].isna().sum().sum()) == 0
    assert source in {"FRED_H10+CACHED_TAIL", "FRED_H10_ONLY"}


def test_build_live_dataset_network_failure_falls_back_cleanly(monkeypatch):
    """When `force_refresh=True` and Yahoo Finance fails, `build_live_dataset` falls back
    gracefully to local cache without raising.
    """
    import src.paper_trader as pt
    from src.data_loader import load_processed_data

    spot_c, rates_c, vix_c = load_processed_data(auto_build=False)
    monkeypatch.setattr(
        pt,
        "refresh_market_data_live",
        lambda timeout_sec=8: (spot_c, rates_c, vix_c, {"validation": "cached_only"}),
    )

    def _yf_down(*_args, **_kwargs):
        raise ConnectionError("Simulated offline environment")

    monkeypatch.setattr(pt, "download_latest_spot_yfinance", _yf_down)

    cutoff = date(2026, 12, 6)
    spot_live, rates_live, source = build_live_dataset(
        save_tail=False,
        today_utc=cutoff,
        force_refresh=True,
    )
    assert not spot_live.empty and not rates_live.empty
    assert spot_live.index.max().date() < cutoff
    assert source in {"FRED_H10+CACHED_TAIL", "FRED_H10_ONLY"}


def test_paper_trader_cli_dry_run_and_audit_readonly(monkeypatch, capsys):
    """Verify `python -m src.paper_trader` CLI entrypoints (`--dry-run` & `--audit`)
    run cleanly without mutating `data/paper_trading_log.csv`.
    """
    import sys

    before_bytes = PAPER_TRADING_LOG_PATH.read_bytes()

    monkeypatch.setattr(sys, "argv", ["src.paper_trader", "--dry-run"])
    paper_trader_main()
    out_dry = capsys.readouterr().out
    assert "DRY-RUN" in out_dry

    monkeypatch.setattr(sys, "argv", ["src.paper_trader", "--audit"])
    paper_trader_main()
    out_audit = capsys.readouterr().out
    assert "AUDIT LIVE PAPER TRADING" in out_audit

    after_bytes = PAPER_TRADING_LOG_PATH.read_bytes()
    assert after_bytes == before_bytes


def test_real_paper_trading_log_five_days_spec_compliant():
    """Read-only verification that `data/paper_trading_log.csv` + `data/paper_vintages/`
    satisfy the 5-day, >=2-rebalance, <1e-12 causality SPEC contract.
    """
    before_bytes = PAPER_TRADING_LOG_PATH.read_bytes()
    spot_live, rates_live, _ = build_live_dataset(
        save_tail=False,
        today_utc=date(2026, 12, 6),
        force_refresh=False,
    )
    audit = audit_live_vs_backtest(
        log_path=PAPER_TRADING_LOG_PATH,
        tolerance=1e-6,
        today_utc=date(2026, 12, 6),
        spot_live=spot_live,
        rates_live=rates_live,
    )
    assert audit.n_days >= 5
    assert audit.n_distinct_rebalances >= 2
    assert audit.causality_all_match is True
    assert audit.causality_max_abs_diff is not None and audit.causality_max_abs_diff < 1e-12
    assert audit.spec_compliant is True
    assert PAPER_TRADING_LOG_PATH.read_bytes() == before_bytes
