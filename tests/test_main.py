"""Acceptance and non-regression tests for the autonomous production entrypoint `main.py`."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import main as prod_main
from src.config import (
    BACKTEST_START_DATE,
    DEFAULT_MAX_LEVERAGE,
    G10_CURRENCIES,
    PAPER_TRADING_LOG_PATH,
    PROJECT_ROOT,
)
from src.paper_trader import _run_frozen_portfolio, build_live_dataset


def test_main_offline_no_record_generates_valid_csvs_and_matches_src(tmp_path: Path):
    """Running `main.py --offline --no-record --output <tmp_path>` must produce both
    daily and today CSVs with 0 NaNs, date < today_utc, leverage <= 4.0x, exact
    agreement (< 1e-12) with `src/`, and zero mutation of `data/paper_trading_log.csv`.
    """
    log_before = PAPER_TRADING_LOG_PATH.read_bytes()
    out_daily = tmp_path / "portfolio_weights_daily.csv"
    out_today = tmp_path / "poids_cibles_du_jour.csv"

    exit_code = prod_main.main(
        [
            "--offline",
            "--no-record",
            "--output",
            str(out_daily),
            "--capital",
            "250000",
        ]
    )
    assert exit_code == 0
    assert out_daily.exists()
    assert out_today.exists()
    assert PAPER_TRADING_LOG_PATH.read_bytes() == log_before

    # 1. Validate full daily weights CSV
    df_daily = pd.read_csv(out_daily)
    expected_cols = ["Date"] + list(G10_CURRENCIES) + ["Exposition_Nette_USD", "Levier_Brut"]
    assert list(df_daily.columns) == expected_cols
    assert len(df_daily) > 6500
    assert not df_daily.isna().any().any()

    dates = pd.to_datetime(df_daily["Date"])
    today_utc = datetime.now(timezone.utc).date()
    assert dates.min() >= pd.Timestamp(BACKTEST_START_DATE)
    assert dates.max().date() < today_utc
    assert (df_daily["Levier_Brut"] <= DEFAULT_MAX_LEVERAGE + 1e-9).all()

    net_usd_expected = -df_daily[G10_CURRENCIES].sum(axis=1)
    assert np.allclose(df_daily["Exposition_Nette_USD"], net_usd_expected, atol=1e-10)

    # 2. Exact match (< 1e-12) against src/ engine
    spot_live, rates_live, _ = build_live_dataset(
        save_tail=False,
        today_utc=today_utc,
        force_refresh=False,
    )
    port = _run_frozen_portfolio(spot=spot_live, rates=rates_live)
    expected_hist = port.weights.loc[BACKTEST_START_DATE:, G10_CURRENCIES]
    assert len(df_daily) == len(expected_hist)
    max_diff = float(
        np.max(
            np.abs(
                df_daily[G10_CURRENCIES].to_numpy(dtype=float)
                - expected_hist.to_numpy(dtype=float)
            )
        )
    )
    assert max_diff < 1e-12, f"main.py output diverged from src/ by {max_diff:.3e}"

    # 3. Validate French operational daily sheet (UTF-8 BOM)
    raw_today = out_today.read_bytes()
    assert raw_today.startswith(b"\xef\xbb\xbf"), "Expected UTF-8 BOM for French Excel compatibility."
    df_today = pd.read_csv(out_today, encoding="utf-8-sig")
    assert len(df_today) == len(G10_CURRENCIES)
    assert not df_today.isna().any().any()
    assert list(df_today.columns) == [
        "Date_Signal",
        "Devise",
        "Position",
        "Poids_Cible",
        "Notional_Cible_USD",
        "Cours_Spot",
        "Taux_Court",
        "Portage_Brut",
        "Tendance_252j",
        "Signal_Carry",
        "Signal_Momentum",
        "Signal_Combine",
    ]
    assert set(df_today["Devise"]) == set(G10_CURRENCIES)
    assert set(df_today["Position"]).issubset({"LONG", "SHORT", "NEUTRE"})
    assert np.allclose(
        df_today["Notional_Cible_USD"],
        df_today["Poids_Cible"] * 250_000.0,
        atol=0.05,
    )


def test_main_audit_readonly_on_real_log(capsys):
    """`main.py --audit` must pass (exit 0) on the real Paper Trading journal (>= 5 days) without mutating it."""
    log_before = PAPER_TRADING_LOG_PATH.read_bytes()
    exit_code = prod_main.main(["--audit"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "AUDIT DE CAUSALITÉ" in out
    assert "Conformité SPEC (>= 5j) : OUI" in out
    assert PAPER_TRADING_LOG_PATH.read_bytes() == log_before


def test_main_rejects_non_positive_capital():
    """Passing --capital <= 0 must abort via argparse with non-zero exit."""
    with pytest.raises(SystemExit) as exc_info:
        prod_main.main(["--offline", "--no-record", "--capital", "-100"])
    assert exc_info.value.code != 0


def test_main_subprocess_autonomous_execution(tmp_path: Path):
    """Verify `python main.py --offline --no-record --output <tmp>` runs autonomously as CLI."""
    out_csv = tmp_path / "cli_weights.csv"
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "main.py"),
            "--offline",
            "--no-record",
            "--output",
            str(out_csv),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"main.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_csv.exists()
    assert (tmp_path / "poids_cibles_du_jour.csv").exists()
