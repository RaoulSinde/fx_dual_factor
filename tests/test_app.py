"""Black-box acceptance & offline-hygiene tests for the FastAPI web application (`app/`).

Covers 100% of FastAPI routes via `TestClient` (without any network calls) plus
strict offline, zero-Plotly, zero-CDN, DOM-contract, and French-language guardrails.
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import APP_DIR, STATIC_DIR, app
from src.config import G10_CURRENCIES, PAPER_SPEC_MIN_DAYS, PAPER_TRADING_LOG_PATH


@pytest.fixture(scope="module")
def client():
    """FastAPI TestClient with hard block against any outbound network calls."""

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError("Outbound network call is forbidden in offline app tests!")

    with (
        patch("src.paper_trader.download_latest_spot_yfinance", side_effect=_forbid_network),
        patch("src.paper_trader.refresh_market_data_live", side_effect=_forbid_network),
        TestClient(app) as test_client,
    ):
        yield test_client


# ---------------------------------------------------------------------------
# 1. HTML / Static / Docs / Favicon / Health
# ---------------------------------------------------------------------------


def test_root_html_tabs_dom_contracts_and_projector(client: TestClient):
    """GET / returns 200 with 5 tabs, contractual DOM IDs, Projector button, and no stale badges."""
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text

    # 5 tabs
    for tab_id in (
        "tab-overview",
        "tab-validation",
        "tab-simulator",
        "tab-desk",
        "tab-methodology",
    ):
        assert f'id="{tab_id}"' in html

    # Contractual DOM IDs
    assert 'id="chart-exp-sharpe-matrix"' in html
    assert 'id="chart-exp-tail-bars"' in html
    assert 'id="chart-exp-tail-dd"' in html

    # Projector Mode (P) button
    assert 'id="btn-projector-mode"' in html
    assert "Mode Projecteur" in html
    assert '<span class="kbd-hint">P</span>' in html

    # Forbidden stale markers
    assert "51/51 Tests Pytest" not in html
    assert "/docs" not in html


def test_favicon_and_disabled_cdn_docs(client: TestClient):
    """GET /favicon.ico serves local SVG; /docs and /redoc return 404 (disabled)."""
    fav = client.get("/favicon.ico")
    assert fav.status_code == 200
    assert "image/svg+xml" in fav.headers["content-type"]
    assert "<svg" in fav.text

    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404


def test_api_health_fields_and_paper_log_stats(client: TestClient):
    """GET /api/health returns 200 with paper log stats (>= 5 days) and zero missing post-2001."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()

    assert data["paper_log_days"] >= 5
    assert data["paper_distinct_rebalances"] >= 2
    assert data["paper_spec_min_days"] == PAPER_SPEC_MIN_DAYS == 5
    assert data["currencies"] == list(G10_CURRENCIES)
    assert all(v == 0 for v in data["missing_spot_after_2015"].values())
    assert all(v == 0 for v in data["missing_rates_after_2015"].values())


# ---------------------------------------------------------------------------
# 2. Backtest, Explorer Matrix & Progressive Routes
# ---------------------------------------------------------------------------


def test_backtest_default_diagnostics_populated(client: TestClient):
    """GET /api/backtest/default populates statistical validation, 6 crises, 5 drawdowns,
    4 VIX regimes, and 3 EWMA ablation rows.
    """
    resp = client.get("/api/backtest/default")
    assert resp.status_code == 200
    bt = resp.json()

    assert bt["statistical_validation"] is not None
    assert bt["statistical_validation"]["in_sample"] is not None
    assert bt["statistical_validation"]["out_of_sample"] is not None
    assert bt["statistical_validation"]["full"] is not None
    assert "48" in bt["statistical_validation"]["dsr"]
    assert "100" in bt["statistical_validation"]["dsr"]

    assert len(bt["crisis_windows"]) == 6
    assert len(bt["top_drawdowns"]) == 5
    assert len(bt["vix_regimes"]) == 4
    assert len(bt["ewma_ablation"]) == 3


def test_post_backtest_variants_and_error_codes(client: TestClient):
    """POST /api/backtest handles valid variants (200), domain errors (400), and Pydantic errors (422)."""
    resp_tc = client.post("/api/backtest", json={"transaction_cost_bps": 10.0})
    assert resp_tc.status_code == 200
    assert resp_tc.json()["config"]["transaction_cost_bps"] == pytest.approx(10.0)

    resp_no_ewma = client.post("/api/backtest", json={"use_asymmetric_vol": False})
    assert resp_no_ewma.status_code == 200
    assert resp_no_ewma.json()["config"]["use_asymmetric_vol"] is False

    # Invalid currency triggers ValueError/KeyError -> HTTP 400
    resp_400 = client.post("/api/backtest", json={"currencies": ["ZZZ"]})
    assert resp_400.status_code == 400

    # Invalid Pydantic enum / bounds -> HTTP 422
    resp_422_method = client.post("/api/backtest", json={"g10_method": "unknown_method"})
    assert resp_422_method.status_code == 422

    resp_422_alpha = client.post("/api/backtest", json={"alpha": 1.5})
    assert resp_422_alpha.status_code == 422


def test_explorer_sharpe_matrix_and_progressive_routes(client: TestClient):
    """GET /api/explorer/sharpe-matrix (4x7 and 5x6) and GET /api/progressive."""
    mat_resp = client.get("/api/explorer/sharpe-matrix")
    assert mat_resp.status_code == 200
    mat = mat_resp.json()
    assert len(mat["lookback_vs_alpha"]["sharpe"]) == 4
    assert len(mat["lookback_vs_alpha"]["sharpe"][0]) == 7
    assert len(mat["method_vs_alpha"]["sharpe"]) == 5
    assert len(mat["method_vs_alpha"]["sharpe"][0]) == 6

    prog_resp = client.get("/api/progressive")
    assert prog_resp.status_code == 200
    prog = prog_resp.json()
    assert [s["id"] for s in prog["stages"]] == ["stage_a", "stage_b", "stage_c"]
    assert set(prog["curves"].keys()) == {"stage_a", "stage_b", "stage_c"}
    assert "data_audit" in prog
    assert "frozen_config" in prog


# ---------------------------------------------------------------------------
# 3. SVG Chart Endpoints (100% French, zero Plotly)
# ---------------------------------------------------------------------------


def test_svg_chart_endpoints_and_french_labels(client: TestClient):
    """Verify all SVG chart routes return valid XML SVGs with French labels and 400 on empty tail items."""
    for view, expected_fr in (
        ("lookback_vs_alpha", "Sharpe (Calibration)"),
        ("method_vs_alpha", "Sharpe (Calibration)"),
    ):
        r = client.get(f"/api/charts/sharpe-matrix.svg?view={view}")
        assert r.status_code == 200
        assert "image/svg+xml" in r.headers["content-type"]
        assert "<svg" in r.text
        assert expected_fr in r.text

    r_mdd = client.get("/api/charts/oos-mdd.svg")
    assert r_mdd.status_code == 200
    assert "image/svg+xml" in r_mdd.headers["content-type"]
    assert "Perte Maximale Hors-échantillon (%)" in r_mdd.text

    r_crises = client.get("/api/charts/crisis-windows.svg")
    assert r_crises.status_code == 200
    assert "image/svg+xml" in r_crises.headers["content-type"]
    assert "Stratégie Combinée" in r_crises.text
    assert "Rendement cumulé" in r_crises.text

    r_desk_svg = client.get("/api/charts/desk-weights.svg")
    assert r_desk_svg.status_code == 200
    assert "image/svg+xml" in r_desk_svg.headers["content-type"]
    assert "Poids cible (% du capital)" in r_desk_svg.text

    # POST /api/charts/tail-risk: 400 on empty items, 200 with daily_svg & dd_svg on valid items
    r_empty = client.post("/api/charts/tail-risk", json={"items": []})
    assert r_empty.status_code == 400

    bt = client.get("/api/backtest/default").json()
    tr = bt["tail_risk"]["strategy"]["full"]
    payload = {
        "items": [
            {
                "label": "Stratégie Combinée",
                "color": "#1D4ED8",
                "highlight": True,
                "var_95": tr["var_95"],
                "cvar_95": tr["cvar_95"],
                "cvar_99": tr["cvar_99"],
                "cf_var_99": tr["cf_var_99"],
                "worst_1d": tr["worst_1d"],
                "max_drawdown": tr["max_drawdown"],
                "cdar_95": tr["cdar_95"],
                "worst_21d": tr["worst_21d"],
                "ulcer_index": tr["ulcer_index"],
            }
        ]
    }
    r_tail = client.post("/api/charts/tail-risk", json=payload)
    assert r_tail.status_code == 200
    tail_json = r_tail.json()
    assert "<svg" in tail_json["daily_svg"]
    assert "<svg" in tail_json["dd_svg"]
    assert "Perte journalière (%)" in tail_json["daily_svg"]
    assert "Indice d'Ulcer" in tail_json["dd_svg"]


# ---------------------------------------------------------------------------
# 4. Paper Trading / Desk Endpoints (Offline Default & Read-Only Dry-Run)
# ---------------------------------------------------------------------------


def test_paper_trade_endpoints_offline_audit_csv_and_dry_run(client: TestClient):
    """Verify current snapshot, audit, UTF-8 BOM FR CSV export, and dry_run=true record."""
    log_before = PAPER_TRADING_LOG_PATH.read_bytes()

    r_cur = client.get("/api/paper-trade/current")
    assert r_cur.status_code == 200
    cur = r_cur.json()
    assert cur["data_mode"] == "cached"
    assert "usd_rate_short_term" in cur
    assert len(cur["positions"]) == len(G10_CURRENCIES)
    required_pos_fields = {
        "rate_short_term",
        "sig_carry",
        "sig_momentum",
        "sig_combined",
        "carry_sleeve_weight",
        "momentum_sleeve_weight",
        "target_weight",
    }
    for pos in cur["positions"]:
        assert required_pos_fields.issubset(pos.keys())
        assert pos["carry_sleeve_weight"] is not None
        assert pos["momentum_sleeve_weight"] is not None

    r_audit = client.get("/api/paper-trade/audit")
    assert r_audit.status_code == 200
    audit = r_audit.json()
    assert audit["spec_compliant"] is True
    assert audit["causality_all_match"] is True
    assert audit["causality_max_abs_diff"] is not None and audit["causality_max_abs_diff"] < 1e-12

    r_csv = client.get("/api/paper-trade/export-csv")
    assert r_csv.status_code == 200
    assert r_csv.content.startswith(b"\xef\xbb\xbf")
    header_line = r_csv.content.decode("utf-8-sig").splitlines()[0]
    assert header_line == (
        "date_signal,devise,position,poids_cible,cours_spot,taux_court,"
        "portage_brut,tendance_252j,signal_portage,signal_tendance,signal_combine"
    )

    r_rec = client.post("/api/paper-trade/record?dry_run=true")
    assert r_rec.status_code == 200
    rec = r_rec.json()
    assert rec["dry_run"] is True
    assert rec["audit"]["spec_compliant"] is True
    assert PAPER_TRADING_LOG_PATH.read_bytes() == log_before


def test_desk_snapshot_locks_friday_weights_after_source_revision(monkeypatch, tmp_path):
    """Le Desk doit afficher les poids verrouillés du vendredi en semaine, même
    après une révision de source qui déplacerait la cible recalculée (bug du 9 déc. 2026)."""
    from datetime import date

    import numpy as np
    import pandas as pd

    from app import main as app_main
    from src.config import ALL_RATE_CURRENCIES
    from src.paper_trader import record_daily_signal

    rng = np.random.default_rng(17)
    bidx = pd.bdate_range(end=pd.Timestamp("2026-12-08"), periods=500)
    rets = rng.normal(0.0, 0.0055, size=(len(bidx), len(G10_CURRENCIES)))
    spot = pd.DataFrame(
        np.exp(np.cumsum(rets, axis=0)), index=bidx, columns=G10_CURRENCIES
    )
    rates = pd.DataFrame(
        {ccy: 0.015 + 0.004 * i for i, ccy in enumerate(ALL_RATE_CURRENCIES)},
        index=bidx,
    )

    log_path = tmp_path / "paper_log.csv"
    vintage_dir = tmp_path / "vintages"
    fri = record_daily_signal(
        dry_run=False,
        log_path=log_path,
        today_utc=date(2026, 12, 5),
        vintage_dir=vintage_dir,
        spot_live=spot.loc[:"2026-12-04"],
        rates_live=rates.loc[:"2026-12-04"],
        tail_source="FRED_H10_ONLY",
    )
    assert fri["signal_date"] == "2026-12-04"

    spot_revised = spot.copy()
    spot_revised.loc["2026-11-25":"2026-12-04", "EUR"] *= 1.15
    spot_revised.loc["2026-11-25":"2026-12-04", "JPY"] *= 0.85

    monkeypatch.setattr(app_main, "PAPER_TRADING_LOG_PATH", log_path)
    monkeypatch.setattr(
        app_main,
        "build_live_dataset",
        lambda save_tail=False, today_utc=None, force_refresh=False, timeout_sec=3: (
            spot_revised,
            rates,
            "FRED_H10_ONLY",
        ),
    )

    snap = app_main._build_live_snapshot_payload(force_refresh=False)
    assert snap["signal_date"] == "2026-12-08"
    assert snap["rebalance_date"] == "2026-12-04"
    assert snap["locked_rebalance_date"] == "2026-12-04"
    pos = {p["currency"]: p["target_weight"] for p in snap["positions"]}
    for ccy in G10_CURRENCIES:
        assert pos[ccy] == round(float(fri[ccy]), 6), f"{ccy} moved mid-week on Desk"
    assert snap["gross_leverage"] == round(float(fri["gross_leverage"]), 6)


# ---------------------------------------------------------------------------
# 5. Tab 5 Methodology / Experiments Endpoint & Sub-View DOM Contracts
# ---------------------------------------------------------------------------


def test_methodology_experiments_endpoint_and_tab5_subviews(client: TestClient):
    """GET /api/methodology/experiments returns 12 structured experiments offline and
    Tab 5 exposes all 4 sub-views without stale pre-refonte markers.
    """
    resp = client.get("/api/methodology/experiments")
    assert resp.status_code == 200
    payload = resp.json()

    assert payload["count"] == 12
    summary = payload["summary"]
    assert summary["total"] == 12
    assert summary["retenu"] + summary["arrete"] + summary["remplace"] == 12
    assert summary["retenu"] >= 1
    assert summary["arrete"] >= 1
    assert summary["remplace"] >= 1

    required_keys = {
        "experiment_id",
        "phase",
        "hypothesis",
        "tested_variants",
        "selection_metric_is",
        "status",
        "decision_label",
        "decision_and_reason",
        "oos_touched",
    }
    ids = []
    for item in payload["experiments"]:
        assert required_keys.issubset(item.keys())
        assert item["status"] in {"retenu", "arrete", "remplace"}
        ids.append(item["experiment_id"])
    assert ids == [f"EXP-{i:02d}" for i in range(1, 13)]
    serialized = str(payload)
    assert "47j" not in serialized
    assert "rates_3m_decimal" not in serialized
    assert "+3,53 %/an" not in serialized

    exp08 = next(item for item in payload["experiments"] if item["experiment_id"] == "EXP-08")
    assert "+0,515" in exp08["decision_and_reason"]
    assert "+0,512" in exp08["decision_and_reason"]

    html = client.get("/").text
    for subview_id in (
        "meth-view-genesis",
        "meth-view-equations",
        "meth-view-audit",
        "meth-view-limits",
    ):
        assert f'id="{subview_id}"' in html
    assert 'id="btn-meth-stress-10bps"' in html
    assert "Synthèse de la Simulation Active — 3 Modèles" in html
    assert "4 Modèles" not in html
    assert "47 jours de 2008" not in html

    # Mathematical & parity regressions (Iteration 2)
    assert "/ σ_i,panier] − μ_10" in html
    assert "− μ_10] / σ_i,panier" not in html
    assert "+0,515" in html
    assert "+3,53 %/an" not in html
    assert "|w_cible − w_préc| ≥ 0,05" in html

    css_text = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    assert ".formula-lg" not in css_text
    assert ".limit-card-lg" not in css_text
    assert "body.presentation-mode .header-meta {" not in css_text


# ---------------------------------------------------------------------------
# 6. Offline Hygiene, Zero Plotly, Zero CDN & Code Hygiene (`app/`)
# ---------------------------------------------------------------------------


def test_app_offline_hygiene_zero_plotly_zero_cdn_and_french_js():
    """Enforce zero Plotly, zero CDN, zero external HTTP(S) URLs, zero legacy bugs,
    and French visible labels across all hand-authored files in `app/`.
    """
    js_dir = STATIC_DIR / "js"
    expected_js = {
        "main.js",
        "overview.js",
        "validation.js",
        "simulator.js",
        "desk.js",
        "methodology.js",
        "utils.js",
    }
    for fname in expected_js:
        assert (js_dir / fname).is_file(), f"Missing frontend JS module: {fname}"

    target_files: list[Path] = [
        APP_DIR / "main.py",
        APP_DIR / "charts.py",
        STATIC_DIR / "index.html",
        STATIC_DIR / "styles.css",
        *sorted(js_dir.glob("*.js")),
    ]

    xml_ns_re = re.compile(r"https?://(?:www\.w3\.org/2000/svg|purl\.org/[^\s\"'<>]*)")
    forbidden_tokens = ("plotly", "cdn.", "unpkg", "jsdelivr", "cdnjs")

    for path in target_files:
        # Exclude vendor bundle explicitly
        assert "vendor" not in path.parts
        text = path.read_text(encoding="utf-8")
        low = text.lower()

        for tok in forbidden_tokens:
            assert tok not in low, f"Forbidden token '{tok}' found in {path}"

        cleaned = xml_ns_re.sub("", low)
        assert "http://" not in cleaned and "https://" not in cleaned, (
            f"Unexpected external http(s) URL in {path}"
        )

        # Regression / hygiene checks
        assert "bt.params" not in text, f"Legacy `bt.params` bug found in {path}"
        assert "font-weight: 650" not in low and "font-weight:650" not in low, (
            f"Invalid CSS font-weight 650 found in {path}"
        )
        assert "/docs" not in text, f"Forbidden `/docs` reference found in {path}"
        assert "51/51 Tests Pytest" not in text, f"Hardcoded pytest badge found in {path}"
        assert "./utils.js?" not in text, f"Divergent query-string utils import in {path}"

    # Verify French visible labels in each key JS module
    french_markers = {
        "main.js": "Chargement",
        "overview.js": "Stratégie Combinée",
        "validation.js": "Calibration",
        "simulator.js": "Simulation",
        "desk.js": "Enregistrer",
        "methodology.js": "Genèse",
        "utils.js": "Hors-échantillon",
    }
    for fname, marker in french_markers.items():
        content = (js_dir / fname).read_text(encoding="utf-8")
        assert marker in content, f"Expected French label '{marker}' in app/static/js/{fname}"
