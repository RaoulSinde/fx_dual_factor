"""Backend FastAPI pour la plateforme FX Bi-Facteur (Carry & Momentum G10).

100 % hors-ligne par défaut (zéro CDN, docs_url=None, redoc_url=None, favicon SVG local).
Toute logique quantitative réside exclusivement dans `src/*` ; `app/main.py` gère
le routage HTTP, le cache avec verrou single-flight par clé et les rendus SVG/CSV.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from app.charts import (
    render_crisis_windows_svg,
    render_desk_weights_svg,
    render_oos_mdd_bar_svg,
    render_sharpe_heatmap_svg,
    render_tail_risk_svgs,
)

from src.backtester import run_backtest
from src.config import (
    BACKTEST_START_DATE,
    DEFAULT_ALPHA,
    DEFAULT_EWMA_LAMBDA,
    DEFAULT_G10_METHOD,
    DEFAULT_MAX_LEVERAGE,
    DEFAULT_MOMENTUM_LOOKBACK,
    DEFAULT_REBALANCE_BUFFER,
    DEFAULT_REBALANCE_FREQ,
    DEFAULT_TC_BPS,
    DEFAULT_USE_ASYMMETRIC_VOL,
    DEFAULT_USE_REGIME_FILTER,
    DEFAULT_VOL_LOOKBACK,
    DEFAULT_VOL_TARGET,
    G10_CURRENCIES,
    IN_SAMPLE_END,
    IN_SAMPLE_START,
    OUT_OF_SAMPLE_START,
    PAPER_SPEC_MIN_DAYS,
    PAPER_TRADING_LOG_PATH,
    PROJECT_ROOT,
)
from src.data_loader import load_processed_data
from src.paper_trader import (
    _latest_rebalance_date,
    _locked_rebalance_weights,
    _run_frozen_portfolio,
    audit_live_vs_backtest,
    build_live_dataset,
    get_utc_today,
    record_daily_signal,
)
from src.portfolio import compute_in_sample_sharpe_matrices
from src.schemas import (
    BacktestRequest,
    BacktestResponse,
    G10PortfolioMethod,
    PaperTradingAuditResponse,
    RebalanceFrequency,
    UniverseStage,
)

logger = logging.getLogger(__name__)

APP_DIR: Path = Path(__file__).resolve().parent
STATIC_DIR: Path = APP_DIR / "static"

_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0%" stop-color="#0F172A"/>'
    '<stop offset="100%" stop-color="#1D4ED8"/>'
    '</linearGradient></defs>'
    '<rect width="32" height="32" rx="7" fill="url(#g)"/>'
    '<text x="16" y="21" text-anchor="middle" fill="#FFFFFF" '
    'font-family="DejaVu Sans Mono, monospace" font-size="13" font-weight="bold">FX</text>'
    '</svg>'
)

# Caches mémoire et verrous single-flight par clé (zéro contention GIL au démarrage)
_DATA_CACHE: Dict[str, Any] = {}
_RESULT_CACHE: Dict[str, Any] = {}
_BACKTEST_CACHE: "OrderedDict[str, BacktestResponse]" = OrderedDict()
_BACKTEST_CACHE_MAX: int = 48

_SINGLE_FLIGHT_LOCKS: Dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_BACKTEST_LRU_LOCK = threading.Lock()
_LIVE_SNAPSHOT_MEM_LOCK = threading.Lock()

T = TypeVar("T")


def _get_key_lock(key: str) -> threading.Lock:
    """Retourne un verrou dédié pour une clé de calcul donnée (pattern single-flight)."""
    with _LOCKS_GUARD:
        lock = _SINGLE_FLIGHT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SINGLE_FLIGHT_LOCKS[key] = lock
        return lock


def _single_flight_compute(
    cache_dict: Dict[str, Any],
    cache_key: str,
    compute_fn: Callable[[], T],
) -> T:
    """Garantit qu'un calcul coûteux identique n'est exécuté qu'une seule fois en parallèle."""
    if cache_key in cache_dict:
        return cache_dict[cache_key]
    lock = _get_key_lock(cache_key)
    with lock:
        if cache_key in cache_dict:
            return cache_dict[cache_key]
        val = compute_fn()
        cache_dict[cache_key] = val
        return val


def _backtest_cache_key(request: BacktestRequest) -> str:
    return json.dumps(request.model_dump(mode="json"), sort_keys=True)


def _run_cached_backtest(
    request: BacktestRequest,
    *,
    include_diagnostics: bool = False,
) -> BacktestResponse:
    """Exécute et met en cache un backtest avec déduplication single-flight."""
    sig = _backtest_cache_key(request)
    cache_key = f"{sig}|diag={int(include_diagnostics)}"

    with _BACKTEST_LRU_LOCK:
        cached = _BACKTEST_CACHE.get(cache_key)
        if cached is not None:
            _BACKTEST_CACHE.move_to_end(cache_key)
            return cached

    lock = _get_key_lock(f"backtest:{cache_key}")
    with lock:
        with _BACKTEST_LRU_LOCK:
            cached = _BACKTEST_CACHE.get(cache_key)
            if cached is not None:
                _BACKTEST_CACHE.move_to_end(cache_key)
                return cached

        spot, rates, vix = _get_market_data()
        res = run_backtest(
            request=request,
            spot=spot,
            rates=rates,
            vix=vix,
            include_diagnostics=include_diagnostics,
        )
        with _BACKTEST_LRU_LOCK:
            _BACKTEST_CACHE[cache_key] = res
            _BACKTEST_CACHE.move_to_end(cache_key)
            while len(_BACKTEST_CACHE) > _BACKTEST_CACHE_MAX:
                _BACKTEST_CACHE.popitem(last=False)
        return res


def _warmup_caches() -> None:
    """Pré-chauffe dans l'ordre léger les caches principaux sans saturer le GIL."""
    try:
        _get_market_data()
        get_default_backtest()
        get_progressive_story()
        get_explorer_sharpe_matrix()
        logger.info("Caches FastAPI principaux pré-chauffés avec succès.")
    except Exception as exc:  # pragma: no cover - warmup défensif
        logger.warning("Pré-chauffage arrière-plan ignoré : %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Démarre le pré-chauffage ordonné en tâche de fond au lancement du serveur."""
    thread = threading.Thread(target=_warmup_caches, name="fx-cache-warmup", daemon=True)
    thread.start()
    yield


app = FastAPI(
    title="Station FX Bi-Facteur — Portage & Tendance G10",
    description=(
        "Plateforme quantitative FX G10 combinant Portage (Risk-Parity sur panier G10) "
        "et Tendance (TSMOM 12M) sans look-ahead bias, 100 % hors-ligne."
    ),
    version="2.1.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_market_data():
    """Charge une seule fois en mémoire les séries traitées Spot, Taux courts et VIX."""
    if "bundle" in _DATA_CACHE:
        return _DATA_CACHE["bundle"]
    lock = _get_key_lock("market_data")
    with lock:
        if "bundle" not in _DATA_CACHE:
            spot, rates, vix = load_processed_data(auto_build=True)
            _DATA_CACHE["bundle"] = (spot, rates, vix)
        return _DATA_CACHE["bundle"]


def _read_paper_log_rows() -> List[Dict[str, Any]]:
    """Lit les enregistrements quotidiens de data/paper_trading_log.csv."""
    if not PAPER_TRADING_LOG_PATH.exists() or PAPER_TRADING_LOG_PATH.stat().st_size == 0:
        return []
    df = pd.read_csv(PAPER_TRADING_LOG_PATH)
    df = df.replace({np.nan: None})
    return df.to_dict(orient="records")


def _read_paper_log_stats() -> Dict[str, int]:
    """Calcule rapidement la progression du journal sans rejouer le backtest complet."""
    if not PAPER_TRADING_LOG_PATH.exists() or PAPER_TRADING_LOG_PATH.stat().st_size == 0:
        return {
            "paper_log_days": 0,
            "paper_distinct_rebalances": 0,
            "paper_spec_min_days": int(PAPER_SPEC_MIN_DAYS),
        }
    df = pd.read_csv(PAPER_TRADING_LOG_PATH)
    if df.empty:
        return {
            "paper_log_days": 0,
            "paper_distinct_rebalances": 0,
            "paper_spec_min_days": int(PAPER_SPEC_MIN_DAYS),
        }
    n_days = int(df["signal_date"].nunique()) if "signal_date" in df.columns else int(len(df))
    if "rebalance_date" in df.columns and df["rebalance_date"].notna().any():
        n_reb = int(df["rebalance_date"].dropna().nunique())
    elif "signal_date" in df.columns:
        n_reb = len({_latest_rebalance_date(pd.Timestamp(d)) for d in df["signal_date"].dropna()})
    else:
        n_reb = 0
    return {
        "paper_log_days": n_days,
        "paper_distinct_rebalances": n_reb,
        "paper_spec_min_days": int(PAPER_SPEC_MIN_DAYS),
    }


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Sert l'application web locale (HTML/CSS/ES Modules)."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Fichier frontend index.html introuvable.")
    return FileResponse(str(index_path))


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> Response:
    """Sert une icône SVG locale minimale (zéro 404 console, zéro requête externe)."""
    return Response(content=_FAVICON_SVG, media_type="image/svg+xml; charset=utf-8")


@app.get("/api/health")
def get_health() -> Dict[str, Any]:
    """Retourne l'état d'intégrité des données et la progression légère du journal."""
    spot, rates, _ = _get_market_data()
    spot_post = spot.loc[BACKTEST_START_DATE:]
    rates_post = rates.loc[BACKTEST_START_DATE:]
    latest_date = spot.index[-1]
    log_stats = _read_paper_log_stats()

    return {
        "start_date": spot.index.min().strftime("%Y-%m-%d"),
        "end_date": latest_date.strftime("%Y-%m-%d"),
        "n_business_days": int(len(spot)),
        "currencies": list(G10_CURRENCIES),
        "missing_spot_after_2015": {c: int(spot_post[c].isna().sum()) for c in G10_CURRENCIES},
        "missing_rates_after_2015": {
            c: int(rates_post[c].isna().sum()) for c in ["USD"] + G10_CURRENCIES
        },
        "latest_spot": {c: round(float(spot.loc[latest_date, c]), 6) for c in G10_CURRENCIES},
        "latest_rates": {
            c: round(float(rates.loc[latest_date, c]), 6) for c in ["USD"] + G10_CURRENCIES
        },
        **log_stats,
    }


@app.get("/api/backtest/default", response_model=BacktestResponse)
def get_default_backtest() -> BacktestResponse:
    """Retourne le backtest officiel figé avec diagnostics statistiques & ablation EWMA."""

    def _compute() -> BacktestResponse:
        req = BacktestRequest()
        return _run_cached_backtest(req, include_diagnostics=True)

    return _single_flight_compute(_RESULT_CACHE, "default_backtest", _compute)


@app.post("/api/backtest", response_model=BacktestResponse)
def post_backtest(request: BacktestRequest) -> BacktestResponse:
    """Exécute un backtest interactif du Simulateur A/B (rapide, sans diagnostics lourds)."""
    try:
        default_sig = _backtest_cache_key(BacktestRequest())
        if _backtest_cache_key(request) == default_sig and "default_backtest" in _RESULT_CACHE:
            return _RESULT_CACHE["default_backtest"]
        return _run_cached_backtest(request, include_diagnostics=False)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Erreur d'exécution du backtest")
        raise HTTPException(status_code=500, detail=f"Erreur backtest : {exc}") from exc


@app.get("/api/explorer/sharpe-matrix")
def get_explorer_sharpe_matrix() -> Dict[str, Any]:
    """Calcule et met en cache les matrices Sharpe en Calibration via `src.portfolio`."""

    def _compute() -> Dict[str, Any]:
        spot, rates, _ = _get_market_data()
        return compute_in_sample_sharpe_matrices(spot=spot, rates=rates)

    return _single_flight_compute(_RESULT_CACHE, "sharpe_matrix", _compute)


@app.get("/api/progressive")
def get_progressive_story() -> Dict[str, Any]:
    """Calcule et met en cache la démarche de diversification (1 paire -> 2 paires -> G10)."""

    def _compute() -> Dict[str, Any]:
        spot, rates, vix = _get_market_data()

        common_kwargs = dict(
            alpha=DEFAULT_ALPHA,
            momentum_lookback=DEFAULT_MOMENTUM_LOOKBACK,
            vol_target=DEFAULT_VOL_TARGET,
            vol_lookback=DEFAULT_VOL_LOOKBACK,
            max_leverage=DEFAULT_MAX_LEVERAGE,
            rebalance_freq=RebalanceFrequency(DEFAULT_REBALANCE_FREQ),
            rebalance_buffer=DEFAULT_REBALANCE_BUFFER,
            g10_method=G10PortfolioMethod(DEFAULT_G10_METHOD),
            use_regime_filter=DEFAULT_USE_REGIME_FILTER,
            transaction_cost_bps=DEFAULT_TC_BPS,
            start_date=IN_SAMPLE_START,
            split_date=OUT_OF_SAMPLE_START,
        )

        stage_a = run_backtest(
            BacktestRequest(stage=UniverseStage.STAGE_A, **common_kwargs),
            spot=spot,
            rates=rates,
            vix=vix,
            include_diagnostics=False,
        )
        stage_b = run_backtest(
            BacktestRequest(stage=UniverseStage.STAGE_B, **common_kwargs),
            spot=spot,
            rates=rates,
            vix=vix,
            include_diagnostics=False,
        )
        stage_c = get_default_backtest()

        nok_ret_mar20 = None
        if pd.Timestamp("2020-03-20") in spot.index and "NOK" in spot.columns:
            nok_chg = spot["NOK"].pct_change().loc[pd.Timestamp("2020-03-20")]
            if np.isfinite(nok_chg):
                nok_ret_mar20 = round(float(nok_chg), 6)

        jpy_cum_ret = None
        if "JPY" in spot.columns:
            jpy_22_24 = spot.loc["2022-01-01":"2024-12-31", "JPY"].dropna()
            if len(jpy_22_24) >= 2:
                jpy_cum_ret = round(float((jpy_22_24.iloc[-1] / jpy_22_24.iloc[0]) - 1.0), 6)

        return {
            "frozen_config": {
                "momentum_lookback": DEFAULT_MOMENTUM_LOOKBACK,
                "alpha": DEFAULT_ALPHA,
                "g10_method": DEFAULT_G10_METHOD,
                "rebalance_freq": DEFAULT_REBALANCE_FREQ,
                "rebalance_buffer": DEFAULT_REBALANCE_BUFFER,
                "vol_target": DEFAULT_VOL_TARGET,
                "vol_lookback": DEFAULT_VOL_LOOKBACK,
                "max_leverage": DEFAULT_MAX_LEVERAGE,
                "transaction_cost_bps": DEFAULT_TC_BPS,
                "use_regime_filter": DEFAULT_USE_REGIME_FILTER,
                "in_sample": f"{IN_SAMPLE_START} → {IN_SAMPLE_END}",
                "out_of_sample": f"{OUT_OF_SAMPLE_START} → {spot.index.max().strftime('%Y-%m-%d')}",
            },
            "data_audit": {
                "source_spot": "FRED H.10 (Taux de change officiels midi de la Fed)",
                "source_rates": "Taux courts quotidiens FRED + BIS WS_CBPOL (décalage +1j ouvré ; repli BoJ +2 mois)",
                "nok_2020_03_20_fred_ret": nok_ret_mar20,
                "nok_2020_03_20_yahoo_bad_tick": 0.3935,
                "jpy_2022_2024_cum_ret": jpy_cum_ret,
                "missing_after_2015": 0,
                "date_range": f"{spot.index.min().strftime('%Y-%m-%d')} → {spot.index.max().strftime('%Y-%m-%d')}",
            },
            "dates": [pt.date for pt in stage_c.equity_curve],
            "curves": {
                "stage_a": [pt.strategy for pt in stage_a.equity_curve],
                "stage_b": [pt.strategy for pt in stage_b.equity_curve],
                "stage_c": [pt.strategy for pt in stage_c.equity_curve],
            },
            "rolling_corr": {
                "dates": stage_c.factor_correlation.rolling_dates if stage_c.factor_correlation else [],
                "stage_b": stage_b.factor_correlation.rolling_corr if stage_b.factor_correlation else [],
                "stage_c": stage_c.factor_correlation.rolling_corr if stage_c.factor_correlation else [],
            },
            "stages": [
                {
                    "id": "stage_a",
                    "title": "1 Paire — EUR/USD",
                    "subtitle": "Signaux Time-Series directionnels · Vol cible 8 %",
                    "currencies": stage_a.currencies_used,
                    "metrics_full": stage_a.metrics_full.model_dump(),
                    "metrics_in_sample": stage_a.metrics_in_sample.model_dump() if stage_a.metrics_in_sample else None,
                    "metrics_out_of_sample": stage_a.metrics_out_of_sample.model_dump() if stage_a.metrics_out_of_sample else None,
                },
                {
                    "id": "stage_b",
                    "title": "2 Paires — EUR/USD + JPY/USD",
                    "subtitle": "Décorrélation Portage vs Tendance sur deux devises majeures",
                    "currencies": stage_b.currencies_used,
                    "metrics_full": stage_b.metrics_full.model_dump(),
                    "metrics_in_sample": stage_b.metrics_in_sample.model_dump() if stage_b.metrics_in_sample else None,
                    "metrics_out_of_sample": stage_b.metrics_out_of_sample.model_dump() if stage_b.metrics_out_of_sample else None,
                },
                {
                    "id": "stage_c",
                    "title": "Portefeuille G10 — 9 Paires vs USD (Retenu)",
                    "subtitle": "Risk-Parity Dual : Portage neutre au panier G10 (10 devises) + TSMOM 12M · Hebdo + Buffer 0.05",
                    "currencies": stage_c.currencies_used,
                    "metrics_full": stage_c.metrics_full.model_dump(),
                    "metrics_in_sample": stage_c.metrics_in_sample.model_dump() if stage_c.metrics_in_sample else None,
                    "metrics_out_of_sample": stage_c.metrics_out_of_sample.model_dump() if stage_c.metrics_out_of_sample else None,
                },
            ],
        }

    return _single_flight_compute(_RESULT_CACHE, "progressive", _compute)


@app.get("/api/methodology/experiments")
def get_methodology_experiments() -> Dict[str, Any]:
    """Retourne le registre structuré des expériences de recherche (100 % hors-ligne)."""

    def _compute() -> Dict[str, Any]:
        csv_path = PROJECT_ROOT / "research" / "experiment_registry.csv"
        if not csv_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Registre research/experiment_registry.csv introuvable.",
            )
        experiments: List[Dict[str, str]] = []
        summary: Dict[str, int] = {"total": 0, "retenu": 0, "arrete": 0, "remplace": 0}
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                exp_id = (row.get("experiment_id") or "").strip()
                if not exp_id:
                    continue
                status = (row.get("status") or "retenu").strip().lower()
                if status not in ("retenu", "arrete", "remplace"):
                    status = "retenu"
                experiments.append(
                    {
                        "experiment_id": exp_id,
                        "phase": (row.get("phase") or "").strip(),
                        "hypothesis": (row.get("hypothesis") or "").strip(),
                        "tested_variants": (row.get("tested_variants") or "").strip(),
                        "selection_metric_is": (row.get("selection_metric_is") or "").strip(),
                        "status": status,
                        "decision_label": (row.get("decision_label") or "").strip(),
                        "decision_and_reason": (row.get("decision_and_reason") or "").strip(),
                        "oos_touched": (row.get("oos_touched") or "Non").strip(),
                    }
                )
                summary["total"] += 1
                summary[status] += 1
        return {
            "count": len(experiments),
            "summary": summary,
            "experiments": experiments,
        }

    try:
        return _single_flight_compute(_RESULT_CACHE, "experiment_registry", _compute)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Erreur lecture registre experiment_registry.csv")
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lecture registre des expériences : {exc}",
        ) from exc


def _build_live_snapshot_payload(force_refresh: bool) -> Dict[str, Any]:
    """Construit le payload complet du dernier portefeuille G10 clôturé."""
    today_utc = get_utc_today()
    try:
        spot_live, rates_live, tail_source = build_live_dataset(
            save_tail=False,
            today_utc=today_utc,
            force_refresh=force_refresh,
            timeout_sec=3,
        )
    except Exception as exc:
        logger.warning("Jeu de données live indisponible (%s) ; repli cache local FRED H.10.", exc)
        spot_hist, rates_hist, _ = _get_market_data()
        spot_live = spot_hist[G10_CURRENCIES].copy()
        rates_live = rates_hist[["USD"] + G10_CURRENCIES].copy()
        tail_source = "FRED_H10_CACHE_LOCAL"

    data_mode = "live" if "YFINANCE" in tail_source else "cached"
    portfolio = _run_frozen_portfolio(spot=spot_live, rates=rates_live)
    sig_ts: pd.Timestamp = portfolio.weights.index[-1]

    weights = portfolio.weights.loc[sig_ts]
    gross_lev = float(portfolio.leverage.loc[sig_ts])
    # Verrouillage du vendredi : si un rebalancement a déjà été enregistré pour
    # cette semaine, le Desk affiche ses poids figés — une révision de source
    # ne doit jamais y apparaître comme un rebalancement en semaine.
    locked_rebalance_date: Optional[str] = None
    lock = _locked_rebalance_weights(
        PAPER_TRADING_LOG_PATH, _latest_rebalance_date(sig_ts)
    )
    if lock is not None and lock["signal_date"] != sig_ts.strftime("%Y-%m-%d"):
        locked_rebalance_date = str(lock["signal_date"])
        weights = pd.Series(
            {ccy: float(lock["weights"][ccy]) for ccy in G10_CURRENCIES}
        )
        gross_lev = float(lock["gross_leverage"])
    carry_sig = portfolio.signal_bundle.carry_signal.loc[sig_ts]
    mom_sig = portfolio.signal_bundle.momentum_signal.loc[sig_ts]
    comb_sig = portfolio.signal_bundle.combined_signal.loc[sig_ts]
    raw_carry = portfolio.signal_bundle.raw_carry.loc[sig_ts]
    raw_mom = portfolio.signal_bundle.raw_momentum.loc[sig_ts]
    carry_w = (
        portfolio.carry_sleeve_weights.loc[sig_ts]
        if portfolio.carry_sleeve_weights is not None
        else None
    )
    mom_w = (
        portfolio.momentum_sleeve_weights.loc[sig_ts]
        if portfolio.momentum_sleeve_weights is not None
        else None
    )

    positions = []
    for ccy in G10_CURRENCIES:
        w = float(weights[ccy])
        side = "LONG" if w > 1e-9 else ("SHORT" if w < -1e-9 else "NEUTRE")
        positions.append(
            {
                "currency": ccy,
                "spot": round(float(spot_live.loc[sig_ts, ccy]), 6),
                "rate_short_term": round(float(rates_live.loc[sig_ts, ccy]), 6),
                "raw_carry": round(float(raw_carry[ccy]), 6),
                "raw_momentum": round(float(raw_mom[ccy]), 6),
                "sig_carry": round(float(carry_sig[ccy]), 4),
                "sig_momentum": round(float(mom_sig[ccy]), 4),
                "sig_combined": round(float(comb_sig[ccy]), 4),
                "carry_sleeve_weight": round(float(carry_w[ccy]), 6) if carry_w is not None else None,
                "momentum_sleeve_weight": round(float(mom_w[ccy]), 6) if mom_w is not None else None,
                "side": side,
                "target_weight": round(w, 6),
            }
        )

    positions.sort(key=lambda r: (r["target_weight"], r["sig_combined"]), reverse=True)
    vol_ratio_val = float(portfolio.vol_ratio.loc[sig_ts])

    return {
        "today_utc": today_utc.isoformat(),
        "signal_date": sig_ts.strftime("%Y-%m-%d"),
        "rebalance_date": _latest_rebalance_date(sig_ts),
        "locked_rebalance_date": locked_rebalance_date,
        "spot_source": tail_source,
        "data_mode": data_mode,
        "gross_leverage": round(gross_lev, 6),
        "net_exposure": round(float(weights.sum()), 12),
        "vol_ratio": round(vol_ratio_val, 4) if np.isfinite(vol_ratio_val) else None,
        "regime_active": bool(portfolio.regime_active.loc[sig_ts]),
        "usd_rate_short_term": round(float(rates_live.loc[sig_ts, "USD"]), 6),
        "frozen_config": {
            "momentum_lookback": DEFAULT_MOMENTUM_LOOKBACK,
            "alpha": DEFAULT_ALPHA,
            "g10_method": DEFAULT_G10_METHOD,
            "rebalance_freq": DEFAULT_REBALANCE_FREQ,
            "rebalance_buffer": DEFAULT_REBALANCE_BUFFER,
            "vol_target": DEFAULT_VOL_TARGET,
            "max_leverage": DEFAULT_MAX_LEVERAGE,
            "use_asymmetric_vol": DEFAULT_USE_ASYMMETRIC_VOL,
            "ewma_lambda": DEFAULT_EWMA_LAMBDA,
            "use_regime_filter": DEFAULT_USE_REGIME_FILTER,
        },
        "positions": positions,
        "log_history": _read_paper_log_rows(),
    }


def _compute_live_snapshot(force_refresh: bool = False) -> Dict[str, Any]:
    """Calcule le dernier portefeuille G10 clôturé avec cache 60 s et mode hors-ligne par défaut."""
    if not force_refresh:
        with _LIVE_SNAPSHOT_MEM_LOCK:
            cached = _RESULT_CACHE.get("live_snapshot")
            if cached is not None and (time.monotonic() - cached["ts"]) < 60.0:
                snapshot = dict(cached["data"])
            else:
                snapshot = None
        if snapshot is not None:
            snapshot["log_history"] = _read_paper_log_rows()
            return snapshot

        lock = _get_key_lock("live_snapshot")
        with lock:
            with _LIVE_SNAPSHOT_MEM_LOCK:
                cached = _RESULT_CACHE.get("live_snapshot")
                if cached is not None and (time.monotonic() - cached["ts"]) < 60.0:
                    snapshot = dict(cached["data"])
                else:
                    snapshot = None
            if snapshot is not None:
                snapshot["log_history"] = _read_paper_log_rows()
                return snapshot

            result = _build_live_snapshot_payload(force_refresh=False)
            with _LIVE_SNAPSHOT_MEM_LOCK:
                _RESULT_CACHE["live_snapshot"] = {"ts": time.monotonic(), "data": result}
            return result

    refresh_lock = _get_key_lock("live_refresh")
    with refresh_lock:
        result = _build_live_snapshot_payload(force_refresh=True)
        with _LIVE_SNAPSHOT_MEM_LOCK:
            _RESULT_CACHE["live_snapshot"] = {"ts": time.monotonic(), "data": result}
        return result


@app.get("/api/paper-trade/current")
def get_paper_trade_current(
    force_refresh: bool = Query(
        default=False,
        description="Si vrai, force le rafraîchissement réseau (hors-ligne par défaut).",
    ),
) -> Dict[str, Any]:
    """Retourne le dernier portefeuille cible G10 clôturé (100 % hors-ligne par défaut)."""
    try:
        return _compute_live_snapshot(force_refresh=force_refresh)
    except Exception as exc:
        logger.exception("Erreur calcul signal Paper Trading")
        raise HTTPException(status_code=500, detail=f"Erreur Paper Trading : {exc}") from exc


@app.get("/api/paper-trade/audit", response_model=PaperTradingAuditResponse)
def get_paper_trade_audit() -> PaperTradingAuditResponse:
    """Audit causalité & réconciliation du journal Paper Trading (hors-ligne par défaut)."""
    try:
        def _compute() -> PaperTradingAuditResponse:
            spot_live, rates_live, _ = build_live_dataset(
                save_tail=False,
                today_utc=get_utc_today(),
                force_refresh=False,
            )
            return audit_live_vs_backtest(spot_live=spot_live, rates_live=rates_live)

        return _single_flight_compute(_RESULT_CACHE, "live_audit", _compute)
    except Exception as exc:
        logger.exception("Erreur audit Paper Trading")
        raise HTTPException(status_code=500, detail=f"Erreur audit : {exc}") from exc


@app.get("/api/charts/sharpe-matrix.svg")
def get_sharpe_matrix_svg(
    view: str = Query(
        default="lookback_vs_alpha",
        pattern="^(lookback_vs_alpha|method_vs_alpha)$",
    ),
) -> Response:
    """Retourne le SVG vectoriel de la matrice de sensibilité Sharpe en Calibration."""
    cache_key = f"svg_sharpe_matrix_{view}"

    def _compute() -> str:
        matrix_payload = get_explorer_sharpe_matrix()
        mat = matrix_payload.get(view)
        if not mat:
            raise HTTPException(status_code=404, detail=f"Vue matrice inconnue : {view}")
        return render_sharpe_heatmap_svg(mat)

    svg = _single_flight_compute(_RESULT_CACHE, cache_key, _compute)
    return Response(content=svg, media_type="image/svg+xml; charset=utf-8")


@app.get("/api/charts/oos-mdd.svg")
def get_oos_mdd_svg() -> Response:
    """Retourne le SVG vectoriel comparant la Perte Maximale Hors-échantillon."""

    def _compute() -> str:
        bt = get_default_backtest()
        items = [
            {"label": "Stratégie Combinée", "val": bt.metrics_out_of_sample.max_drawdown * 100.0, "color": "#047857"},
            {"label": "Momentum Seul", "val": bt.benchmark_metrics["momentum_only"].out_of_sample.max_drawdown * 100.0, "color": "#0F766E"},
            {"label": "Carry Seul", "val": bt.benchmark_metrics["carry_only"].out_of_sample.max_drawdown * 100.0, "color": "#B45309"},
        ]
        return render_oos_mdd_bar_svg(items)

    svg = _single_flight_compute(_RESULT_CACHE, "svg_oos_mdd", _compute)
    return Response(content=svg, media_type="image/svg+xml; charset=utf-8")


@app.get("/api/charts/crisis-windows.svg")
def get_crisis_windows_svg() -> Response:
    """Retourne le SVG vectoriel comparant Stratégie vs Carry vs Momentum sur 6 crises."""

    def _compute() -> str:
        bt = get_default_backtest()
        windows = [cw.model_dump() for cw in (bt.crisis_windows or [])]
        if not windows:
            raise HTTPException(status_code=404, detail="Données de crises historiques indisponibles.")
        return render_crisis_windows_svg(windows)

    svg = _single_flight_compute(_RESULT_CACHE, "svg_crisis_windows", _compute)
    return Response(content=svg, media_type="image/svg+xml; charset=utf-8")


@app.post("/api/charts/tail-risk")
def post_tail_risk_svgs(payload: Dict[str, Any] = Body(...)) -> Dict[str, str]:
    """Retourne les deux SVG vectoriels d'analyse des risques extrêmes."""
    items = payload.get("items") or []
    if not items:
        raise HTTPException(status_code=400, detail="Liste d'éléments Tail Risk manquante.")
    try:
        return render_tail_risk_svgs(items)
    except Exception as exc:
        logger.exception("Erreur rendu SVG Tail Risk")
        raise HTTPException(status_code=500, detail=f"Erreur rendu SVG : {exc}") from exc


@app.get("/api/charts/desk-weights.svg")
def get_desk_weights_svg(
    force_refresh: bool = Query(default=False),
) -> Response:
    """Retourne le SVG vectoriel des poids cibles G10 (partage le cache snapshot 60 s)."""
    try:
        snapshot = _compute_live_snapshot(force_refresh=force_refresh)
        svg = render_desk_weights_svg(snapshot["positions"])
        return Response(content=svg, media_type="image/svg+xml; charset=utf-8")
    except Exception as exc:
        logger.exception("Erreur rendu SVG poids Desk")
        raise HTTPException(status_code=500, detail=f"Erreur rendu SVG : {exc}") from exc


@app.get("/api/paper-trade/export-csv")
def export_paper_trade_csv() -> Response:
    """Télécharge le dernier portefeuille cible G10 en CSV UTF-8 BOM (en-têtes 100 % FR)."""
    try:
        snapshot = _compute_live_snapshot(force_refresh=False)
        buf = io.StringIO()
        fieldnames = [
            "date_signal",
            "devise",
            "position",
            "poids_cible",
            "cours_spot",
            "taux_court",
            "portage_brut",
            "tendance_252j",
            "signal_portage",
            "signal_tendance",
            "signal_combine",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for pos in snapshot["positions"]:
            writer.writerow(
                {
                    "date_signal": snapshot["signal_date"],
                    "devise": pos["currency"],
                    "position": pos["side"],
                    "poids_cible": pos["target_weight"],
                    "cours_spot": pos["spot"],
                    "taux_court": pos["rate_short_term"],
                    "portage_brut": pos["raw_carry"],
                    "tendance_252j": pos["raw_momentum"],
                    "signal_portage": pos["sig_carry"],
                    "signal_tendance": pos["sig_momentum"],
                    "signal_combine": pos["sig_combined"],
                }
            )
        filename = f"poids_cibles_g10_{snapshot['signal_date']}.csv"
        csv_bom = "\ufeff" + buf.getvalue()
        return Response(
            content=csv_bom,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as exc:
        logger.exception("Erreur export CSV portefeuille cible")
        raise HTTPException(status_code=500, detail=f"Erreur export CSV : {exc}") from exc


@app.post("/api/paper-trade/record")
def post_paper_trade_record(
    dry_run: bool = Query(
        default=False,
        description="Si vrai, simule le signal sans écrire dans data/paper_trading_log.csv.",
    ),
    force_refresh: bool = Query(
        default=False,
        description="Si vrai, tente une actualisation réseau avant d'enregistrer.",
    ),
) -> Dict[str, Any]:
    """Enregistre le dernier signal G10 clôturé dans le journal CSV et retourne l'audit."""
    try:
        record = record_daily_signal(dry_run=dry_run, force_refresh=force_refresh)
        if not dry_run:
            with _LIVE_SNAPSHOT_MEM_LOCK:
                _RESULT_CACHE.pop("live_snapshot", None)
            _RESULT_CACHE.pop("live_audit", None)

        def _compute_audit() -> PaperTradingAuditResponse:
            spot_live, rates_live, _ = build_live_dataset(
                save_tail=False,
                today_utc=get_utc_today(),
                force_refresh=False,
            )
            return audit_live_vs_backtest(spot_live=spot_live, rates_live=rates_live)

        audit = _single_flight_compute(_RESULT_CACHE, "live_audit", _compute_audit)
        return {
            "dry_run": dry_run,
            "force_refresh": force_refresh,
            "recorded": record,
            "log_history": _read_paper_log_rows(),
            "audit": audit.model_dump(),
        }
    except Exception as exc:
        logger.exception("Erreur enregistrement signal Paper Trading")
        raise HTTPException(status_code=500, detail=f"Erreur enregistrement : {exc}") from exc
