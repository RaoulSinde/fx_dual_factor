"""Point d'entrée autonome de production — Stratégie FX G10 Bi-Facteur (Carry & Momentum).

Conforme au cahier des charges Master 222 (Partie 2 — Production) :
- Flux réseau unique via `build_live_dataset` (téléchargement incrémental FRED H.10,
  taux courts quotidiens FRED/BIS, VIX et clôtures Yahoo Finance < today_utc avec
  repli automatique et sûr sur le cache local, ou 100 % hors-ligne via `--offline`).
- Calcul du portefeuille G10 figé (configuration calibrée In-Sample `src/config.py`).
- Contrôle strict des invariants avant écriture (zéro bougie intraday, zéro NaN,
  levier brut <= 4.0x).
- Sauvegarde systématique :
    1) `outputs/portfolio_weights_daily.csv` (ou `--output`) : historique quotidien complet
    2) `outputs/poids_cibles_du_jour.csv` : fiche opérationnelle du jour (UTF-8 BOM)
    3) Journal idempotent `data/paper_trading_log.csv` + vintage (sauf si `--no-record`)

Usage :
    python main.py [--offline] [--output PATH] [--capital FLOAT] [--no-record] [--audit]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BACKTEST_START_DATE,
    DEFAULT_ALPHA,
    DEFAULT_DAILY_WEIGHTS_OUTPUT_PATH,
    DEFAULT_G10_METHOD,
    DEFAULT_MAX_LEVERAGE,
    DEFAULT_MOMENTUM_LOOKBACK,
    DEFAULT_REBALANCE_BUFFER,
    DEFAULT_REBALANCE_FREQ,
    DEFAULT_VOL_LOOKBACK,
    DEFAULT_VOL_TARGET,
    G10_CURRENCIES,
)
from src.paper_trader import (  # noqa: E402
    _run_frozen_portfolio,
    audit_live_vs_backtest,
    build_live_dataset,
    get_utc_today,
    record_daily_signal,
)


def _positive_float(raw_value: str) -> float:
    val = float(raw_value)
    if not np.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(
            f"Le capital doit être un nombre fini strictement positif, reçu : {raw_value}"
        )
    return val


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Générateur autonome des poids quotidiens G10 (Carry & Momentum) "
            "— Master 222 Dauphine"
        )
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Ignore tout téléchargement réseau et utilise exclusivement le cache local.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DAILY_WEIGHTS_OUTPUT_PATH,
        help=(
            "Chemin du fichier CSV complet de poids quotidiens "
            f"(défaut : {DEFAULT_DAILY_WEIGHTS_OUTPUT_PATH})."
        ),
    )
    parser.add_argument(
        "--capital",
        type=_positive_float,
        default=100_000.0,
        help="Capital de référence en USD pour les notionnels cibles (défaut : 100000.0).",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help=(
            "Sauvegarde les fichiers de poids dans outputs/ sans modifier "
            "data/paper_trading_log.csv ni data/paper_vintages/."
        ),
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Exécute l'audit de causalité et réconciliation live-vs-backtest.",
    )
    return parser


def run_audit_cli() -> int:
    """Exécute l'audit live-vs-backtest et retourne 1 si la causalité échoue."""
    res = audit_live_vs_backtest()
    print("\n" + "=" * 86)
    print("  AUDIT DE CAUSALITÉ & RÉCONCILIATION — PAPER TRADING G10")
    print("=" * 86)
    print(
        f"  Jours enregistrés       : {res.n_days} (cible >= {res.spec_min_days}) | "
        f"Rebalancements distincts : {res.n_distinct_rebalances}"
    )
    if res.causality_max_abs_diff is not None:
        caus_status = "CONFORME (< tolérance)" if res.causality_all_match else "ÉCHEC CAUSALITÉ"
        print(
            f"  Écart causalité vintage : {res.causality_max_abs_diff:.3e} [{caus_status}]"
        )
    else:
        print("  Écart causalité vintage : N/A (aucune vintage enregistrée)")
    print(
        f"  Réconciliation source   : {res.max_abs_diff:.3e} "
        f"(tolérance < {res.tolerance:.1e} -> {'MATCH' if res.all_match else 'RÉVISION SOURCE'})"
    )
    print(f"  Conformité SPEC (>= 5j) : {'OUI' if res.spec_compliant else 'NON'}")
    if res.reconciliation_note:
        print(f"  Diagnostic              : {res.reconciliation_note}")
    print("=" * 86 + "\n")

    if res.causality_all_match is False:
        return 1
    return 0


def run_production_pipeline(
    offline: bool = False,
    output_path: Path = DEFAULT_DAILY_WEIGHTS_OUTPUT_PATH,
    capital: float = 100_000.0,
    no_record: bool = False,
) -> int:
    """Flux unique de production : données -> portefeuille figé -> invariants -> CSV/log."""
    if capital <= 0.0 or not np.isfinite(capital):
        raise ValueError(f"Le capital doit être > 0, reçu : {capital}")

    today_utc = get_utc_today()

    # 1. Flux unique de récupération & validation des données
    spot_live, rates_live, tail_source = build_live_dataset(
        save_tail=not no_record,
        today_utc=today_utc,
        force_refresh=not offline,
    )

    # 2. Calcul du modèle G10 figé (configuration IS calibrée)
    portfolio = _run_frozen_portfolio(spot=spot_live, rates=rates_live)

    # 3. Vérification stricte des invariants avant écriture
    weights_hist = portfolio.weights.loc[BACKTEST_START_DATE:, G10_CURRENCIES]
    if weights_hist.empty:
        raise RuntimeError("Historique de poids vide à partir de BACKTEST_START_DATE.")

    latest_ts: pd.Timestamp = weights_hist.index[-1]
    if latest_ts.date() >= today_utc:
        raise RuntimeError(
            f"Violation du garde-fou intraday : {latest_ts.date()} >= {today_utc}"
        )

    latest_w = weights_hist.iloc[-1]
    if latest_w.isna().any():
        bad = [c for c in G10_CURRENCIES if pd.isna(latest_w[c])]
        raise RuntimeError(f"NaN détecté sur la dernière ligne de poids : {bad}")

    gross_lev = float(latest_w.abs().sum())
    if gross_lev > DEFAULT_MAX_LEVERAGE + 1e-9:
        raise RuntimeError(
            f"Violation du plafond de levier : {gross_lev:.6f}x > {DEFAULT_MAX_LEVERAGE:.2f}x"
        )

    # 4. Écriture des deux fichiers CSV dans outputs/ (ou dossier parent de --output)
    out_daily_path = Path(output_path)
    out_daily_path.parent.mkdir(parents=True, exist_ok=True)
    out_today_path = out_daily_path.parent / "poids_cibles_du_jour.csv"

    daily_export = weights_hist.copy()
    daily_export["Exposition_Nette_USD"] = -daily_export[G10_CURRENCIES].sum(axis=1)
    daily_export["Levier_Brut"] = daily_export[G10_CURRENCIES].abs().sum(axis=1)
    daily_export = daily_export.reset_index()
    daily_export = daily_export.rename(columns={daily_export.columns[0]: "Date"})
    daily_export["Date"] = pd.to_datetime(daily_export["Date"]).dt.strftime("%Y-%m-%d")
    daily_export.to_csv(out_daily_path, index=False)

    # Fiche opérationnelle du jour en français (UTF-8 avec BOM pour Excel FR)
    sig_date_str = latest_ts.strftime("%Y-%m-%d")
    sig_carry = portfolio.signal_bundle.carry_signal.loc[latest_ts]
    sig_mom = portfolio.signal_bundle.momentum_signal.loc[latest_ts]
    sig_comb = portfolio.signal_bundle.combined_signal.loc[latest_ts]
    raw_carry = portfolio.signal_bundle.raw_carry.loc[latest_ts]
    raw_mom = portfolio.signal_bundle.raw_momentum.loc[latest_ts]

    today_rows = []
    for ccy in G10_CURRENCIES:
        w = float(latest_w[ccy])
        if w > 1e-9:
            pos = "LONG"
        elif w < -1e-9:
            pos = "SHORT"
        else:
            pos = "NEUTRE"
        today_rows.append(
            {
                "Date_Signal": sig_date_str,
                "Devise": ccy,
                "Position": pos,
                "Poids_Cible": round(w, 8),
                "Notional_Cible_USD": round(w * float(capital), 2),
                "Cours_Spot": round(float(spot_live.loc[latest_ts, ccy]), 6),
                "Taux_Court": round(float(rates_live.loc[latest_ts, ccy]), 6),
                "Portage_Brut": round(float(raw_carry[ccy]), 6),
                "Tendance_252j": round(float(raw_mom[ccy]), 6),
                "Signal_Carry": round(float(sig_carry[ccy]), 6),
                "Signal_Momentum": round(float(sig_mom[ccy]), 6),
                "Signal_Combine": round(float(sig_comb[ccy]), 6),
            }
        )

    today_df = pd.DataFrame(today_rows).sort_values(
        by="Poids_Cible", ascending=False
    ).reset_index(drop=True)
    today_df.to_csv(out_today_path, index=False, encoding="utf-8-sig")

    # 5. Enregistrement idempotent dans data/paper_trading_log.csv (zéro 2e appel réseau)
    if not no_record:
        record_daily_signal(
            dry_run=False,
            today_utc=today_utc,
            spot_live=spot_live,
            rates_live=rates_live,
            tail_source=tail_source,
        )

    usd_net = float(-latest_w.sum())
    print("\n" + "=" * 96)
    print("  PRODUCTION FX G10 — GÉNÉRATION DES POIDS QUOTIDIENS (MODÈLE FIGÉ)")
    print("=" * 96)
    print(f"  Mode données            : {'HORS-LIGNE (cache local)' if offline else 'DIRECT (avec repli cache)'} [{tail_source}]")
    print(f"  Dernière clôture        : {sig_date_str} (< {today_utc.isoformat()} UTC)")
    print(
        f"  Paramètres figés        : {DEFAULT_G10_METHOD} (Neutre au panier G10) | α={DEFAULT_ALPHA:.2f} | "
        f"L={DEFAULT_MOMENTUM_LOOKBACK}j | {DEFAULT_REBALANCE_FREQ} (buf={DEFAULT_REBALANCE_BUFFER:.2f}) | "
        f"Vol={DEFAULT_VOL_TARGET:.0%} ({DEFAULT_VOL_LOOKBACK}j, cap {DEFAULT_MAX_LEVERAGE:.1f}x)"
    )
    print(
        f"  Capital de référence    : {capital:,.2f} USD | Levier brut : {gross_lev:.4f}x | "
        f"Expo USD implicite : {usd_net:+.4%}"
    )
    print(f"  Historique quotidien    : {out_daily_path} ({len(daily_export)} lignes)")
    print(f"  Fiche du jour (Excel)   : {out_today_path}")
    print(
        f"  Journal Paper Trading   : {'Non modifié (--no-record)' if no_record else 'Enregistré (idempotent)'}"
    )
    print("-" * 96)
    print(
        today_df[
            [
                "Devise",
                "Position",
                "Poids_Cible",
                "Notional_Cible_USD",
                "Cours_Spot",
                "Taux_Court",
                "Portage_Brut",
                "Tendance_252j",
            ]
        ].to_string(index=False)
    )
    print("=" * 96 + "\n")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    if args.audit:
        return run_audit_cli()
    return run_production_pipeline(
        offline=args.offline,
        output_path=args.output,
        capital=args.capital,
        no_record=args.no_record,
    )


if __name__ == "__main__":
    raise SystemExit(main())
