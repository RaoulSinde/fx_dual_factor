"""Renderers SVG Matplotlib orientés objet (thread-safe) pour l'analyse quantitative.

Graphiques analytiques, matriciels et catégoriels :
- Matrices de sensibilité du Ratio de Sharpe en Calibration (Onglet 2.A)
- Perte Maximale Hors-échantillon comparée (Onglet 1 / utilitaire)
- Risques extrêmes & anatomie des drawdowns (Onglet 2.C)
- Performance sur les 6 fenêtres de crises historiques (Onglet 2.C)
- Poids cibles G10 du Desk quotidien (Onglet 4)

Utilise exclusivement l'API orientée objet `Figure` + `FigureCanvasSVG`
(sans état global `pyplot`) pour un rendu vectoriel 100 % thread-safe sous FastAPI.
"""

from __future__ import annotations

import io
import re
from typing import Any, Dict, List, Sequence

import numpy as np
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter

# Palette institutionnelle alignée sur app/static/styles.css
COLOR_INK = "#0F172A"
COLOR_SECONDARY = "#334155"
COLOR_MUTED = "#64748B"
COLOR_GRID = "#E2E8F0"
COLOR_SURFACE = "#FFFFFF"
COLOR_STRATEGY = "#1D4ED8"
COLOR_CARRY = "#B45309"
COLOR_MOMENTUM = "#0F766E"
COLOR_POSITIVE = "#047857"
COLOR_NEGATIVE = "#BE123C"
COLOR_FLAT = "#CBD5E1"

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "fx_sharpe",
    [
        (0.00, "#F1F5F9"),
        (0.35, "#DBEAFE"),
        (0.65, "#60A5FA"),
        (0.85, "#1D4ED8"),
        (1.00, "#047857"),
    ],
)

FONT_SANS = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"


def _figure_to_clean_svg(fig: Figure) -> str:
    """Sérialise une Figure Matplotlib en SVG inline responsive sans dimensions fixes."""
    buf = io.StringIO()
    FigureCanvasSVG(fig).print_svg(buf)
    svg = buf.getvalue()
    svg = re.sub(r"<\?xml[^?]*\?>\s*", "", svg)
    svg = re.sub(r"<!DOCTYPE[^>]*>\s*", "", svg)
    svg = re.sub(r'\s+width="[^"]+"', "", svg, count=1)
    svg = re.sub(r'\s+height="[^"]+"', "", svg, count=1)
    return svg.strip()


def _style_clean_axes(ax, *, grid_axis: str = "x") -> None:
    """Applique un habillage épuré et lisible sur vidéoprojecteur."""
    ax.set_facecolor(COLOR_SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLOR_GRID)
    ax.spines["bottom"].set_color(COLOR_GRID)
    ax.tick_params(colors=COLOR_SECONDARY, labelsize=10.0, length=0, pad=6)
    ax.grid(axis=grid_axis, color="#F1F5F9", linestyle="-", linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)


def render_sharpe_heatmap_svg(mat: Dict[str, Any]) -> str:
    """Rendu vectoriel de la matrice de sensibilité Sharpe en Calibration (2001–2018)."""
    z = np.asarray(mat["sharpe"], dtype=float)
    cagr = np.asarray(mat.get("cagr_net", np.zeros_like(z)), dtype=float)
    x_labels: List[str] = list(mat["x_labels"])
    y_labels: List[str] = list(mat["y_labels"])
    frozen = mat.get("frozen_cell") or {}
    frozen_r = frozen.get("row")
    frozen_c = frozen.get("col")

    n_rows, n_cols = z.shape
    fig_h = 3.55 if n_rows <= 4 else 4.20
    fig = Figure(figsize=(11.2, fig_h), dpi=110, facecolor=COLOR_SURFACE, layout="constrained")
    ax = fig.add_subplot(111)

    vmin = float(np.nanmin(z))
    vmax = float(np.nanmax(z))
    if abs(vmax - vmin) < 1e-6:
        vmax = vmin + 0.1
    mid_v = vmin + 0.56 * (vmax - vmin)

    im = ax.imshow(
        z,
        cmap=HEATMAP_CMAP,
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    ax.set_xticks(np.arange(n_cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=COLOR_SURFACE, linestyle="-", linewidth=3.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(x_labels, fontsize=10.0, fontweight="bold", color=COLOR_INK, family=FONT_SANS)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(y_labels, fontsize=10.0, fontweight="normal", color=COLOR_INK, family=FONT_SANS)
    ax.tick_params(which="major", length=0, pad=8)

    ax.set_xlabel(
        mat.get("x_title", ""),
        fontsize=10.5,
        fontweight="bold",
        color=COLOR_SECONDARY,
        labelpad=10,
        family=FONT_SANS,
    )
    ax.set_ylabel(
        mat.get("y_title", ""),
        fontsize=10.5,
        fontweight="bold",
        color=COLOR_SECONDARY,
        labelpad=10,
        family=FONT_SANS,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    for r in range(n_rows):
        for c in range(n_cols):
            val = float(z[r, c])
            cagr_pct = float(cagr[r, c]) * 100.0
            is_frozen = (r == frozen_r) and (c == frozen_c)
            txt_color = "#FFFFFF" if val >= mid_v else COLOR_INK
            sub_color = "#E2E8F0" if val >= mid_v else COLOR_MUTED

            main_txt = f"{val:+.2f}" + (" ★" if is_frozen else "")
            ax.text(
                c,
                r - 0.11,
                main_txt,
                ha="center",
                va="center",
                fontsize=11.5 if is_frozen else 10.5,
                fontweight="bold",
                color=txt_color,
                family=FONT_MONO,
            )
            ax.text(
                c,
                r + 0.23,
                f"CAGR {cagr_pct:+.1f}%",
                ha="center",
                va="center",
                fontsize=8.6,
                color=sub_color,
                family=FONT_MONO,
            )

            if is_frozen:
                rect = Rectangle(
                    (c - 0.48, r - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor="#0F172A",
                    linewidth=2.3,
                    zorder=5,
                )
                ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.outline.set_edgecolor(COLOR_GRID)
    cbar.outline.set_linewidth(0.8)
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%+.2f"))
    cbar.ax.tick_params(labelsize=9.5, colors=COLOR_SECONDARY, length=0)
    cbar.set_label(
        "Sharpe (Calibration)",
        fontsize=10.0,
        fontweight="bold",
        color=COLOR_SECONDARY,
        labelpad=8,
        family=FONT_SANS,
    )

    return _figure_to_clean_svg(fig)


def render_oos_mdd_bar_svg(items: Sequence[Dict[str, Any]]) -> str:
    """Barres horizontales comparant la Perte Maximale Hors-échantillon."""
    labels = [str(it["label"]) for it in items]
    vals = [float(it["val"]) for it in items]
    colors = [str(it.get("color", COLOR_STRATEGY)) for it in items]

    fig = Figure(figsize=(6.4, 3.3), dpi=110, facecolor=COLOR_SURFACE, layout="constrained")
    ax = fig.add_subplot(111)
    _style_clean_axes(ax, grid_axis="x")

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, height=0.56, color=colors, alpha=0.92, zorder=3)

    min_v = min(vals) if vals else -30.0
    left_lim = min(-42.0, np.floor((min_v * 1.24) / 5.0) * 5.0)
    ax.set_xlim(left_lim, 1.5)
    ax.axvline(0.0, color=COLOR_MUTED, linewidth=1.0, zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10.0, fontweight="bold", color=COLOR_INK, family=FONT_SANS)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f%%"))
    ax.set_xlabel(
        "Perte Maximale Hors-échantillon (%)",
        fontsize=10.0,
        fontweight="bold",
        color=COLOR_SECONDARY,
        labelpad=6,
        family=FONT_SANS,
    )

    for bar, v in zip(bars, vals):
        ax.text(
            v - 0.8,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.2f}%",
            ha="right",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color=COLOR_INK,
            family=FONT_MONO,
        )

    return _figure_to_clean_svg(fig)


def _render_tail_grouped_bars(
    categories: Sequence[str],
    series_list: Sequence[Dict[str, Any]],
    y_title: str,
    val_digits: int = 2,
    abs_last_label: bool = False,
) -> str:
    """Barres groupées propres pour les risques extrêmes et l'anatomie des pertes."""
    fig = Figure(figsize=(6.8, 3.85), dpi=110, facecolor=COLOR_SURFACE, layout="constrained")
    ax = fig.add_subplot(111)
    _style_clean_axes(ax, grid_axis="y")

    n_cats = len(categories)
    n_series = len(series_list)
    x = np.arange(n_cats)
    group_width = 0.76
    bar_w = group_width / max(n_series, 1)

    all_vals: List[float] = []
    for idx, s in enumerate(series_list):
        vals = [float(v) for v in s["vals"]]
        all_vals.extend(vals)
        offset = (idx - (n_series - 1) / 2.0) * bar_w
        is_hl = bool(s.get("highlight", False))
        bars = ax.bar(
            x + offset,
            vals,
            width=bar_w * 0.90,
            label=s["label"],
            color=s["color"],
            alpha=0.96 if is_hl else 0.72,
            edgecolor=COLOR_INK if is_hl else "none",
            linewidth=0.6 if is_hl else 0.0,
            zorder=3 if is_hl else 2,
        )
        if is_hl:
            for ci, (bar, v) in enumerate(zip(bars, vals)):
                disp_v = abs(v) if (abs_last_label and ci == n_cats - 1) else v
                label_txt = f"{disp_v:.{val_digits}f}%"
                ax.annotate(
                    label_txt,
                    xy=(bar.get_x() + bar.get_width() / 2.0, v),
                    xytext=(0, -12 if v < 0 else 6),
                    textcoords="offset points",
                    ha="center",
                    va="top" if v < 0 else "bottom",
                    fontsize=9.2,
                    fontweight="bold",
                    color=COLOR_STRATEGY,
                    family=FONT_MONO,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=0.7),
                    zorder=6,
                )

    min_v = min(all_vals) if all_vals else -5.0
    max_v = max(0.0, max(all_vals) if all_vals else 0.0)
    pad_bottom = abs(min_v) * 0.25 + 0.40
    ax.set_ylim(min_v - pad_bottom, max_v + (0.2 if max_v == 0 else max_v * 0.15))
    ax.axhline(0.0, color=COLOR_MUTED, linewidth=1.0, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.8, fontweight="bold", color=COLOR_INK, family=FONT_SANS)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f%%" if abs(min_v) < 12 else "%.0f%%"))
    ax.set_ylabel(y_title, fontsize=10.0, fontweight="bold", color=COLOR_SECONDARY, labelpad=6, family=FONT_SANS)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=min(4, n_series),
        frameon=False,
        fontsize=9.5,
        handlelength=1.2,
        columnspacing=1.0,
    )

    return _figure_to_clean_svg(fig)


def render_tail_risk_svgs(items: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Génère les deux SVG de risques extrêmes (pertes journalières & drawdowns)."""
    daily_cats = ["VaR 95 %", "CVaR 95 %", "CVaR 99 %", "VaR CF 99 %", "Pire Jour"]
    daily_series = [
        {
            "label": it["label"],
            "color": it["color"],
            "highlight": it.get("highlight", False),
            "vals": [
                float(it["var_95"]) * 100.0,
                float(it["cvar_95"]) * 100.0,
                float(it["cvar_99"]) * 100.0,
                float(it["cf_var_99"]) * 100.0,
                float(it["worst_1d"]) * 100.0,
            ],
        }
        for it in items
    ]

    dd_cats = ["Perte Max", "CDaR 95 %", "Pire Mois (21j)", "Indice d'Ulcer"]
    dd_series = [
        {
            "label": it["label"],
            "color": it["color"],
            "highlight": it.get("highlight", False),
            "vals": [
                float(it["max_drawdown"]) * 100.0,
                float(it["cdar_95"]) * 100.0,
                float(it["worst_21d"]) * 100.0,
                -abs(float(it["ulcer_index"])) * 100.0,
            ],
        }
        for it in items
    ]

    return {
        "daily_svg": _render_tail_grouped_bars(
            daily_cats,
            daily_series,
            y_title="Perte journalière (%)",
            val_digits=2,
            abs_last_label=False,
        ),
        "dd_svg": _render_tail_grouped_bars(
            dd_cats,
            dd_series,
            y_title="Amplitude (%)",
            val_digits=1,
            abs_last_label=True,
        ),
    }


def _shorten_crisis_label(name: str) -> str:
    """Formate les noms de crises sur deux lignes courtes pour un axe X lisible."""
    mapping = {
        "GFC / Débouclage Carry (2008)": "GFC / Carry\n(2008)",
        "Crise Dette Euro (2011–2012)": "Crise Euro\n(2011–2012)",
        "Dé-peg BNS Franc Suisse (2015)": "Dé-peg BNS\n(2015)",
        "Choc COVID-19 (2020)": "COVID-19\n(2020)",
        "Cycle Hausses de Taux (2022–2023)": "Hausses Taux\n(2022–2023)",
        "Débouclage Yen & Volatilité (2024)": "Débouclage Yen\n(2024)",
    }
    if name in mapping:
        return mapping[name]
    return name.replace(" (", "\n(")


def render_crisis_windows_svg(crisis_windows: Sequence[Dict[str, Any]]) -> str:
    """Barres groupées comparant Stratégie Combinée vs Portage Seul vs Tendance Seule sur 6 crises."""
    categories = [_shorten_crisis_label(str(c["crisis"])) for c in crisis_windows]
    series_list = [
        {
            "label": "Stratégie Combinée",
            "color": COLOR_STRATEGY,
            "highlight": True,
            "vals": [float(c["strategy_cum_return"]) * 100.0 for c in crisis_windows],
        },
        {
            "label": "Portage Seul",
            "color": COLOR_CARRY,
            "highlight": False,
            "vals": [float(c["carry_cum_return"]) * 100.0 for c in crisis_windows],
        },
        {
            "label": "Tendance Seule",
            "color": COLOR_MOMENTUM,
            "highlight": False,
            "vals": [float(c["momentum_cum_return"]) * 100.0 for c in crisis_windows],
        },
    ]

    fig = Figure(figsize=(11.2, 3.85), dpi=110, facecolor=COLOR_SURFACE, layout="constrained")
    ax = fig.add_subplot(111)
    _style_clean_axes(ax, grid_axis="y")

    n_cats = len(categories)
    n_series = len(series_list)
    x = np.arange(n_cats)
    group_width = 0.74
    bar_w = group_width / max(n_series, 1)

    all_vals: List[float] = []
    for idx, s in enumerate(series_list):
        vals = s["vals"]
        all_vals.extend(vals)
        offset = (idx - (n_series - 1) / 2.0) * bar_w
        is_hl = bool(s["highlight"])
        bars = ax.bar(
            x + offset,
            vals,
            width=bar_w * 0.88,
            label=s["label"],
            color=s["color"],
            alpha=0.96 if is_hl else 0.74,
            edgecolor=COLOR_INK if is_hl else "none",
            linewidth=0.6 if is_hl else 0.0,
            zorder=3 if is_hl else 2,
        )
        if is_hl:
            for bar, v in zip(bars, vals):
                ax.annotate(
                    f"{v:+.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2.0, v),
                    xytext=(0, 6 if v >= 0 else -12),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=9.2,
                    fontweight="bold",
                    color=COLOR_STRATEGY,
                    family=FONT_MONO,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=0.7),
                    zorder=6,
                )

    min_v = min(0.0, min(all_vals) if all_vals else -20.0)
    max_v = max(0.0, max(all_vals) if all_vals else 10.0)
    ax.set_ylim(min_v - 4.2, max_v + 4.2)
    ax.axhline(0.0, color=COLOR_MUTED, linewidth=1.1, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10.0, fontweight="bold", color=COLOR_INK, family=FONT_SANS)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%+.0f%%"))
    ax.set_ylabel(
        "Rendement cumulé sur la fenêtre (%)",
        fontsize=10.0,
        fontweight="bold",
        color=COLOR_SECONDARY,
        labelpad=6,
        family=FONT_SANS,
    )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        fontsize=10.0,
        handlelength=1.4,
        columnspacing=1.6,
    )

    return _figure_to_clean_svg(fig)


def render_desk_weights_svg(positions: Sequence[Dict[str, Any]]) -> str:
    """Barres divergentes horizontales pour les poids cibles G10 du Desk."""
    ccys = [str(p["currency"]) for p in positions]
    weights_pct = [float(p["target_weight"]) * 100.0 for p in positions]
    colors = [
        COLOR_POSITIVE if w > 1e-4 else (COLOR_NEGATIVE if w < -1e-4 else COLOR_FLAT)
        for w in weights_pct
    ]

    fig = Figure(figsize=(5.4, 3.95), dpi=110, facecolor=COLOR_SURFACE, layout="constrained")
    ax = fig.add_subplot(111)
    _style_clean_axes(ax, grid_axis="x")

    y_pos = np.arange(len(ccys))
    bars = ax.barh(y_pos, weights_pct, height=0.62, color=colors, alpha=0.92, zorder=3)

    max_abs = max([35.0] + [abs(w) for w in weights_pct])
    axis_bound = float(np.ceil((max_abs * 1.34) / 10.0) * 10.0)
    ax.set_xlim(-axis_bound, axis_bound)
    ax.axvline(0.0, color=COLOR_MUTED, linewidth=1.1, zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ccys, fontsize=10.5, fontweight="bold", color=COLOR_INK, family=FONT_MONO)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(FormatStrFormatter("%+.0f%%"))
    ax.set_xlabel(
        "Poids cible (% du capital)",
        fontsize=10.0,
        fontweight="bold",
        color=COLOR_SECONDARY,
        labelpad=6,
        family=FONT_SANS,
    )

    offset = axis_bound * 0.028
    for bar, w in zip(bars, weights_pct):
        is_pos = w >= 0.0
        ax.text(
            w + (offset if is_pos else -offset),
            bar.get_y() + bar.get_height() / 2.0,
            f"{w:+.1f}%",
            ha="left" if is_pos else "right",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=COLOR_POSITIVE if w > 1e-4 else (COLOR_NEGATIVE if w < -1e-4 else COLOR_MUTED),
            family=FONT_MONO,
        )

    return _figure_to_clean_svg(fig)
