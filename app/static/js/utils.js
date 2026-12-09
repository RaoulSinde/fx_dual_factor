/**
 * Utilitaires partagés, jetons visuels, formatage et moteur Lightweight Charts local.
 * Moteur graphique local Lightweight Charts — 100 % autonome hors-ligne.
 */

export const COLORS = {
  strategy: '#1D4ED8',   // Bleu Cobalt (Stratégie Combinée)
  carry: '#B45309',      // Ambre (Portage Seul)
  momentum: '#0F766E',   // Sarcelle (Tendance Seule)
  reference: '#0F172A',  // Encre (Référence Officielle)
  stageA: '#64748B',
  stageB: '#0F766E',
  stageC: '#1D4ED8',
  positive: '#047857',
  negative: '#BE123C',
  grid: '#E2E8F0',
  ink: '#0F172A',
  muted: '#475569',
};

export const PERIOD_LABELS = {
  full: 'Totale (2001–2026)',
  in_sample: 'Calibration (2001–2018)',
  out_of_sample: 'Hors-échantillon (2019–2026)',
};

export const FROZEN_DEFAULTS = {
  stage: 'stage_c',
  momentum_lookback: 252,
  alpha: 0.60,
  g10_method: 'risk_parity_dual',
  rebalance_freq: 'weekly',
  rebalance_buffer: 0.05,
  vol_target: 8,
  transaction_cost_bps: 2,
  use_asymmetric_vol: true,
};

export const SIMULATOR_PRESETS = {
  official: {
    label: 'Modèle Officiel (α=0,60)',
    params: { ...FROZEN_DEFAULTS },
  },
  high_cost: {
    label: 'Stress Coûts (10 bps)',
    params: { ...FROZEN_DEFAULTS, transaction_cost_bps: 10 },
  },
  carry_only: {
    label: 'Portage Pur (α=1,0)',
    params: { ...FROZEN_DEFAULTS, alpha: 1.0 },
  },
  mom_only: {
    label: 'Tendance Pure (α=0,0)',
    params: { ...FROZEN_DEFAULTS, alpha: 0.0 },
  },
  vol_60d_only: {
    label: 'Sans Frein EWMA (60j seul)',
    params: { ...FROZEN_DEFAULTS, use_asymmetric_vol: false },
  },
};

export const fmtPct = (v, digits = 2, signed = true) => {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const pct = Number(v) * 100;
  const sign = signed && pct > 0 ? '+' : '';
  return `${sign}${pct.toFixed(digits)}%`;
};

export const fmtNum = (v, digits = 2, signed = true) => {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const num = Number(v);
  const sign = signed && num > 0 ? '+' : '';
  return `${sign}${num.toFixed(digits)}`;
};

export const fmtUsd = (v, signed = true) => {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const num = Number(v);
  const absVal = Math.abs(num);
  const formatted = absVal.toLocaleString('fr-FR', { maximumFractionDigits: 0 });
  if (num < -0.5) return `-${formatted} $`;
  if (signed && num > 0.5) return `+${formatted} $`;
  return `${formatted} $`;
};

export const fmtTurnover = (v) => {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return `${Number(v).toFixed(1)}x`;
};

export const valClass = (v) => {
  if (v === null || v === undefined || Number.isNaN(v)) return 'val-muted';
  if (v > 1e-9) return 'val-pos';
  if (v < -1e-9) return 'val-neg';
  return '';
};

export const showToast = (message, tone = 'info') => {
  const el = document.getElementById('global-toast');
  if (!el) return;
  el.className = `toast ${tone}`;
  el.textContent = message;
  el.classList.remove('hidden');
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add('hidden'), 4000);
};

// ===========================================================================
// Registre Unique Lightweight Charts (importé via './utils.js')
// ===========================================================================

const CHART_REGISTRY = new Map();

export const destroyChart = (containerId) => {
  const entry = CHART_REGISTRY.get(containerId);
  if (!entry) return;
  try {
    entry.ro?.disconnect();
    entry.chart?.remove();
  } catch {
    // ignore cleanup errors
  }
  CHART_REGISTRY.delete(containerId);
};

export const resizeVisibleCharts = () => {
  requestAnimationFrame(() => {
    CHART_REGISTRY.forEach((entry) => {
      const wrap = entry.canvasWrap;
      if (!wrap || wrap.offsetParent === null) return;
      const w = Math.floor(wrap.clientWidth);
      const h = Math.floor(wrap.clientHeight);
      if (w > 20 && h > 20) {
        entry.chart.applyOptions({ width: w, height: h });
        if (!entry.hasFittedVisible) {
          entry.chart.timeScale().fitContent();
          entry.hasFittedVisible = true;
        }
        entry.updateOverlay?.();
      }
    });
  });
};

const toLwData = (dates, values) => {
  const out = [];
  let prevTime = '';
  for (let i = 0; i < dates.length; i += 1) {
    const t = dates[i];
    const v = values[i];
    if (!t || t <= prevTime || v === null || v === undefined || !Number.isFinite(v)) continue;
    out.push({ time: t, value: Number(v) });
    prevTime = t;
  }
  return out;
};

const findNearestDateOnOrAfter = (dates, targetDate) => {
  if (!dates || !dates.length || !targetDate) return null;
  if (targetDate <= dates[0] || targetDate >= dates[dates.length - 1]) return null;
  for (let i = 0; i < dates.length; i += 1) {
    if (dates[i] >= targetDate) return dates[i];
  }
  return null;
};

/**
 * Monte un graphique Lightweight Charts interactif uniquement si l'hôte est visible
 * (ou dès qu'il est appelé sur l'onglet actif).
 */
export const mountTimeSeriesChart = (
  containerId,
  {
    seriesList = [],
    valueFormatter = (v) => v.toFixed(2),
    splitDate = null,
    splitLabel = 'Hors-échantillon (2019–2026) →',
    shadeOos = false,
    zeroLine = false,
  }
) => {
  const host = document.getElementById(containerId);
  if (!host || typeof window.LightweightCharts === 'undefined') return;
  if (host.offsetParent === null) return;

  destroyChart(containerId);
  host.innerHTML = '';

  const legendBar = document.createElement('div');
  legendBar.className = 'lw-legend-bar';
  const legendItemsWrap = document.createElement('div');
  legendItemsWrap.className = 'lw-legend-items';
  const dateReadout = document.createElement('span');
  dateReadout.className = 'lw-legend-date num';
  legendBar.appendChild(legendItemsWrap);
  legendBar.appendChild(dateReadout);

  const canvasWrap = document.createElement('div');
  canvasWrap.className = 'lw-canvas-wrap';

  host.appendChild(legendBar);
  host.appendChild(canvasWrap);

  const initW = Math.max(240, Math.floor(canvasWrap.clientWidth));
  const initH = Math.max(190, Math.floor(canvasWrap.clientHeight));

  const { createChart, CrosshairMode, LineStyle } = window.LightweightCharts;
  const styleMap = {
    solid: LineStyle.Solid,
    dotted: LineStyle.Dotted,
    dashed: LineStyle.Dashed,
  };

  const chart = createChart(canvasWrap, {
    width: initW,
    height: initH,
    layout: {
      background: { type: 'solid', color: '#FFFFFF' },
      textColor: '#475569',
      fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
      fontSize: 11,
      attributionLogo: false,
    },
    grid: {
      vertLines: { color: '#F1F5F9' },
      horzLines: { color: '#F1F5F9' },
    },
    rightPriceScale: {
      borderColor: '#E2E8F0',
      scaleMargins: { top: 0.08, bottom: 0.08 },
    },
    timeScale: {
      borderColor: '#E2E8F0',
      timeVisible: false,
      rightOffset: 2,
      fixLeftEdge: true,
      fixRightEdge: true,
    },
    crosshair: {
      mode: CrosshairMode.Normal,
      vertLine: { color: '#94A3B8', width: 1, style: LineStyle.Dashed, labelBackgroundColor: '#0F172A' },
      horzLine: { color: '#94A3B8', width: 1, style: LineStyle.Dashed, labelBackgroundColor: '#0F172A' },
    },
    handleScroll: { mouseWheel: false, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
    handleScale: { mouseWheel: false, pinch: true, axisPressedMouseMove: true },
  });

  const mountedSeries = [];
  let allDates = [];

  seriesList.forEach((spec) => {
    const data = toLwData(spec.dates, spec.values);
    if (!data.length) return;
    if (!allDates.length) allDates = data.map((d) => d.time);

    const commonOpts = {
      lineWidth: spec.width || 2,
      lineStyle: styleMap[spec.dash || 'solid'] ?? LineStyle.Solid,
      lastValueVisible: false,
      priceLineVisible: false,
      crosshairMarkerVisible: true,
      crosshairMarkerRadius: 3.5,
      priceFormat: { type: 'custom', formatter: valueFormatter, minMove: 0.001 },
    };

    let seriesApi;
    if (spec.type === 'area') {
      seriesApi = chart.addAreaSeries({
        ...commonOpts,
        lineColor: spec.color,
        topColor: spec.topColor || 'rgba(29, 78, 216, 0.16)',
        bottomColor: spec.bottomColor || 'rgba(29, 78, 216, 0.02)',
        invertFilledArea: Boolean(spec.invertFilledArea),
      });
    } else {
      seriesApi = chart.addLineSeries({
        ...commonOpts,
        color: spec.color,
      });
    }

    seriesApi.setData(data);

    if (zeroLine && mountedSeries.length === 0) {
      seriesApi.createPriceLine({
        price: 0,
        color: '#94A3B8',
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: false,
      });
    }

    const lastPt = data[data.length - 1];
    const itemEl = document.createElement('span');
    itemEl.className = 'lw-legend-item';
    const dashClass = spec.dash === 'dashed' ? 'dashed' : spec.dash === 'dotted' ? 'dotted' : '';
    itemEl.innerHTML =
      `<span class="lw-swatch ${dashClass}" style="border-color:${spec.color};background:${spec.dash ? 'transparent' : spec.color};"></span>` +
      `<span class="lw-name">${spec.name}</span>` +
      `<span class="lw-val num">${valueFormatter(lastPt.value)}</span>`;
    legendItemsWrap.appendChild(itemEl);

    mountedSeries.push({
      api: seriesApi,
      valEl: itemEl.querySelector('.lw-val'),
      lastValue: lastPt.value,
      lastTime: lastPt.time,
    });
  });

  const lastDateStr = mountedSeries[0]?.lastTime || '';
  dateReadout.textContent = lastDateStr;

  chart.subscribeCrosshairMove((param) => {
    if (!param || !param.time || !param.seriesData || param.seriesData.size === 0) {
      dateReadout.textContent = lastDateStr;
      mountedSeries.forEach((s) => {
        s.valEl.textContent = valueFormatter(s.lastValue);
      });
      return;
    }
    dateReadout.textContent = typeof param.time === 'string' ? param.time : '';
    mountedSeries.forEach((s) => {
      const pt = param.seriesData.get(s.api);
      if (pt && pt.value !== undefined) {
        s.valEl.textContent = valueFormatter(pt.value);
      }
    });
  });

  const resolvedSplitDate = findNearestDateOnOrAfter(allDates, splitDate);
  let updateOverlay = null;

  if (resolvedSplitDate) {
    const lineEl = document.createElement('div');
    lineEl.className = 'lw-split-line';
    const tagEl = document.createElement('span');
    tagEl.className = 'lw-split-tag';
    tagEl.textContent = splitLabel;
    lineEl.appendChild(tagEl);
    canvasWrap.appendChild(lineEl);

    let oosShadeEl = null;
    if (shadeOos) {
      oosShadeEl = document.createElement('div');
      oosShadeEl.className = 'lw-oos-shade';
      canvasWrap.appendChild(oosShadeEl);
    }

    updateOverlay = () => {
      const coord = chart.timeScale().timeToCoordinate(resolvedSplitDate);
      const priceScaleW = Number(chart.priceScale('right')?.width?.() || 56);
      const plotW = Math.max(0, canvasWrap.clientWidth - priceScaleW);
      if (coord === null || coord < 4 || coord > plotW) {
        lineEl.style.display = 'none';
        if (oosShadeEl) oosShadeEl.style.display = 'none';
        return;
      }
      lineEl.style.display = 'block';
      lineEl.style.left = `${Math.round(coord)}px`;
      if (oosShadeEl) {
        oosShadeEl.style.display = 'block';
        oosShadeEl.style.left = `${Math.round(coord)}px`;
        oosShadeEl.style.width = `${Math.max(0, Math.round(plotW - coord))}px`;
      }
    };

    chart.timeScale().subscribeVisibleTimeRangeChange(updateOverlay);
    chart.timeScale().subscribeSizeChange?.(() => {
      requestAnimationFrame(() => requestAnimationFrame(updateOverlay));
    });
  }

  const scheduleOverlay = () => {
    if (!updateOverlay) return;
    requestAnimationFrame(() => requestAnimationFrame(updateOverlay));
  };

  chart.timeScale().fitContent();
  scheduleOverlay();

  const entry = {
    chart,
    canvasWrap,
    updateOverlay: scheduleOverlay,
    hasFittedVisible: true,
    ro: null,
  };

  if (typeof ResizeObserver !== 'undefined') {
    const ro = new ResizeObserver((entries) => {
      for (const rec of entries) {
        const w = Math.floor(rec.contentRect.width);
        const h = Math.floor(rec.contentRect.height);
        if (w > 20 && h > 20) {
          chart.applyOptions({ width: w, height: h });
          if (!entry.hasFittedVisible) {
            chart.timeScale().fitContent();
            entry.hasFittedVisible = true;
          }
          scheduleOverlay();
        }
      }
    });
    ro.observe(canvasWrap);
    entry.ro = ro;
  }

  CHART_REGISTRY.set(containerId, entry);
};

// ===========================================================================
// Filtrage Période, Métriques, 5 KPIs & Graphiques de Performance
// ===========================================================================

export const filterEquityByPeriod = (equityCurve, periodKey) => {
  if (!equityCurve || !equityCurve.length) return [];
  if (periodKey === 'in_sample') return equityCurve.filter((p) => p.date <= '2018-12-31');
  if (periodKey === 'out_of_sample') return equityCurve.filter((p) => p.date >= '2019-01-01');
  return equityCurve;
};

export const getBacktestPeriodMetric = (bt, curveKey, periodKey) => {
  if (!bt) return null;
  if (curveKey === 'strategy') {
    if (periodKey === 'in_sample') return bt.metrics_in_sample || bt.metrics_full;
    if (periodKey === 'out_of_sample') return bt.metrics_out_of_sample || bt.metrics_full;
    return bt.metrics_full;
  }
  const bundle = bt.benchmark_metrics?.[curveKey];
  if (!bundle) return null;
  if (periodKey === 'in_sample') return bundle.in_sample || bundle.full;
  if (periodKey === 'out_of_sample') return bundle.out_of_sample || bundle.full;
  return bundle.full;
};

export const getTailRiskPeriod = (bt, curveKey, periodKey) => {
  const bundle = bt?.tail_risk?.[curveKey];
  if (!bundle) return null;
  if (periodKey === 'in_sample') return bundle.in_sample || bundle.full;
  if (periodKey === 'out_of_sample') return bundle.out_of_sample || bundle.full;
  return bundle.full;
};

export const computeDrawdownSeries = (eqArr) => {
  let peak = -Infinity;
  return eqArr.map((v) => {
    if (v > peak) peak = v;
    return peak > 0 ? v / peak - 1 : 0;
  });
};

const rebaseSeries = (arr) => {
  if (!arr.length) return [];
  const base = arr[0] || 1;
  return arr.map((v) => v / base);
};

const formatDeltaPill = (diff, formatter, higherIsBetter = true) => {
  if (diff === null || diff === undefined || Math.abs(diff) < 1e-6) return '';
  const good = higherIsBetter ? diff > 0 : diff < 0;
  const cls = good ? 'delta-pos' : 'delta-neg';
  return `<span class="kpi-delta ${cls}" title="Écart vs Modèle Officiel">${formatter(diff)}</span>`;
};

export const renderStrategyKpis = (containerId, metrics, options = {}) => {
  const el = document.getElementById(containerId);
  if (!el || !metrics) return;

  const { extraNotes = {}, config = null, baselineMetrics = null } = options;
  const cfg = config || {};
  const volTargetPct = cfg.vol_target !== undefined ? (cfg.vol_target * 100).toFixed(1) : '8.0';
  const tcBps = cfg.transaction_cost_bps !== undefined ? Number(cfg.transaction_cost_bps).toFixed(1).replace(/\.0$/, '') : '2';
  const rebalLabel = cfg.rebalance_freq === 'daily' ? 'journalier' : cfg.rebalance_freq === 'monthly' ? 'mensuel' : 'hebdo';
  const bufPct = cfg.rebalance_buffer !== undefined ? `${Math.round(cfg.rebalance_buffer * 100)} %` : '5 %';

  const b = baselineMetrics;
  const corrTxt = metrics.carry_momentum_corr !== null && metrics.carry_momentum_corr !== undefined
    ? `Corr C/M : ${fmtNum(metrics.carry_momentum_corr, 2)}`
    : '';

  const cards = [
    {
      label: 'Rendement Net (CAGR)',
      tip: `Rendement annuel composé net de coûts de transaction (${tcBps} bps).`,
      val: fmtPct(metrics.cagr_net),
      cls: valClass(metrics.cagr_net),
      delta: b ? formatDeltaPill(metrics.cagr_net - b.cagr_net, (d) => fmtPct(d, 2, true), true) : '',
      note: extraNotes.cagr || `Brut : ${fmtPct(metrics.cagr_gross)}`,
      accent: false,
    },
    {
      label: 'Ratio de Sharpe',
      tip: 'Rendement annuel divisé par la volatilité annualisée (années calendaires exactes).',
      val: fmtNum(metrics.sharpe_ratio),
      cls: valClass(metrics.sharpe_ratio),
      delta: b ? formatDeltaPill(metrics.sharpe_ratio - b.sharpe_ratio, (d) => fmtNum(d, 2, true), true) : '',
      note: extraNotes.sharpe || `Sortino : ${fmtNum(metrics.sortino_ratio)}`,
      accent: true,
    },
    {
      label: 'Perte Max (MDD)',
      tip: 'Pire baisse cumulée enregistrée depuis un sommet historique sur la période.',
      val: fmtPct(metrics.max_drawdown, 2, false),
      cls: 'val-neg',
      delta: b ? formatDeltaPill(metrics.max_drawdown - b.max_drawdown, (d) => fmtPct(d, 1, true), true) : '',
      note: `Calmar : ${fmtNum(metrics.calmar_ratio)}`,
      accent: false,
    },
    {
      label: 'Volatilité Ann.',
      tip: `Volatilité réalisée annualisée (cible : ${volTargetPct} %/an).`,
      val: fmtPct(metrics.annualized_vol, 2, false),
      cls: '',
      delta: '',
      note: `Cible : ${volTargetPct} %/an`,
      accent: false,
    },
    {
      label: 'Rotation & Coûts',
      tip: `Rotation annuelle (${rebalLabel}, buffer ${bufPct}, frais ${tcBps} bps).`,
      val: fmtTurnover(metrics.annual_turnover),
      cls: '',
      delta: b ? formatDeltaPill(metrics.annual_turnover - b.annual_turnover, (d) => `${d > 0 ? '+' : ''}${d.toFixed(1)}x`, false) : '',
      note: `Coûts : ${fmtPct(-metrics.cost_drag)}${corrTxt ? ` · ${corrTxt}` : ''}`,
      accent: false,
      alignRightTip: true,
    },
  ];

  el.innerHTML = cards
    .map(
      (c) => `
        <div class="kpi-card ${c.accent ? 'accent' : ''}">
          <div class="kpi-label">
            <span>${c.label}</span>
            <span class="info-tip ${c.alignRightTip ? 'tip-right' : ''}" data-tip="${c.tip}">?</span>
          </div>
          <div class="kpi-value-row">
            <div class="kpi-value ${c.cls}">${c.val}</div>
            ${c.delta}
          </div>
          <div class="kpi-note">${c.note}</div>
        </div>
      `
    )
    .join('');
};

export const renderModelsTable = (tbodyId, bt, periodKey) => {
  const tbody = document.getElementById(tbodyId);
  if (!tbody || !bt) return;

  const rowsDef = [
    { key: 'strategy', label: 'Stratégie Combinée (Portage + Tendance)', highlight: true },
    { key: 'carry_only', label: 'Benchmark 1 — Portage Seul (α = 1,0)', highlight: false },
    { key: 'momentum_only', label: 'Benchmark 2 — Tendance Seule (α = 0,0)', highlight: false },
  ];

  tbody.innerHTML = rowsDef
    .map((r) => {
      const m = getBacktestPeriodMetric(bt, r.key, periodKey);
      if (!m) return '';
      return `
        <tr class="${r.highlight ? 'row-highlight' : ''}">
          <td>${r.label}</td>
          <td class="num text-right ${valClass(m.cagr_net)}">${fmtPct(m.cagr_net)}</td>
          <td class="num text-right val-muted">${fmtPct(m.cagr_gross)}</td>
          <td class="num text-right">${fmtPct(m.annualized_vol, 2, false)}</td>
          <td class="num text-right ${valClass(m.sharpe_ratio)}">${fmtNum(m.sharpe_ratio)}</td>
          <td class="num text-right val-neg">${fmtPct(m.max_drawdown, 2, false)}</td>
          <td class="num text-right">${fmtNum(m.skewness)}</td>
          <td class="num text-right">${fmtTurnover(m.annual_turnover)}</td>
          <td class="num text-right ${valClass(m.spot_pnl_contrib)}">${fmtPct(m.spot_pnl_contrib)}</td>
          <td class="num text-right ${valClass(m.carry_pnl_contrib)}">${fmtPct(m.carry_pnl_contrib)}</td>
          <td class="num text-right val-neg">${fmtPct(-m.cost_drag)}</td>
        </tr>
      `;
    })
    .join('');
};

export const renderPerformanceCharts = ({
  bt,
  period = 'full',
  equityId,
  drawdownId = null,
  attribId = null,
  costPillId = null,
  referenceBt = null,
  shadeOos = false,
  compareDrawdownOnly = false,
}) => {
  if (!bt) return;

  const pts = filterEquityByPeriod(bt.equity_curve, period);
  if (!pts.length) return;

  const dates = pts.map((p) => p.date);
  const stratEq = rebaseSeries(pts.map((p) => p.strategy));
  const carryEq = rebaseSeries(pts.map((p) => p.carry_only));
  const momEq = rebaseSeries(pts.map((p) => p.momentum_only));

  if (equityId) {
    const equitySeries = [
      { name: 'Stratégie Combinée', dates, values: stratEq, color: COLORS.strategy, width: 2.5 },
    ];

    if (referenceBt) {
      const refPts = filterEquityByPeriod(referenceBt.equity_curve, period);
      if (refPts.length) {
        equitySeries.push({
          name: 'Officielle (Réf.)',
          dates: refPts.map((p) => p.date),
          values: rebaseSeries(refPts.map((p) => p.strategy)),
          color: COLORS.reference,
          width: 1.9,
          dash: 'dashed',
        });
      }
    }

    equitySeries.push(
      { name: 'Portage Seul', dates, values: carryEq, color: COLORS.carry, width: 1.6 },
      { name: 'Tendance Seule', dates, values: momEq, color: COLORS.momentum, width: 1.6 }
    );

    mountTimeSeriesChart(equityId, {
      seriesList: equitySeries,
      valueFormatter: (v) => v.toFixed(2),
      splitDate: period === 'full' ? '2019-01-01' : null,
      splitLabel: shadeOos ? 'Hors-échantillon (2019–2026) →' : 'Césure 2019',
      shadeOos: shadeOos && period === 'full',
    });
  }

  if (drawdownId) {
    const stratDD = computeDrawdownSeries(stratEq).map((v) => v * 100);
    const ddSeries = [
      {
        name: compareDrawdownOnly ? 'Simulation Active' : 'Stratégie Combinée',
        dates,
        values: stratDD,
        type: 'area',
        color: COLORS.strategy,
        topColor: 'rgba(29, 78, 216, 0.04)',
        bottomColor: 'rgba(29, 78, 216, 0.20)',
        invertFilledArea: true,
        width: 2.2,
      },
    ];

    if (referenceBt) {
      const refPts = filterEquityByPeriod(referenceBt.equity_curve, period);
      if (refPts.length) {
        const refDD = computeDrawdownSeries(rebaseSeries(refPts.map((p) => p.strategy))).map((v) => v * 100);
        ddSeries.push({
          name: 'Officielle (Réf.)',
          dates: refPts.map((p) => p.date),
          values: refDD,
          color: COLORS.reference,
          width: 1.8,
          dash: 'dashed',
        });
      }
    }

    if (!compareDrawdownOnly) {
      const carryDD = computeDrawdownSeries(carryEq).map((v) => v * 100);
      const momDD = computeDrawdownSeries(momEq).map((v) => v * 100);
      ddSeries.push(
        { name: 'Portage Seul', dates, values: carryDD, color: COLORS.carry, width: 1.4, dash: 'dotted' },
        { name: 'Tendance Seule', dates, values: momDD, color: COLORS.momentum, width: 1.4, dash: 'dashed' }
      );
    }

    mountTimeSeriesChart(drawdownId, {
      seriesList: ddSeries,
      valueFormatter: (v) => `${v.toFixed(1)}%`,
      zeroLine: true,
    });
  }

  if (attribId) {
    const spot0 = pts[0].spot_cum_pnl || 0;
    const carry0 = pts[0].carry_cum_pnl || 0;
    const spotCum = pts.map((p) => ((p.spot_cum_pnl || 0) - spot0) * 100);
    const carryCum = pts.map((p) => ((p.carry_cum_pnl || 0) - carry0) * 100);
    const grossCum = pts.map((p, i) => spotCum[i] + carryCum[i]);

    mountTimeSeriesChart(attribId, {
      seriesList: [
        { name: 'Portage (%)', dates, values: carryCum, color: COLORS.positive, width: 2.2 },
        { name: 'Spot (%)', dates, values: spotCum, color: COLORS.negative, width: 2.0 },
        { name: 'Total Brut (%)', dates, values: grossCum, color: COLORS.strategy, width: 1.6, dash: 'dotted' },
      ],
      valueFormatter: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)}%`,
      zeroLine: true,
    });
  }

  if (costPillId) {
    const pillEl = document.getElementById(costPillId);
    const periodMetric = getBacktestPeriodMetric(bt, 'strategy', period);
    if (pillEl && periodMetric) {
      pillEl.textContent = `Coûts (${dates[0].slice(0, 4)}–${dates[dates.length - 1].slice(0, 4)}) : ${fmtPct(-periodMetric.cost_drag)}`;
    }
  }
};
