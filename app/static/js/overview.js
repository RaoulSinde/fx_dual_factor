/**
 * Onglet 1 — Synthèse & Modèle (Officiel G10, Calibration vs Hors-échantillon).
 */

import {
  PERIOD_LABELS,
  fmtNum,
  fmtPct,
  getBacktestPeriodMetric,
  renderPerformanceCharts,
  renderStrategyKpis,
  valClass,
} from './utils.js';

export const renderOverviewTab = async (state) => {
  const bt = state.defaultBacktest;
  if (!bt) return;

  const period = state.overviewPeriod;
  const label = PERIOD_LABELS[period] || PERIOD_LABELS.full;

  const badgeEl = document.getElementById('ov-period-badge');
  if (badgeEl) badgeEl.textContent = label;

  const tcBps = bt.config?.transaction_cost_bps !== undefined
    ? Number(bt.config.transaction_cost_bps).toFixed(1).replace(/\.0$/, '')
    : '2';

  const eqSubEl = document.getElementById('ov-equity-subtitle');
  if (eqSubEl) {
    const baseTxt =
      period === 'out_of_sample'
        ? 'Base 1,00 au 01/01/2019 (Test aveugle Hors-échantillon)'
        : period === 'in_sample'
        ? 'Base 1,00 au 01/01/2001 (Calibration)'
        : 'Base 1,00 · Zone bleue = Hors-échantillon (2019–2026)';
    eqSubEl.innerHTML = `${baseTxt} · Exécution <code>w(t-1)·R(t)</code> · Frais ${tcBps} bps`;
  }

  const mStrat = getBacktestPeriodMetric(bt, 'strategy', period);
  const oosSharpeNote =
    period === 'full' && bt.metrics_out_of_sample
      ? `Hors-éch. : ${fmtNum(bt.metrics_out_of_sample.sharpe_ratio)}`
      : undefined;

  renderStrategyKpis('overview-kpis', mStrat, {
    extraNotes: { sharpe: oosSharpeNote },
    config: bt.config,
  });

  if (state.activeTab === 'overview') {
    renderPerformanceCharts({
      bt,
      period,
      equityId: 'chart-ov-equity',
      drawdownId: 'chart-ov-drawdown',
      attribId: 'chart-ov-attrib',
      costPillId: 'ov-cost-pill',
      shadeOos: true,
    });
  }

  const models = [
    { label: 'Stratégie Combinée (Officielle)', is: bt.metrics_in_sample, oos: bt.metrics_out_of_sample, highlight: true },
    { label: 'Portage Seul (α = 1,0)', is: bt.benchmark_metrics.carry_only.in_sample, oos: bt.benchmark_metrics.carry_only.out_of_sample, highlight: false },
    { label: 'Tendance Seule (α = 0,0)', is: bt.benchmark_metrics.momentum_only.in_sample, oos: bt.benchmark_metrics.momentum_only.out_of_sample, highlight: false },
  ];

  const tbody = document.getElementById('table-ov-is-oos-body');
  if (tbody) {
    tbody.innerHTML = models
      .map((row) => {
        const mddOosCls = row.highlight ? 'val-pos' : 'val-neg';
        return `
          <tr class="${row.highlight ? 'row-highlight' : ''}">
            <td>${row.label}</td>
            <td class="num text-right border-left ${valClass(row.is.cagr_net)}">${fmtPct(row.is.cagr_net)}</td>
            <td class="num text-right">${fmtPct(row.is.annualized_vol, 2, false)}</td>
            <td class="num text-right ${valClass(row.is.sharpe_ratio)}">${fmtNum(row.is.sharpe_ratio)}</td>
            <td class="num text-right val-neg">${fmtPct(row.is.max_drawdown, 2, false)}</td>
            <td class="num text-right border-left bg-oos-cell ${valClass(row.oos.cagr_net)}">${fmtPct(row.oos.cagr_net)}</td>
            <td class="num text-right bg-oos-cell">${fmtPct(row.oos.annualized_vol, 2, false)}</td>
            <td class="num text-right bg-oos-cell ${valClass(row.oos.sharpe_ratio)}">${fmtNum(row.oos.sharpe_ratio)}</td>
            <td class="num text-right bg-oos-cell ${mddOosCls}" style="${row.highlight ? 'font-weight:700;' : ''}">${fmtPct(row.oos.max_drawdown, 2, false)}</td>
            <td class="num text-right bg-oos-cell">${fmtNum(row.oos.skewness)}</td>
          </tr>
        `;
      })
      .join('');
  }
};
