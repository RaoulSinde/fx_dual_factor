/**
 * Onglet 2 — Preuve Scientifique (3 sous-vues : Sensibilité, Diversification, Statistiques & Crises).
 */

import {
  COLORS,
  PERIOD_LABELS,
  fmtNum,
  fmtPct,
  fmtTurnover,
  getTailRiskPeriod,
  mountTimeSeriesChart,
  showToast,
  valClass,
} from './utils.js';

const tailSvgCache = new Map();

const rebase = (arr) => {
  if (!arr.length) return [];
  const base = arr[0] || 1;
  return arr.map((v) => v / base);
};

// ===========================================================================
// Sous-vue A : Plateaux de Sensibilité (Calibration 2001–2018)
// ===========================================================================

export const loadSharpeMatrix = async (state) => {
  const loadEl = document.getElementById('sharpe-matrix-loading');
  const chartEl = document.getElementById('chart-exp-sharpe-matrix');
  state.sharpeMatrixLoading = true;
  loadEl?.classList.remove('hidden');
  chartEl?.classList.add('hidden');

  try {
    if (!state.sharpeMatrix) {
      const resp = await fetch('/api/explorer/sharpe-matrix');
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.sharpeMatrix = await resp.json();
    }
    await renderSharpeMatrix(state);
  } catch (err) {
    showToast(`Erreur chargement matrice Sharpe : ${err.message}`, 'error');
  } finally {
    loadEl?.classList.add('hidden');
    chartEl?.classList.remove('hidden');
    state.sharpeMatrixLoading = false;
  }
};

export const renderSharpeMatrix = async (state) => {
  const chartEl = document.getElementById('chart-exp-sharpe-matrix');
  if (!chartEl) return;

  const view = state.matrixView;
  const mat = state.sharpeMatrix?.[view];
  const subEl = document.getElementById('sharpe-matrix-subtitle');
  if (subEl && mat) {
    subEl.textContent = `${mat.subtitle} · ${state.sharpeMatrix.period} · Cellule encadrée ★ = configuration retenue`;
  }

  state.sharpeMatrixSvgs = state.sharpeMatrixSvgs || {};
  if (state.sharpeMatrixSvgs[view]) {
    chartEl.innerHTML = state.sharpeMatrixSvgs[view];
    return;
  }

  const loadEl = document.getElementById('sharpe-matrix-loading');
  loadEl?.classList.remove('hidden');
  chartEl.classList.add('hidden');
  try {
    const resp = await fetch(`/api/charts/sharpe-matrix.svg?view=${encodeURIComponent(view)}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const svg = await resp.text();
    state.sharpeMatrixSvgs[view] = svg;
    chartEl.innerHTML = svg;
  } catch (err) {
    chartEl.innerHTML = `<div class="loading-state">Erreur rendu graphique : ${err.message}</div>`;
  } finally {
    loadEl?.classList.add('hidden');
    chartEl.classList.remove('hidden');
  }
};

// ===========================================================================
// Sous-vue B : Diversification (1 Paire -> 2 Paires -> G10)
// ===========================================================================

const getStagePeriodMetrics = (stageObj, periodKey) => {
  if (periodKey === 'in_sample') return stageObj.metrics_in_sample || stageObj.metrics_full;
  if (periodKey === 'out_of_sample') return stageObj.metrics_out_of_sample || stageObj.metrics_full;
  return stageObj.metrics_full;
};

export const renderDiversificationSection = (state) => {
  const data = state.progressiveData;
  if (!data) return;

  const period = state.progPeriod;
  const periodLabel = PERIOD_LABELS[period] || PERIOD_LABELS.out_of_sample;

  const progSubEl = document.getElementById('prog-table-subtitle');
  if (progSubEl) progSubEl.textContent = `Période affichée : ${periodLabel}`;

  const progBody = document.getElementById('table-prog-body');
  if (progBody) {
    progBody.innerHTML = data.stages
      .map((st) => {
        const m = getStagePeriodMetrics(st, period);
        const isG10 = st.id === 'stage_c';
        return `
          <tr class="${isG10 ? 'row-highlight' : ''}">
            <td>${st.title}</td>
            <td class="num text-right ${valClass(m.cagr_net)}">${fmtPct(m.cagr_net)}</td>
            <td class="num text-right">${fmtPct(m.annualized_vol, 2, false)}</td>
            <td class="num text-right ${valClass(m.sharpe_ratio)}">${fmtNum(m.sharpe_ratio)}</td>
            <td class="num text-right val-neg">${fmtPct(m.max_drawdown, 2, false)}</td>
            <td class="num text-right">${fmtNum(m.skewness)}</td>
            <td class="num text-right">${fmtTurnover(m.annual_turnover)}</td>
            <td class="num text-right" style="font-weight:600;">${fmtNum(m.carry_momentum_corr, 3)}</td>
          </tr>
        `;
      })
      .join('');
  }

  // Montage paresseux des courbes uniquement lorsque la sous-vue est visible
  if (state.activeTab !== 'validation' || state.valView !== 'diversification') {
    return;
  }

  const idxMask = data.dates.reduce((acc, d, idx) => {
    if (period === 'in_sample' && d <= '2018-12-31') acc.push(idx);
    else if (period === 'out_of_sample' && d >= '2019-01-01') acc.push(idx);
    else if (period === 'full') acc.push(idx);
    return acc;
  }, []);

  const filtDates = idxMask.map((i) => data.dates[i]);
  const pickRebased = (arr) => rebase(idxMask.map((i) => arr[i]));

  mountTimeSeriesChart('chart-prog-equity', {
    seriesList: [
      { name: '1 Paire (EUR/USD)', dates: filtDates, values: pickRebased(data.curves.stage_a), color: COLORS.stageA, width: 1.5, dash: 'dotted' },
      { name: '2 Paires (EUR + JPY)', dates: filtDates, values: pickRebased(data.curves.stage_b), color: COLORS.stageB, width: 1.9, dash: 'dashed' },
      { name: 'Portefeuille G10 (9 paires)', dates: filtDates, values: pickRebased(data.curves.stage_c), color: COLORS.stageC, width: 2.5 },
    ],
    valueFormatter: (v) => v.toFixed(2),
    splitDate: period === 'full' ? '2019-01-01' : null,
    splitLabel: 'Hors-échantillon (2019–2026) →',
  });

  const corrDates = data.rolling_corr?.dates || [];
  const corrIdx = corrDates.reduce((acc, d, idx) => {
    if (period === 'in_sample' && d <= '2018-12-31') acc.push(idx);
    else if (period === 'out_of_sample' && d >= '2019-01-01') acc.push(idx);
    else if (period === 'full') acc.push(idx);
    return acc;
  }, []);

  mountTimeSeriesChart('chart-prog-corr', {
    seriesList: [
      { name: '2 Paires', dates: corrIdx.map((i) => corrDates[i]), values: corrIdx.map((i) => data.rolling_corr.stage_b[i]), color: COLORS.stageB, width: 1.4, dash: 'dotted' },
      { name: 'G10 (9 paires)', dates: corrIdx.map((i) => corrDates[i]), values: corrIdx.map((i) => data.rolling_corr.stage_c[i]), color: COLORS.stageC, width: 2.2 },
    ],
    valueFormatter: (v) => fmtNum(v, 2),
    zeroLine: true,
  });
};

// ===========================================================================
// Sous-vue C : Statistiques, Ablation EWMA, Crises & Risques Extrêmes
// ===========================================================================

const renderStatisticalValidation = (bt) => {
  const tbody = document.getElementById('table-stat-validation-body');
  const dsrWrap = document.getElementById('dsr-badges');
  const sv = bt?.statistical_validation;

  if (dsrWrap) {
    const dsrMap = sv?.dsr || {};
    const keys = Object.keys(dsrMap);
    if (keys.length) {
      dsrWrap.innerHTML = keys
        .map((k) => {
          const d = dsrMap[k];
          const cls = d.dsr_prob >= 0.8 ? 'badge-live' : 'badge-cached';
          return `<span class="badge ${cls}" title="Sharpe Déflaté (Bailey & Lopez de Prado) sur ${d.n_trials} essais en Calibration">DSR (N=${d.n_trials}) : ${(d.dsr_prob * 100).toFixed(1)} %</span>`;
        })
        .join('');
    } else {
      dsrWrap.innerHTML = '';
    }
  }

  if (!tbody) return;
  if (!sv) {
    tbody.innerHTML = '<tr><td colspan="8" class="text-center val-muted">Validation statistique indisponible.</td></tr>';
    return;
  }

  const periods = [
    { key: 'in_sample', label: 'Calibration (2001–2018)' },
    { key: 'out_of_sample', label: 'Hors-échantillon (2019–2026)' },
    { key: 'full', label: 'Période Totale (2001–2026)', highlight: true },
  ];

  tbody.innerHTML = periods
    .map((p) => {
      const item = sv[p.key];
      if (!item) return '';
      const s = item.strategy_sig;
      const vc = item.vs_carry;
      const vm = item.vs_momentum;
      return `
        <tr class="${p.highlight ? 'row-highlight' : ''}">
          <td>${p.label}</td>
          <td class="num text-right">${s.n_obs} j</td>
          <td class="num text-right ${valClass(s.sharpe_ann)}">${fmtNum(s.sharpe_ann, 3)}</td>
          <td class="num text-right">${fmtNum(s.t_stat_nonnorm, 2)} <span class="val-muted">(p=${s.p_value_nonnorm.toFixed(3)})</span></td>
          <td class="num text-right">[${fmtNum(s.ci_95_low, 2)} ; ${fmtNum(s.ci_95_high, 2)}]</td>
          <td class="num text-right ${valClass(vc.delta_sharpe)}">${fmtNum(vc.delta_sharpe, 3)} <span class="val-muted">(p=${vc.jkm_p_value.toFixed(3)})</span></td>
          <td class="num text-right ${valClass(vm.delta_sharpe)}">${fmtNum(vm.delta_sharpe, 3)} <span class="val-muted">(p=${vm.jkm_p_value.toFixed(3)})</span></td>
          <td class="num text-right">${(vm.boot_prob_le_zero * 100).toFixed(1)} %</td>
        </tr>
      `;
    })
    .join('');
};

const renderEwmaAblation = (bt) => {
  const tbody = document.getElementById('table-ewma-ablation-body');
  if (!tbody) return;
  const rows = bt?.ewma_ablation || [];
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="9" class="text-center val-muted">Données d’ablation EWMA indisponibles.</td></tr>';
    return;
  }

  tbody.innerHTML = rows
    .map((r) => {
      const isTotal = r.period.toLowerCase().includes('totale');
      return `
        <tr class="${isTotal ? 'row-highlight' : ''}">
          <td>${r.period}</td>
          <td class="num text-right ${valClass(r.with_ewma_sharpe)}">${fmtNum(r.with_ewma_sharpe, 3)}</td>
          <td class="num text-right val-muted">${fmtNum(r.without_ewma_sharpe, 3)}</td>
          <td class="num text-right ${valClass(r.with_ewma_cagr)}">${fmtPct(r.with_ewma_cagr)}</td>
          <td class="num text-right val-muted">${fmtPct(r.without_ewma_cagr)}</td>
          <td class="num text-right val-pos" style="font-weight:700;">${fmtPct(r.with_ewma_max_dd, 2, false)}</td>
          <td class="num text-right val-neg">${fmtPct(r.without_ewma_max_dd, 2, false)}</td>
          <td class="num text-right">${r.with_ewma_max_dd_days} j vs ${r.without_ewma_max_dd_days} j</td>
          <td class="num text-right" style="font-weight:700;">${r.dd_duration_ratio.toFixed(2)}x</td>
        </tr>
      `;
    })
    .join('');
};

const renderCrisisWindows = async (state, bt) => {
  const tbody = document.getElementById('table-crisis-windows-body');
  const rows = bt?.crisis_windows || [];
  if (tbody) {
    tbody.innerHTML = rows
      .map(
        (c) => `
          <tr>
            <td style="font-weight:600;color:var(--ink);">${c.crisis}</td>
            <td class="num" style="font-size:11.5px;color:var(--muted);">${c.start} → ${c.end}</td>
            <td class="num text-right">${c.n_days} j</td>
            <td class="num text-right ${valClass(c.strategy_cum_return)}" style="font-weight:700;">${fmtPct(c.strategy_cum_return)}</td>
            <td class="num text-right val-neg">${fmtPct(c.strategy_max_dd, 2, false)}</td>
            <td class="num text-right val-neg">${fmtPct(c.strategy_worst_day, 2, false)}</td>
            <td class="num text-right ${valClass(c.carry_cum_return)}">${fmtPct(c.carry_cum_return)}</td>
            <td class="num text-right ${valClass(c.momentum_cum_return)}">${fmtPct(c.momentum_cum_return)}</td>
          </tr>
        `
      )
      .join('');
  }

  const chartEl = document.getElementById('chart-crisis-windows');
  if (!chartEl) return;
  if (state.crisisWindowsSvg) {
    chartEl.innerHTML = state.crisisWindowsSvg;
    return;
  }
  try {
    const resp = await fetch('/api/charts/crisis-windows.svg');
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const svg = await resp.text();
    state.crisisWindowsSvg = svg;
    chartEl.innerHTML = svg;
  } catch (err) {
    chartEl.innerHTML = `<div class="loading-state">Erreur graphique crises : ${err.message}</div>`;
  }
};

export const renderTailAndValidationSection = async (state) => {
  const bt = state.defaultBacktest;
  if (!bt) return;

  renderStatisticalValidation(bt);
  renderEwmaAblation(bt);

  const curves = [
    { key: 'strategy', label: 'Stratégie Combinée', color: COLORS.strategy, highlight: true },
    { key: 'carry_only', label: 'Portage Seul', color: COLORS.carry, highlight: false },
    { key: 'momentum_only', label: 'Tendance Seule', color: COLORS.momentum, highlight: false },
  ];

  const items = curves
    .map((c) => ({ ...c, tr: getTailRiskPeriod(bt, c.key, 'full') }))
    .filter((c) => c.tr !== null);

  const tailBody = document.getElementById('table-val-tail-body');
  if (tailBody && items.length) {
    tailBody.innerHTML = items
      .map((it) => {
        const t = it.tr;
        const crashStr =
          t.carry_crash_mean_ret !== null && t.carry_crash_mean_ret !== undefined
            ? `${(t.carry_crash_mean_ret * 10000).toFixed(1)} bps/j`
            : '—';
        const vixStr =
          t.vix_stress_ann_ret !== null && t.vix_stress_ann_ret !== undefined
            ? fmtPct(t.vix_stress_ann_ret)
            : '—';
        return `
          <tr class="${it.highlight ? 'row-highlight' : ''}">
            <td>${it.label}</td>
            <td class="num text-right ${valClass(t.skewness)}">${fmtNum(t.skewness)}</td>
            <td class="num text-right">${fmtNum(t.excess_kurtosis)}</td>
            <td class="num text-right val-neg">${fmtPct(t.cvar_99, 2, false)}</td>
            <td class="num text-right val-neg">${fmtPct(t.cf_var_99, 2, false)} <span class="val-muted">(${t.cf_to_gauss_ratio.toFixed(2)}x)</span></td>
            <td class="num text-right">${t.tail_ratio_95.toFixed(2)}</td>
            <td class="num text-right">${fmtPct(t.ulcer_index, 2, false)}</td>
            <td class="num text-right ${valClass(t.carry_crash_mean_ret)}">${crashStr}</td>
            <td class="num text-right ${valClass(t.vix_stress_ann_ret)}">${vixStr}</td>
          </tr>
        `;
      })
      .join('');
  }

  // Montage paresseux des SVG uniquement lorsque l'onglet 2 sous-vue C est visible
  if (state.activeTab !== 'validation' || state.valView !== 'tail') {
    return;
  }

  const dailyEl = document.getElementById('chart-exp-tail-bars');
  const ddEl = document.getElementById('chart-exp-tail-dd');
  if (dailyEl && ddEl && items.length) {
    const payloadItems = items.map((it) => ({
      label: it.label,
      color: it.color,
      highlight: it.highlight,
      var_95: it.tr.var_95,
      cvar_95: it.tr.cvar_95,
      cvar_99: it.tr.cvar_99,
      cf_var_99: it.tr.cf_var_99,
      worst_1d: it.tr.worst_1d,
      max_drawdown: it.tr.max_drawdown,
      cdar_95: it.tr.cdar_95,
      worst_21d: it.tr.worst_21d,
      ulcer_index: it.tr.ulcer_index,
    }));
    const cacheKey = JSON.stringify(payloadItems);
    if (tailSvgCache.has(cacheKey)) {
      const cached = tailSvgCache.get(cacheKey);
      dailyEl.innerHTML = cached.daily_svg;
      ddEl.innerHTML = cached.dd_svg;
    } else {
      try {
        const resp = await fetch('/api/charts/tail-risk', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ items: payloadItems }),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const svgs = await resp.json();
        tailSvgCache.set(cacheKey, svgs);
        dailyEl.innerHTML = svgs.daily_svg;
        ddEl.innerHTML = svgs.dd_svg;
      } catch (err) {
        dailyEl.innerHTML = `<div class="loading-state">Erreur rendu SVG : ${err.message}</div>`;
        ddEl.innerHTML = '';
      }
    }
  }

  await renderCrisisWindows(state, bt);
};
