/**
 * Onglet 3 — Simulateur A/B (Comparaison vs Officielle, Drawdowns comparés & Export CSV UTF-8 BOM).
 */

import {
  FROZEN_DEFAULTS,
  PERIOD_LABELS,
  SIMULATOR_PRESETS,
  fmtNum,
  fmtPct,
  getBacktestPeriodMetric,
  renderModelsTable,
  renderPerformanceCharts,
  renderStrategyKpis,
  showToast,
  valClass,
} from './utils.js';

export const applyFormParams = (cfg) => {
  const stageEl = document.getElementById('param-stage');
  if (stageEl) stageEl.value = cfg.stage || 'stage_c';
  document.getElementById('param-lookback').value = String(cfg.momentum_lookback);
  document.getElementById('param-alpha').value = String(cfg.alpha);
  document.getElementById('param-alpha-val').textContent = Number(cfg.alpha).toFixed(2);
  document.getElementById('param-g10-method').value = cfg.g10_method;
  document.getElementById('param-rebal').value = cfg.rebalance_freq;
  document.getElementById('param-buffer').value = String(cfg.rebalance_buffer);
  document.getElementById('param-vol-target').value = String(cfg.vol_target);
  document.getElementById('param-tc-bps').value = String(cfg.transaction_cost_bps);
  document.getElementById('param-asym-vol').checked = cfg.use_asymmetric_vol !== false;
};

export const setActivePresetChip = (presetKey) => {
  document.querySelectorAll('button[data-preset]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.preset === presetKey);
  });
};

const isDifferentFromDefault = (bt, defaultBt) => {
  if (!bt || !defaultBt || bt === defaultBt) return false;
  const p = bt.config || {};
  const d = defaultBt.config || {};
  return (
    p.stage !== d.stage ||
    p.momentum_lookback !== d.momentum_lookback ||
    Math.abs((p.alpha ?? 0.6) - (d.alpha ?? 0.6)) > 1e-6 ||
    p.g10_method !== d.g10_method ||
    p.rebalance_freq !== d.rebalance_freq ||
    Math.abs((p.rebalance_buffer ?? 0.05) - (d.rebalance_buffer ?? 0.05)) > 1e-6 ||
    Math.abs((p.vol_target ?? 0.08) - (d.vol_target ?? 0.08)) > 1e-6 ||
    Math.abs((p.transaction_cost_bps ?? 2) - (d.transaction_cost_bps ?? 2)) > 1e-6 ||
    Boolean(p.use_asymmetric_vol ?? true) !== Boolean(d.use_asymmetric_vol ?? true)
  );
};

const renderDiffBanner = (bt, defaultBt, period) => {
  const banner = document.getElementById('sim-diff-banner');
  if (!banner) return;

  if (!isDifferentFromDefault(bt, defaultBt)) {
    banner.classList.add('hidden');
    banner.innerHTML = '';
    return;
  }

  const p = bt.config || {};
  const d = defaultBt.config || {};
  const diffs = [];
  if (p.stage !== d.stage) {
    const map = { stage_a: '1 Paire (EUR/USD)', stage_b: '2 Paires', stage_c: 'G10' };
    diffs.push(`Univers : <strong>${map[p.stage] || p.stage}</strong>`);
  }
  if (Math.abs((p.alpha ?? 0.6) - (d.alpha ?? 0.6)) > 1e-6) {
    diffs.push(`α Portage : <strong>${Number(p.alpha).toFixed(2)}</strong> (vs ${Number(d.alpha).toFixed(2)})`);
  }
  if (p.momentum_lookback !== d.momentum_lookback) {
    diffs.push(`Horizon L : <strong>${p.momentum_lookback}j</strong> (vs ${d.momentum_lookback}j)`);
  }
  if (p.g10_method !== d.g10_method) {
    const methMap = {
      risk_parity_dual: 'Risk-Parity Dual',
      top_bottom: 'Top 3 / Bottom 3 (Neutre USD)',
      continuous: 'Z-Score Continu (Neutre USD)',
    };
    diffs.push(`Méthode : <strong>${methMap[p.g10_method] || p.g10_method}</strong>`);
  }
  if (p.rebalance_freq !== d.rebalance_freq) {
    const rebMap = { daily: 'Journalier', weekly: 'Hebdomadaire', monthly: 'Mensuel' };
    diffs.push(`Rebalancement : <strong>${rebMap[p.rebalance_freq] || p.rebalance_freq}</strong>`);
  }
  if (Math.abs((p.rebalance_buffer ?? 0.05) - (d.rebalance_buffer ?? 0.05)) > 1e-6) {
    diffs.push(`Buffer : <strong>${Number(p.rebalance_buffer).toFixed(2)}</strong>`);
  }
  if (Math.abs((p.vol_target ?? 0.08) - (d.vol_target ?? 0.08)) > 1e-6) {
    diffs.push(`Vol Cible : <strong>${(p.vol_target * 100).toFixed(0)} %</strong>`);
  }
  if (Math.abs((p.transaction_cost_bps ?? 2) - (d.transaction_cost_bps ?? 2)) > 1e-6) {
    diffs.push(`Frais : <strong>${p.transaction_cost_bps} bps</strong> (vs ${d.transaction_cost_bps} bps)`);
  }
  if (Boolean(p.use_asymmetric_vol ?? true) !== Boolean(d.use_asymmetric_vol ?? true)) {
    diffs.push(`Frein Vol : <strong>${p.use_asymmetric_vol ? 'max(EWMA 0,94, 60j)' : '60j seul'}</strong>`);
  }

  const mCur = getBacktestPeriodMetric(bt, 'strategy', period);
  const mRef = getBacktestPeriodMetric(defaultBt, 'strategy', period);
  const dSharpe = mCur && mRef ? mCur.sharpe_ratio - mRef.sharpe_ratio : 0;
  const dCagr = mCur && mRef ? mCur.cagr_net - mRef.cagr_net : 0;
  const dMdd = mCur && mRef ? mCur.max_drawdown - mRef.max_drawdown : 0;

  banner.innerHTML = `
    <div class="flex-between" style="width:100%;">
      <div>
        <span class="badge badge-cached" style="margin-right:8px;">SIMULATION ACTIVE</span>
        <span>${diffs.join(' · ')}</span>
      </div>
      <div class="num" style="font-size:12px;">
        vs Officielle :
        <strong class="${valClass(dSharpe)}">ΔSharpe ${fmtNum(dSharpe)}</strong> ·
        <strong class="${valClass(dCagr)}">ΔCAGR ${fmtPct(dCagr)}</strong> ·
        <strong class="${valClass(dMdd)}">ΔMDD ${fmtPct(dMdd, 2, true)}</strong>
      </div>
    </div>
  `;
  banner.classList.remove('hidden');
};

export const renderSimulatorTab = (state) => {
  const bt = state.currentBacktest;
  if (!bt) return;

  const period = state.expPeriod;
  const label = PERIOD_LABELS[period] || PERIOD_LABELS.full;
  const isCustom = isDifferentFromDefault(bt, state.defaultBacktest);

  renderDiffBanner(bt, state.defaultBacktest, period);

  const badgeEl = document.getElementById('exp-period-badge');
  if (badgeEl) badgeEl.textContent = label;

  const eqSubEl = document.getElementById('exp-equity-subtitle');
  if (eqSubEl) {
    const tc = bt.config?.transaction_cost_bps ?? 2;
    const baseTxt = period === 'out_of_sample' ? 'Base 1,00 au 01/01/2019 (rebasée)' : 'Base 1,00 au 01/01/2001';
    eqSubEl.textContent = `${baseTxt} · Net de frais (${tc} bps)${isCustom ? ' · Pointillés = Modèle Officiel' : ''}`;
  }

  const mStrat = getBacktestPeriodMetric(bt, 'strategy', period);
  const mBaseline = isCustom ? getBacktestPeriodMetric(state.defaultBacktest, 'strategy', period) : null;

  renderStrategyKpis('explorer-kpis', mStrat, {
    config: bt.config,
    baselineMetrics: mBaseline,
  });

  const subEl = document.getElementById('exp-table-subtitle');
  if (subEl) subEl.textContent = `Période affichée : ${label}`;

  renderModelsTable('table-exp-body', bt, period);

  // Montage paresseux uniquement lorsque l'onglet 3 est actif
  if (state.activeTab === 'simulator') {
    renderPerformanceCharts({
      bt,
      period,
      equityId: 'chart-exp-equity',
      drawdownId: 'chart-exp-drawdown',
      referenceBt: isCustom ? state.defaultBacktest : null,
      compareDrawdownOnly: true,
    });
  }
};

const clearBacktestLoadingUi = () => {
  document.getElementById('bt-spinner')?.classList.add('hidden');
  document.getElementById('sim-loading-overlay')?.classList.add('hidden');
  const btn = document.getElementById('btn-run-backtest');
  if (btn) btn.disabled = false;
};

export const runCustomBacktest = async (state, toastLabel = null) => {
  const reqId = (state.backtestReqSeq = (state.backtestReqSeq || 0) + 1);
  const spinner = document.getElementById('bt-spinner');
  const btn = document.getElementById('btn-run-backtest');
  const overlay = document.getElementById('sim-loading-overlay');
  spinner?.classList.remove('hidden');
  overlay?.classList.remove('hidden');
  if (btn) btn.disabled = true;

  const payload = {
    stage: document.getElementById('param-stage')?.value || 'stage_c',
    momentum_lookback: parseInt(document.getElementById('param-lookback').value, 10),
    alpha: parseFloat(document.getElementById('param-alpha').value),
    g10_method: document.getElementById('param-g10-method').value,
    rebalance_freq: document.getElementById('param-rebal').value,
    rebalance_buffer: parseFloat(document.getElementById('param-buffer').value),
    vol_target: parseFloat(document.getElementById('param-vol-target').value) / 100.0,
    transaction_cost_bps: parseFloat(document.getElementById('param-tc-bps').value),
    use_asymmetric_vol: document.getElementById('param-asym-vol').checked,
  };

  try {
    const resp = await fetch('/api/backtest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${resp.status}`);
    }
    const result = await resp.json();
    if (reqId !== state.backtestReqSeq) return;
    state.currentBacktest = result;
    renderSimulatorTab(state);
    showToast(toastLabel ? `Scénario appliqué : ${toastLabel}` : 'Simulation recalculée avec succès.', 'success');
  } catch (err) {
    if (err?.name === 'AbortError' || reqId !== state.backtestReqSeq) return;
    showToast(`Erreur lors du backtest : ${err.message}`, 'error');
  } finally {
    if (reqId === state.backtestReqSeq) {
      clearBacktestLoadingUi();
    }
  }
};

export const applyPreset = async (state, presetKey) => {
  const preset = SIMULATOR_PRESETS[presetKey];
  if (!preset) return;
  applyFormParams(preset.params);
  setActivePresetChip(presetKey);

  if (presetKey === 'official' && state.defaultBacktest) {
    state.backtestReqSeq = (state.backtestReqSeq || 0) + 1;
    clearBacktestLoadingUi();
    state.currentBacktest = state.defaultBacktest;
    renderSimulatorTab(state);
    showToast(`Scénario appliqué : ${preset.label}`, 'info');
    return;
  }
  await runCustomBacktest(state, preset.label);
};

export const resetSimulatorParams = (state) => {
  applyFormParams(FROZEN_DEFAULTS);
  setActivePresetChip('official');
  if (state.defaultBacktest) {
    state.backtestReqSeq = (state.backtestReqSeq || 0) + 1;
    clearBacktestLoadingUi();
    state.currentBacktest = state.defaultBacktest;
    renderSimulatorTab(state);
    showToast('Paramètres réinitialisés sur le modèle officiel.', 'info');
  }
};

const safeFixed = (v, d = 4) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : '');

export const exportSimulatorCsv = (state) => {
  const bt = state.currentBacktest;
  if (!bt) return;
  const period = state.expPeriod;
  const cfg = bt.config || {};
  const rows = [
    [
      'periode',
      'univers',
      'alpha_portage',
      'horizon_tendance_j',
      'methode_g10',
      'rebalancement',
      'buffer',
      'vol_cible',
      'frais_bps',
      'frein_ewma',
      'modele',
      'cagr_net',
      'cagr_brut',
      'volatilite_ann',
      'sharpe',
      'perte_max_mdd',
      'asymetrie',
      'rotation_ann',
      'pnl_spot',
      'pnl_portage',
      'couts_transaction',
    ],
  ];

  const models = [
    { key: 'strategy', label: 'Strategie_Combinee' },
    { key: 'carry_only', label: 'Portage_Seul' },
    { key: 'momentum_only', label: 'Tendance_Seule' },
  ];

  models.forEach((mod) => {
    const m = getBacktestPeriodMetric(bt, mod.key, period);
    if (!m) return;
    rows.push([
      period,
      cfg.stage ?? '',
      cfg.alpha ?? '',
      cfg.momentum_lookback ?? '',
      cfg.g10_method ?? '',
      cfg.rebalance_freq ?? '',
      cfg.rebalance_buffer ?? '',
      cfg.vol_target ?? '',
      cfg.transaction_cost_bps ?? '',
      cfg.use_asymmetric_vol ?? '',
      mod.label,
      safeFixed(m.cagr_net, 6),
      safeFixed(m.cagr_gross, 6),
      safeFixed(m.annualized_vol, 6),
      safeFixed(m.sharpe_ratio, 4),
      safeFixed(m.max_drawdown, 6),
      safeFixed(m.skewness, 4),
      safeFixed(m.annual_turnover, 3),
      safeFixed(m.spot_pnl_contrib, 6),
      safeFixed(m.carry_pnl_contrib, 6),
      safeFixed(m.cost_drag, 6),
    ]);
  });

  const csvContent = '\uFEFF' + rows.map((r) => r.join(',')).join('\n');
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `simulation_fx_${cfg.stage || 'g10'}_a${Number(cfg.alpha ?? 0.6).toFixed(2)}_${period}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  showToast('Métriques de simulation exportées en CSV (UTF-8).', 'success');
};
