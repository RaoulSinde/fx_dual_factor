/**
 * Station FX Bi-Facteur — Contrôleur Principal (5 Onglets 1280×720 + Mode Projecteur).
 * Raccourcis clavier : 1–5 (onglets), ←/→ (diapositives), P (Mode Projecteur), F (période).
 */

import { resizeVisibleCharts, showToast } from './utils.js';
import { renderOverviewTab } from './overview.js';
import {
  applyPreset,
  exportSimulatorCsv,
  renderSimulatorTab,
  resetSimulatorParams,
  runCustomBacktest,
  setActivePresetChip,
} from './simulator.js';
import {
  loadSharpeMatrix,
  renderDiversificationSection,
  renderSharpeMatrix,
  renderTailAndValidationSection,
} from './validation.js';
import {
  handlePaperRecord,
  initDeskCapitalInput,
  loadDeskTab,
  persistDeskCapital,
  renderDeskBlotterTable,
} from './desk.js';
import {
  renderAuditFromHealthAndProgressive,
  renderEquationsAndParams,
  renderExperimentsTable,
  renderLimitsAndVix,
  renderMethodologyTab,
} from './methodology.js';

const TAB_ORDER = ['overview', 'validation', 'simulator', 'desk', 'methodology'];
const PERIOD_CYCLE = ['full', 'in_sample', 'out_of_sample'];

const state = {
  activeTab: 'overview',
  overviewPeriod: 'full',
  expPeriod: 'full',
  valView: 'sensitivity',
  methView: 'genesis',
  methExpFilter: 'all',
  progPeriod: 'out_of_sample',
  matrixView: 'lookback_vs_alpha',
  projectorMode: false,
  healthData: null,
  defaultBacktest: null,
  currentBacktest: null,
  backtestReqSeq: 0,
  progressiveData: null,
  sharpeMatrix: null,
  sharpeMatrixSvgs: {},
  sharpeMatrixLoading: false,
  crisisWindowsSvg: null,
  experimentsData: null,
  experimentsLoading: false,
  paperCurrent: null,
  paperAudit: null,
  paperAuditLoading: false,
  paperLoaded: false,
};

const syncValViewContent = (viewKey) => {
  if (viewKey === 'sensitivity') {
    if (!state.sharpeMatrix && !state.sharpeMatrixLoading) {
      loadSharpeMatrix(state);
    }
  } else if (viewKey === 'diversification') {
    renderDiversificationSection(state);
  } else if (viewKey === 'tail') {
    renderTailAndValidationSection(state);
  }
};

const switchMethView = (viewKey) => {
  state.methView = viewKey;
  document.querySelectorAll('button[data-meth-view]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.methView === viewKey);
  });
  ['genesis', 'equations', 'audit', 'limits'].forEach((v) => {
    document.getElementById(`meth-view-${v}`)?.classList.toggle('hidden', v !== viewKey);
  });
  if (state.activeTab === 'methodology') {
    renderMethodologyTab(state);
  }
};

const switchTab = (tabId) => {
  if (!TAB_ORDER.includes(tabId)) return;
  state.activeTab = tabId;

  document.querySelectorAll('nav button[data-tab]').forEach((btn) => {
    btn.setAttribute('aria-selected', btn.dataset.tab === tabId ? 'true' : 'false');
  });

  TAB_ORDER.forEach((id) => {
    document.getElementById(`tab-${id}`)?.classList.toggle('hidden', id !== tabId);
  });

  if (tabId === 'overview') {
    renderOverviewTab(state);
  } else if (tabId === 'validation') {
    syncValViewContent(state.valView);
  } else if (tabId === 'simulator') {
    renderSimulatorTab(state);
  } else if (tabId === 'desk' && !state.paperLoaded) {
    loadDeskTab(state, false);
  } else if (tabId === 'methodology') {
    renderMethodologyTab(state);
  }

  resizeVisibleCharts();
};

const switchValView = (viewKey) => {
  state.valView = viewKey;
  document.querySelectorAll('button[data-val-view]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.valView === viewKey);
  });
  ['sensitivity', 'diversification', 'tail'].forEach((v) => {
    document.getElementById(`val-view-${v}`)?.classList.toggle('hidden', v !== viewKey);
  });
  if (state.activeTab === 'validation') {
    syncValViewContent(viewKey);
  }
  resizeVisibleCharts();
};

const toggleProjectorMode = () => {
  state.projectorMode = !state.projectorMode;
  document.body.classList.toggle('presentation-mode', state.projectorMode);
  const btn = document.getElementById('btn-projector-mode');
  const lbl = document.getElementById('projector-btn-label');
  if (btn) btn.classList.toggle('active', state.projectorMode);
  if (lbl) lbl.textContent = state.projectorMode ? 'Quitter Projecteur' : 'Mode Projecteur';
  resizeVisibleCharts();
};

const cycleActivePeriod = () => {
  const nextOf = (cur) => PERIOD_CYCLE[(PERIOD_CYCLE.indexOf(cur) + 1) % PERIOD_CYCLE.length];

  if (state.activeTab === 'overview') {
    state.overviewPeriod = nextOf(state.overviewPeriod);
    document.querySelectorAll('button[data-ov-period]').forEach((b) => {
      b.classList.toggle('active', b.dataset.ovPeriod === state.overviewPeriod);
    });
    renderOverviewTab(state);
  } else if (state.activeTab === 'validation' && state.valView === 'diversification') {
    state.progPeriod = nextOf(state.progPeriod);
    document.querySelectorAll('button[data-prog-period]').forEach((b) => {
      b.classList.toggle('active', b.dataset.progPeriod === state.progPeriod);
    });
    renderDiversificationSection(state);
  } else if (state.activeTab === 'simulator') {
    state.expPeriod = nextOf(state.expPeriod);
    document.querySelectorAll('button[data-exp-period]').forEach((b) => {
      b.classList.toggle('active', b.dataset.expPeriod === state.expPeriod);
    });
    renderSimulatorTab(state);
  }
};

const bindEvents = () => {
  document.querySelectorAll('nav button[data-tab]').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  document.getElementById('btn-projector-mode')?.addEventListener('click', toggleProjectorMode);

  const keyToTab = {
    '1': 'overview',
    '2': 'validation',
    '3': 'simulator',
    '4': 'desk',
    '5': 'methodology',
  };

  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = (document.activeElement?.tagName || '').toUpperCase();
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

    if (keyToTab[e.key]) {
      switchTab(keyToTab[e.key]);
      return;
    }

    if (e.key === 'ArrowRight' || e.key === 'PageDown') {
      e.preventDefault();
      const idx = TAB_ORDER.indexOf(state.activeTab);
      switchTab(TAB_ORDER[(idx + 1) % TAB_ORDER.length]);
    } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
      e.preventDefault();
      const idx = TAB_ORDER.indexOf(state.activeTab);
      switchTab(TAB_ORDER[(idx - 1 + TAB_ORDER.length) % TAB_ORDER.length]);
    } else if (e.key === 'p' || e.key === 'P') {
      toggleProjectorMode();
    } else if (e.key === 'f' || e.key === 'F') {
      cycleActivePeriod();
    }
  });

  // Onglet 1 : Période
  document.querySelectorAll('button[data-ov-period]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.overviewPeriod = btn.dataset.ovPeriod;
      document.querySelectorAll('button[data-ov-period]').forEach((b) => b.classList.toggle('active', b === btn));
      renderOverviewTab(state);
    });
  });

  // Onglet 2 : Sous-vues, Matrices & Diversification
  document.querySelectorAll('button[data-val-view]').forEach((btn) => {
    btn.addEventListener('click', () => switchValView(btn.dataset.valView));
  });

  document.querySelectorAll('button[data-matrix-view]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.matrixView = btn.dataset.matrixView;
      document.querySelectorAll('button[data-matrix-view]').forEach((b) => b.classList.toggle('active', b === btn));
      renderSharpeMatrix(state);
    });
  });

  document.querySelectorAll('button[data-prog-period]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.progPeriod = btn.dataset.progPeriod;
      document.querySelectorAll('button[data-prog-period]').forEach((b) => b.classList.toggle('active', b === btn));
      renderDiversificationSection(state);
    });
  });

  // Onglet 3 : Simulateur A/B
  document.querySelectorAll('button[data-exp-period]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.expPeriod = btn.dataset.expPeriod;
      document.querySelectorAll('button[data-exp-period]').forEach((b) => b.classList.toggle('active', b === btn));
      renderSimulatorTab(state);
    });
  });

  document.querySelectorAll('button[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(state, btn.dataset.preset));
  });

  document.getElementById('param-alpha')?.addEventListener('input', (e) => {
    document.getElementById('param-alpha-val').textContent = parseFloat(e.target.value).toFixed(2);
    setActivePresetChip(null);
  });

  ['param-stage', 'param-lookback', 'param-g10-method', 'param-rebal', 'param-buffer', 'param-vol-target', 'param-tc-bps', 'param-asym-vol'].forEach((id) => {
    document.getElementById(id)?.addEventListener('change', () => setActivePresetChip(null));
  });

  document.getElementById('btn-run-backtest')?.addEventListener('click', () => runCustomBacktest(state));
  document.getElementById('btn-reset-params')?.addEventListener('click', () => resetSimulatorParams(state));
  document.getElementById('btn-export-sim-csv')?.addEventListener('click', () => exportSimulatorCsv(state));

  // Onglet 4 : Desk & Ordres du Jour
  initDeskCapitalInput();
  document.getElementById('desk-capital-usd')?.addEventListener('input', (e) => {
    persistDeskCapital(e.target.value);
    renderDeskBlotterTable(state);
  });
  document.getElementById('btn-desk-refresh')?.addEventListener('click', () => loadDeskTab(state, true));
  document.getElementById('btn-paper-record')?.addEventListener('click', () => handlePaperRecord(state));

  // Onglet 5 : Genèse & Méthode (4 sous-vues, filtres expériences, saut Stress 10 bps)
  document.querySelectorAll('button[data-meth-view]').forEach((btn) => {
    btn.addEventListener('click', () => switchMethView(btn.dataset.methView));
  });

  document.querySelectorAll('button[data-exp-filter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.methExpFilter = btn.dataset.expFilter;
      document.querySelectorAll('button[data-exp-filter]').forEach((b) => b.classList.toggle('active', b === btn));
      renderExperimentsTable(state);
    });
  });

  document.getElementById('btn-meth-stress-10bps')?.addEventListener('click', () => {
    switchTab('simulator');
    applyPreset(state, 'high_cost');
  });

  window.addEventListener('resize', () => resizeVisibleCharts());
};

const loadProgressiveInBackground = async () => {
  try {
    const resp = await fetch('/api/progressive');
    if (!resp.ok) return;
    state.progressiveData = await resp.json();
    renderAuditFromHealthAndProgressive(state);
    if (state.activeTab === 'validation' && state.valView === 'diversification') {
      renderDiversificationSection(state);
    }
  } catch {
    // Chargement non bloquant en arrière-plan
  }
};

const initApp = async () => {
  bindEvents();

  try {
    // Chargement prioritaire pour afficher l'onglet 1 immédiatement
    const [healthResp, btResp] = await Promise.all([
      fetch('/api/health'),
      fetch('/api/backtest/default'),
    ]);

    if (healthResp.ok) {
      const health = await healthResp.json();
      state.healthData = health;
      const rangeEl = document.getElementById('meta-date-range');
      if (rangeEl) {
        rangeEl.textContent = `FRED H.10 : ${health.start_date} → ${health.end_date}`;
      }
      const paperPill = document.getElementById('meta-paper-progress');
      if (paperPill && health.paper_log_days !== undefined) {
        paperPill.textContent = `Journal : ${health.paper_log_days}/${health.paper_spec_min_days || 5} j`;
      }
      renderAuditFromHealthAndProgressive(state);
    }

    if (btResp.ok) {
      const defaultBt = await btResp.json();
      state.defaultBacktest = defaultBt;
      if (!state.currentBacktest) {
        state.currentBacktest = defaultBt;
      }
      renderOverviewTab(state);
      renderEquationsAndParams(state);
      renderLimitsAndVix(state);
      if (state.activeTab === 'simulator') {
        renderSimulatorTab(state);
      } else if (state.activeTab === 'validation') {
        syncValViewContent(state.valView);
      }
    }

    // Chargement asynchrone non bloquant pour l'onglet 2 (Diversification) & onglet 5 (Audit)
    loadProgressiveInBackground();
  } catch (err) {
    showToast(`Erreur de chargement initial : ${err.message}`, 'error');
  }
};

document.addEventListener('DOMContentLoaded', initApp);
