/**
 * Onglet 5 — Genèse, Méthodologie, Audit & Limites (4 sous-vues 1280×720).
 * Hydrate dynamiquement le registre EXP-01..12, les paramètres figés,
 * l'audit qualité/causalité (/api/health + /api/paper-trade/audit) et le bilan VIX/EWMA.
 */

import { showToast, valClass } from './utils.js';

const fmtFrNumber = (value, digits = 2, signed = false) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  const num = Number(value);
  const absStr = Math.abs(num).toFixed(digits).replace('.', ',');
  if (num < -1e-12) return `−${absStr}`;
  if (signed && num > 1e-12) return `+${absStr}`;
  return absStr;
};

const fmtFrPct = (value, digits = 2, signed = true) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return `${fmtFrNumber(Number(value) * 100, digits, signed)} %`;
};

const fmtFrInt = (value) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return Math.round(Number(value)).toLocaleString('fr-FR');
};

const fmtSciFr = (value, digits = 3) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return Number(value)
    .toExponential(digits)
    .replace(/e([+-])(\d)$/, 'e$10$2')
    .replace('.', ',');
};

const escapeHtml = (text) =>
  String(text ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');

const STATUS_META = {
  retenu: { label: 'Retenu', cls: 'badge-long' },
  arrete: { label: 'Arrêté', cls: 'badge-short' },
  remplace: { label: 'Remplacé', cls: 'badge-cached' },
};

// ===========================================================================
// 5.A — Genèse & Parcours (Registre EXP-01 → EXP-12)
// ===========================================================================

export const renderExperimentsTable = (state) => {
  const data = state.experimentsData;
  const tbody = document.getElementById('meth-exp-table-body');
  if (!tbody) return;

  if (!data) {
    tbody.innerHTML = '<tr><td colspan="7" class="text-center val-muted">Chargement du registre des expériences…</td></tr>';
    return;
  }

  const summary = data.summary || {};
  const total = summary.total ?? data.count ?? 0;
  const retenu = summary.retenu ?? 0;
  const arrete = summary.arrete ?? 0;
  const remplace = summary.remplace ?? 0;
  const stopped = arrete + remplace;

  const setText = (id, txt) => {
    const el = document.getElementById(id);
    if (el) el.textContent = txt;
  };

  setText('meth-kpi-total', fmtFrInt(total));
  setText('meth-kpi-retenu', fmtFrInt(retenu));
  setText('meth-kpi-stopped', fmtFrInt(stopped));
  setText('meth-kpi-stopped-note', `${arrete} arrêtées · ${remplace} remplacées`);

  const filterAllBtn = document.querySelector('button[data-exp-filter="all"]');
  const filterRetBtn = document.querySelector('button[data-exp-filter="retenu"]');
  const filterStopBtn = document.querySelector('button[data-exp-filter="stopped"]');
  if (filterAllBtn) filterAllBtn.textContent = `Tout (${total})`;
  if (filterRetBtn) filterRetBtn.textContent = `Retenu (${retenu})`;
  if (filterStopBtn) filterStopBtn.textContent = `Arrêté / Remplacé (${stopped})`;

  const activeFilter = state.methExpFilter || 'all';
  const rows = (data.experiments || []).filter((exp) => {
    if (activeFilter === 'retenu') return exp.status === 'retenu';
    if (activeFilter === 'stopped') return exp.status === 'arrete' || exp.status === 'remplace';
    return true;
  });

  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="7" class="text-center val-muted">Aucune expérience pour ce filtre.</td></tr>';
    return;
  }

  tbody.innerHTML = rows
    .map((exp) => {
      const meta = Object.hasOwn(STATUS_META, exp.status) ? STATUS_META[exp.status] : STATUS_META.retenu;
      const oosText = exp.oos_touched || 'Non';
      const oosClass = oosText.toLowerCase().startsWith('non') ? 'val-pos' : 'val-muted';
      return `
        <tr>
          <td class="num" style="font-weight:700; white-space:nowrap;">${escapeHtml(exp.experiment_id)}</td>
          <td style="white-space:nowrap; font-weight:600; color:var(--ink-secondary);">${escapeHtml(exp.phase)}</td>
          <td>
            <div style="font-weight:600; color:var(--ink);">${escapeHtml(exp.hypothesis)}</div>
            <div style="font-size:11.5px; color:var(--muted); margin-top:2px;">${escapeHtml(exp.tested_variants)}</div>
          </td>
          <td style="font-size:11.5px; color:var(--ink-secondary);">${escapeHtml(exp.selection_metric_is)}</td>
          <td style="white-space:nowrap;">
            <span class="badge ${meta.cls}">${escapeHtml(meta.label)}</span>
          </td>
          <td style="font-size:12px;">
            <div style="font-weight:600; color:var(--ink);">${escapeHtml(exp.decision_label)}</div>
            <div style="color:var(--ink-secondary); margin-top:2px;">${escapeHtml(exp.decision_and_reason)}</div>
          </td>
          <td class="${oosClass}" style="font-size:11.5px; white-space:nowrap; font-weight:600;">${escapeHtml(oosText)}</td>
        </tr>
      `;
    })
    .join('');
};

export const loadExperimentsRegistry = async (state) => {
  if (state.experimentsData || state.experimentsLoading) return;
  state.experimentsLoading = true;
  try {
    const resp = await fetch('/api/methodology/experiments');
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.experimentsData = await resp.json();
    renderExperimentsTable(state);
  } catch (err) {
    const tbody = document.getElementById('meth-exp-table-body');
    if (tbody) {
      tbody.innerHTML = `<tr><td colspan="7" class="text-center val-neg">Erreur de chargement du registre des expériences (${escapeHtml(err.message)}).</td></tr>`;
    }
    showToast(`Erreur chargement registre expériences : ${err.message}`, 'error');
  } finally {
    state.experimentsLoading = false;
  }
};

// ===========================================================================
// 5.B — Théorie, Équations & Paramètres Figés
// ===========================================================================

export const renderEquationsAndParams = (state) => {
  const bt = state.defaultBacktest;
  if (!bt) return;

  const corrEl = document.getElementById('meth-eq-corr');
  if (corrEl && bt.factor_correlation?.full_corr !== undefined && bt.factor_correlation?.full_corr !== null) {
    corrEl.textContent = fmtFrNumber(bt.factor_correlation.full_corr, 3, true);
  }

  const cfg = bt.config || {};
  const tbody = document.getElementById('meth-params-body');
  if (!tbody) return;

  const rows = [
    {
      param: 'Univers & Convention Spot',
      value: `${(bt.currencies_used || []).length || 9} paires G10 vs USD (XXX/USD) · ACT/365`,
      origin: 'Verrouillé a priori',
      badge: 'badge-tag',
      rationale: 'Devises G10 les plus liquides ; portage symétrique 10 devises (USD inclus).',
    },
    {
      param: 'Architecture de portefeuille',
      value: cfg.g10_method === 'risk_parity_dual' ? 'Risk-Parity Dual (10 dev.)' : String(cfg.g10_method || 'risk_parity_dual'),
      origin: 'Calibré IS (Étape 1)',
      badge: 'badge-long',
      rationale: 'Surclasse top_bottom (+0,281) et continuous (+0,463) sur 2001–2018 (+0,666).',
    },
    {
      param: 'Horizon Momentum (L)',
      value: `${cfg.momentum_lookback ?? 252} jours ouvrés (12 mois)`,
      origin: 'Verrouillé a priori',
      badge: 'badge-tag',
      rationale: 'Horizon canonique Moskowitz-Ooi-Pedersen (2012) ; Multi(63/126/252) écarté par parcimonie.',
    },
    {
      param: 'Budget de risque Portage (α)',
      value: `α = ${fmtFrNumber(cfg.alpha ?? 0.6, 2)} (Portage) · 1−α = ${fmtFrNumber(1 - (cfg.alpha ?? 0.6), 2)} (Tendance)`,
      origin: 'Calibré IS (Étape 3)',
      badge: 'badge-long',
      rationale: 'Rang n°1 de stabilité inter-blocs 3×6 ans au centre du plateau [0,50 ; 0,70].',
    },
    {
      param: 'Rebalancement & Bande morte',
      value: `${cfg.rebalance_freq === 'weekly' ? 'Hebdomadaire (vendredi)' : cfg.rebalance_freq} · buffer = ${fmtFrNumber(cfg.rebalance_buffer ?? 0.05, 2)}`,
      origin: 'Hebdo a priori · Buffer IS',
      badge: 'badge-long',
      rationale: 'Élimine les micro-ajustements et abaisse la rotation IS de 16,3× à 11,4×/an.',
    },
    {
      param: 'Ciblage de volatilité & Frein EWMA',
      value: `Cible ${fmtFrPct(cfg.vol_target ?? 0.08, 0, false)} · max(EWMA λ=${fmtFrNumber(cfg.ewma_lambda ?? 0.94, 2)}, ${cfg.vol_lookback ?? 60}j) · Levier ≤ ${fmtFrNumber(cfg.max_leverage ?? 4.0, 1)}×`,
      origin: 'Verrouillé a priori',
      badge: 'badge-tag',
      rationale: 'Double ciblage 9×9 + frein asymétrique RiskMetrics (1996) sans paramètre libre.',
    },
    {
      param: 'Filtre de régime binaire',
      value: cfg.use_regime_filter ? 'Activé' : 'Désactivé (False)',
      origin: 'Rejeté IS (Étape 2)',
      badge: 'badge-short',
      rationale: 'Gain IS concentré sur 2008–2009 (53j) ; non significatif hors GFC (p = 0,597).',
    },
    {
      param: 'Frais & Exécution',
      value: `${fmtFrNumber(cfg.transaction_cost_bps ?? 2.0, 1)} bps aller simple · Exécution J+1 stricte`,
      origin: 'Verrouillé a priori',
      badge: 'badge-tag',
      rationale: 'Poids appliqués au rendement du lendemain (.shift(1)) ; 0 look-ahead vérifié.',
    },
  ];

  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td style="font-weight:600; color:var(--ink);">${escapeHtml(r.param)}</td>
        <td class="num" style="font-weight:600;">${escapeHtml(r.value)}</td>
        <td style="white-space:nowrap;"><span class="badge ${r.badge}">${escapeHtml(r.origin)}</span></td>
        <td style="color:var(--ink-secondary);">${escapeHtml(r.rationale)}</td>
      </tr>
    `
    )
    .join('');
};

// ===========================================================================
// 5.C — Données, Causalité & Production
// ===========================================================================

export const renderAuditFromHealthAndProgressive = (state) => {
  const health = state.healthData;
  if (health) {
    const covEl = document.getElementById('meth-kpi-coverage');
    const covNote = document.getElementById('meth-kpi-coverage-note');
    if (covEl) {
      covEl.textContent = `${health.start_date.slice(0, 4)} → ${health.end_date.slice(0, 4)}`;
    }
    if (covNote) {
      covNote.textContent = `${health.start_date} → ${health.end_date} · ${fmtFrInt(health.n_business_days)} j.o.`;
    }

    const nanSpot = Object.values(health.missing_spot_after_2015 || {}).reduce((a, b) => a + Number(b || 0), 0);
    const nanRates = Object.values(health.missing_rates_after_2015 || {}).reduce((a, b) => a + Number(b || 0), 0);
    const nanEl = document.getElementById('meth-kpi-nans');
    const nanNote = document.getElementById('meth-kpi-nans-note');
    if (nanEl) {
      nanEl.textContent = `${nanSpot} / ${nanRates}`;
      nanEl.className = `kpi-value ${nanSpot === 0 && nanRates === 0 ? 'val-pos' : 'val-neg'}`;
    }
    if (nanNote) {
      nanNote.textContent = `Spot FX (${(health.currencies || []).length} dev.) & Taux courts · 0 série périmée`;
    }

    if (!state.paperAudit && health.paper_log_days !== undefined) {
      const daysEl = document.getElementById('meth-kpi-paper-days');
      if (daysEl) {
        daysEl.textContent = `${fmtFrInt(health.paper_log_days)} j · ${fmtFrInt(health.paper_distinct_rebalances)} rebal.`;
      }
    }
  }

  const prog = state.progressiveData;
  if (prog?.data_audit) {
    const nokEl = document.getElementById('audit-nok-fred');
    const jpyEl = document.getElementById('audit-jpy-fred');
    if (nokEl && prog.data_audit.nok_2020_03_20_fred_ret !== null && prog.data_audit.nok_2020_03_20_fred_ret !== undefined) {
      nokEl.textContent = `${fmtFrPct(prog.data_audit.nok_2020_03_20_fred_ret, 2, true)} (FRED H.10)`;
    }
    if (jpyEl && prog.data_audit.jpy_2022_2024_cum_ret !== null && prog.data_audit.jpy_2022_2024_cum_ret !== undefined) {
      jpyEl.textContent = `${fmtFrPct(prog.data_audit.jpy_2022_2024_cum_ret, 2, true)} (cohérent)`;
    }
  }
};

export const renderPaperAuditKpis = (state) => {
  const audit = state.paperAudit;
  if (!audit) return;

  const daysEl = document.getElementById('meth-kpi-paper-days');
  const daysNote = document.getElementById('meth-kpi-paper-days-note');
  if (daysEl) {
    daysEl.textContent = `${fmtFrInt(audit.n_days)} j · ${fmtFrInt(audit.n_distinct_rebalances)} rebal.`;
  }
  if (daysNote) {
    daysNote.textContent = `Vintages figées · Cible ≥ ${audit.spec_min_days || 5} j (${audit.spec_compliant ? 'CONFORME' : 'EN COURS'})`;
  }

  const causEl = document.getElementById('meth-kpi-causality');
  const causBadge = document.getElementById('meth-kpi-causality-badge');
  const causNote = document.getElementById('meth-kpi-causality-note');
  if (causEl) {
    causEl.textContent =
      audit.causality_max_abs_diff !== null && audit.causality_max_abs_diff !== undefined
        ? fmtSciFr(audit.causality_max_abs_diff, 3)
        : fmtSciFr(audit.max_abs_diff, 3);
    causEl.className = `kpi-value ${audit.causality_all_match ? 'val-pos' : 'val-neg'}`;
  }
  if (causBadge) {
    causBadge.textContent = audit.causality_all_match ? 'CONFORME' : 'ALERTE';
    causBadge.className = `kpi-delta ${audit.causality_all_match ? 'delta-pos' : 'delta-neg'}`;
  }
  if (causNote) {
    const rec =
      audit.source_reconciliation_max_abs_diff !== null && audit.source_reconciliation_max_abs_diff !== undefined
        ? fmtSciFr(audit.source_reconciliation_max_abs_diff, 3)
        : '—';
    causNote.textContent = `Tolérance < 1e-12 · Réconciliation source : ${rec}`;
  }
};

export const loadPaperAuditForMethodology = async (state) => {
  if (state.paperAudit || state.paperAuditLoading) return;
  state.paperAuditLoading = true;
  try {
    const resp = await fetch('/api/paper-trade/audit');
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.paperAudit = await resp.json();
    renderPaperAuditKpis(state);
  } catch (err) {
    const causEl = document.getElementById('meth-kpi-causality');
    const causBadge = document.getElementById('meth-kpi-causality-badge');
    const causNote = document.getElementById('meth-kpi-causality-note');
    if (causEl) {
      causEl.textContent = '—';
      causEl.className = 'kpi-value val-neg';
    }
    if (causBadge) {
      causBadge.textContent = 'ERREUR';
      causBadge.className = 'kpi-delta delta-neg';
    }
    if (causNote) {
      causNote.textContent = `Audit indisponible (${err.message})`;
    }
    showToast(`Erreur audit causalité Paper Trading : ${err.message}`, 'error');
  } finally {
    state.paperAuditLoading = false;
  }
};

// ===========================================================================
// 5.D — Bilan, Limites & Régimes VIX
// ===========================================================================

export const renderLimitsAndVix = (state) => {
  const bt = state.defaultBacktest;
  if (!bt) return;

  const setText = (id, txt) => {
    const el = document.getElementById(id);
    if (el) el.textContent = txt;
  };

  // Ablation EWMA dynamique
  const abl = bt.ewma_ablation || [];
  const ablIs = abl.find((r) => {
    const p = String(r.period).toLowerCase();
    return p.includes('(is)') || p.includes('calibration') || p.includes('in-sample') || p.includes('2001–2018');
  });
  const ablFull = abl.find((r) => {
    const p = String(r.period).toLowerCase();
    return p.includes('full') || p.includes('total');
  });

  if (ablIs) {
    setText(
      'meth-ewma-is-dd',
      `${fmtFrPct(ablIs.with_ewma_max_dd, 2, true)} vs ${fmtFrPct(ablIs.without_ewma_max_dd, 2, true)}`
    );
  }
  if (ablFull) {
    setText(
      'meth-ewma-dur',
      `${fmtFrInt(ablFull.with_ewma_max_dd_days)} vs ${fmtFrInt(ablFull.without_ewma_max_dd_days)} j.o.`
    );
  }

  if (bt.metrics_full?.annual_turnover !== undefined) {
    setText('meth-full-to', `${fmtFrNumber(bt.metrics_full.annual_turnover, 1)}×`);
  }

  // Puissance statistique OOS vs Total
  const svOos = bt.statistical_validation?.out_of_sample?.strategy_sig;
  const svFull = bt.statistical_validation?.full?.strategy_sig;
  if (svOos) {
    setText('meth-oos-years', fmtFrNumber(svOos.n_years, 2));
    setText('meth-oos-sr', fmtFrNumber(svOos.sharpe_ann, 3, true));
    setText('meth-oos-p', `p = ${fmtFrNumber(svOos.p_value_nonnorm, 3)}`);
  }
  if (svFull) {
    setText('meth-full-years', fmtFrNumber(svFull.n_years, 1));
    setText('meth-full-sr', fmtFrNumber(svFull.sharpe_ann, 3, true));
    setText('meth-full-p', `p = ${fmtFrNumber(svFull.p_value_nonnorm, 3)}`);
  }

  // Skewness dynamique
  const trFull = bt.tail_risk?.strategy?.full;
  const trOos = bt.tail_risk?.strategy?.out_of_sample;
  if (trFull && trFull.skewness !== undefined) {
    setText('meth-full-skew', fmtFrNumber(trFull.skewness, 2, true));
  }
  if (trOos && trOos.skewness !== undefined) {
    setText('meth-oos-skew', fmtFrNumber(trOos.skewness, 2, true));
  }

  // Tableau des 4 régimes VIX
  const vixBody = document.getElementById('meth-vix-regimes-body');
  if (vixBody && Array.isArray(bt.vix_regimes) && bt.vix_regimes.length) {
    vixBody.innerHTML = bt.vix_regimes
      .map((row) => {
        const isStress = row.ann_return < 0;
        const rowCls = isStress ? 'meth-vix-stress-row' : '';
        return `
          <tr class="${rowCls}">
            <td style="font-weight:600; color:var(--ink);">${escapeHtml(row.regime)}</td>
            <td class="num text-right">${fmtFrInt(row.n_days)}</td>
            <td class="num text-right ${valClass(row.ann_return)}" style="font-weight:700;">${fmtFrPct(row.ann_return, 2, true)}</td>
            <td class="num text-right">${fmtFrPct(row.ann_vol, 2, false)}</td>
            <td class="num text-right ${valClass(row.sharpe)}" style="font-weight:700;">${fmtFrNumber(row.sharpe, 2, true)}</td>
            <td class="num text-right ${valClass(row.mean_daily_bps)}">${fmtFrNumber(row.mean_daily_bps, 1, true)} bps</td>
            <td class="num text-right val-neg">${fmtFrPct(row.worst_day, 2, true)}</td>
          </tr>
        `;
      })
      .join('');
  }
};

// ===========================================================================
// Point d'entrée principal de l'Onglet 5
// ===========================================================================

export const renderMethodologyTab = (state) => {
  renderAuditFromHealthAndProgressive(state);
  renderEquationsAndParams(state);
  renderLimitsAndVix(state);
  renderExperimentsTable(state);
  renderPaperAuditKpis(state);

  if (!state.experimentsData && !state.experimentsLoading) {
    loadExperimentsRegistry(state);
  }
  if (!state.paperAudit && !state.paperAuditLoading) {
    loadPaperAuditForMethodology(state);
  }
};
