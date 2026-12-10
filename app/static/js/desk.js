/**
 * Onglet 4 — Desk & Ordres du Jour (Hors-ligne par défaut, Carnet 8 colonnes & Journal d'opérations).
 */

import {
  fmtNum,
  fmtPct,
  fmtUsd,
  showToast,
  valClass,
} from './utils.js';

const CAPITAL_STORAGE_KEY = 'fx_desk_capital_usd';

export const initDeskCapitalInput = () => {
  const input = document.getElementById('desk-capital-usd');
  if (!input) return;
  const saved = window.localStorage?.getItem(CAPITAL_STORAGE_KEY);
  if (saved && Number(saved) >= 1000) {
    input.value = saved;
  }
};

export const getDeskCapitalUsd = () => {
  const input = document.getElementById('desk-capital-usd');
  const val = Number(input?.value || 100000);
  return Number.isFinite(val) && val > 0 ? val : 100000;
};

const getPriorLogRow = (logHistory, currentSignalDate) => {
  if (!logHistory || !logHistory.length) return null;
  const prior = logHistory
    .filter((r) => String(r.signal_date) < String(currentSignalDate))
    .sort((a, b) => String(a.signal_date).localeCompare(String(b.signal_date)));
  return prior.length ? prior[prior.length - 1] : null;
};

export const renderDeskBlotterTable = (state) => {
  const data = state.paperCurrent;
  if (!data) return;

  const capitalUsd = getDeskCapitalUsd();
  const logHistory = data.log_history || [];
  const isAlreadyLogged = logHistory.some((r) => String(r.signal_date) === String(data.signal_date));

  const loggedBadge = document.getElementById('desk-logged-badge');
  if (loggedBadge) {
    loggedBadge.classList.toggle('hidden', !isAlreadyLogged);
  }

  const prevLog = getPriorLogRow(logHistory, data.signal_date);
  const hasPrevLog = Boolean(prevLog);

  let ordersCount = 0;
  let totalOrderNotional = 0;

  document.getElementById('table-paper-signals-body').innerHTML = data.positions
    .map((p) => {
      const prevW =
        hasPrevLog && prevLog[p.currency] !== null && prevLog[p.currency] !== undefined
          ? Number(prevLog[p.currency])
          : 0.0;
      const deltaW = hasPrevLog ? p.target_weight - prevW : p.target_weight;
      const absDelta = Math.abs(deltaW);
      const isTrade = absDelta > 1e-4;

      if (isTrade) {
        ordersCount += 1;
        totalOrderNotional += absDelta * capitalUsd;
      }

      const orderNotional = deltaW * capitalUsd;

      let actionBadge;
      if (!hasPrevLog) {
        actionBadge =
          p.side === 'LONG'
            ? '<span class="badge badge-long">OUVRIR LONG</span>'
            : p.side === 'SHORT'
            ? '<span class="badge badge-short">OUVRIR SHORT</span>'
            : '<span class="badge badge-flat">NEUTRE</span>';
      } else if (Math.abs(prevW) <= 1e-4 && p.target_weight > 1e-4) {
        actionBadge = '<span class="badge badge-long">OUVRIR LONG</span>';
      } else if (Math.abs(prevW) <= 1e-4 && p.target_weight < -1e-4) {
        actionBadge = '<span class="badge badge-short">OUVRIR SHORT</span>';
      } else if (isTrade && deltaW > 0) {
        actionBadge = '<span class="badge badge-long">ACHETER</span>';
      } else if (isTrade && deltaW < 0) {
        actionBadge = '<span class="badge badge-short">VENDRE</span>';
      } else if (Math.abs(p.target_weight) <= 1e-4) {
        actionBadge = '<span class="badge badge-flat">NEUTRE</span>';
      } else {
        actionBadge = '<span class="badge badge-flat">CONSERVER</span>';
      }

      return `
        <tr>
          <td class="num" style="font-weight:700;color:var(--ink);">${p.currency}</td>
          <td class="num text-right">${p.spot.toFixed(4)}</td>
          <td class="num text-right">
            <div class="signal-pair">
              <span class="${valClass(p.raw_carry)}">P : ${fmtPct(p.raw_carry, 2)} <span class="val-muted">(${fmtNum(p.sig_carry, 2)})</span></span>
              <span class="${valClass(p.raw_momentum)}">T : ${fmtPct(p.raw_momentum, 1)} <span class="val-muted">(${fmtNum(p.sig_momentum, 2)})</span></span>
            </div>
          </td>
          <td class="num text-right ${valClass(p.target_weight)}" style="font-weight:700;">${fmtPct(p.target_weight, 1)}</td>
          <td class="num text-right val-muted">${hasPrevLog ? fmtPct(prevW, 1) : '—'}</td>
          <td class="num text-right ${isTrade ? valClass(deltaW) : 'val-muted'}" style="${isTrade ? 'font-weight:700;' : ''}">${hasPrevLog ? fmtPct(deltaW, 1) : fmtPct(p.target_weight, 1)}</td>
          <td class="num text-right ${isTrade ? valClass(orderNotional) : 'val-muted'}" style="${isTrade ? 'font-weight:700;' : ''}">${fmtUsd(orderNotional)}</td>
          <td class="text-center">${actionBadge}</td>
        </tr>
      `;
    })
    .join('');

  const summaryEl = document.getElementById('desk-rebal-summary');
  if (summaryEl) {
    if (!hasPrevLog) {
      summaryEl.textContent = 'Initialisation (aucune séance antérieure)';
      summaryEl.className = 'badge badge-tag';
    } else if (ordersCount > 0) {
      summaryEl.textContent = `vs ${prevLog.signal_date} : ${ordersCount} ordre${ordersCount > 1 ? 's' : ''} (${fmtUsd(totalOrderNotional, false)})`;
      summaryEl.className = 'badge badge-cached';
    } else {
      summaryEl.textContent = `vs ${prevLog.signal_date} : Portefeuille inchangé`;
      summaryEl.className = 'badge badge-live';
    }
  }

  renderOperationsHistory(logHistory, capitalUsd);
};

export const renderDeskTab = async (state) => {
  const data = state.paperCurrent;
  if (!data) return;

  const badgeEl = document.getElementById('desk-mode-badge');
  if (badgeEl) {
    if (data.data_mode === 'live') {
      badgeEl.className = 'badge badge-live';
      badgeEl.innerHTML = '<span class="status-dot"></span> EN DIRECT (Clôture officielle)';
    } else {
      badgeEl.className = 'badge badge-cached';
      badgeEl.innerHTML = '<span class="status-dot amber"></span> CACHE HORS-LIGNE';
    }
  }

  document.getElementById('paper-status-line').innerHTML =
    `Date UTC : <strong class="num">${data.today_utc}</strong> · ` +
    `Dernière clôture retenue : <strong class="num val-pos">${data.signal_date}</strong> ` +
    `(garde-fou <code>&lt; ${data.today_utc}</code>) · Source : <code>${data.spot_source}</code>`;

  const cfg = data.frozen_config || {};
  const carryPct = Math.round(Number(cfg.alpha ?? 0.6) * 100);
  const momPct = 100 - carryPct;
  const volTargetPct = Math.round(Number(cfg.vol_target ?? 0.08) * 100);
  const lookback = cfg.momentum_lookback ?? 252;

  const weightsSubEl = document.getElementById('desk-weights-subtitle');
  if (weightsSubEl) {
    const volBrake = cfg.use_asymmetric_vol !== false ? 'max(EWMA 0,94, 60j)' : '60j';
    weightsSubEl.textContent =
      `Risk-Parity Dual (${carryPct} % Portage / ${momPct} % Tendance ${lookback}j) · Vol ${volTargetPct} % (${volBrake})`;
  }

  document.getElementById('paper-signals-subtitle').textContent =
    `Clôture du ${data.signal_date} · α=${Number(cfg.alpha ?? 0.6).toFixed(2)} · Rebal. hebdo (buffer ${Math.round(Number(cfg.rebalance_buffer ?? 0.05) * 100)} %)`;

  const kpis = [
    { label: 'Date de Clôture', val: data.signal_date, cls: '', note: 'Dernier jour ouvré clos' },
    { label: 'Levier Brut (Σ|w|)', val: `${data.gross_leverage.toFixed(2)}x`, cls: '', note: `Plafond : ${Number(cfg.max_leverage ?? 4).toFixed(1)}x` },
    { label: 'Exposition Nette (Σw₁..₉)', val: fmtNum(data.net_exposure, 3), cls: valClass(data.net_exposure), note: 'Poids USD implicite : −Σw' },
    { label: 'Ratio Vol (20j/252j)', val: data.vol_ratio !== null ? data.vol_ratio.toFixed(3) : '—', cls: '', note: 'Indicateur de stress court terme' },
    { label: 'Taux Directeur USD', val: fmtPct(data.usd_rate_short_term, 2, false), cls: '', note: 'Référence taux court USD' },
  ];

  document.getElementById('paper-kpis').innerHTML = kpis
    .map(
      (k) => `
        <div class="kpi-card">
          <div class="kpi-label">${k.label}</div>
          <div class="kpi-value ${k.cls}" style="font-size: 18px;">${k.val}</div>
          <div class="kpi-note">${k.note}</div>
        </div>
      `
    )
    .join('');

  renderDeskBlotterTable(state);
  renderLogHistory(data.log_history);

  // Partage le snapshot fraîchement calculé sans double appel réseau (?force_refresh=false)
  const chartEl = document.getElementById('chart-paper-weights');
  if (chartEl) {
    try {
      const resp = await fetch('/api/charts/desk-weights.svg');
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      chartEl.innerHTML = await resp.text();
    } catch (err) {
      chartEl.innerHTML = `<div class="loading-state">Erreur graphique poids : ${err.message}</div>`;
    }
  }
};

export const renderOperationsHistory = (logHistory, capitalUsd = getDeskCapitalUsd()) => {
  const opsBody = document.getElementById('table-paper-ops-body');
  const countEl = document.getElementById('paper-ops-count');
  if (!opsBody) return;

  const ccys = ['EUR', 'GBP', 'AUD', 'NZD', 'JPY', 'CHF', 'CAD', 'SEK', 'NOK'];
  if (!logHistory || logHistory.length === 0) {
    if (countEl) countEl.textContent = '0 opération';
    opsBody.innerHTML = `
      <tr>
        <td colspan="8" class="text-center" style="padding:18px;color:var(--muted);">
          Aucune opération reconstituée dans le journal.
        </td>
      </tr>
    `;
    return;
  }

  const chrono = [...logHistory].sort((a, b) => String(a.signal_date).localeCompare(String(b.signal_date)));
  // Seuls les jours de rebalancement sont des jours d'opérations : la première
  // ligne est l'initialisation, les suivantes sont des vendredis (signal_date
  // == rebalance_date). Une ligne de semaine ne déclenche aucune opération —
  // ses poids sont le report verrouillé du vendredi — et ne doit jamais porter
  // le badge REBALANCEMENT.
  const tradeRows = chrono.filter(
    (row, idx) => idx === 0 || String(row.signal_date) === String(row.rebalance_date || '')
  );
  const ops = [];

  tradeRows.forEach((row, idx) => {
    const prev = idx > 0 ? tradeRows[idx - 1] : null;
    const isInit = idx === 0;

    ccys.forEach((c) => {
      const newW = Number(row[c] ?? 0);
      const prevW = prev ? Number(prev[c] ?? 0) : 0;
      const deltaW = newW - prevW;
      if (Math.abs(deltaW) <= 1e-4) return;

      let actionBadge;
      if (isInit || Math.abs(prevW) <= 1e-4) {
        actionBadge =
          newW > 0
            ? '<span class="badge badge-long">OUVRIR LONG</span>'
            : '<span class="badge badge-short">OUVRIR SHORT</span>';
      } else if (deltaW > 0) {
        actionBadge = '<span class="badge badge-long">ACHETER</span>';
      } else {
        actionBadge = '<span class="badge badge-short">VENDRE</span>';
      }

      const eventBadge = isInit
        ? '<span class="badge badge-tag">INITIALISATION</span>'
        : '<span class="badge badge-cached">REBALANCEMENT</span>';

      ops.push({
        date: String(row.signal_date),
        eventBadge,
        currency: c,
        actionBadge,
        prevW,
        newW,
        deltaW,
        notional: deltaW * capitalUsd,
      });
    });
  });

  if (countEl) {
    const firstDate = chrono[0].signal_date;
    countEl.textContent = `${ops.length} opération${ops.length > 1 ? 's' : ''} depuis le ${firstDate}`;
  }

  if (ops.length === 0) {
    opsBody.innerHTML = `
      <tr>
        <td colspan="8" class="text-center" style="padding:18px;color:var(--muted);">
          Aucun mouvement de poids détecté dans l'historique.
        </td>
      </tr>
    `;
    return;
  }

  // Plus récent en haut, puis par ampleur décroissante au sein d'une même date
  ops.sort((a, b) => {
    const d = b.date.localeCompare(a.date);
    if (d !== 0) return d;
    return Math.abs(b.deltaW) - Math.abs(a.deltaW);
  });

  opsBody.innerHTML = ops
    .map(
      (op) => `
        <tr>
          <td class="num" style="font-weight:700;color:var(--ink);">${op.date}</td>
          <td>${op.eventBadge}</td>
          <td class="num" style="font-weight:700;color:var(--ink);">${op.currency}</td>
          <td class="text-center">${op.actionBadge}</td>
          <td class="num text-right val-muted">${fmtPct(op.prevW, 1)}</td>
          <td class="num text-right ${valClass(op.newW)}" style="font-weight:700;">${fmtPct(op.newW, 1)}</td>
          <td class="num text-right ${valClass(op.deltaW)}" style="font-weight:700;">${fmtPct(op.deltaW, 1)}</td>
          <td class="num text-right ${valClass(op.notional)}" style="font-weight:700;">${fmtUsd(op.notional)}</td>
        </tr>
      `
    )
    .join('');
};

export const renderLogHistory = (logHistory) => {
  const logBody = document.getElementById('table-paper-log-body');
  const countEl = document.getElementById('paper-log-count');
  const ccys = ['EUR', 'GBP', 'AUD', 'NZD', 'JPY', 'CHF', 'CAD', 'SEK', 'NOK'];
  const n = logHistory ? logHistory.length : 0;

  if (countEl) {
    countEl.textContent = n > 1 ? `${n} entrées` : `${n} entrée`;
  }

  if (!logHistory || logHistory.length === 0) {
    logBody.innerHTML = `
      <tr>
        <td colspan="13" class="text-center" style="padding:22px;color:var(--muted);">
          Aucune entrée enregistrée dans <code>data/paper_trading_log.csv</code>.
          Cliquez sur <strong>« Enregistrer au Journal »</strong> pour sauvegarder le portefeuille du jour.
        </td>
      </tr>
    `;
    return;
  }

  const sorted = [...logHistory].sort((a, b) => String(b.signal_date).localeCompare(String(a.signal_date)));
  logBody.innerHTML = sorted
    .map((row) => {
      const wCells = ccys
        .map((c) => {
          const v = Number(row[c]);
          return `<td class="num text-right ${valClass(v)}">${fmtPct(v, 1)}</td>`;
        })
        .join('');
      return `
        <tr>
          <td class="num" style="font-weight:700;color:var(--ink);">${row.signal_date}</td>
          <td class="num" style="font-size:11.5px;color:var(--muted);">${row.rebalance_date || '—'}</td>
          <td class="num" style="font-size:11.5px;">${row.spot_source}</td>
          <td class="num text-right">${Number(row.gross_leverage).toFixed(2)}x</td>
          ${wCells}
        </tr>
      `;
    })
    .join('');
};

export const loadDeskTab = async (state, forceRefresh = false) => {
  const spinner = document.getElementById('desk-refresh-spinner');
  const btn = document.getElementById('btn-desk-refresh');
  if (forceRefresh) {
    spinner?.classList.remove('hidden');
    if (btn) btn.disabled = true;
  }
  try {
    const qs = forceRefresh ? '?force_refresh=true' : '';
    const resp = await fetch(`/api/paper-trade/current${qs}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.paperCurrent = await resp.json();
    state.paperLoaded = true;
    await renderDeskTab(state);
    if (forceRefresh) {
      showToast(`Données du Desk actualisées (clôture ${state.paperCurrent.signal_date}).`, 'info');
    }
  } catch (err) {
    showToast(`Erreur Desk : ${err.message}`, 'error');
  } finally {
    if (forceRefresh) {
      spinner?.classList.add('hidden');
      if (btn) btn.disabled = false;
    }
  }
};

export const handlePaperRecord = async (state) => {
  const spinner = document.getElementById('paper-record-spinner');
  const btn = document.getElementById('btn-paper-record');
  spinner?.classList.remove('hidden');
  if (btn) btn.disabled = true;

  try {
    const resp = await fetch('/api/paper-trade/record?force_refresh=true', { method: 'POST' });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${resp.status}`);
    }
    const data = await resp.json();
    if (state.paperCurrent) {
      state.paperCurrent.log_history = data.log_history;
    }
    if (data.audit) {
      state.paperAudit = data.audit;
      const paperPill = document.getElementById('meta-paper-progress');
      if (paperPill && data.audit.n_days !== undefined) {
        paperPill.textContent = `Journal : ${data.audit.n_days}/${data.audit.spec_min_days || 5} j`;
      }
    }
    renderDeskBlotterTable(state);
    renderLogHistory(data.log_history);
    showToast(`Portefeuille du ${data.recorded.signal_date} enregistré au journal CSV.`, 'success');
  } catch (err) {
    showToast(`Erreur d'enregistrement : ${err.message}`, 'error');
  } finally {
    spinner?.classList.add('hidden');
    if (btn) btn.disabled = false;
  }
};

export const persistDeskCapital = (val) => {
  try {
    window.localStorage?.setItem(CAPITAL_STORAGE_KEY, String(val));
  } catch {
    // ignore storage errors
  }
};
