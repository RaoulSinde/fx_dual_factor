/**
 * Test de régression du tableau « Historique des Opérations » (onglet Desk).
 *
 * Bug du 9 décembre 2026 : une ligne de semaine (signal 2026-12-08, poids
 * révisés après le vendredi 2026-12-04) apparaissait avec le badge
 * REBALANCEMENT, alors que les rebalancements n'ont lieu que le vendredi.
 * `renderOperationsHistory` ne doit retenir comme jours d'opérations que
 * l'initialisation (première ligne) et les vendredis (signal_date ==
 * rebalance_date).
 *
 * Lancer avec : node tests/test_desk_ops.mjs
 */
import { strict as assert } from 'node:assert';

const opsBody = { innerHTML: '' };
const countEl = { textContent: '' };
globalThis.document = {
  getElementById: (id) => {
    if (id === 'table-paper-ops-body') return opsBody;
    if (id === 'paper-ops-count') return countEl;
    return null;
  },
};
globalThis.window = { localStorage: { getItem: () => null } };

const { renderOperationsHistory } = await import('../app/static/js/desk.js');

const mkRow = (signal_date, rebalance_date, aud, chf) => ({
  signal_date,
  rebalance_date,
  EUR: -0.3015,
  GBP: 0.3917,
  AUD: aud,
  NZD: -0.1132,
  JPY: -0.4349,
  CHF: chf,
  CAD: -0.2668,
  SEK: -0.3182,
  NOK: 0.3824,
  gross_leverage: 3.4,
});

// Vendredi 2026-12-04 puis mercredi 2026-12-08 avec des poids révisés
// (révision FRED/Yahoo) : la ligne du mercredi ne doit jamais apparaître.
const logHistory = [
  mkRow('2026-12-03', '2026-11-27', 0.492367, -0.818576),
  mkRow('2026-12-04', '2026-12-04', 0.430482, -0.763384),
  mkRow('2026-12-08', '2026-12-04', 0.4169, -0.7336),
];

renderOperationsHistory(logHistory, 100000);

assert.ok(
  !opsBody.innerHTML.includes('2026-12-08'),
  'la ligne du mercredi 2026-12-08 ne doit pas apparaître dans les opérations',
);
assert.ok(
  opsBody.innerHTML.includes('2026-12-04'),
  'le rebalancement du vendredi 2026-12-04 doit être conservé',
);
assert.ok(
  opsBody.innerHTML.includes('REBALANCEMENT'),
  'le badge REBALANCEMENT doit subsister pour les vendredis',
);
assert.ok(
  opsBody.innerHTML.includes('INITIALISATION'),
  'la première ligne doit rester INITIALISATION',
);

console.log('OK: aucune opération en semaine, rebalancements du vendredi conservés');
