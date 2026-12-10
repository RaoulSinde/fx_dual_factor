# Stratégie FX G10 bi-facteur : carry et momentum

**Master 222** Nathan Gardon, Mathias Cuenot, Erwann Feltz, Raoul Sinde

Stratégie systématique sur le change G10 : neuf paires contre le dollar
(EUR, GBP, AUD, NZD, JPY, CHF, CAD, SEK, NOK), combinaison de deux primes
— le carry et le momentum 12 mois — avec un ciblage de volatilité à 8 %.
Calibration sur 2001–2018, validation hors échantillon sur 2019–2026.

## Démarrage

Une seule commande, à copier-coller dans le terminal. Elle crée
l'environnement virtuel, installe les dépendances, récupère les
données les plus récentes, calcule le signal du jour, puis lance
l'application.

### Windows (PowerShell)

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt; python main.py; uvicorn app.main:app --host 127.0.0.1 --port 18765
```

### macOS / Linux (bash, zsh)

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python main.py && uvicorn app.main:app --host 127.0.0.1 --port 18765
```

Puis ouvrir `http://127.0.0.1:18765` dans un navigateur.

Ce que fait la commande, dans l'ordre :

1. Crée `.venv` puis l'active.
2. Installe les dépendances (`pip install -r requirements.txt`).
3. Lance `python main.py` : récupère les données en ligne (FRED, taux,
   clôtures récentes) et calcule le signal du dernier jour clôturé.
4. Lance le serveur (`uvicorn app.main:app --host 127.0.0.1 --port 18765`).

Prérequis : Python 3.10 ou plus. Pour arrêter l'application : `Ctrl+C`
dans le terminal.

Raccourcis dans l'application : `1–5` pour les onglets, `P` pour le
mode projecteur (1280×720), `F` pour la période.

Note : lancer le serveur seul, sans `python main.py` avant, démarre
l'application sur les données figées dans le dépôt (dernier signal :
4 décembre 2026). La commande ci-dessus évite ce cas.

## Résultats

Modèle figé, paramètres dans `src/config.py`, convention ACT/365,
frais de 2 bps aller simple, exécution J+1, rebalancement hebdomadaire
le vendredi.

| Période | CAGR net | Vol. | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| In-sample, 2001–2018 | +5,29 % | 8,25 % | +0,67 | −23,98 % |
| Hors échantillon, 2019–2026 | +4,41 % | 8,29 % | +0,56 | −16,09 % |
| Total, 2001–2026 | +5,02 % | 8,26 % | +0,63 | −23,98 % |

À titre de comparaison, sur la période hors échantillon : portage seul
+3,20 % (Sharpe +0,43), tendance seule +1,81 % (Sharpe +0,26).
Le Sharpe hors échantillon, sur 7,9 ans, n'est pas significatif seul
(t de Lo +1,55, p = 0,121) ; il est cohérent avec le Sharpe total
(t de Lo +3,18, p = 0,001). Le détail statistique est dans
`src/stats_validation.py` et dans le notebook.

## La stratégie, en bref

**Carry (poids 0,60).** On est long des devises à taux élevé, short
de celles à taux bas. Les poids viennent d'un z-score transversal des
taux des dix devises G10 (dollar inclus), borné à ±3, pondéré par
l'inverse de la volatilité face au panier G10, puis recentré pour
somme nulle. Le dollar n'est donc pas neutre par construction :
`w_USD = −Σ w_1..9`.

**Momentum 12 mois (poids 0,40).** Pour chaque paire, on mesure le
rendement total sur 252 jours ouvrés, normalisé par sa volatilité
(t-statistique), borné par `tanh`, pondéré par `1/σ`.

**Risque.** Chaque poche est ciblée à 8 % de volatilité, puis le
portefeuille combiné est re-ciblé à 8 %. La volatilité effective est
`σ_eff = max(σ_EWMA(λ = 0,94), σ_60j)` : le frein RiskMetrics, sans
paramètre calibré, désendette vite en cas de choc. Le levier brut est
plafonné à 4,0×. Une bande morte de 0,05 évite de rebalancer pour des
mouvements négligeables.

**Rendement total.** Pour une devise i, le rendement journalier est le
rendement spot plus le portage couru :
`R_total = ΔS/S + (r_i − r_USD) · Δt_cal / 365`, avec les taux décalés
d'un jour ouvré (on n'utilise jamais un taux publié après le jour du signal).

## Données

- **Spot :** FRED H.10 (`DEXUSEU` à `DEXNOUS`), 1999–2026. Yahoo Finance
  a été écarté pour le backtest après la détection d'un bad tick sur
  USD/NOK le 20 mars 2020 (+39,35 % puis −34,22 %, contre −3,64 %
  sur FRED). Yahoo ne sert qu'aux clôtures récentes en production,
  uniquement des barres officiellement clôturées.
- **Taux :** taux courts quotidiens FRED (`DFF`, `ECBDFR`, `IUDSOIA`)
  et BIS (`WS_CBPOL`), décalés d'un jour ouvré, avec un repli mensuel
  pour la Banque du Japon pendant les périodes de taux cible nul
  (2001–2006, 2013–2016).
- **VIX :** utilisé pour les graphiques et l'analyse des régimes,
  pas dans le signal (`use_regime_filter = False`).


## Méthode : ce qui a été testé, ce qui a été écarté

Douze expériences sont tracées dans `research/experiment_registry.csv`.
Les choix sont faits sur 2001–2018 uniquement ; 2019–2026 n'a servi
qu'à valider le modèle figé.

- **Horizon de tendance 252 jours** verrouillé a priori (Moskowitz,
  Ooi & Pedersen 2012). Les horizons courts (21 à 126 jours) donnent
  un Sharpe inférieur et une rotation jusqu'à 30×.
- **α = 0,60 figé.** α = 0,70 a un Sharpe in-sample légèrement
  supérieur (+0,675 contre +0,666) mais une stabilité inter-blocs
  inférieure et un drawdown plus profond. Un α dynamique (walk-forward)
  dégrade aussi la performance.
- **Filtre de régime rejeté.** Un filtre qui réduit α à 0,20 quand
  `vol_20j / vol_252j > 1,5` améliore le Sharpe in-sample (+0,81),
  mais il n'est actif que 121 jours sur 4 696, dont 53 pendant la
  crise de 2008–2009. Hors cette crise, l'effet est nul
  (p = 0,597). C'est du sur-apprentissage sur une crise unique.
- **Convention ACT/365.** Diviser le différentiel de taux par 252
  sur-pondérait le portage d'environ 20 bps/an de CAGR.
  La correction est appliquée dans le moteur.

## Les cinq onglets

1. **Synthèse & Modèle** — courbe de richesse, drawdown,
   attribution spot / portage, comparaison in-sample /
   hors échantillon / total.
2. **Preuve scientifique** — sensibilité des paramètres,
   diversification 1 → 2 → G10, statistiques (Lo, JKM,
   deflated Sharpe), six crises, risques extrêmes.
3. **Simulateur** — tous les hyperparamètres modifiables,
   scénarios pré-enregistrés (dont coûts à 10 bps et
   sans frein EWMA), export CSV.
4. **Desk & Ordres** — poids cibles G10, ordres du jour,
   journal de paper trading, export CSV.
5. **Genèse & Méthode** — parcours des douze expériences,
   théorie, équations, limites.

### Les boutons du Desk (onglet 4)

- **Actualiser en direct** : récupère les données en ligne
  et recalcule le signal, en mémoire seulement. Rien n'est
  écrit sur le disque.
- **Enregistrer au Journal** : récupère les données en ligne,
  puis enregistre le signal dans le journal de paper trading.
  L'opération est idempotente : enregistrer deux fois le même
  jour ne crée pas de doublon. Les poids du rebalancement du
  vendredi sont verrouillés : entre deux vendredis, le journal
  et le Desk reportent ces poids inchangés, même si FRED H.10
  ou Yahoo révise les données entre-temps — une révision de
  source ne peut donc jamais ressembler à un rebalancement
  en semaine.
- **Exporter** : télécharge les poids cibles en CSV, sans écrire
  de fichier dans le dépôt.

## Arborescence

```text
fx_dual_factor/
├── README.md                          # ce document
├── main.py                            # moteur de production (signaux, journal)
├── requirements.txt                   # dépendances Python
├── research/
│   ├── strategy_research.ipynb        # notebook, étapes 0 à 7
│   └── experiment_registry.csv        # registre des 12 expériences
├── src/
│   ├── config.py                      # paramètres figés, séries, conventions
│   ├── data_loader.py                 # ingestion FRED/BIS, décalages, cache local
│   ├── signals.py                     # rendements ACT/365, portage, TSMOM 12M
│   ├── portfolio.py                   # risk-parity dual, frein EWMA, matrices
│   ├── backtester.py                  # simulation J+1, métriques, ablation EWMA
│   ├── stats_validation.py            # Lo, JKM, bootstrap, deflated Sharpe
│   ├── tail_risk.py                   # VaR/CVaR, Ulcer, CDaR, crises, VIX
│   ├── calibrate_is.py                # protocole de calibration in-sample
│   └── paper_trader.py                # journal de paper trading
├── app/
│   ├── main.py                        # serveur FastAPI, cache single-flight
│   ├── charts.py                      # graphiques SVG (Matplotlib)
│   └── static/                        # interface, Lightweight Charts en local
├── data/
│   ├── raw/                           # caches bruts (FRED, BIS, VIX, queue live)
│   ├── processed/                     # jeux traités (spot, taux, VIX)
│   └── paper_trading_log.csv          # journal des signaux
├── outputs/
│   ├── portfolio_weights_daily.csv    # historique quotidien des poids
│   └── poids_cibles_du_jour.csv       # fiche du dernier signal clôturé
└── tests/
    ├── check_data.py                  # contrôle qualité des données
    └── test_*.py                      # tests automatisés
```

## Commandes utiles

Activer d'abord l'environnement virtuel, puis lancer la commande
voulue. Activation : Windows PowerShell `.\.venv\Scripts\Activate.ps1`,
Windows cmd `.venv\Scripts\activate.bat`, macOS / Linux
`source .venv/bin/activate`.

```bash
python main.py --offline --capital 100000 --no-record   # hors-ligne, sans toucher au journal
python -m src.calibrate_is                              # protocole de calibration in-sample
pytest -v                                                # tests
```

## Limites

- Le Sharpe hors échantillon n'est pas significatif seul sur
  7,9 ans ; la thèse repose sur la cohérence in-sample /
  hors échantillon / total, pas sur une seule période.
- Le profil reste vulnérable aux retournements brutaux de
  volatilité (VIX ≥ 30, choc BNS 2015, débouclage du yen 2024).
- Le portage utilise les taux directeurs, pas les points
  forward 1M/3M : la base de parité couverte est ignorée.
- Des frais fixes de 2 bps sous-estiment le spread sur
  SEK/NOK et en période de stress (un scénario à 10 bps est
  disponible dans le simulateur).
- Entre deux vendredis, les poids dérivent avec le spot sans
  rééquilibrage intermédiaire.
- Pistes : forwards 1M/3M, coûts dynamiques, troisième
  facteur décorrélé (value FX), suivi du slippage réel.
