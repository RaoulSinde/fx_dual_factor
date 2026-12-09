# Stratégie Quantitative FX G10 Bi-Facteur — Carry Trade & Time-Series Momentum

> **Projet de groupe — Master 222 (*Introduction to Python*), Université Paris Dauphine (PSL)**  
> **Périmètre :** recherche quantitative systématique, backtest sans biais temporel (*zero look-ahead*), moteur de production autonome (`main.py`), journal *Paper Trading* audité sur vintages figées et plateforme web locale d'analyse 100 % hors-ligne.

---

## Synthèse exécutive

Ce dépôt présente la conception, la calibration strictement *In-Sample* (`2001–2018`), la validation *Out-of-Sample* (`2019–2026`) et la mise en production d'une stratégie systématique de change sur les **9 paires G10 face au dollar américain** (`EUR, GBP, AUD, NZD, JPY, CHF, CAD, SEK, NOK`). La stratégie combine deux primes de risque macroéconomiques faiblement corrélées (**corrélation totale `+0,150`** sur `25,89` ans) :

- **Portage G10 (*Carry Trade*, `α = 0,60`)** : exposition symétrique sur les **10 devises G10 (USD inclus)**, pondérée par l'inverse de la volatilité face au panier G10 (`w_USD = −Σ w_1..9`).
- **Tendance 12 mois (*TSMOM 252 j*, `1 − α = 0,40`)** : suivi de tendance directionnel face au dollar sur indices de rendement total (*Total Return Index*), borné par `tanh` et pondéré `1/σ`.
- **Contrôle du risque & exécution** : double ciblage de volatilité à **`8 %`**, frein asymétrique **RiskMetrics sans paramètre libre** `σ_eff = max(σ_EWMA(0,94), σ_60j)`, levier brut plafonné à `4,0×`, rebalancement hebdomadaire (vendredi) avec bande morte causale de `0,05`, exécution stricte **`J+1`** et frais de `2 bps` aller simple.

### Performances vérifiées du modèle figé (`src/config.py`, convention `ACT/365`)

| Période | Obs. (Années) | CAGR Net | CAGR Brut | Vol Ann. | Sharpe | Sortino | Max DD | Skew | Rotation | PnL Spot (add.) | PnL Portage (add.) | Corr. C/M | t-stat Lo (p-val) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **In-Sample (`2001–2018`)** | 4 696 (18,00 a) | **+5,29 %** | +5,53 % | **8,25 %** | **+0,666** | +0,922 | −23,98 % | −0,54 | 11,4× | +37,26 % | +65,71 % | +0,158 | +2,79 (`p = 0,005`) |
| **Out-of-Sample (`2019–2026`)** | 2 060 (7,89 a) | **+4,41 %** | +4,73 % | **8,29 %** | **+0,562** | +0,748 | **−16,09 %** | −0,96 | 15,6× | +9,04 % | +30,19 % | +0,133 | +1,55 (`p = 0,121`) |
| **Total (`2001–2026`)** | 6 756 (25,89 a) | **+5,02 %** | +5,28 % | **8,26 %** | **+0,634** | +0,867 | −23,98 % | −0,67 | 12,7× | +46,30 % | +95,90 % | +0,150 | +3,18 (`p = 0,001`) |

*Benchmarks Out-of-Sample (`2019–2026`, mêmes règles de risque et frais) :* **Stratégie Combinée `+0,562`** (`+4,41 %` CAGR, `−16,09 %` MaxDD) contre **Portage Seul `+0,430`** (`+3,20 %`, `−14,57 %`) et **Tendance Seule `+0,258`** (`+1,81 %`, `−16,59 %`).

---

## 1. Genèse du projet & Fondements économiques

### Choix d'une stratégie originale sur le marché FX G10

Plutôt que de reproduire l'une des stratégies mono-actif usuelles sur actions, le groupe a retenu une stratégie systématique **FX G10 bi-facteur** pour trois raisons structurelles :

1. **Profondeur de liquidité et coûts maîtrisés** : le change G10 constitue le marché le plus liquide au monde, sans restriction de vente à découvert (*short selling*).
2. **Absence de biais de survie d'entreprises** : un univers souverain G10 sur 25 ans évite les faillites, radiations de cote et biais de sélection propres aux panels actions historiques.
3. **Ancrage macroéconomique clair** : les rendements FX répondent directement aux divergences de politique monétaire des banques centrales (Fed, BCE, BoE, BoJ, BNS, RBA, RBNZ, BoC, Riksbank, Norges Bank).

### Complémentarité théorique des deux facteurs

- **Portage G10 (*Carry Trade*) — Violation empirique de l'UIP** : si la Parité Couverte des Taux d'Intérêt (**CIP**) est assurée par arbitrage, la Parité Non Couverte (**UIP**) est systématiquement rejetée empiriquement (*Forward Premium Puzzle*, Fama 1984 : dans `Δs_{t+1} = α + β(i*_t − i_t) + ε_{t+1}`, on observe `β < 1`, voire `β < 0`). Les devises à taux élevés rémunèrent une prime de risque de liquidité et d'aversion au risque en régime calme, au prix d'une asymétrie négative lors des débouclages brutaux (*crash risk*, Brunnermeier, Nagel & Pedersen 2008).
- **Tendance 12 mois (*TSMOM 12M*) — Cycles monétaires persistants** : l'ajustement graduel des taux directeurs par les banques centrales engendre une autocorrélation directionnelle persistante sur 12 mois (`L = 252` jours ouvrés, Moskowitz, Ooi & Pedersen 2012). Peu corrélée au Portage (`+0,150` sur l'ensemble de la période), la Tendance amortit les phases de stress prolongé (`COVID-19` en 2020, cycle de hausses de taux `2022–2023`).

---

## 2. Parcours de recherche : démarche progressive, essais et pistes abandonnées

L'architecture finale résulte de **12 expériences tracées** dans [`research/experiment_registry.csv`](research/experiment_registry.csv) (`EXP-01 → EXP-12`). Afin de prévenir le sur-apprentissage, chaque choix d'architecture et de paramètre a été évalué en **Calibration stricte (`2001–2018`, 18,00 années exactes)**, l'échantillon **Hors-échantillon (`2019–2026`, 7,89 ans)** restant verrouillé jusqu'à la validation finale.

> *Note méthodologique :* les essais `EXP-01` à `EXP-11` ont été historiquement explorés sur des versions intermédiaires du pipeline (taux mensuels OCDE 3M, convention `/252`, volatilité `60j` seule) avant la refonte complète `EXP-12` (`ACT/365`, taux quotidiens FRED+BIS, Portage 10 devises, frein `EWMA 0,94`). Les comparaisons intermédiaires (notamment `Multi(63/126/252)` en `EXP-04`) sont explicitement identifiées comme telles ci-dessous.

### Étape 1 — Fiabilisation des données & hygiène causale (`EXP-01`, `EXP-09`, `EXP-12`)

- **Abandon de Yahoo Finance pour le backtest Spot** : l'audit des rendements extrêmes a mis en évidence un *bad tick* majeur sur `USDNOK=X` le `20/03/2020` (`+39,35 %` puis `−34,22 %`), qui corrompait le signal TSMOM 12M et l'asymétrie. Le backtest repose exclusivement sur les séries officielles de la Réserve fédérale **FRED H.10** (`DEXUSEU..DEXNOUS`, `1999-09-01 → 2026-11-23`, 7 104 jours ouvrés), où `NOK/USD` recule de **`−3,64 %`** le `20/03/2020`. L'inversion `1/S` des 5 paires cotées `USD/XXX` (`JPY, CHF, CAD, SEK, NOK`) est vérifiée sur `JPY/USD 2022–2024 = −26,75 %`. Yahoo Finance est confiné aux clôtures récentes de production avec garde-fou strict `date < today_utc`.
- **Migration des taux mensuels OCDE 3M vers des taux courts quotidiens officiels** : les séries mensuelles OCDE 3M (désormais supprimées du dépôt) présentaient des séries EUR et GBP gelées en 2026 ainsi qu'un trou USD en avril 2020. Elles ont été remplacées par les taux courts quotidiens **FRED** (`DFF`, `ECBDFR`, `IUDSOIA`) et **BIS `WS_CBPOL`** (`AU, NZ, JP, CH, CA, SE, NO`) décalés causalement de **`+1` jour ouvré**, complétés uniquement pendant les suspensions de taux cible QE de la BoJ (`2001–2006` et `2013–2016`) par le repli mensuel `IRSTCI01JPM156N` décalé de **`+2` mois** (`0` série périmée, `0` NaN post-2001).
- **Correction de la convention d'accumulation (`/252 → ACT/365`)** : diviser le différentiel de taux par `252` sur un calendrier de `260,89` jours ouvrés par an créait une sur-accumulation relative du portage de **`+3,46 %`** vs `ACT/365` (`+3,53 %` vs année exacte `365,25 j`, écart dû aux années bissextiles `365,25 / 365`, soit **`≈ +20 bps/an`** — exactement `+19,7 bps/an` — de CAGR net artificiel sur `2001–2026`). Le moteur applique désormais `Δt_cal / 365` exact et `365,25` jours calendaires par an pour les métriques annualisées, séparé du facteur causal `WEEKDAYS_PER_YEAR = 260,8929`.

### Étape 2 — Diversification progressive de l'univers (`EXP-02`, IS `2001–2018`)

À règles de risque identiques (`vol 8 %`, `2 bps`, hebdomadaire, `α = 0,60`, `buffer = 0,05`), l'élargissement de l'univers réduit drastiquement le risque idiosyncratique :

| Étape univers (IS `2001–2018`) | Devises | CAGR Net | Vol Ann. | Sharpe IS | Max DD | Calmar | Rotation | Corr. C/M |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Étape A — 1 paire** (`EUR/USD`) | 1 | +0,82 % | 7,85 % | +0,143 | −43,31 % | 0,02 | 4,5× | −0,023 |
| **Étape B — 2 paires** (`EUR + JPY`) | 2 | +2,09 % | 7,92 % | +0,301 | −38,69 % | 0,05 | 8,6× | +0,023 |
| **Étape C — Portefeuille G10 (Retenu)** | **9 vs USD** | **+5,29 %** | **8,25 %** | **+0,666** | **−23,98 %** | **0,22** | **11,4×** | **+0,158** |

### Étape 3 — Architecture de portefeuille & cohérence dollar (`EXP-03`, `EXP-11`)

- **Comparaison des schémas de pondération G10 (IS `2001–2018`, `α = 0,60`, `buffer = 0,05`)** :
  - `top_bottom` (Top 3 Long `+1/3` / Bottom 3 Short `−1/3`) : Sharpe `+0,281`, MaxDD `−28,32 %`, rotation `22,3×` → **arrêté** (écarte 3 devises et double la rotation).
  - `continuous` (Z-score continu 9 paires neutre USD) : Sharpe `+0,463`, MaxDD `−26,11 %`, rotation `10,5×` → **arrêté** (supprime la composante directionnelle dollar et ignore l'hétérogénéité de volatilité).
  - `risk_parity_dual` : Sharpe **`+0,666`**, MaxDD **`−23,98 %`**, rotation `11,4×` → **retenu**.
- **Symétrie G10 à 10 devises (USD inclus)** : dans la version initiale (`v1`), la poche Portage était forcée neutre au dollar (`Σ_{i=1..9} w_i = 0`) tandis que TSMOM autorisait une exposition USD. La version `v2a` retenue pondère le Z-score de Portage par `1 / σ_i,panier` puis recentre les poids sur les **10 devises G10 (USD compris)** (`Σ_{i=1..10} w_i = 0 ⇒ w_USD = −Σ_{i=1..9} w_i ≠ 0`), rendant les deux poches économiquement cohérentes face au dollar.

### Étape 4 — Calibration hiérarchique strictement In-Sample (`EXP-04..08`, `EXP-10`)

Au lieu de sélectionner l'`argmax` brut d'une grille de 48 configurations, un protocole en trois temps (`src/calibrate_is.py`) a été appliqué exclusivement sur `2001–2018` :

1. **Verrouillage *a priori* des conventions** : l'horizon Momentum **`L = 252` j** (12M, Moskowitz-Ooi-Pedersen 2012) et le rebalancement **hebdomadaire (vendredi)** sont verrouillés par parcimonie. Sur le moteur final, les horizons courts (`21j : +0,540 / 30,4×`, `63j : +0,547 / 19,4×`, `126j : +0,587 / 14,3×`) dégradent Sharpe et rotation face à `252j` (`+0,666 / 11,4×`). Le composite `Multi(63/126/252)` (qui devançait légèrement `252j` lors d'un test intermédiaire pré-refonte `ACT/365` à `α = 0,70` : `+0,620` vs `+0,578`) a été arrêté pour éviter des degrés de liberté superflus.
2. **Rejet formel du filtre de régime binaire (`vol_20j / vol_252j > 1,5 → α = 0,20`)** : bien que ce filtre fasse grimper le Sharpe IS brut (`+0,806` à `α = 0,70`, `+0,762` à `α = 0,60`), son audit strictement IS prouve un sur-apprentissage sur crise unique :
   - Actif seulement **`121 / 4 696` jours (`2,58 %`, 13 épisodes)** dont **`53` jours en `2008–2009` (GFC, `ΔSR = +0,763`)**.
   - Effet sur les **16 autres années IS hors GFC** (`68` jours) : `ΔSR = +0,015`, test Jobson-Korkie-Memmel **`z = +0,53` (`p = 0,597`)**, IC 95 % bootstrap `[-0,033 ; +0,076]`, `P(ΔSR ≤ 0) = 31,9 %`, et dégradation pendant la crise de la zone euro `2010–2014` (`ΔSR = −0,036`).
   - *Confirmation ex-post en OOS (`2019–2026`)* : le modèle sans filtre (`α = 0,60`) surperforme aussi bien la variante filtrée à `α = 0,60` (**`+0,562` vs `+0,515`**) que l'`argmax` brut avec filtre (`α = 0,70`, filtre actif : **`+0,562` vs `+0,512`**).
3. **Sélection par stabilité multi-blocs (`3×6 ans` & `6×3 ans`) et rejet du Walk-Forward dynamique** :
   - L'ancien défaut `α = 0,70` affichait un Sharpe IS légèrement supérieur (`+0,675` vs `+0,666`), mais une stabilité inférieure (rang moyen n°2 = `3,33`, seulement `3/6` blocs de 3 ans positifs, MaxDD `−25,98 %`).
   - **`α = 0,60` + `buffer = 0,05`** se classe **n°1 en stabilité inter-blocs 3×6 ans** (rang moyen **`3,00`**, **`4/6`** blocs de 3 ans positifs, MaxDD `−23,98 %`) au centre du plateau `[0,50 ; 0,70]`. Par transparence, le troisième bloc IS (`2013–2018`, environnement ZIRP/taux bas) ressort légèrement négatif après passage à `ACT/365` (`2001–2006 : +1,974` | `2007–2012 : +0,111` | `2013–2018 : −0,032`).
   - Le **Walk-Forward dynamique d'`α`** dégrade la performance en poursuivant les gagnants passés : Sharpe `+0,111` vs `+0,194` figé en WF interne IS (`2009–2018`), et Sharpe `+0,20` (MaxDD `−19,64 %`) vs `+0,30` (MaxDD `−16,09 %`) en WF glissant 10 ans (`2011–2026`).

### Étape 5 — Frein asymétrique RiskMetrics sans paramètre libre (`EXP-12`)

Le ciblage de volatilité seul sur fenêtre glissante `60j` réagit lentement au déclenchement d'une crise. Remplacer `σ_60j` par `σ_eff = max(σ_EWMA(λ = 0,94), σ_60j)` (constante canonique RiskMetrics 1996, **zéro paramètre calibré**) assure un désendettement rapide en choc et un ré-endettement prudent (ablation complète en Section 3).

### Synthèse des essais et pistes arrêtées

| # | Piste testée | Résultat empirique observé | Décision & justification scientifique |
|---|---|---|---|
| 1 | **Spot historique Yahoo Finance** (`EXP-01`) | *Bad tick* `NOK/USD +39,35 %` puis `−34,22 %` le `20/03/2020` (vs `−3,64 %` FRED H.10). | **Remplacé par FRED H.10** pour le backtest ; Yahoo confiné aux clôtures live `< today_utc`. |
| 2 | **Taux mensuels OCDE 3M** (`EXP-09`) | Séries EUR/GBP gelées en 2026, trou USD `2020-04`, fort retard de publication. | **Remplacé par FRED + BIS quotidiens (`+1j`)** et repli mensuel BoJ QE (`+2 mois`). |
| 3 | **Univers restreints 1 & 2 paires** (`EXP-02`) | IS : `EUR/USD` Sharpe `+0,143` (MDD `−43,31 %`) ; `EUR+JPY` `+0,301` (`−38,69 %`). | **Arrêtés** comme modèles finaux ; passage au **G10 (9 paires)** (`+0,666` IS, `−23,98 %` MDD). |
| 4 | **Architectures `top_bottom`, `continuous` & Portage 9 paires** (`EXP-03`, `EXP-11`) | IS : `top_bottom +0,281` (`22,3×`), `continuous +0,463` ; Portage 9 paires asymétrique vs TSMOM USD. | **Arrêtés / remplacés** par `risk_parity_dual` à **10 devises G10** (USD inclus, `+0,666` IS). |
| 5 | **Horizons courts (`21j–126j`) & `Multi(63/126/252)`** (`EXP-04`) | `21j–126j` : Sharpe IS `+0,540` à `+0,587` et rotation jusqu'à `30,4×` ; `Multi` (`+0,620` vs `+0,578` en test intermédiaire pré-ACT/365 à `α = 0,70`). | **Arrêtés** par parcimonie ; horizon canonique **`L = 252j`** (12M) verrouillé *a priori*. |
| 6 | **Rebalancements `daily` / `monthly` & `buffer = 0,00`** (`EXP-06`) | `buffer = 0,00` : rotation IS `16,3×` (vs `11,4×`), Sharpe `+0,634` (vs `+0,666`), rang 6a `4,33` (vs `3,00`). | **Arrêtés** ; **hebdomadaire (vendredi)** verrouillé *a priori* + **`buffer = 0,05`** retenu. |
| 7 | **Filtre de régime binaire `vol_20j/vol_252j > 1,5`** (`EXP-08`, `EXP-10`) | Actif `121/4 696 j` (`2,58 %`) IS dont `53 j` en `2008–2009` (`ΔSR +0,763`) ; hors GFC : `ΔSR +0,015`, **`p = 0,597`** ; OOS `+0,515` à `α = 0,60` (`+0,512` pour l'argmax `α = 0,70`) vs `+0,562` sans filtre. | **Rejeté formellement** (sur-apprentissage sur une crise unique ; `use_regime_filter = False`). |
| 8 | **Ancien défaut `α = 0,70` & Walk-Forward dynamique** (`EXP-05`, `EXP-10`) | `α = 0,70` : `3/6` blocs 3a positifs, MDD `−25,98 %` ; WF dynamique `2011–2026` : Sharpe `+0,20` (MDD `−19,64 %`) vs `+0,30` (`−16,09 %`) figé. | **Arrêtés / remplacés** par **`α = 0,60` figé** (rang n°1 stabilité `3×6a`, `4/6` blocs 3a > 0). |
| 9 | **Convention `/252` & volatilité `60j` seule** (`EXP-12`) | `/252` induit `+3,46 %` de sur-accumulation relative du portage vs `ACT/365` (`+3,53 %` vs année `365,25 j`, soit `≈ +20 bps/an` de CAGR net) ; `60j` seul subit `−27,52 %` MDD IS et `3 825 j.o.` de drawdown max. | **Corrigés / remplacés** par **`ACT/365`** et frein **`max(EWMA 0,94, 60j)`**. |

---

## 3. Modèle final retenu & Validation empirique (`2001–2026`)

### Spécification mathématique du moteur (`src/signals.py`, `src/portfolio.py`, `src/backtester.py`)

```text
1. Standardisation XXX/USD & Rendement Total ACT/365 :
   S_XXX/USD = 1 / S_USD/XXX                          pour i ∈ {JPY, CHF, CAD, SEK, NOK}
   R_total(i, t) = [S(i, t) / S(i, t−1) − 1] + [r(i, t−1) − r_USD(t−1)] · Δt_cal / 365

2. Deux poches factorielles ciblées individuellement à 8 % (Risk-Parity Dual) :
   Portage (10 dev. G10, USD inclus) :
     w_C(i) ∝ [clip(Z_xs(r_1..10), −3, +3) / σ_i,panier] − μ_10(Z/σ)    (Σ_10 w = 0 ⇒ w_USD = −Σ_9 w_i)
   Tendance 12M (sur Total Return Index, face à USD) :
     w_M(i) ∝ tanh(R_TRI,252(i) / (σ_i · √(252 / 260,8929))) / σ_i

3. Combinaison & Double Ciblage de Volatilité (matrice 9×9 + frein RiskMetrics) :
   w_comb = 0,60 · w_C + 0,40 · w_M       ;   σ_p = √(w' Σ w · 260,8929)
   σ_eff(t) = max(σ_EWMA(λ=0,94), σ_60j)  ⇒   w_cible = w_comb · min(8 % / σ_eff ; 4,0 / Σ|w_comb|)

4. Rebalancement Hebdomadaire (vendredi), Buffer 0,05 & Exécution causale J+1 :
   Mise à jour par devise ssi vendredi et |w_cible(i) − w_préc(i)| ≥ 0,05
   PnL_net(t) = Σ_i w_final(i, t−1) · R_total(i, t) − 2 bps · Σ_i |w_final(i, t−1) − w_final(i, t−2)|
```

### Inférence statistique (`src/stats_validation.py`)

- **Significativité ajustée non-normalité (Lo 2002)** :
  - **Total (`2001–2026`, 25,89 ans)** : Sharpe **`+0,634`**, `t_Lo = +3,18` (**`p = 0,001`**), IC 95 % `[+0,243 ; +1,025]`.
  - **In-Sample (`2001–2018`, 18,00 ans)** : Sharpe **`+0,666`**, `t_Lo = +2,79` (**`p = 0,005`**), IC 95 % `[+0,198 ; +1,133]`.
  - **Out-of-Sample (`2019–2026`, 7,89 ans)** : Sharpe **`+0,562`**, `t_Lo = +1,55` (**`p = 0,121`**), IC 95 % `[-0,148 ; +1,272]` (puissance statistique intrinsèquement limitée sur 8 ans).
- **Tests de différence de Sharpe (Jobson-Korkie-Memmel + Bootstrap par blocs de 21j)** :
  - Total vs Momentum Seul : `ΔSR = +0,341`, JKM `z = +1,93` (`p = 0,053`), `P_boot(ΔSR ≤ 0) = 2,5 %`.
  - Total vs Portage Seul : `ΔSR = +0,140`, JKM `z = +1,32` (`p = 0,188`), `P_boot(ΔSR ≤ 0) = 11,0 %`.
  - OOS vs Portage Seul : `ΔSR = +0,132`, JKM `z = +0,66` (`p = 0,506`), `P_boot(ΔSR ≤ 0) = 26,2 %`.
- **Deflated Sharpe Ratio (Bailey & López de Prado 2014, sur IS, `Std(SR essais) = 0,162`)** : **`89,6 %`** pour `N = 48` (`SR* = +0,365`), **`86,6 %`** pour `N = 87` (`SR* = +0,401`), **`85,9 %`** pour `N = 100` (`SR* = +0,409`).

### Ablation contrôlée du frein asymétrique RiskMetrics (`λ = 0,94`)

| Période | Sharpe (avec EWMA) | Sharpe (60j seul) | Max DD (avec EWMA) | Max DD (60j seul) | Gain Max DD | Durée max DD (avec vs sans) |
|---|---:|---:|---:|---:|---:|---:|
| **In-Sample (`2001–2018`)** | **+0,666** | +0,635 | **−23,98 %** | −27,52 % | **−354 bps** | 2 984 vs 2 984 j.o. |
| **Out-of-Sample (`2019–2026`)** | **+0,562** | +0,532 | **−16,09 %** | −17,22 % | **−113 bps** | 467 vs 467 j.o. |
| **Total (`2001–2026`)** | **+0,634** | +0,603 | **−23,98 %** | −27,52 % | **−354 bps** | **3 281 vs 3 825 j.o.** (`−544 j.o.`, `1,17×`) |

### Comportement sur 6 crises historiques, risques extrêmes & régimes VIX (`src/tail_risk.py`)

| Fenêtre de crise | Période | Stratégie Combinée | Max DD Strat. | Portage Seul | Tendance Seule | Lecture |
|---|---|---:|---:|---:|---:|---|
| **GFC (Subprimes)** | `2008-07 → 2009-03` | −15,90 % | −20,43 % | −15,38 % | −3,74 % | Débouclage systémique du Portage |
| **Crise Dette Euro** | `2011-05 → 2012-07` | **+2,07 %** | −9,28 % | +4,36 % | −13,33 % | Portage absorbe la faiblesse Tendance |
| **Choc BNS (CHF)** | `2015-01-12 → 01-30` | −7,69 % | −7,35 % | −8,39 % | +0,81 % | Saut discret intrajournalier (`+13,9 %` CHF) |
| **Choc COVID-19** | `2020-02-15 → 04-30` | **−5,35 %** | −11,30 % | −9,37 % | **+3,22 %** | TSMOM divise quasi par 2 la perte Carry |
| **Cycle Hausses Taux** | `2022-01 → 2023-12` | **+9,68 %** | −8,45 % | +1,71 % | +5,70 % | Synergie pleine Portage + Tendance USD |
| **Débouclage Yen** | `2024-07 → 2024-09` | −6,75 % | −11,42 % | −7,29 % | −4,91 % | Renversement rapide commun aux 2 facteurs |

- **Métriques de risque extrême (Total `2001–2026`)** : Skewness `−0,67`, Excess Kurtosis `+3,71`, VaR 99 % `−1,47 %`, CVaR 99 % `−1,98 %`, Cornish-Fisher VaR 99 % `−1,78 %` (`1,52×` la VaR gaussienne), **CDaR 95 % `−19,61 %`** (vs `−23,35 %` Carry / `−24,88 %` Momentum), **Indice d'Ulcer `8,38 %`** (vs `12,29 %` / `13,23 %`), pire séance `−3,63 %`, pire 21j `−9,59 %`.
- **Décomposition par régimes de volatilité VIX (`2001–2026`)** :

| Régime VIX | Jours | Rendement Ann. | Sharpe | Moy. Jour (bps) |
|---|---:|---:|---:|---:|
| `VIX < 20` (Calme) | 4 311 | **+8,93 %** | **+1,14** | +3,4 bps |
| `20 ≤ VIX < 30` (Modéré) | 1 805 | +4,16 % | +0,49 | +1,6 bps |
| `VIX ≥ 30` (Stress) | 640 | −16,61 % | −1,64 | −6,4 bps |
| `Top 5 % ΔVIX` (Choc brutal) | 339 | −95,33 % | −7,58 | −36,5 bps |

### Production, *Paper Trading* sur vintages figées & audit de causalité

- **Anti-look-ahead mathématique** : l'injection d'un choc artificiel massif à `T+1` produit un écart nul sur tout l'historique `≤ T` (`max |Δw| = 0,00e+00`, `max |ΔPnL| = 0,00e+00`, testé multi-dates dans `tests/test_no_lookahead.py`).
- **Journal *Paper Trading* (transparence sur la constitution)** : `data/paper_trading_log.csv` couvre **20 jours ouvrés (`2026-11-09 → 2026-12-04`)** et **5 rebalancements hebdomadaires distincts**, accompagnés de **60 fichiers de vintages figées** (`data/paper_vintages/` : `spot`, `rates`, `state` par date). Ce journal a été constitué le `2026-12-06` par rejeu causal sur vintages historiques figées (combinées à la file locale `data/raw/paper_spot_tail.csv` qui prolonge les données traitées FRED du `2026-11-23` au `2026-12-04`).
- **Audit non tautologique (`python main.py --audit`)** : chaque vintage figée est étendue par les observations futures et rejouée via le moteur complet ; l'écart maximal constaté sur les 20 jours est **`1,443e-14`** (`< 1e-12`, statut **CONFORME**) avec une réconciliation source de **`0,000e+00`**.

### Limites assumées & pistes d'amélioration

1. **Puissance statistique OOS** : un Sharpe OOS de `+0,562` sur `7,89` ans (`p = 0,121`) reste en dessous du seuil usuel de `5 %` pris isolément, même s'il demeure cohérent avec le Sharpe total (`+0,634`, `p = 0,001`).
2. **Asymétrie négative & chocs de liquidité** : le profil reste vulnérable aux retournements brutaux de volatilité (`VIX ≥ 30`, BNS 2015, débouclage Yen 2024).
3. **Proxy de portage & coûts fixes** : l'utilisation des taux directeurs ignore la base de parité couverte (*CIP basis*) des forwards FX 1M/3M ; l'hypothèse de `2 bps` fixes sous-estime l'écart acheteur-vendeur sur `SEK/NOK` ou en stress `VIX ≥ 30` (un stress-test à `10 bps` est disponible en un clic dans l'Onglet 3).
4. **Dérive intrasemaine** : entre deux vendredis, les poids effectifs dérivent légèrement au gré du Spot sans rééquilibrage intermédiaire.
5. **Pistes priorisées** : **(P1)** intégration de points forwards 1M/3M ; **(P2)** coûts de transaction dynamiques indexés sur la volatilité implicite FX ; **(P3)** ajout d'un 3e facteur décorrélé (*FX Value* via PPA / taux de change réel) pour amortir les périodes sans tendance (`2013–2018`) ; **(P4)** suivi automatisé du *slippage* réel d'exécution.

---

## 4. Architecture, livrables & navigation du dépôt

### Correspondance avec les livrables Master 222

- **Partie 1 — Recherche & Backtesting :** [`research/strategy_research.ipynb`](research/strategy_research.ipynb) (notebook pédagogique progressif `Étape 0 → Étape 7`, exécutable 100 % hors-ligne, aligné étape par étape avec ce document et l'application web) + [`research/experiment_registry.csv`](research/experiment_registry.csv).
- **Partie 2 — Code de production autonome :** [`main.py`](main.py) générant [`outputs/portfolio_weights_daily.csv`](outputs/portfolio_weights_daily.csv) (historique quotidien) et [`outputs/poids_cibles_du_jour.csv`](outputs/poids_cibles_du_jour.csv) (fiche opérationnelle UTF-8 BOM).
- **Application web interactive 100 % hors-ligne (`app/`) :** interface FastAPI + Lightweight Charts local + SVG vectoriels Matplotlib (zéro CDN, zéro requête externe), optimisée pour projection `1280×720` (**raccourcis clavier `1–5`**, **`←/→`**, **`P`** Mode Projecteur, **`F`** période) :
  - **Onglet 1 (`Synthèse & Modèle`)** : courbe de richesse, drawdown, attribution additive Spot/Portage et comparaison IS / OOS / Total.
  - **Onglet 2 (`Preuve Scientifique`)** : 3 sous-vues (*A. Plateaux de Sensibilité IS*, *B. Diversification 1 → 2 → G10*, *C. Statistiques Lo/JKM/DSR, 6 Crises & Risques Extrêmes*).
  - **Onglet 3 (`Simulateur A/B`)** : modification libre de tous les hyperparamètres + scénarios pré-enregistrés (dont *Stress Coûts 10 bps* et *Sans Frein EWMA*) + export CSV.
  - **Onglet 4 (`Desk & Ordres du Jour`)** : carnet d'ordres opérationnel 8 colonnes, poids cibles G10, journal d'opérations 20j et export CSV.
  - **Onglet 5 (`Genèse & Méthode`)** : 4 sous-vues dédiées (*A. Genèse & Parcours EXP-01 → 12 filtrable*, *B. Théorie économique, Équations exactes & Paramètres figés*, *C. Audit Données, Causalité Vintage & Production*, *D. Bilan, Limites, Régimes VIX & saut Stress 10 bps*).

### Arborescence du dépôt

```text
fx_carry_momentum/
├── README.md                              # Présentation académique, genèse, essais et résultats
├── main.py                                # Point d'entrée de production autonome (Partie 2)
├── requirements.txt                       # Dépendances Python exactes (incl. httpx pour tests)
├── research/
│   ├── strategy_research.ipynb            # Notebook pédagogique progressif (Étape 0 → Étape 7)
│   └── experiment_registry.csv            # Registre structuré des 12 expériences (EXP-01..12)
├── src/
│   ├── config.py                          # Paramètres figés, séries FRED/BIS & conventions
│   ├── schemas.py                         # Contrats Pydantic de l'API et du backtester
│   ├── data_loader.py                     # Ingestion FRED/BIS, décalages +1j/+2m & cache local
│   ├── signals.py                         # Rendements ACT/365, Portage 10 dev. & TSMOM 12M
│   ├── portfolio.py                       # Risk-Parity Dual, frein EWMA 0,94 & matrices IS
│   ├── backtester.py                      # Simulation J+1, métriques & ablation EWMA
│   ├── stats_validation.py                # Lo (2002), JKM, bootstrap blocs 21j & DSR
│   ├── tail_risk.py                       # VaR/CVaR/CF-VaR, Ulcer, CDaR, 6 crises & VIX
│   ├── calibrate_is.py                    # Protocole hiérarchique IS 3 étapes & Walk-Forward
│   └── paper_trader.py                    # Journal idempotent, vintages figées & audit causal
├── app/
│   ├── main.py                            # Serveur FastAPI hors-ligne & cache single-flight
│   ├── charts.py                          # Graphiques vectoriels SVG (Matplotlib)
│   └── static/
│       ├── index.html                     # Interface 5 onglets (Mode Projecteur 1280×720)
│       ├── styles.css                     # Design institutionnel responsive
│       ├── vendor/                        # Lightweight Charts embarqué localement
│       └── js/                            # Modules ES : main, overview, validation, simulator, desk, methodology, utils
├── data/
│   ├── raw/                               # 5 caches bruts hors-ligne (FRED, BIS, VIX, tail live)
│   ├── processed/                         # 3 jeux traités (spot_xxx_usd, rates_short_term_decimal, vix_daily)
│   ├── paper_trading_log.csv              # Journal Paper Trading (20 j.o., 5 rebalancements)
│   └── paper_vintages/                    # 60 fichiers vintages figées (20 × spot/rates/state)
├── outputs/
│   ├── portfolio_weights_daily.csv        # Historique complet des poids quotidiens
│   └── poids_cibles_du_jour.csv           # Fiche opérationnelle du dernier signal clôturé
└── tests/
    ├── check_data.py                      # Rapport d'intégrité, bad ticks & lags (+1j / +2m)
    └── test_*.py                          # Suite automatisée (anti-look-ahead, stats, tail risk, paper, main, app)
```

---

## 5. Installation, exécution hors-ligne & vérification

Toutes les données historiques et vintages étant incluses dans `data/`, l'intégralité du projet s'exécute **100 % hors-ligne** dès l'installation des dépendances Python (`Python 3.10+` recommandé).

### 1. Environnement et dépendances

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Application web interactive (hors-ligne)

```bash
uvicorn app.main:app --host 127.0.0.1 --port 18765
```

Ouvrir `http://127.0.0.1:18765` dans un navigateur (appuyer sur **`P`** pour le Mode Projecteur `1280×720`, **`1–5`** pour naviguer entre les onglets).

### 3. Production autonome, audit & vérification complète

```bash
# Calcul autonome hors-ligne des poids cibles (sans modifier le journal CSV)
python main.py --offline --capital 100000 --no-record

# Audit non tautologique de causalité sur les 20 vintages figées
python main.py --audit

# Contrôle complet de qualité des données, bad ticks et décalages (+1j / +2m)
python -m tests.check_data

# Protocole complet de calibration strictement In-Sample (3 étapes)
python -m src.calibrate_is

# Suite de tests automatisés complète (anti-look-ahead, stats, app hors-ligne, CLI)
pytest -v
```
