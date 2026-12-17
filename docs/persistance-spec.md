# Schéma de persistance — Parquet + SQLite (v0.1)

> Spécification du stockage, décision Q2 : **Parquet pour les trajectoires** (séries temporelles volumineuses, colonnes, analyse), **SQLite pour la base de connaissances** (règles, évidences, métadonnées — requêtes, intégrité). Aucun code : ce document fixe les schémas et les règles de circulation des données avant implémentation.

## 1. Organisation des fichiers

```
training-diag-data/
├── runs/
│   └── <run_id>/                      # ex. run-2026-014
│       ├── meta.json                  # copie lisible : modèle, dataset, thèmes, hyperparams
│       ├── trajectories.parquet       # TOUTES les séries temporelles du run
│       └── events.parquet             # alertes + epochs marquants (rejouabilité rapide)
└── kb/
    └── knowledge.sqlite               # LA base de connaissances (multi-runs)
```

Séparation volontaire : **un run = un dossier jetable/regroupable** (on peut supprimer ou archiver un run sans toucher à la base) ; **la base de connaissances survit aux runs**. Le champ `run_id` relie les deux mondes.

## 2. Parquet — les trajectoires

### 2.1 `trajectories.parquet` (format long)

| Colonne | Type | Description |
|---|---|---|
| `run_id` | string | redondant avec le dossier, utile après concaténation multi-runs |
| `step` | int64 | step global d'entraînement |
| `epoch` | int32 | époque courante (déduite, stockée pour éviter le recalcul) |
| `layer` | string | identifiant de couche (nom torchinfo), `model` pour les mesures globales |
| `metric` | string | nom de mesure : `frac_dead`, `act_norm`, `grad_norm`, `attn_entropy`, `attn_gini`, `contribution`, `pred_error_patch`, `perf_theme`, `loss`, … |
| `theme` | string \| null | thème associé (`contribution`, `perf_theme`, `pred_error_theme`), sinon null |
| `head` | int \| null | tête d'attention pour `attn_*`, sinon null |
| `value` | float64 | la valeur mesurée |
| `cadence` | int | période d'échantillonnage du capteur (1 = chaque step, 50, 500 ; les mesures d'époque portent la période de leur déclenchement) |

Format **long** (une ligne par mesure) : les métriques évoluent run après run sans migrer le schéma — une nouvelle mesure est juste une nouvelle valeur de `metric`.

Correspondance des noms : les YAML du catalogue C1 nomment les mesures en toutes lettres (`fraction_morts`, `norme_gradient`, `entropie_attention`, `performance_thème`…), les identifiants Parquet sont courts (`frac_dead`, `grad_norm`, `attn_entropy`, `perf_theme`…). **Table figée en P1** (contrat capteurs ↔ règles — plus aucun renommage après les premiers runs) :

| YAML catalogue | Identifiant Parquet | Phase |
|---|---|---|
| fraction_morts | `frac_dead` | P1 |
| norme_activation | `act_norm` | P1 |
| norme_gradient | `grad_norm` | P1 |
| quantile_p99 | `quantile_p99` | P1 |
| fraction_saturée | `frac_saturated` | P1 |
| entropie_attention | `attn_entropy` | P1 |
| gini_attention | `attn_gini` | P1 |
| delta_poids | `delta_weights` | P1 |
| fréquence_thème | `freq_theme` | P1 |
| loss | `loss` | P1 |
| contribution | `contribution` | P2 |
| performance_thème | `perf_theme` | P2 |
| capacité_utilisée | `eff_rank` | P2 |
| angle_representations | `repr_angle` | P2 |
| erreur_prédiction | `pred_error` | v1.x (JEPA, Q8) |

Règles :

- **Rythmes** (section 2 de la pré-spec) : les mesures par step échantillonné, par N steps et par époque cohabitent dans le même fichier ; la colonne `cadence` (int : période d'échantillonnage) les distingue si besoin de filtrer.
- **Écriture** : buffers en mémoire, flush Parquet tous les N steps (append par fichier de partie `trajectories/part-*.parquet` si besoin) — jamais d'écriture dans la boucle d'entraînement elle-même (objectif < 5 % d'overhead, critère 1).
- **Lecture dashboard** : chargement paresseux (pyarrow dataset), filtres pushdown sur `run_id/layer/metric` ; sous-échantillonnage à l'affichage au-delà de ~10⁶ points.

### 2.2 `events.parquet`

| Colonne | Type | Description |
|---|---|---|
| `run_id` | string | |
| `step` / `epoch` | int | moment de l'événement |
| `kind` | string | `alert`, `epoch_summary`, `intervention` (remède appliqué hors logiciel), `checkpoint` |
| `rule_id` | string \| null | règle déclencheuse (`alert`), sinon null |
| `payload` | string (JSON) | détails : chemin de l'arbre suivi, mesures au moment T, remède choisi, etc. |

Sert au rejeu rapide (film A5, post-mortem) sans recharger toutes les trajectoires. Note d'autorité : pour les applications de remède, **`kb.applications` fait foi** (intégrité, lien vers vérifications) ; `events` n'en garde qu'une trace de rejouabilité — l'importeur déduplique sur `app_id`.

## 3. SQLite — la base de connaissances (`kb/knowledge.sqlite`)

Tables alignées sur les objets conceptuels de la section 5 de la pré-spec (le chaînage `Run → Métriques → Signaux → Diagnostics → Remèdes → Applications → Vérifications → mise à jour des Règles et Résultats possibles`).

### 3.1 Tables d'identité

```sql
runs          (run_id PK, started_at, model_family, n_layers, n_params,
               dataset, themes TEXT /* JSON list */, hyperparams TEXT /* JSON */,
               status)                      -- running / done / aborted

themes        (theme_id PK, name, modality, source)   -- source: manual (v1) | cluster (v1.x, Q6)

rules         (rule_id PK, name, yaml_path, yaml_hash,
               contexts TEXT /* JSON */, confidence REAL,
               created_at, updated_at)     -- le YAML reste la source (Q1) ;
                                           -- SQLite indexe, hache et comptabilise
```

Découpage important : **le YAML de la règle vit dans un fichier** (lisible, versionné, éditable à la main) ; SQLite n'en garde que le hachage et les champs dérivés (confiance courante, statistiques). Une modification du YAML est détectée par changement de `yaml_hash`.

### 3.2 Tables de la boucle

```sql
signals       (signal_id PK, run_id FK, rule_id FK, step_detected,
               step_onset_est,   -- début estimé → coût du retard (B2)
               severity, paths TEXT /* JSON : chemin de l'arbre macro parcouru */)

remedies      (remedy_id PK, rule_id FK, action TEXT, note)
              -- dérivée des YAML (Q1) : importée par l'importeur, jamais éditée
              -- directement ; le YAML reste maître (même logique que rules)

possible_outcomes (                   -- C7 : distribution prédite par combinaison
               outcome_id PK, remedy_id FK, outcome TEXT,   -- amélioration/stagnation/aggravation
               predicted_p REAL,        -- proba prédite (a priori, évolue)
               observed_count INTEGER, observed_confirmed INTEGER)  -- boucle ⑤

applications  (app_id PK, run_id FK, signal_id FK, remedy_id FK,
               applied_at, applied_by TEXT,   -- l'humain (D4), jamais auto en v1
               params TEXT /* JSON */)

verifications (verif_id PK, app_id FK,
               before_path TEXT, after_path TEXT,  -- refs vers Parquet (plages de steps)
               outcome TEXT,             -- amélioration/stagnation/aggravation/effet_secondaire
               matched_prediction INTEGER,   -- conforme à la distribution C7 ?
               decided_at)

evidence      (evidence_id PK,           -- l'unité d'apprentissage de la base
               rule_id FK, remedy_id FK, verif_id FK,
               context TEXT /* JSON : contexte indexé (cf. 6.5) */,
               effect_size REAL, ci_low REAL, ci_high REAL,  -- sur N seeds (critère 5)
               n_seeds INTEGER, scope TEXT)  -- "mini-ViT class" etc.
```

### 3.3 Le folding (C6/G1-G3) : dérivé, stocké comme artefact

L'arbre macro est **régénérable** (G3) : il n'est pas une table maîtresse mais un artefact de sortie.

```sql
folding_versions (folding_id PK, generated_at, generator_version,
                  rules_hash TEXT,  -- hach de l'ensemble des règles qui l'ont produit
                  artifact_path)    -- l'arbre sérialisé (JSON/parquet) sur disque
```

Le folding mini (F3) vit au niveau du run : `runs/<run_id>/folding_mini.json`, régénéré par G2 quand les configurations locales ou les résultats changent. Un mauvais pliage ne corrompt donc jamais la base : on régénère.

## 4. Circulation des données (résumé)

```
hooks (D1-D3) ──buffer──► runs/<id>/trajectories.parquet
     │
     ▼ à chaque époque
moteur B (lit trajectoires) ──alerte──► events.parquet + kb.signals
     │
     ▼ humain applique (D4)
kb.applications ──► à l'époque suivante : moteur compare avant/après
     │                                   (plages de Parquet référencées)
     ▼
kb.verifications ──► kb.evidence ──► mise à jour rules.confidence
                                      et possible_outcomes (boucle ⑤)
     │
     ▼ sur demande (G1/G3)
régénération du folding ──► folding_versions (artefact dérivé)
```

## 5. Décisions et garde-fous du schéma

1. **SQLite en écriture groupée** : la base n'est jamais écrite dans la boucle d'entraînement ; seuls les événements (alertes, époques) la touchent, par lots — elle peut vivre sur le même disque que les runs ou être copiée/synchronisée séparément.
2. **Pas de tables pour les trajectoires** : c'est le piège classique ; les séries restent en Parquet, SQLite ne référence que des plages (`before_path/after_path`).
3. **Le YAML des règles reste maître** (Q1) : SQLite n'importe quoi d'irréversible ; le `yaml_hash` rend visible toute divergence entre le fichier édité et l'état indexé.
4. **Archivage** : supprimer un run = supprimer son dossier ; les `evidence` restent, mais leur `context` enregistre tout ce qu'il faut pour les relire sans le run brut (hypothèse explicite, à valider en v0.1).
5. **Champ libre `payload`/`context` en JSON** : assumé tant que la v0.1 explore ; la stabilisation des champs en colonnes est un livrable de la spécification détaillée, pas un prérequis.
