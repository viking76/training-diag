# tasks.md — suivi de développement

> Traduction opérationnelle de [`docs/plan-developpement.md`](docs/plan-developpement.md) : une case = une tâche vérifiable. Les jalons J1–J8 marquent les sorties de phase. Règle : une case cochée = sa preuve existe (test, artefact, mesure) — pas « à peu près fait ».

## Phase 0 — Socle projet [S] → sortie : CI verte

- [x] Créer `pyproject.toml` (Python ≥ 3.10, dépendances : torch, captum, pyarrow, pandas, streamlit, altair, pytest)
- [x] Créer la structure `src/training_diag/` : `model/`, `sensors/`, `probes/`, `storage/`, `engine/`, `kb/`, `folding/`, `runner/`, `dashboard/`
- [x] Créer `tests/` avec un test factice vert par paquet
- [x] CI minimale : lint (ruff) + pytest sur chaque push
- [ ] Trancher l'environnement CPU vs GPU pour les runs (critère : coût d'un run de 2 époques × 10 seeds) et le noter dans le README — *code device-agnostique en place ; décision par mesure en P1*
- [x] Choisir les 3 à 5 thèmes CIFAR-10 suivis (Q5) et les documenter — *proposition : avion, oiseau, chat, cheval, navire (README, à valider)*

## Phase 1 — Mini-ViT + capteurs D1 [M] → jalon J1

- [x] Implémenter le mini-ViT de référence (4-6 couches, ~1M params) et **figer** sa config (`model/reference.yaml`)
- [x] Pipeline de données CIFAR-10 avec étiquettes de thèmes (sous-ensembles)
- [x] Hooks `register_forward_hook` échantillonnés : 3 rythmes (par step 1/50, par N steps 500, par époque)
- [x] Mesures de base (couverture complète des règles hors sondes) : `frac_dead`, `act_norm`, `grad_norm`, `loss`, `quantile_p99`, `fraction_saturée`, `attn_entropy`, `attn_gini`, `delta_poids`, `freq_theme`
- [x] Écriture Parquet format long (`trajectories.parquet`), buffers + flush périodique
- [x] `meta.json` par run (modèle, dataset, thèmes, hyperparams, seed)
- [x] Test : mêmes mesures à seed fixe (reproductibilité)
- [ ] Mesure d'overhead : < 5 % sur un run complet **→ J1**
- [x] CLI : `python -m training_diag.runner --config …`

## Phase 2 — Sondes et attribution D2/D3 [M] → jalon J2

- [x] Sondes linéaires par thème (activations gelées, une par thème, par époque)
- [x] Mesures `contribution(t, k)` et `perf_theme(t)` dans le Parquet (`theme` rempli)
- [x] Captum : LayerActivation + LayerGradCam par couche
- [x] Mesures dérivées des sondes : `capacité_utilisée(k)` (rang effectif, requise par R-005) et `angle_representations(t1, t2, k)` (requise par R-009)
- [x] Test : les contributions correspondent à un cas connu (thème très présent ≫ thème rare)
- [x] Export de la matrice thèmes × couches par époque **→ J2**

## Phase 3 — Base de connaissances et rejouabilité [M] → jalon J3

- [x] Créer `kb/knowledge.sqlite` : tables `runs`, `themes`, `rules`, `signals`, `remedies`, `possible_outcomes`, `applications`, `verifications`, `evidence`, `folding_versions` (schéma `persistance-spec.md` §3)
- [x] Convertir `docs/catalogue-c1.md` en `rules/*.yaml` (10 fichiers, YAML maître + `yaml_hash` en base)
- [x] Importeur YAML → SQLite (dérivés uniquement, jamais de duplication maîtresse)
- [x] `events.parquet` par run (alertes, epochs, interventions)
- [x] CLI post-mortem : charger un run, filtrer plages, exporter
- [x] Test : les requêtes « signaux du run X », « règles + confiance » fonctionnent **→ J3**

## Phase 4 — Moteur de règles B1 hors-ligne [L] → jalon J4

- [x] Lecteur YAML : mesures + motifs (pente, stagnation, croisement, ratio à fenêtre)
- [x] Interpréteur de motifs sur trajectoires (pur, testable sans modèle)
- [x] Évaluation hors-ligne : règle × run enregistré → `signals`
- [ ] Construire le jeu de runs de provocation :
  - [ ] R-001 : init dégradée (neurones morts)
  - [ ] R-002 : lr élevé sans normalisation (saturation)
  - [ ] R-003 : lr × 10 sans warmup (explosion)
  - [ ] R-004 : régularisation d'attention nulle (collapse)
  - [ ] R-005/R-009 : deux thèmes rivaux sur une couche étroite
  - [ ] R-006 : ~~thème à erreur de prédiction élevée~~ **reportée** avec le prétexte JEPA (v1.x, décision Q8) — J4 couvre 9 règles
  - [ ] R-007 : batchs déséquilibrés
  - [ ] R-008 : thème gelé après progression
  - [ ] R-010 : init Xavier inadaptée (warmup manqué)
  - [ ] + un run sain de référence (aucune règle ne doit se déclencher)
- [ ] Matrice de détection règle × run publiée (chaque règle : déclenchement sur son run provoqué, silence sur le run sain) **→ J4**
- [x] Commencer par R-001, R-003, R-007 (motifs simples) avant les composés

## Phase 5 — Boucle complète B2/B7/C2/C5/D4/D5 [M] → jalon J5

- [x] `step_onset_est` : rétrospection du début du motif → coût du retard (B2)
- [x] Mise à jour de confiance des règles après vérification (B7)
- [x] Mise à jour des distributions `possible_outcomes` (C7)
- [x] Journal de run C5 (alertes, décisions, vérifications)
- [x] Flux D4 : déclaration manuelle du remède appliqué → comparaison avant/après à l'époque suivante (D5)
- [ ] Campagne : la confiance d'au moins une règle évolue mesurablement **→ J5**

## Phase 6 — Dashboard v1 [L] → jalon J6

- [x] Socle Streamlit : sidebar (run, curseur, thèmes) + curseur temporel partagé
- [x] Vue Trajectoires (A2) : courbes par couche, seuils, drapeaux d'alerte, zoom/brush
- [ ] Vue Heatmap (A3) : image + superposition (erreur prédiction / attribution), comparaison d'époques
- [x] Vue Graphe (A1) : thèmes → couches, épaisseur = contribution, couleur = état de règle
- [x] Panneau d'alertes : diagnostic, confiance, coût du retard, remèdes + liens vers vues
- [ ] Lecture paresseuse Parquet (sous-échantillonnage > 10⁶ points)
- [ ] Parcours complet sans code : alerte → vue → choix du remède **→ J6**

## Phase 7 — Générateur G1 minimal [L] → jalon J7

- [x] Induction de l'arbre macro : fusion des signatures, tests par gain d'information, seuils dérivés (G1)
- [x] Artefact dérivé versionné (`folding_versions`), régénération au changement de règles (G3)
- [x] Navigation « quelles causes restent possibles ? » dans le panneau d'alertes
- [x] Test de non-régression : l'arbre retrouve 100 % des détections de la phase 4 **→ J7**

## Phase 8 — Validation v1 [M] → jalon J8

- [ ] Critère 1 : overhead < 5 % confirmé sur campagne
- [ ] Critère 2 : ≥ 3 signatures/4 détectées sur runs provoqués
- [ ] Critère 3 : lisibilité des alertes (revue : diagnostic + vue sans lire le code)
- [ ] Critère 4 : évolution de confiance après ~10 runs
- [ ] Critère 5 : une évidence répliquée sur N seeds avec intervalle de confiance
- [ ] Rapport de bilan : ce qui marche, ce qui part en v1.x
- [ ] Rédiger le plan v1.x (A4, A5, B3-B5 complets, G2, F2/F4, E4)

## En attente de décision (ne pas commencer sans accord)

- [ ] Prétexte JEPA (predictor + erreur par patch, R-006, capteur B6) : **décidé — v1.x** (Q8, pré-spec 10.1) ; à planifier avec le v1.x
- [ ] Publication des premiers runs de provocation (artefacts lourds : où les stocker ?)

---

*Progression : 42 / 59 tâches. Mettre à jour ce compteur à chaque case cochée.*
>
> Restent : mesures P8 (overhead, matrice de provocation réelle, campagne de confiance), vue Heatmap complète, lecture paresseuse > 10⁶ points, choix CPU/GPU par mesure, prétexte JEPA (v1.x).
