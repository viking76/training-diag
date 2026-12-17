# Plan de développement — training-diag v1

> Plan d'implémentation du cœur image sur très petits modèles (périmètre v1 de la pré-spec). Les références A/B/C/D/F/G renvoient aux idées de `docs/pre-spec.md`, les règles aux fichiers de `docs/`. Ce plan ne fige pas de dates : les tailles (S/M/L) sont des ordres de grandeur de complexité, à recaler au fil des phases.

---

## 1. Principes directeurs

1. **Chaque phase livre quelque chose d'utilisable** — pas de phase « en construction » sans livrable testable.
2. **L'ordre suit les données, pas les écrans** : capteurs → stockage → analyse → règles → vues. Un dashboard sans données riches déçoit ; des données riches sans dashboard restent exploitables (scripts).
3. **Le mini-ViT de référence est écrit tôt et reste figé** (Q4) : c'est le banc de test de tout le reste ; le changer en cours de route invalide les comparaisons.
4. **Le moteur de règles est développé hors-ligne d'abord** : sur des trajectoires enregistrées, rejouables à volonté — jamais débogué en direct sur un run.
5. **Humain dans la boucle dès le premier jour** (D4) : aucune écriture automatique dans un run, jamais.

## 2. Structure cible du dépôt

```
training-diag/
├── docs/                    # spécifications (existant)
├── rules/                   # règles C1 en YAML (source maîtresse, Q1)
│   └── r001_dead_units.yaml …
├── src/training_diag/
│   ├── model/               # mini-ViT de référence + variantes de provocation
│   ├── sensors/             # D1 hooks échantillonnés
│   ├── probes/              # D2 sondes par thème, D3 attribution (Captum)
│   ├── storage/             # écriture/lecture Parquet + SQLite (persistance-spec)
│   ├── engine/              # B1-B7 : motifs sur trajectoires, alertes, confiance
│   ├── kb/                  # C1-C7 : lecture YAML, évidences, vérifications
│   ├── folding/             # G1-G3 : générateur d'arbres macro/mini
│   ├── runner/              # instrumentation d'un run, CLI
│   └── dashboard/           # A1-A3, panneau d'alertes (Streamlit)
├── tests/                   # pytest, un module par paquet ci-dessus
└── experiments/             # scripts de runs (seeds, configurations)
```

Stack : Python ≥ 3.10, PyTorch, Captum, pyarrow/pandas, SQLite (stdlib), Streamlit + Altair, pytest. `pyproject.toml` dès la phase 0.

## 3. Les phases

### Phase 0 — Socle projet [S]

- `pyproject.toml`, structure ci-dessus, CI minimale (lint + pytest à chaque push).
- Décision d'environnement : GPU ou CPU ? Les tailles mini rendent le CPU viable pour beaucoup de runs — à vérifier dès la phase 1, ça conditionne le coût des répétitions de seeds.
- **Sortie de phase** : `pytest` vert sur un dépôt squelette, CI active.

### Phase 1 — Le banc : mini-ViT + capteurs D1 [M]

- Mini-ViT 4-6 couches (~1M params), pipeline CIFAR-10 avec sous-ensembles à thèmes étiquetés (ciel, texture, visage, …) — 3 à 5 thèmes (Q5).
- Capteurs D1 : hooks `register_forward_hook` échantillonnés (3 rythmes de la section 2 de la pré-spec). Mesures de base (couverture complète des règles hors sondes) : `frac_dead`, `act_norm`, `grad_norm`, `loss`, `quantile_p99`, `fraction_saturée`, `attn_entropy`, `attn_gini`, `delta_poids`, `freq_theme`.
- Écriture Parquet (format long de `persistance-spec.md`), buffers, flush périodique.
- **Tests** : les mesures d'un run de 2 époques sont reproductibles à seed fixe ; overhead mesuré < 5 %.
- **Sortie de phase** : `python -m training_diag.runner --config …` produit un `runs/<id>/trajectories.parquet` complet et rejouable. *Premier jalon vérifiable : on peut déjà tracer des courbes depuis un notebook.*

### Phase 2 — Sondes et attribution D2/D3 [M]

- Sondes linéaires par thème, entraînées à la volée sur activations gelées, une fois par époque → `contribution(t, k)`, `perf_theme(t)`.
- Mesures dérivées des sondes, requises par les règles de conflit : `capacité_utilisée(k)` (rang effectif, R-005) et `angle_representations(t1, t2, k)` (R-009).
- Captum : LayerGradCam, LayerActivation ; erreur de prédiction par patch (capteur B6 : reportée avec le prétexte JEPA en v1.x, décision Q8).
- Écriture dans le même Parquet (`theme`, `head` remplis).
- **Sortie de phase** : matrice thèmes × couches par époque, exportable. *C'est la matière première de toutes les vues et de toutes les règles.*

### Phase 3 — Base de connaissances et rejouabilité [M]

- SQLite `kb/knowledge.sqlite` : tables d'identité + boucle (`persistance-spec.md` §3).
- Import des règles C1 : `docs/catalogue-c1.md` devient `rules/*.yaml` (fichiers maîtres, hachés).
- CLI de post-mortem : recharger un run, filtrer, exporter une plage.
- **Sortie de phase** : la base répond à des questions (« quels signaux sur le run X ? », « quelles règles avec quelle confiance ? ») sans dashboard.

### Phase 4 — Moteur de règles B1, hors-ligne [L]

- Lecteur YAML (mesures + motifs, annexe A / Q1) ; interpréteur de motifs sur trajectoires : pente, stagnation, croisement, ratio à fenêtre.
- Évaluation des 10 règles sur les runs enregistrés ; alertes écrites dans `signals`.
- Jeu de runs de provocation : configurer volontairement chaque symptôme (mauvaise init pour R-001, lr élevé pour R-003, déséquilibre CIFAR pour R-007…) — chaque règle doit se déclencher sur son run provoqué et **pas** sur le run sain. R-006 est reportée avec le prétexte JEPA (v1.x, décision Q8) : le jalon J4 couvre 9 règles.
- **Sortie de phase** : matrice de détection règle × run de test, publiée dans le README des expériences. *C'est le cœur de la valeur : c'est ici que le projet prouve ou pas son intérêt.*

### Phase 5 — Boucle complète B2/B7/C2/C5/D4/D5 [M]

- Coût du retard (détection de `step_onset_est` par rétrospection du motif) ; confiance mise à jour par vérification ; distributions C7 mises à jour dans `possible_outcomes` ; journal C5.
- Flux D4 : alerte → humain applique hors logiciel → déclaration de l'application → comparaison avant/après à l'époque suivante.
- **Sortie de phase** : sur une campagne de runs, la confiance d'au moins une règle évolue mesurablement (critère de succès 4).

### Phase 6 — Dashboard v1 [L]

- Dans l'ordre : **Trajectoires (A2)** d'abord (le plus simple, le plus utile), **Heatmap (A3)** ensuite, **Graphe (A1)** enfin (le plus coûteux, dépend du folding).
- Curseur temporel partagé, filtre de thèmes, panneau d'alertes avec liens de visualisation (maquettes).
- Streamlit + Altair ; lecture paresseuse Parquet.
- **Sortie de phase** : le parcours 2 complet de la pré-spec (recevoir une alerte → voir le problème → choisir un remède) se fait sans écrire de code.

### Phase 7 — Générateur G1 minimal [L]

- Induction de l'arbre macro : fusion des signatures des règles actives (9 en v1 ; R-006 les rejoint en v1.x avec JEPA), choix des tests par gain d'information, seuils dérivés (les YAML n'en ont pas — cf. annexe A.4).
- Artefact régénérable `folding_versions` ; régénération déclenchée à chaque changement de règles (G3).
- Navigation dans l'arbre pendant un run (« quelles causes restent possibles ? ») exposée dans le panneau d'alertes.
- **Sortie de phase** : l'arbre généré reproduit les détections de la phase 4 (le folding ne doit rien perdre par rapport aux règles indépendantes — test de non-régression fort).

### Phase 8 — Validation v1 et bilan [M]

- Campagne finale : overhead (critère 1), 3 signatures/4 détectées sur runs provoqués (critère 2), lisibilité des alertes (critère 3), évolution de confiance (critère 4), réplication sur N seeds (critère 5).
- Bilan écrit : ce qui marche, ce qui est reporté en v1.x (A4, A5, B3-B5 complets, G2, F2/F4, E4).

## 4. Dépendances (ordre imposé)

```
P0 ─► P1 ─► P2 ─► P3 ─► P4 ─► P5 ─► P6 ─► P7 ─► P8
      │      │             ▲
      │      └─────────────┘   (P4 peut démarrer sur les données de P2)
      └─ le mini-ViT figé dès P1 conditionne tout
```

P6 (dashboard) pourrait chevaucher P4/P5 en parallèle sur les vues A2/A3, mais au prix d'un rework probable des interactions quand le moteur d'alertes arrive — séquence linéaire recommandée pour un projet à une personne + agent.

## 5. Risques et parades

| Risque | Phase | Parade |
|---|---|---|
| Overhead capteurs > 5 % | P1 | échantillonnage agressif, flush groupé ; mesurer dès le premier run, pas à la fin |
| Les sondes par thème coûtent trop cher | P2 | limiter à 3 thèmes au départ (Q5), mesures par époque seulement |
| Les motifs sur trajectoires sont difficiles à exprimer | P4 | commencer par 3 règles simples (R-001, R-003, R-007) avant les motifs composés ; le format YAML est extensible |
| Le folding généré perd des détections | P7 | test de non-régression : l'arbre doit retrouver 100 % des alertes de P4 sur le jeu de runs de provocation |
| Périmètre qui enfle | toutes | toute idée nouvelle va dans la pré-spec (v1.x/v2), pas dans la phase courante |

## 6. Ce qui est explicitement hors plan v1

G2 (plans d'expériences mini), F2/F4 (folding macro complet et couplage), A4/A5, E4, texte (E1), SAE (E2), causalité (C4), automatisation (E3). Le plan v1.x sera rédigé à la fin de la phase 8, sur la base du bilan — pas avant.

## 7. Récapitulatif des jalons

| # | Jalon | Preuve |
|---|---|---|
| J1 | Un run produit des trajectoires complètes | Parquet rejouable, overhead < 5 % |
| J2 | Matrice thèmes × couches par époque | export Parquet avec contributions |
| J3 | La base répond aux questions sans UI | requêtes SQLite sur signaux/règles |
| J4 | Les règles détectent les symptômes provoqués | matrice règle × run de test |
| J5 | La confiance évolue avec les vérifications | historique des règles sur une campagne |
| J6 | Le parcours alerte → vue → remède sans code | démo dashboard |
| J7 | L'arbre généré ne perd aucune détection | test de non-régression |
| J8 | Les 5 critères de succès v1 mesurés | rapport de la phase 8 |
