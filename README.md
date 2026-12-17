# training-diag

Diagnostic et visualisation de l'entraînement des réseaux de neurones, en temps réel.

**training-diag** observe un modèle *pendant* son entraînement (image et texte), visualise ses dynamiques internes (activations, gradients, attention, congestion par thème), détecte les problèmes avant qu'un run ne soit gâché, et propose des améliorations à partir d'une base de connaissances d'interliaisons statistiques.

## Pourquoi

Les outils classiques (TensorBoard, Weights & Biases) montrent des courbes de loss : ils constatent, ils n'expliquent pas. training-diag vise la boucle complète :

1. **Observer** — hooks instrumentés sur les couches, échantillonnés pour un overhead quasi nul
2. **Détecter** — comparaison des trajectoires de métriques aux signatures de dérive connues
3. **Diagnostiquer** — relier les signaux entre eux et aux thèmes (« le thème X décroche depuis 2 époques »)
4. **Prescrire** — interroger la base de connaissances → remèdes candidats + coût du retard estimé
5. **Vérifier** — re-tester après correctif → confirmer ou abandonner → nourrir la base

Le point clé : chaque métrique est une **trajectoire**, pas un état. Le diagnostic porte sur des dynamiques (progression, stagnation, divergence), ce qui permet d'agir tant qu'il est encore temps.

## Architecture (résumé)

```
PLAN CAPTEURS (léger, permanent)
  hooks PyTorch échantillonnés → séries temporelles de métriques
       │
PLAN VISUALISATION (temps quasi-réel)
  dashboard : courbes par couche, heatmaps évolutives,
  graphe thèmes → couches qui se colore quand une règle se déclenche
       │
PLAN DIAGNOSTIC (règles sur trajectoires)
  signature détectée → cause probable → remèdes candidats
  + confiance de la base + fenêtre d'action restante
```

Le détail (boucle, granularité temporelle, base de connaissances, catalogue de règles) est dans [docs/architecture.md](docs/architecture.md).

## Décisions actuelles

| Sujet | Décision |
|---|---|
| Moment observé | Pendant l'entraînement (pas l'inférence sur modèle gelé) |
| Modalités | Image et texte — **v1 : image** (ViT/JEPA), texte ensuite |
| Intervention | Humain dans la boucle : le logiciel alerte, propose et chiffre le coût ; l'humain décide |
| Base de connaissances | Règles expertes enrichies statistiquement à chaque run |
| Stack visée | PyTorch (hooks, Captum), dashboard dédié couplant visualisation et diagnostic |

## Statut

Spécification v0.1 complète, tout fusionné dans `main` :

- **Pré-spécification** (`docs/pre-spec.md` + `docs/architecture.md`) : idées, faisabilité des briques, folding macro/mini, générateur, décisions Q1–Q7 tranchées ;
- **Catalogue C1** (`docs/catalogue-c1.md`) : 10 règles de diagnostic au format YAML (R-001 à R-010), prêtes pour le générateur G1 ;
- **Maquettes dashboard** (`docs/dashboard-maquettes.md`) : 3 vues (graphe, trajectoires, heatmap) + panneau d'alertes ;
- **Persistance** (`docs/persistance-spec.md`) : Parquet (trajectoires) + SQLite (base de connaissances), folding comme artefact dérivé.

Aucun code pour l'instant ; le plan de développement est dans [`docs/plan-developpement.md`](docs/plan-developpement.md) (8 phases, jalons J1–J8, prochaine étape : phase 0 — socle projet).

## Décisions d'implémentation

- **Device-agnostique** : le code cible CPU d'abord (la CI tourne sur des wheels CPU) et utilise le GPU s'il est présent. La décision CPU vs GPU pour les campagnes de runs sera tranchée en P1 par la mesure prévue au plan (coût d'un run de 2 époques × 10 seeds).
- **Thèmes CIFAR-10 proposés (Q5, à valider en P1)** : avion, oiseau, chat, cheval, navire — 5 classes sémantiquement distinctes, équilibrées.

## Développement

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # ou GPU selon la machine
pip install -e ".[dev]"
ruff check . && pytest

# Run de référence (P1) :
python -m training_diag.runner --config configs/reference_run.yaml
# Banc d'overhead :
python experiments/bench_overhead.py
```

## Licence

[MIT](LICENSE).
