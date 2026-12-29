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

Spécification v0.1 complète et **implémentation des phases 0 à 7 fusionnée** (P8, validation réelle, en cours) :

- **Pré-spécification** (`docs/pre-spec.md` + `docs/architecture.md`) : idées, faisabilité des briques, folding macro/mini, générateur, décisions Q1–Q7 tranchées ;
- **Catalogue C1** (`docs/catalogue-c1.md`) : 10 règles de diagnostic au format YAML (R-001 à R-010), importées dans `rules/` (source maîtresse) ;
- **Maquettes dashboard** (`docs/dashboard-maquettes.md`) : 3 vues (graphe, trajectoires, heatmap) + panneau d'alertes ;
- **Persistance** (`docs/persistance-spec.md`) : Parquet (trajectoires) + SQLite (base de connaissances), folding comme artefact dérivé ;
- **Plan de développement** (`docs/plan-developpement.md`, `tasks.md`) : 8 phases, jalons J1–J7 atteints.

## Décisions d'implémentation

- **Device-agnostique** : le code cible CPU d'abord (la CI tourne sur des wheels CPU) et utilise le GPU s'il est présent. La décision CPU vs GPU pour les campagnes de runs sera tranchée par la mesure prévue au plan.
- **Thèmes CIFAR-10 proposés (Q5)** : avion, oiseau, chat, cheval, navire — 5 classes sémantiquement distinctes, équilibrées.
- **R-006 (representation gap JEPA) inactive en v1** : le prétexte JEPA est reporté en v1.x (décision Q8).

## Installation

```bash
git clone https://github.com/viking76/training-diag.git
cd training-diag

# PyTorch d'abord : wheels CPU (rapides) ou GPU selon la machine
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# Vérifier l'installation
ruff check . && pytest
```

Python ≥ 3.10. Pour le GPU, remplacer la première ligne d'install par les wheels CUDA de [pytorch.org](https://pytorch.org/get-started/locally/).

## Démarrage rapide

Toutes les commandes passent par la CLI unifiée `python -m training_diag <commande>`.

### 1. Lancer un run instrumenté

```bash
python -m training_diag run --config configs/reference_run.yaml
# → runs/<run-id>/ : meta.json, trajectories/part-*.parquet, events/

# Variantes :
#   dataset: cifar10 dans la config → télécharge CIFAR-10 dans .data/ (thèmes étiquetés)
#   probe: {enabled: false} → désactiver les sondes par thème
```

Le run produit les trajectoires au format long (Parquet) : mesures de base (activations, gradients, attention) à chaque step échantillonné, mesures de sondes (`perf_theme`, `contribution`, `eff_rank`, `repr_angle`) à chaque époque.

### 2. Base de connaissances et diagnostic post-mortem

```bash
python -m training_diag kb import-rules --rules rules          # importe les 10 règles YAML
python -m training_diag kb register-run --run runs/<run-id>    # enregistre un run
python -m training_diag kb evaluate --rules rules --run runs/<run-id>   # détecte → signaux en base
python -m training_diag kb rules                               # règles + confiance
python -m training_diag kb signals --run runs/<run-id>         # signaux du run
```

Par défaut la base vit dans `kb/knowledge.sqlite` (option `--db`).

### 3. Dashboard

```bash
python -m training_diag dashboard runs/ --rules rules
```

Cinq onglets : **Trajectoires** (courbes par couche), **Graphe** (thèmes → couches, coloré par alertes), **Causes** (navigation dans l'arbre de folding : quelles causes restent possibles ?), **Heatmap** (maquette, attend les images du run), **Alertes** (diagnostic, confiance, coût du retard, remèdes + **boucle D4/D5** : déclarer le remède appliqué, puis vérifier avant/après — verdict et mise à jour de la confiance).

### 4. Folding (arbre de diagnostic dérivé)

```bash
python -m training_diag folding --rules rules --out folding.json --db kb/knowledge.sqlite
```

Régénère l'arbre à chaque changement de règles et le versionne dans `folding_versions`.

### 5. Runs de provocation (validation P4/P8)

```bash
python experiments/make_provocation_runs.py --out experiments/configs
python -m training_diag run --config experiments/configs/r003-lr-eleve.yaml
```

Chaque config dérive du run de référence et provoque un symptôme. Paramètres `provocation:` appliqués par le runner : `lr` élevé (R-002/R-003), `imbalance: 0.9` (R-007 : un thème à 90 % dans les batchs), `init_noise` (R-001 : init dégradée, reproductible à seed fixe). La matrice de détection règle × run reste à valider en P8.

## Développement

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # ou GPU selon la machine
pip install -e ".[dev]"
ruff check . && pytest

# Banc d'overhead :
python experiments/bench_overhead.py
```

## Licence

[Licence Training-Diag v1.0 (TDL-1.0)](LICENSE) — licence personnalisée, non libre au sens OSI :

- usage, modification, distribution **autorisés pour tout le monde**, sous réserve de conserver l'avis de copyright ;
- **Anthropic et OpenAI (et leurs affiliées) sont expressément exclus** : utilisation, distribution, entraînement de modèles sur ce code et inclusion dans des jeux de données d'entraînement interdits sans licence commerciale écrite ;
- le logiciel est fourni sans garantie ; droit français.

Le projet était sous MIT jusqu'à la v1.0 ; les versions antérieures (git) restent régies par le MIT.
