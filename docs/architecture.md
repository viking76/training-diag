# Architecture — training-diag

> **Document historique** (premier cadrage, antérieur à la pré-spécification). Les décisions finales sont dans [`pre-spec.md`](pre-spec.md) §10.1 (Q1–Q8) ; la section 7 ci-dessous (« À trancher ensuite ») est obsolète — toutes ces décisions sont prises. Les règles annoncées sont détaillées dans [`catalogue-c1.md`](catalogue-c1.md).

Document de cadrage. Il définit la boucle de diagnostic, la granularité temporelle des capteurs, l'architecture en trois plans, la conception de la base de connaissances et le premier catalogue de règles.

---

## 1. La boucle complète

```
① OBSERVER     hooks + Captum → mesures (activations, gradients, erreurs par patch/token)
     │
② DÉTECTER     comparaison aux trajectoires "saines" → signaux d'alerte
     │         (congestion, neurones morts, saturation, stagnation)
③ DIAGIQUER    relier les signaux entre eux et aux thèmes → "pourquoi ça rate"
     │
④ PRESCRIRE    interroger la base de connaissances → améliorations candidates
     │         + confiance + coût du retard estimé
⑤ VÉRIFIER     re-tester après correctif → confirmer ou abandonner → nourrir la base
     └────────────── retour en ①
```

La boucle ⑤ est ce qui rend la base de connaissances crédible plutôt que décorative : sans vérification systématique, elle accumulerait des coïncidences (corrélation ≠ cause).

## 2. Granularité temporelle

On n'instrumente pas tout à chaque step. Trois rythmes, avec sous-échantillonnage des steps, batchs et couches sondes :

| Rythme | Quoi mesurer | Coût | Exemples de diagnostics |
|---|---|---|---|
| Chaque step (échantillonné, ex. 1/50) | loss, norme de gradient, activations de 2–3 couches sondes | quasi nul | divergence, explosion, stagnation précoce |
| Chaque N steps (ex. 500) | histogrammes d'activations toutes couches, % neurones morts, entropie d'attention | léger | saturation progressive, collapse d'attention |
| Chaque époque | sondes par thème, erreur par thème, matrice thèmes × couches | plus lourd | déséquilibre d'apprentissage entre thèmes |

C'est la condition pour que le système tourne sur tous les runs, pas seulement les coûteux.

## 3. Architecture en trois plans

```
PLAN CAPTEURS (léger, permanent)
  hooks PyTorch échantillonnés → séries temporelles de métriques
       │
PLAN VISUALISATION (temps quasi-réel)
  dashboard : courbes par couche, heatmaps évolutives,
  graphe thèmes → couches qui "s'enrichit" au fil des époques
       │
PLAN DIAGNOSTIC (règles sur trajectoires)
  détection de signatures → cause probable → remèdes candidats
  + niveau de confiance de la base + "fenêtre d'action" restante
```

Choix de visualisation : un dashboard dédié où visualisation et diagnostic sont couplés (le graphe thèmes → couches se colore quand une règle se déclenche), en s'appuyant éventuellement sur W&B/TensorBoard pour les courbes brutes.

Deux vues complémentaires dans l'interface :

- **vue modèle** — quels neurones/couches sont encombrés, globalement (agrégé sur les runs) ;
- **vue run** — sur CE run, où le modèle bute, avec la fenêtre d'action restante.

## 4. La base de connaissances d'interliaisons statistiques

Trois formes possibles, par ordre de complexité :

1. **Règles expertes** (point de départ) — entrées du type :
   `si % neurones morts couche k > X ET gradient couche k < seuil → cause probable : initialisation/normalisation → remèdes : [init LeCun, LayerNorm, lr ÷ N]`, chacune avec un taux de succès observé. Le domaine a un vocabulaire de corrections bien établi (vanishing gradients, dead ReLU, attention saturée…), donc la base s'amorce sans rien inventer.
2. **Réseau de corrélations appris** — chaque run de diagnostic enrichit une table : signaux observés ↔ cause ↔ remède ↔ résultat. Les recommandations s'appuient sur ce qui a marché *chez vous*.
3. **Graphe causal / bayésien** (plus tard) — distinguer corrélation et cause : deux symptômes peuvent partager une cause racine ; le graphe remonte à la racine au lieu de traiter les symptômes.

**Stratégie : démarrer en (1) avec une structure qui permette (2).** Chaque application de règle devient une ligne de statistiques. Chaque règle porte trois champs : *signature détectée*, *confiance*, *coût du retard estimé*.

Pièges anticipés :

- **Corrélation ≠ cause** → la boucle ⑤ est obligatoire.
- **Recettes vs contexte** → la base est indexée par contexte (architecture, taille, données), pas seulement par symptôme.
- **Boucle fermée risquée** → humain dans la boucle en v1 : le logiciel propose, l'humain applique, le logiciel vérifie.

## 5. Catalogue initial de règles de diagnostic

Symptômes les plus fréquents et leurs remèdes :

| Signal détecté | Diagnostic probable | Améliorations proposables |
|---|---|---|
| Neurones morts, gradients faibles | dying units / vanishing gradients | init, normalisation, fonction d'activation, lr |
| Activations énormes | saturation / explosion | clipping, normalisation, régularisation |
| Attention concentrée sur peu de tokens/patches | collapse d'attention | entropie minimale, diversité de têtes |
| Une couche congestée par plusieurs thèmes | conflit de capacité | élargir la couche, MoE, features SAE séparées |
| Erreur de prédiction élevée sur les patches d'un thème | representation gap | données d'entraînement du thème, masquage adapté |
| Performance thème A ≫ thème B | déséquilibre de données | rééchantillonnage, augmentation ciblée |

### Signatures dynamiques propres à l'entraînement

Ce que le diagnostic peut dire *pendant* le run, et pas après :

- **Point de non-retour** — divergence au step 800 : le remède « relancer avec lr ÷ 10 » coûte 800 steps ; au step 20 000, il en coûterait 20 000. Le logiciel chiffre le coût du retard.
- **Thème qui décroche** — la sonde du thème X progressait et stagne depuis 2 époques pendant que les autres montent → problème de données/équilibrage, pas d'architecture.
- **Conflit émergent** — deux thèmes qui partageaient une couche sans conflit commencent à se disputer (leurs contributions divergent) → prédiction d'un plafond de performance à venir.
- **Fenêtre de warmup manquée** — les gradients des premières couches n'ont pas décollé dans les N premiers milliers de steps → elles ne décolleront probablement jamais sans intervention.

## 6. Outils mobilisés

| Outil | Rôle dans training-diag |
|---|---|
| hooks PyTorch (`register_forward_hook`) | capteurs d'activations par couche (plan ①) |
| Captum (LayerGradCam, LayerActivation, attributions) | attributions et heatmaps par patch/token |
| torchinfo / Netron | contexte d'indexation de la base (architecture, tailles) |
| SAE (SAELens, à terme) | transformer les neurones polysémiques en thèmes lisibles → diagnostics explicables |
| Sondes linéaires / TCAV (réimplémenté) | validation de la correspondance thèmes ↔ couches |
| UMAP / t-SNE | projection des activations, clusters par thème |

## 7. Décisions verrouillées et prochaines étapes

Verrouillé :

- Observation **pendant l'entraînement** (trajectoires, pas états) ;
- Intervention humaine en v1 (alerte + proposition + coût, pas d'action automatique) ;
- **v1 : image** (ViT/JEPA) — hooks plus simples, erreur par patch comme capteur gratuit, visualisation immédiate ; le texte suit avec la même architecture capteurs → règles.

À trancher ensuite :

- format exact des entrées de la base (schéma de règle) ;
- format de persistance des séries temporelles (parquet ? SQLite ?) ;
- choix du socle du dashboard (web local type Streamlit/Plotly Dash vs couplage W&B) ;
- modèle de référence v1 (ViT petit type I-JEPA sur un dataset à thèmes étiquetés).
