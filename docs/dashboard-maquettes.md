# Maquettes du dashboard — les 3 vues (v0.1)

> Spécification visuelle des 3 vues principales de la v1 (issues des idées A1, A2, A3), socle Streamlit tranché en Q3. Aucun code : ce document fixe le contenu, les interactions et le couplage des vues. Les maquettes sont en ASCII ; elles servent de contrat avant implémentation.

## 0. Principes de couplage (communs aux 3 vues)

1. **Une alerte = une vue qui montre le problème.** Toute notification renvoie vers la vue et la sélection qui rendent le diagnostic visible (règle de lisibilité de la section 9 de la pré-spec).
2. **Un curseur temporel partagé.** Les 3 vues sont synchronisées sur le même *step/époque* : déplacer le curseur dans une vue déplace tout le dashboard.
3. **Un filtre de thèmes partagé.** La sélection de thèmes (par défaut : les 3-5 thèmes suivis, Q5) filtre graphe, courbes et heatmap simultanément.
4. **Le graphe se colore, il ne parle pas seul.** Le rouge d'une couche renvoie à la règle déclenchée ; l'explication complète vit dans le panneau d'alertes.

### Layout général (Streamlit)

```
┌──────────────────────────────────────────────────────────────────────┐
│ SIDEBAR                                                              │
│  Run ▾ [run-2026-014 ▾]   Cursor ▸ step 12 400 (époque 3)            │
│  Thèmes ☑ ciel ☑ texture ☐ visage   Filtre couches ▾ [toutes]        │
│  ⚠ 2 alertes actives          [Voir]                                 │
├──────────────────────────────────────────────────────────────────────┤
│ ZONE PRINCIPALE — onglets : [Graphe] [Trajectoires] [Heatmap] [JSON] │
│   (l'onglet actif peut être forcé par une alerte : voir §4)          │
└──────────────────────────────────────────────────────────────────────┘
```

Composants Streamlit pressentis (indicatifs, à confirmer à l'implémentation) : graphe → `st.graphviz_chart` ou pyvis ; courbes → Altair via `st.altair_chart` (interactivité sélection) ; heatmap → `st.image` + superposition calculée ; curseur → `st.slider` ; rafraîchissement → `streamlit-autorefresh` (composant tiers, pas natif) pendant un run actif.

## 1. Vue Graphe — thèmes → couches (A1)

```
        ciel            texture         visage
          │  ▄▄▄▄          │ ──           │ ▄▄
          ▼  ▀▀▀▀          ▼              ▼
      ┌─────────┐     ┌─────────┐    ┌─────────┐
      │ patch   │     │ patch   │    │ patch   │
      │ embed   │     │ embed   │    │ embed   │
      └────┬────┘     └─────────┘    └─────────┘
           │ ▄▄▄▄▄
      ┌────▼──────────────────────┐
      │ couche 2 (ViT block)  ⚠R-005│   ← rouge : règle R-005 active
      └────┬──────────────────────┘
      ┌────▼──────────────────────┐
      │ couche 3 (ViT block)      │   ← vert : saine
      └───────────────────────────┘
           │
      ═════╪═════ lecture : épaisseur = contribution du thème (sonde D2)
```

**Contenu** : nœuds thèmes (haut) → couches du modèle (bas, issues de la fiche A6). Épaisseur d'arête = contribution du thème à la couche à l'instant du curseur. Couleur du nœud couche : vert (saine) / orange (alerte passé) / rouge (règle active), avec badge de l'ID de règle.

**Interactions** :

| Action | Effet |
|---|---|
| clic sur une couche rouge | ouvre le panneau d'alerte correspondant (diagnostic, confiance, remèdes) |
| clic sur une arête | affiche dans la vue Trajectoires la courbe `contribution(thème, couche)` |
| survol d'un thème | met en évidence ses arêtes, atténue les autres |
| déplacement du curseur (sidebar) | recalcul des épaisseurs et couleurs à l'instant choisi |

**Cas texte (v2, E1)** : même vue, arêtes thème → tête d'attention au lieu de couche ; disposition matricielle plutôt que verticale.

## 2. Vue Trajectoires — courbes par couche (A2)

```
  % neurones morts / couche                      ⚠ alerte R-001 @ step 9 800
  30 ┤                                    ╭────
     │                               ╭────╯
  20 ┤                          ╭────╯   ← couche 2 (rouge)
     │                     ╭────╯
  10 ┤ ─ ─ ─ ─ ─ ─ ─ ─╌╌╌╌╌╌╌╌╌╌╌╌╌╌   ← seuil sain (pointillé)
     │  ╭──── couche 3 ────╮
   0 ┼──╯                  ╰────────────
     └───────┬─────────────┬─────────┬───
           step 5k      step 10k   step 15k
   [ ═══════════●──────────────────────── ]  ← curseur partagé (step 12 400)
```

**Contenu** : une métrique à la fois (sélecteur : % morts, norme activation, norme gradient, entropie d'attention, contribution par thème), courbes superposées par couche, seuil sain en pointillé, marqueurs d'alertes historiques (drapeaux positionnés sur l'axe).

**Interactions** :

| Action | Effet |
|---|---|
| clic sur un drapeau d'alerte | curseur saute au step de l'alerte ; graphe se colore en conséquence |
| zoom / brush sur une plage | la plage devient la fenêtre du film (A5, v1.x) |
| clic sur une courbe de couche | isole la couche dans les autres vues |
| bascule « échelle log » | pour les métriques à dynamique exponentielle (R-003) |

**Données** : lues directement depuis Parquet (cf. `persistance-spec.md`) — la vue doit rendre fluide ~10⁵–10⁶ points par run mini ; sous-échantillonnage à l'affichage au-delà.

## 3. Vue Heatmap — cartes par patch (A3)

```
   image d'entrée (batch courant)          erreur de prédiction JEPA (R-006, v1.x)
  ┌─────────────────────┐               ┌─────────────────────┐
  │ ░░░░░░░│▒▒▒▒│░░░░░░░│               │        │▓▓▓▓│       │
  │ ░░░░░░░│▒▒▒▒│░░░░░░░│    ────►      │  ░░░░  │▓▓▓▓│  ░░░  │
  │ ░░░░░░░│▒▒▒▒│░░░░░░░│               │        │▓▓▓▓│       │
  └─────────────────────┘               └─────────────────────┘
   thème sélectionné : texture            patches ▓ = forte erreur
   époque 3 — curseur step 12 400         médiane tous thèmes : 0.21
```

**Contenu** : image d'entrée à gauche, superposition à droite (Grad-CAM Captum D3, ou erreur de prédiction par patch — capteur gratuit B6, disponible à partir de l'intégration JEPA : v1.x, décision Q8). Sélecteur de mode : erreur de prédiction (v1.x) / attribution / contribution du thème sélectionné. Statistiques du thème sous l'image (médiane, quantiles, comparaison aux autres thèmes).

**Interactions** :

| Action | Effet |
|---|---|
| choix du thème (sidebar) | la carte montre la mesure restreinte à ce thème |
| slider d'époque / curseur | rejoue la carte à l'instant choisi (début de « film » A5) |
| clic sur un patch | liste les steps où ce patch a déclenché ou alimenté une alerte |
| bascule « comparaison d'époques » | deux cartes côte à côte (avant/après remède — entrée de la boucle ⑤) |

**Cas texte (v2, E1)** : la heatmap devient une surimpression sur les tokens critiques, même mode d'emploi.

## 4. Panneau d'alertes (transversal)

```
 ⚠ 2 alertes actives
 ┌──────────────────────────────────────────────────────────┐
 │ R-005 conflit de capacité — couche 2                      │
 │   « ciel » et « texture » se disputent la couche 2 ;      │
 │   rang effectif saturé depuis l'époque 2.                 │
 │   Confiance : 0.31 (base) · Retard : 2 400 steps          │
 │   Remèdes : [élargir la couche] [rééquilibrer batchs]     │
 │   [Voir dans Graphe]  [Voir dans Trajectoires]            │
 ├──────────────────────────────────────────────────────────┤
 │ R-007 déséquilibre de données — thème « texture »         │
 │   ...                                                     │
 └──────────────────────────────────────────────────────────┘
```

Chaque alerte porte : diagnostic en langage clair, confiance (B7), coût du retard (B2), remèdes candidats avec distributions (C7), et **deux liens de visualisation** — le principe n°1 en action. Les remèdes sont proposés, jamais appliqués automatiquement (D4).

## 5. Ce que la v1 ne fait pas encore

- A4 (carte UMAP des thèmes), A5 (film complet), A6 (fiche modèle détaillée) : v1.x — le layout prévoit les onglets vides pour les accueillir.
- Comparaison multi-runs (E4) : v1.x.
- Vue texte (E1) : v2.
- Le panneau d'alertes n'a pas de bouton « appliquer » : l'application du remède se fait hors du logiciel en v1 (D4), la vérification ⑤ reprend la main à l'époque suivante.
