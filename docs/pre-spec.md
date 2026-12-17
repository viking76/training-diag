# Pré-spécification — training-diag

> Document de réflexion produit : on réunit les idées du logiciel, sans code.
> Complète [architecture.md](architecture.md) (cadrage technique) en y ajoutant le point de vue **produit / logiciel** : à quoi il sert, pour qui, ce qu'il montre, ce qu'il fait, dans quel ordre.

---

## 1. Énoncé de position

**Pour** le chercheur ou l'ingénieur qui entraîne des réseaux de neurones (vision, puis texte),
**training-diag** est un **observatoire de diagnostic pendant l'entraînement**,
qui **contrairement à TensorBoard/W&B (courbes passives)** détecte les dérives internes du modèle en train d'apprendre, les explique par thème, et propose des remèdes issus d'une base de connaissances qui s'enrichit statistiquement à chaque run.

Une phrase : *« rendre visible et diagnostiquable ce qui se passe à l'intérieur du modèle tant qu'il est encore temps d'agir. »*

## 2. Utilisateurs visés

| Persona | Besoin principal | Usage type |
|---|---|---|
| Chercheur (labs, université) | comprendre ce que son modèle apprend, par thème | lance un run instrumenté, explore le graphe thèmes → couches, lit les diagnostics |
| Ingénieur ML (production) | éviter les runs gâchés, fiabiliser les entraînements | surveille le dashboard, applique les remèdes prescrits, relance |
| Étudiant / curieux | voir un réseau apprendre | vues pédagogiques (heatmaps, graphe qui « grossit ») |

Hors périmètre v1 : équipes MLOps multi-tenant, gestion de flottes de runs, automatisation complète.

## 3. Idées logicielles rassemblées

Les idées émergées lors des échanges, regroupées et numérotées pour servir de base aux fonctionnalités.

### A. Voir le modèle (visualisation)

- **A1 — Graphe thèmes → couches/neurones** : le « graphe des connexions » interne ; épaisseur des arêtes = contribution d'un thème à une couche ; les nœuds/couches se colorent (vert → rouge) quand une règle de diagnostic se déclenche.
- **A2 — Courbes de trajectoires par couche** : % neurones morts, norme d'activation, norme de gradient, entropie d'attention — en fonction des steps, superposables, avec seuils sains affichés.
- **A3 — Heatmaps évolutives sur la donnée** : pour l'image, cartes par patch (Grad-CAM, erreur de prédiction JEPA) rejouables à différentes époques ; pour le texte plus tard, surimpresson sur les tokens critiques.
- **A4 — Carte thèmes (projection UMAP/t-SNE)** : embeddings des activations regroupés par thème ; les zones denses = « congestion », les clusters qui fusionnent = conflit émergent.
- **A5 — Vue « film » de l'entraînement** : rejouer une époque / un intervalle de steps et voir le graphe A1 et les heatmaps A3 évoluer (pédagogie + post-mortem).
- **A6 — Inventaire du modèle** : fiche structurelle (torchinfo/Netron-like) — couches, tailles, nombre de paramètres ; sert aussi de contexte d'indexation de la base de connaissances.

### B. Diagnostiquer (moteur de règles)

- **B1 — Moteur de signatures** : règles exprimées sur des *trajectoires* (pente, stagnation, croisement), pas sur des états.
- **B2 — Chiffre du coût du retard** : chaque alerte indique combien de steps ont déjà été « dépensés » depuis le début du problème et ce qu'une relance coûterait maintenant (ex. divergence détectée au step 800 → relance = 800 steps).
- **B3 — Détection de conflits émergents** : deux thèmes qui se disputent une même couche (leurs contributions divergent) → prédiction d'un plafond de performance à venir.
- **B4 — Thème qui décroche** : sonde d'un thème qui stagne pendant que les autres progressent → orientation données/équilibrage plutôt qu'architecture.
- **B5 — Fenêtre de warmup manquée** : gradients des premières couches qui n'ont pas décollé dans les N premiers milliers de steps → alerte « sans intervention, elles ne décolleront pas ».
- **B6 — Capteur gratuit JEPA** : l'erreur de prédiction par patch du predictor sert directement d'indicateur de congestion thématique (zones d'incertitude).
- **B7 — Niveau de confiance** : chaque diagnostic porte la fiabilité statistique de la règle qui l'a produit, mise à jour par la boucle de vérification.

### C. Prescrire (base de connaissances)

- **C1 — Base de règles expertes amorcée** : catalogue initial (vanishing gradients, dead units, saturation, collapse d'attention, conflit de capacité, déséquilibre de données…) indexé par contexte (architecture, taille, modalité, données).
- **C2 — Remèdes candidates chiffrés** : pour chaque diagnostic, 1 à 3 remèdes avec confiance et coût estimé ; l'humain choisit.
- **C3 — Enrichissement statistique** : chaque remède appliqué + vérifié devient une ligne (signal ↔ cause ↔ remède ↔ résultat) ; les recommandations futures s'appuient sur ce qui a marché *chez l'utilisateur*.
- **C4 — Évolution vers un graphe causal** (plus tard) : distinguer corrélation et cause, remonter à la racine commune de plusieurs symptômes.
- **C5 — Journal de run explorable** : historique des alertes, décisions humaines, vérifications — la mémoire du projet.

### D. Boucle et instrumentation

- **D1 — Hooks échantillonnés** : capteurs PyTorch sur les couches, à 3 rythmes (par step échantillonné / par N steps / par époque) pour un overhead quasi nul.
- **D2 — Sondes par thème** : sondes linéaires entraînées à la volée sur les activations gelées, une par thème étiqueté du dataset.
- **D3 — Attribution (Captum)** : attributions par couche, Grad-CAM par patch/token — la matière première des vues A2/A3.
- **D4 — Humain dans la boucle** : le logiciel alerte, propose, chiffre ; l'humain applique et le logiciel vérifie (aucune modification automatique du run en v1).
- **D5 — Vérification post-correctif** : après application d'un remède, comparaison des trajectoires avant/après → confirme ou abandonne la règle, et nourrit C3.

### E. Extensions envisagées (non spécifiées)

- **E1 — Modalité texte** : mêmes plans, unité = token/tête d'attention ; features SAE pour démêler les neurones polysémiques ; vues matricielles (couche × thème) plutôt que heatmaps.
- **E2 — SAE intégrées** : remplacer les neurones par des features monosémantiques alignables aux thèmes → diagnostics en langage humain.
- **E3 — Interventions automatiques** (v3+) : ajustement du lr, gel de couches en cours de run — puissant mais risqué, explicitement hors v1.
- **E4 — Comparaison de runs** : superposer les trajectoires de deux runs (avant/après remède, ou deux configurations).

## 4. Parcours utilisateurs clés

### Parcours 1 — Lancer un run instrumenté
1. L'utilisateur déclare son modèle, son dataset et **les thèmes étiquetés** qu'il veut suivre (ex. « ciel », « texture bois », « visage »).
2. training-diag installe les capteurs (D1) et les sondes (D2), affiche la fiche du modèle (A6).
3. Le run démarre ; le dashboard vit : courbes (A2), graphe (A1) qui s'enrichit, heatmaps (A3).

### Parcours 2 — Recevoir et traiter une alerte
1. Une règle se déclenche (ex. B3) : notification avec diagnostic en langage clair, confiance (B7), coût du retard (B2).
2. L'utilisateur clique sur l'alerte → le graphe A1 se centre sur la couche en conflit, la carte A4 montre les deux thèmes qui fusionnent.
3. La base propose des remèdes (C2). L'utilisateur en applique un (hors du logiciel, en v1).
4. À l'époque suivante, training-diag vérifie (D5) : la trajectoire s'infléchit → la règle gagne en confiance ; sinon → contre-exemple enregistré.

### Parcours 3 — Post-mortem
1. Le run est terminé (réussi ou raté). L'utilisateur rejoue le film (A5).
2. Il consulte le journal (C5) : quelles alertes, quelles décisions, quels effets.
3. Le bilan alimente la base : règles confirmées, infirmées, à affiner.

## 5. Objets de données conceptuels

(Conceptuel uniquement — le format physique est une décision ultérieure.)

| Objet | Rôle | Attributs conceptuels |
|---|---|---|
| **Run** | un entraînement instrumenté | modèle, dataset, thèmes suivis, hyperparamètres, statut |
| **Métrique (trajectoire)** | série temporelle par couche | nom, couche, rythme de mesure, valeurs, seuils sains |
| **Thème** | étiquette sémantique suivie par sonde | nom, modalité, exemples d'attache, historique de contributions par couche |
| **Signal** | anomalie détectée | règle déclencheuse, trajectoire fautive, gravité, début estimé (→ coût du retard) |
| **Diagnostic** | interprétation d'un signal | cause probable, explication en langage clair, confiance |
| **Remède** | amélioration proposée | actions concrètes, confiance, coût estimé, conditions d'application |
| **Application de remède** | décision humaine tracée | remède choisi, moment, paramètres |
| **Vérification** | issu de la boucle ⑤ | trajectoires avant/après, verdict (confirmé/abandonné) |
| **Règle de diagnostic** | entrée de la base | signature (formule sur trajectoires), contexte d'indexation, confiance courante, historique |

Chaînage naturel : `Run → Métriques → Signaux → Diagnostics → Remèdes → Applications → Vérifications → mise à jour des Règles`.

## 6. Analyse de faisabilité : briques technologiques et couverture

Question de cadrage : *peut-on construire training-diag en assemblant des briques existantes ?* Réponse courte : **oui pour les capteurs (étage ①) et la validation des thèmes (②-③) ; non — et c'est voulu — pour les étages ③-⑤, qui constituent la proposition de valeur.**

Formule de couverture à retenir : *« ~50 % de l'étage ① est du prêt-à-l'emploi ; 100 % des étages ③-⑤ sont à construire. »*

### 6.1 Couverture brique par brique

| Brique | Étage couvert | Verdict | Réserves |
|---|---|---|---|
| **Hooks PyTorch** (`register_forward_hook`) | ① capteurs | ✅ adopter | mécanique standard, sans toucher au code d'entraînement ; le sous-échantillonnage (D1) reste à écrire |
| **Captum** (LayerGradCam, LayerActivation, attributions) | ① capteurs + matière première de A3 | ✅ adopter | maintenu par Meta, BSD ; s'intègre nativement à un ViT PyTorch |
| **Captum TCAV/CAV** (`captum.attr.TCAV`, `LayerTCAV`) | ②-③ validation des thèmes | ✅ adopter | **simplification importante** : le TCAV historique (TensorFlow/CNN, vieillissant) est absorbé — pas de dépendance externe, tout reste dans l'écosystème PyTorch |
| **torchinfo** | ① fiche modèle (A6), clé d'indexation du contexte de la base | ✅ adopter | bibliothèque intégrable au dashboard |
| **Netron** | ① inspection de checkpoints | 🔶 outil à côté, pas un composant | visualiseur externe ; utile en développement, pas intégrable au dashboard |
| **SAELens** | ②-③ thèmes lisibles → diagnostics en langage humain | 🔶 reporter en v2 (E2) | conçue pour les transformers de texte ; en v1 image il faudrait entraîner ses propres SAE sur les activations du ViT — faisable mais travail de recherche, pas d'assemblage |
| **TensorBoard / W&B** | plan visualisation | 🔶 socle optionnel | passifs, sans diagnostic ; au mieux pour les courbes brutes, pas pour le couplage A1/règles |

### 6.2 Ce qu'aucune brique ne couvre (le cœur à construire)

| Besoin | Brique existante ? |
|---|---|
| Moteur de **signatures sur trajectoires** (pentes, stagnations, croisements — B1–B5) | ❌ rien d'existant |
| **Coût du retard** estimé par alerte (B2) | ❌ personne ne le fait |
| **Base de connaissances** signal ↔ cause ↔ remède ↔ résultat, avec confiance évolutive (C1–C3) | ❌ les outils de diagnostic existants sont sans mémoire |
| **Boucle de vérification** post-correctif (D5) | ❌ |
| **Dashboard couplé** visualisation/diagnostic (graphe qui se colore quand une règle se déclenche) | ❌ à habiller sur un socle (Streamlit/Dash/Plotly) |

### 6.3 Conséquences pour le plan de versions

- La **v1 est tenable** : l'étage capteurs, le plus coûteux et le plus sensible aux bugs, est du côté de l'assemblage (hooks + Captum y compris TCAV + torchinfo) ; l'effort se concentre sur le moteur de règles et la base de connaissances.
- Le trio **hooks + sondes linéaires + Captum TCAV** suffit à produire des diagnostics explicables dès la v1, **sans SAE** — les SAE restent un amplificateur de lisibilité pour la v2 (E2), pas un prérequis.
- Les briques retenues conditionnent une **question ouverte** : le format de persistance des trajectoires (Q2), seul composant intermédiaire sans équivalent prêt-à-l'emploi entre capteurs et moteur de règles.

## 7. Périmètre par version

### v0.1 — Preuve de conception (pas de code produit, spécification)
- Schéma des règles de diagnostic (formule de signature, contexte, confiance).
- Définition des métriques exactes par rythme de mesure.
- Maquettes des 3 vues principales (graphe, courbes, heatmap).

### v1 — Cœur image (ViT / JEPA)
- D1, D2, D3 (capteurs + sondes + attributions, image).
- A1, A2, A3, A6 (graphe, courbes, heatmaps, fiche modèle).
- B1, B2, B6, B7 (moteur de signatures, coût du retard, capteur JEPA, confiance).
- C1, C2, C5 (base amorcée, remèdes, journal).
- D4, D5 (humain dans la boucle, vérification).

### v1.x — Consolidation
- A4 (carte thèmes), A5 (film), B3, B4, B5 (signatures avancées), C3 (enrichissement statistique), E4 (comparaison de runs).

### v2 — Texte et au-delà
- E1 (modalité texte), E2 (features SAE), C4 (graphe causal).

### v3 — Automatisation (très en aval, prudence)
- E3 (interventions automatiques), avec garde-fous à spécifier séparément.

## 8. Critères de succès (v1)

1. Un run ViT/JEPA instrumenté survit avec **< 5 % d'overhead** de temps d'entraînement.
2. Au moins 3 des 4 signatures dynamiques (décrochage de thème, conflit émergent, warmup manqué, divergence précoce) sont détectées sur des runs de test où elles sont provoquées volontairement.
3. Chaque alerte est compréhensible sans lire le code : diagnostic en langage clair + vue qui montre le problème.
4. La boucle ⑤ modifie mesurablement la confiance des règles après une dizaine de runs.

## 9. Risques et angles morts à garder en tête

- **Corrélation ≠ cause** : sans la vérification systématique, la base accumule des coïncidences.
- **Recettes vs contexte** : un même symptôme n'a pas la même cause selon l'architecture, la taille, les données → la base doit être indexée par contexte.
- **Boucle fermée auto-convaincue** : le logiciel ne doit jamais juger son propre remède sans vérification indépendante des trajectoires.
- **Coût des sondes par époque** : à cadrer tôt (sous-échantillonnage, nombre de thèmes suivis).
- **Complexité des vues** : risque de dashboard illisible → la règle « une alerte = une vue qui montre le problème » doit rester centrale.

## 10. Questions ouvertes

| # | Question | Impact |
|---|---|---|
| Q1 | Format exact d'une règle de diagnostic (DSL ? formule sur séries ? code déclaré ?) | cœur du moteur B |
| Q2 | Persistance des trajectoires (fichiers parquet ? SQLite ?) | instrumentation + rejouabilité |
| Q3 | Socle du dashboard (web local type Streamlit/Dash ? couplage W&B pour le brut ?) | plan visualisation |
| Q4 | Modèle et dataset de référence v1 (ViT petit type I-JEPA, dataset à thèmes étiquetés) | banc de test des règles |
| Q5 | Combien de thèmes suivre simultanément sans exploser le coût des sondes ? | granularité temporelle |
| Q6 | Les thèmes sont-ils toujours étiquetés à la main, ou découvrables (clustering non supervisé) en v1.x ? | périmètre C/D |
| Q7 | Licence du projet | diffusion |

## 11. Glossaire

- **Congestion** : zone (couche, neurone, patch) où plusieurs thèmes convergent et se disputent la même capacité, ou où le signal sature/meurt.
- **Trajectoire** : évolution d'une métrique au cours des steps — l'unité d'observation de training-diag (par opposition à l'état instantané).
- **Signature** : motif sur une trajectoire (pente, stagnation, croisement) reconnu par une règle de diagnostic.
- **Thème** : étiquette sémantique (visuelle ou textuelle) dont on suit l'apprentissage via une sonde.
- **Coût du retard** : nombre de steps écoulés entre le début estimé d'un problème et sa détection — ce qu'une correction tardive coûte de plus.
- **Boucle ⑤** : la vérification post-correctif qui valide ou invalide une règle et met à jour la base de connaissances.
