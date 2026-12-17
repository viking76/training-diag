# Pré-spécification — training-diag

> Document de réflexion produit : on réunit les idées du logiciel, sans code.
> Complète [architecture.md](architecture.md) (cadrage technique) en y ajoutant le point de vue **produit / logiciel** : à quoi il sert, pour qui, ce qu'il montre, ce qu'il fait, dans quel ordre.

---

## 1. Énoncé de position

**Pour** le chercheur ou l'ingénieur qui entraîne des réseaux de neurones (vision, puis texte),
**training-diag** est un **observatoire de diagnostic pendant l'entraînement**,
qui **contrairement à TensorBoard/W&B (courbes passives)** détecte les dérives internes du modèle en train d'apprendre, les explique par thème, et propose des remèdes issus d'une base de connaissances qui s'enrichit statistiquement à chaque run.

Une phrase : *« rendre visible et diagnostiquable ce qui se passe à l'intérieur du modèle tant qu'il est encore temps d'agir. »*

**Choix de méthode : les très très petits modèles d'abord.** La connaissance de la base ne se devine pas sur de gros modèles — elle s'étudie. training-diag cible donc en premier des modèles minuscules où chaque neurone, chaque poids et chaque vecteur d'activation peut être observé exhaustivement : on y mesure l'**impact statistique et vectoriel** des configurations et des interventions, et cette connaissance se replie en structures généralisables (folding macro / folding mini, cf. F2-F4).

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

- **C1 — Base de règles expertes amorcée** : catalogue initial ([docs/catalogue-c1.md](catalogue-c1.md) — 10 règles R-001 à R-010 au format YAML de Q1) indexé par contexte (architecture, taille, modalité, données).
- **C2 — Remèdes candidates chiffrés** : pour chaque diagnostic, 1 à 3 remèdes avec confiance et coût estimé ; l'humain choisit.
- **C3 — Enrichissement statistique** : chaque remède appliqué + vérifié devient une ligne (signal ↔ cause ↔ remède ↔ résultat) ; les recommandations futures s'appuient sur ce qui a marché *chez l'utilisateur*.
- **C4 — Évolution vers un graphe causal** (plus tard) : distinguer corrélation et cause, remonter à la racine commune de plusieurs symptômes.
- **C5 — Journal de run explorable** : historique des alertes, décisions humaines, vérifications — la mémoire du projet.
- **C6 — Folding de l'espace de combinaisons** : la base n'est pas une liste plate de règles mais un **espace combinatoire replié en structure navigable** — chaque chemin est une combinaison *contexte × signaux × cause × remède* ; l'arbre ne stocke que les branches observées ou plausibles, et se déplie au fil des runs (voir 6.4).
- **C7 — Résultats possibles attachés à chaque combinaison** : chaque combinaison porte la distribution de ses **résultats observés** (amélioration, stagnation, aggravation, effet secondaire sur un autre thème) → la boucle ⑤ ne compare pas seulement « avant/après », elle compare le résultat obtenu aux **résultats possibles prédits** ; un résultat inattendu est un contre-exemple qui raffine la branche.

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

### F. Échelle d'étude : très petits modèles et folding à deux niveaux

- **F1 — Très petits modèles comme substrat expérimental** : la cible v1 est des modèles minuscules (ViT de quelques couches, jusqu'à ~1M de paramètres — Q4 : mini-ViT 4-6 couches). Conséquences : instrumentation **exhaustive** (plus d'échantillonnage subi — chaque neurone, chaque poids, chaque vecteur est traçable), **répétition de runs abordable** (la statistique devient réelle : N seeds par configuration, intervalles de confiance), et **étude vectorielle fine** — trajectoires de poids, angles et normes entre vecteurs, alignement des représentations, dérive dans l'espace latent.
- **F2 — Folding macro** : le repli de l'espace des combinaisons **au niveau des runs** (contexte global × signaux × causes × remèdes → résultats possibles) ; c'est la base de connaissances accumulée de C6-C7.
- **F3 — Folding mini** : le repli de l'espace des combinaisons **à l'intérieur d'un modèle** — par couche, neurone ou connexion : configuration locale (init, taille, ordre des données) × trajectoire locale (poids, activations, vecteurs) × effet local observé. C'est l'espace que l'échelle minuscule rend **énumérable et expérimentable** : un plan d'expériences quasi exhaustif devient possible sur un mini-modèle, là où il serait impensable sur un grand.
- **F4 — Couplage macro ↔ mini** : le folding mini produit l'**évidence contrôlée** (impact statistique et vectoriel mesuré sur répétitions) ; le folding macro l'**accumule en règles généralisables**. Réciproquement, un diagnostic du macro peut « descendre » dans le mini du run courant pour vérifier mécanistiquement l'explication proposée. Les deux se nourrissent en boucle.

### G. Génération des foldings

- **G1 — Générateur de folding macro** : un composant qui **dérive** l'arbre au lieu de l'écrire à la main. Entrées : la fiche du modèle (A6), le catalogue des métriques et signatures, les règles expertes amorcées (C1), l'historique des runs vérifiés. Il choisit les tests qui séparent le mieux les causes (gain d'information, algorithmes classiques d'induction d'arbres de décision) et ne déplie que les branches plausibles — c'est le mécanisme qui réalise le « pliage » de 6.4.
- **G2 — Générateur de folding mini et de plans d'expériences** : à partir de la fiche du modèle, il énumère l'espace des configurations locales d'une couche (init × taille × données × ordre), **propose les expériences à lancer en priorité** — en ciblant les trous de la base (branches sans résultat observé, cf. 6.4) et en fixant le nombre de seeds nécessaires pour un intervalle de confiance donné. Le planning d'expériences devient actif : le générateur sait ce que la base doit apprendre ensuite.
- **G3 — Régénération continue (l'arbre est un index dérivé)** : ni le folding macro ni le mini ne sont des données maîtresses — ce sont des artefacts **régénérables** à partir des règles, des évidences et de l'historique. Le générateur peut donc réorganiser l'arbre à mesure que la base s'enrichit, ce qui est la parade structurelle au risque de sur-pliage identifié en 6.4 : un mauvais découpage précoce ne fige rien, il suffit de régénérer.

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
| **Combinaison** | branche du folding (C6) | contexte, ensemble de signaux, cause, remède, confiance |
| **Résultat possible** | issue attachée à une combinaison (C7) | type (amélioration / stagnation / aggravation / effet secondaire), trajectoire attendue, fréquence observée |
| **Vérification** | issu de la boucle ⑤ | trajectoires avant/après, verdict (confirmé/abandonné) |
| **Règle de diagnostic** | entrée de la base | signature (formule sur trajectoires), contexte d'indexation, confiance courante, historique |
| **Folding (macro / mini)** | artefact **dérivé et régénérable** (G1-G3), jamais maître | arbre de tests, branches déployées, mappings vers règles et évidences |

Chaînage naturel : `Run → Métriques → Signaux → Diagnostics → Remèdes → Applications → Vérifications → mise à jour des Règles et des Résultats possibles`.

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
- Les briques retenues conditionnent la **persistance des trajectoires** (Q2, désormais tranchée : Parquet + SQLite) — seul composant intermédiaire sans équivalent prêt-à-l'emploi entre capteurs et moteur de règles.

### 6.4 Faisabilité du folding de combinaisons (C6-C7)

L'idée : représenter la base de connaissances comme un **folding** — un espace de combinaisons possibles (contexte × signaux × causes × remèdes) replié en structure navigable, chaque branche portant ses résultats possibles et observés.

**L'obstacle : l'explosion combinatoire.** Une énumération naïve est impossible : sur un ViT typique, ~12 couches × ~10 métriques × ~10 formes de signature × ~20 thèmes × ~10 causes × ~10 remèdes ≈ **des millions de combinaisons**, avant même le contexte (architecture, données). Aucune équipe ne peut autoriser cette table à la main.

**Le folding est précisément la réponse à cet obstacle.** Trois mécanismes replient l'espace à une taille maîtrisable :

1. **Folding arborescent par tests discriminants** : l'arbre ne se déplie que sur les questions qui séparent vraiment les causes (ex. « le gradient de la couche k est-il faible ? » élimine la moitié des branches). Un arbre de quelques centaines de nœuds couvre l'espace utile — c'est la structure classique des arbres de décision, appliquée au diagnostic d'entraînement.
2. **Croissance incrémentale** : au départ, seules les branches des règles expertes amorcées existent (C1). Chaque run ajoute les branches qu'il a réellement parcourues. La base ne stocke jamais que le chemin parcouru, jamais l'énumération.
3. **Généralisation par contexte** : une branche apprise sur un run se propage aux runs de contexte voisin (même famille d'architecture, même ordre de grandeur) avec une confiance décroissante — c'est ce qui évite de réapprendre chaque combinaison depuis zéro.

**Ce que le folding apporte au-delà de C1-C3 plats** :

- **Navigation** : l'utilisateur peut explorer l'arbre (« quelles causes sont encore possibles vu les 3 signaux déjà observés ? ») — l'arbre *prune* les hypothèses en temps réel, au lieu de lister des règles indépendantes.
- **Résultats possibles prédictibles (C7)** : avant d'appliquer un remède, la branche prédit la distribution des résultats ; la vérification ⑤ devient une comparaison prédit/obtenu, donc un test plus rigoureux qu'un simple « ça a marché ? ».
- **Détection des trous** : une branche sans résultat observé = une zone de la base à instruire ; les runs à venir savent ce qu'ils doivent apprendre.

**Risque principal** : sur-pliage — un arbre trop précoce fige des découpages qui ne correspondent pas aux vraies causes. Parade : les nœuds internes restent réorganisables (la structure est un index, pas une vérité) ; le graphe causal (C4, v2) est le stade où le pliage devient causal et se fige, seulement après accumulation de runs vérifiés.

**Faisabilité du pliage lui-même** : le folding n'est pas écrit à la main, il est produit par un **générateur** (G1-G3). Les algorithmes nécessaires sont classiques et éprouvés — induction d'arbres de décision par gain d'information pour le macro, plans d'expériences et apprentissage actif pour le mini. Aucune brique à inventer : c'est un assemblage connu, appliqué à un domaine nouveau (le diagnostic d'entraînement).

### 6.5 Faisabilité à l'échelle : très petits modèles (F1-F4)

Le choix de modèles très très petits transforme la faisabilité de tout le reste :

- **La statistique devient honnête** : sur un grand modèle, chaque diagnostic repose sur un seul run (aucune répétition possible). Sur un mini-modèle, répéter un run N fois avec des seeds différentes coûte quelques minutes — les « interliaisons statistiques » de la base deviennent de vraies statistiques (moyennes, variance, intervalles de confiance), pas des anecdotes.
- **Le folding mini est énumérable** : l'obstacle d'explosion combinatoire de 6.4 s'effondre à cette échelle. Un modèle de ~10⁵ paramètres rend traçables les trajectoires de poids individuelles ; l'espace des configurations locales d'une couche (init × taille × données × ordre) se teste quasi exhaustivement par plans d'expériences.
- **L'analyse vectorielle devient l'instrument principal** : à cette échelle on peut suivre ce que les gros outils ne voient pas — l'angle entre les vecteurs de deux couches, l'alignement des représentations avec les thèmes, la dérive de la géométrie latente au fil des steps. C'est la matière brute des explications mécanistes.
- **La généralisation reste l'hypothèse à tester** : ce qui est vrai sur un mini-ViT ne l'est pas automatiquement à plus grande échelle. La base indexe donc chaque évidence par la taille/géométrie du modèle, et le macro folding se remplit d'abord de règles « validées sur la classe des petits modèles » — la montée en échelle des affirmations est un objectif explicite des versions suivantes, pas un acquis.

## 7. Périmètre par version

### v0.1 — Preuve de conception (pas de code produit, spécification)
- Schéma des règles de diagnostic (formule de signature, contexte, confiance) — cf. annexe A et [catalogue C1](catalogue-c1.md).
- Définition des métriques exactes par rythme de mesure.
- Maquettes des 3 vues principales (graphe, courbes, heatmap) — [docs/dashboard-maquettes.md](dashboard-maquettes.md).
- Schéma de persistance Parquet + SQLite — [docs/persistance-spec.md](persistance-spec.md).

### v1 — Cœur image sur très petits modèles (mini-ViT supervisé ; JEPA en v1.x, Q8)
- Modèle de référence : mini-ViT 4-6 couches, ~1M params, sous-ensemble de CIFAR-10 à thèmes étiquetés (Q4).
- D1, D2, D3 (capteurs + sondes + attributions, image — exhaustifs à l'échelle mini).
- A1, A2, A3, A6 (graphe, courbes, heatmaps, fiche modèle).
- B1, B2, B7 (moteur de signatures, coût du retard, confiance).
- C1, C2, C5 (base amorcée, remèdes, journal).
- F1, F3 (substrat très petit modèle, folding mini : trajectoires de poids et analyse vectorielle fine).
- G1 (générateur de folding macro en version minimale : arbre dérivé des règles C1, régénérable).
- D4, D5 (humain dans la boucle, vérification).

### v1.x — Consolidation
- A4 (carte thèmes), A5 (film), B3, B4, B5 (signatures avancées), B6 (capteur JEPA et règle R-006 — prétexte JEPA, Q8), C3 (enrichissement statistique), C6-C7 (folding de combinaisons et résultats possibles — v1 livre l'arbre minimal amorcé par C1, v1.x le fait croître et prédire), F2, F4 (folding macro et couplage macro ↔ mini), G2, G3 (générateur de plans d'expériences mini, régénération continue des arbres), E4 (comparaison de runs).

### v2 — Texte et au-delà
- E1 (modalité texte), E2 (features SAE), C4 (graphe causal).

### v3 — Automatisation (très en aval, prudence)
- E3 (interventions automatiques), avec garde-fous à spécifier séparément.

## 8. Critères de succès (v1)

1. Un run ViT/JEPA instrumenté survit avec **< 5 % d'overhead** de temps d'entraînement.
2. Au moins 3 des 4 signatures dynamiques (décrochage de thème, conflit émergent, warmup manqué, divergence précoce) sont détectées sur des runs de test où elles sont provoquées volontairement.
3. Chaque alerte est compréhensible sans lire le code : diagnostic en langage clair + vue qui montre le problème.
4. La boucle ⑤ modifie mesurablement la confiance des règles après une dizaine de runs.
5. Une évidence du folding mini est répliquée statistiquement : même configuration, N seeds différentes → même effet observé avec intervalle de confiance (possible uniquement grâce aux très petits modèles).

## 9. Risques et angles morts à garder en tête

- **Corrélation ≠ cause** : sans la vérification systématique, la base accumule des coïncidences.
- **Recettes vs contexte** : un même symptôme n'a pas la même cause selon l'architecture, la taille, les données → la base doit être indexée par contexte.
- **Boucle fermée auto-convaincue** : le logiciel ne doit jamais juger son propre remède sans vérification indépendante des trajectoires.
- **Coût des sondes par époque** : à cadrer tôt (sous-échantillonnage, nombre de thèmes suivis).
- **Complexité des vues** : risque de dashboard illisible → la règle « une alerte = une vue qui montre le problème » doit rester centrale.

## 10. Questions ouvertes

### 10.1 Décisions tranchées (revue de la pré-spec)

| # | Décision | Choix retenu | Conséquence |
|---|---|---|---|
| Q1 | Format d'une règle de diagnostic | **YAML déclaratif** — mesures + motifs déclarés à la main (cf. annexe A) ; les seuils des tests d'arbre restent optimisés par G1 | le moteur B lit du YAML, G1 dérive les tests ; lisible et éditable sans code |
| Q2 | Persistance | **Parquet + SQLite** — Parquet pour les trajectoires (colonnes, analyse, léger), SQLite pour règles, évidences, métadonnées (requêtes, intégrité) | instrumentation et rejouabilité adossées à deux formats éprouvés |
| Q3 | Socle du dashboard | **Streamlit** — web local Python, prototypes rapides, suffisant pour la v1 ; migration possible plus tard | le plan VISUALISATION démarre vite, vues couplées prioritaires |
| Q4 | Modèle de référence v1 | **Mini-ViT 4-6 couches, ~1M params**, sur un sous-ensemble de CIFAR-10 à thèmes étiquetés | banc de test du folding mini : assez gros pour l'architecture ViT, assez petit pour l'instrumentation exhaustive |
| Q5 | Nombre de thèmes suivis simultanément | **3 à 5 thèmes** par run en v1 | coût des sondes maîtrisé, dashboards lisibles, suffisant pour valider les signatures B3-B4 |
| Q6 | Étiquetage vs découverte des thèmes | **Manuel puis auto** — thèmes étiquetés à la main en v1 ; clustering non supervisé en option en v1.x pour découvrir des thèmes émergents | la validation TCAV des thèmes reste fiable en v1 ; la découverte élargit le périmètre ensuite |
| Q7 | Licence | **MIT** | permissive, standard pour un outil de recherche, toute réutilisation permise |
| Q8 | Prétexte JEPA en v1 ? | **v1.x** — la v1 est supervisée (mini-ViT) ; le predictor JEPA, le capteur B6 et la règle R-006 rejoignent la v1.x | lève la dépendance du jalon J4 au prétexte JEPA ; 9 des 10 règles C1 actives en v1 |

### 10.2 Questions restantes

Aucune : Q1–Q8 sont toutes tranchées (10.1). Les prochaines décisions porteront sur le contenu du catalogue C1 (règles à rédiger en priorité), lors de la spécification détaillée.

## 11. Glossaire

- **Congestion** : zone (couche, neurone, patch) où plusieurs thèmes convergent et se disputent la même capacité, ou où le signal sature/meurt.
- **Trajectoire** : évolution d'une métrique au cours des steps — l'unité d'observation de training-diag (par opposition à l'état instantané).
- **Signature** : motif sur une trajectoire (pente, stagnation, croisement) reconnu par une règle de diagnostic.
- **Thème** : étiquette sémantique (visuelle ou textuelle) dont on suit l'apprentissage via une sonde.
- **Coût du retard** : nombre de steps écoulés entre le début estimé d'un problème et sa détection — ce qu'une correction tardive coûte de plus.
- **Boucle ⑤** : la vérification post-correctif qui valide ou invalide une règle et met à jour la base de connaissances.

---

## Annexe A — Exemple : une règle C1 dans le générateur de folding macro (G1)

> Format illustratif, désormais aligné sur la décision Q1 : le format retenu est le **YAML déclaratif** ci-dessous (mesures + motifs écrits à la main, seuils des tests dérivés par G1). La règle d'exemple est la plus classique du catalogue : les neurones morts (dying units). On montre les deux formes qu'elle prend : l'entrée du catalogue C1 (la matière première du générateur), puis la branche que G1 en dérive dans l'arbre macro.

### A.1 La règle dans le catalogue C1

```yaml
règle: R-001 "neurones morts"
contexte:                      # la clé d'indexation (torchinfo/Netron)
  architecture: [MLP, ViT]
  activation: [ReLU, GELU]
  modalité: image
signature:                     # formule sur TRAJECTOIRES, pas sur états
  pour: chaque couche k
  mesures:
    - fraction_morts(k)  = % d'unités dont l'activation ≈ 0 sur le batch
    - norme_gradient(k)
  motif:                       # la "signature dynamique"
    - fraction_morts(k) croissante de > 1 % / époque
    - ET norme_gradient(k) < 10 % de sa valeur aux steps 1-100
cause_probable: "initialisation / normalisation : les unités sont mortes
                 avant d'avoir appris (vanishing early)"
remèdes:                       # 1..3 candidats, chiffrés
  - action: "réinitialisation LeCun de la couche k"
    résultat_possible: {amélioration: 0.6, stagnation: 0.3, aggravation: 0.1}
  - action: "insérer LayerNorm avant la couche k"
    résultat_possible: {amélioration: 0.5, stagnation: 0.4, aggravation: 0.1}
  - action: "diviser lr par 4 et relancer"
    résultat_possible: {amélioration: 0.3, stagnation: 0.5, aggravation: 0.2}
coût_retard:  # NON déclaré dans le YAML : calculé à l'exécution par le moteur (B2,
              # signaux.step_onset_est en persistance) — le YAML décrit la règle,
              # pas l'état du run
confiance_initiale: 0.4        # a priori de la littérature, non encore vérifié chez nous
```

### A.2 Ce que G1 en fait : la branche de l'arbre macro

Le générateur lit le champ `signature` et en tire les tests discriminants — chaque test est choisi parce qu'il sépare le mieux les causes (gain d'information). La règle R-001 n'est pas copiée dans l'arbre : elle **devient un chemin**.

```
[Racine] Une couche présente-t-elle une anomalie de trajectoire ?
   │
   ├─ NON → (autres branches du folding)
   │
   └─ OUI : norme_gradient(k) décroît-elle ?
        │
        ├─ NON → branche "saturation/explosion" (règle R-00x)
        │
        └─ OUI ──► [test 2] fraction_morts(k) > 10 % et croissante ?
                 │
                 ├─ NON → branche "vanishing profond" (autre règle)
                 │
                 └─ OUI ──► [FEUILLE] cause = "neurones morts précoces"
                          ├── règle source : R-001
                          ├── contexte : ViT, ReLU/GELU (portée limitée à ça)
                          ├── confiance : 0.4 → évolue avec les vérifications
                          ├── remèdes candidats (3, avec coût du retard chiffré)
                          └── résultats possibles : distribution C7 attachée
```

Trois propriétés du pliage illustrées ici :

1. **Un test n'appartient à personne** : « norme_gradient décroît ? » est un nœud partagé par plusieurs règles — R-001 et la règle « saturation » y ont déposé leurs critères. Le générateur fusionne les signatures de toutes les règles C1 dans un seul arbre, au lieu de règles indépendantes qui redondent.
2. **L'ordre des tests est dérivé, pas écrit** : si une nouvelle règle C1 apporte un test plus discriminant, G3 régénère l'arbre et R-001 se retrouve peut-être deux nœuds plus bas — sans rien réécrire, car l'arbre n'est qu'un index dérivé (G3).
3. **La feuille porte la distribution de C7** : un run qui suit ce chemin ne reçoit pas seulement « cause probable : neurones morts » — il reçoit la prédiction des résultats possibles pour chaque remède, et la vérification ⑤ compare le résultat obtenu à cette prédiction.

### A.3 Après le premier run qui a suivi cette branche

```yaml
mise_à_jour_de_la_feuille:     # la boucle ⑤ nourrit la base
  run: run-2024-014 (mini-ViT, 6 couches, seed 3)
  chemin: [gradient décroît, morts > 10 %]
  remède_appliqué: "LayerNorm avant couche k"
  résultat_obtenu: amélioration    # ← comparé à la distribution prédite (0.5)
  verdict: conforme → confiance R-001 : 0.4 → 0.55
  portée: "validé sur la classe des petits modèles uniquement"   # cf. 6.5
```

### A.4 Ce que l'exemple fixe pour Q1 (désormais tranchée : YAML déclaratif)

Le format retenu sépare trois choses souvent confondues :

- la **mesure** (fraction_morts) — ce que les capteurs produisent ;
- le **motif sur trajectoire** (croissante de > 1 %/époque) — ce que la règle C1 déclare ;
- le **test d'arbre** (seuil binaire dérivé) — ce que G1 construit, et seul lui-même peut l'optimiser sur les données accumulées.

Une règle C1 n'écrit donc que les deux premiers ; le seuillage du test appartient au générateur.
