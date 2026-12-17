# Catalogue C1 — les premières règles de diagnostic

> Les règles d'amorçage de la base de connaissances, écrites au **format YAML déclaratif tranché en Q1** (mesures + motifs écrits à la main ; les seuils des tests d'arbre restent dérivés par G1 — cf. annexe A de la [pré-spécification](pre-spec.md)).
>
> Conventions communes à toutes les règles :
> - **Trajectoires, pas états** : chaque motif porte sur l'évolution d'une mesure (pente, stagnation, croisement), jamais sur une valeur instantanée seule.
> - **Contexte = portée** : la règle ne s'applique qu'aux contextes listés ; la confiance n'est valable que dans cette classe (cf. 6.5 — généralisation à tester).
> - **Résultats possibles (C7)** : les distributions ci-dessous sont des a priori de littérature (`confiance_initiale` basse) ; la boucle ⑤ les remplace progressivement par les résultats observés chez l'utilisateur.
> - **Mesures** : produites par les capteurs D1-D3 (hooks, Captum, sondes) aux 3 rythmes de la section 2 de la pré-spec.
> - **Coût du retard** : non déclaré dans les YAML — il est calculé à l'exécution par le moteur (B2, `signals.step_onset_est`), le YAML décrit la règle, pas l'état d'un run.
>
> Nommage : les mesures sont écrites ici en toutes lettres (`fraction_morts`…) ; leurs identifiants Parquet courts (`frac_dead`…) sont dans [`persistance-spec.md`](persistance-spec.md) §2.1, la table de correspondance sera figée en P1.

Index : [R-001](#r-001--neurones-morts-dying-units) · [R-002](#r-002--saturation-des-activations) · [R-003](#r-003--explosion-de-gradients) · [R-004](#r-004--collapse-dattention) · [R-005](#r-005--conflit-de-capacité) · [R-006](#r-006--representation-gap-jepa) · [R-007](#r-007--déséquilibre-de-données-entre-thèmes) · [R-008](#r-008--décrochage-de-thème) · [R-009](#r-009--conflit-émergent-entre-thèmes) · [R-010](#r-010--fenêtre-de-warmup-manquée)

---

<a id="r-001--neurones-morts-dying-units"></a>
## R-001 — Neurones morts (dying units)

Référence complète en annexe A de la pré-spécification. Résumé :

```yaml
règle: R-001 "neurones morts"
contexte: {architecture: [MLP, ViT], activation: [ReLU, GELU], modalité: image}
signature:
  mesures: [fraction_morts(k), norme_gradient(k)]
  motif:
    - fraction_morts(k) croissante de > 1 % / époque
    - ET norme_gradient(k) < 10 % de sa valeur aux steps 1-100
cause_probable: "initialisation/normalisation : unités mortes avant d'avoir appris"
remèdes:
  - action: "réinitialisation LeCun de la couche k"
    résultat_possible: {amélioration: 0.6, stagnation: 0.3, aggravation: 0.1}
  - action: "insérer LayerNorm avant la couche k"
    résultat_possible: {amélioration: 0.5, stagnation: 0.4, aggravation: 0.1}
  - action: "diviser lr par 4 et relancer"
    résultat_possible: {amélioration: 0.3, stagnation: 0.5, aggravation: 0.2}
confiance_initiale: 0.4
```

<a id="r-002--saturation-des-activations"></a>
## R-002 — Saturation des activations

```yaml
règle: R-002 "saturation des activations"
contexte: {architecture: [MLP, ViT], activation: [ReLU, GELU, tanh, sigmoid], modalité: image}
signature:
  mesures:
    - norme_activation(k)            # norme L2 des activations de la couche k
    - quantile_p99(k)                # 99e percentile des valeurs d'activation
    - fraction_saturée(k)            # % d'unités à |activation| > borne de quasi-saturation
  motif:
    - norme_activation(k) multipliée par > 4 en < 1 époque
    - ET quantile_p99(k) > borne de saturation de la fonction d'activation
    - ET fraction_saturée(k) croissante de > 2 % / époque
  note: "miroir de R-001 : ici les valeurs montent au lieu de mourir"
cause_probable: "lr trop élevé, absence de normalisation, init trop large ;
                 le signal sature et le gradient s'annule au plateau"
remèdes:
  - action: "activer le clipping de gradient (norme max) et reprendre"
    résultat_possible: {amélioration: 0.5, stagnation: 0.4, aggravation: 0.1}
  - action: "insérer LayerNorm / BatchNorm avant la couche k"
    résultat_possible: {amélioration: 0.6, stagnation: 0.3, aggravation: 0.1}
  - action: "diviser lr par 2 et relancer"
    résultat_possible: {amélioration: 0.4, stagnation: 0.5, aggravation: 0.1}
confiance_initiale: 0.5
```

<a id="r-003--explosion-de-gradients"></a>
## R-003 — Explosion de gradients

```yaml
règle: R-003 "explosion de gradients"
contexte: {architecture: [MLP, ViT, petit-transformer], modalité: image}
signature:
  mesures:
    - norme_gradient_globale         # norme L2 de l'ensemble des gradients
    - norme_gradient(k)              # par couche
    - loss(step)
  motif:
    - norme_gradient_globale multipliée par > 10 en < 100 steps
    - OU loss(step) passant de < L à > 10·L en < 50 steps
    - ET le phénomène se produit avant l'époque 2 (divergence précoce)
  note: "déclenche l'alerte B2 'coût du retard' : relancer tôt coûte peu"
cause_probable: "lr trop élevé au démarrage, absence de warmup, init instable"
remèdes:
  - action: "relancer avec warmup linéaire sur 500-1000 steps"
    résultat_possible: {amélioration: 0.7, stagnation: 0.2, aggravation: 0.1}
  - action: "relancer avec lr divisé par 10"
    résultat_possible: {amélioration: 0.6, stagnation: 0.3, aggravation: 0.1}
  - action: "clipping de gradient à la norme 1.0"
    résultat_possible: {amélioration: 0.5, stagnation: 0.4, aggravation: 0.1}
confiance_initiale: 0.6
```

<a id="r-004--collapse-dattention"></a>
## R-004 — Collapse d'attention

```yaml
règle: R-004 "collapse d'attention"
contexte: {architecture: [ViT, petit-transformer], tête: toutes, modalité: image}
signature:
  mesures:
    - entropie_attention(tête h, couche k)   # entropie des poids d'attention
    - gini_attention(tête h, couche k)       # concentration sur peu de patches
  motif:
    - entropie_attention(h, k) qui chute de > 50 % en < 1 époque
    - ET gini_attention(h, k) > 0.9 de façon persistante (>= 2 époques)
    - ET la chute n'existait pas aux époques précédentes
  note: "une tête toujours rivée aux mêmes patches (ex. le token CLS) peut être
         légitime ; le motif 'chute récente + persistance' distingue la dérive"
cause_probable: "effondrement de la diversité des têtes ; certaines têtes
                 ne portent plus d'information"
remèdes:
  - action: "renforcer la régularisation d'entropie d'attention"
    résultat_possible: {amélioration: 0.5, stagnation: 0.3, aggravation: 0.2}
  - action: "réduire le nombre de têtes / augmenter la taille de tête"
    résultat_possible: {amélioration: 0.4, stagnation: 0.4, aggravation: 0.2}
  - action: "abandonner (attention sélective légitime) et marquer le cas"
    résultat_possible: {amélioration: 0.0, stagnation: 1.0, aggravation: 0.0}
  note_remède: "le 3e remède matérialise le droit de ne pas agir ; il nourrit
                la base d'un contre-exemple utile"
confiance_initiale: 0.35
```

<a id="r-005--conflit-de-capacité"></a>
## R-005 — Conflit de capacité

```yaml
règle: R-005 "conflit de capacité"
contexte: {architecture: [MLP, ViT], sondes_thèmes: active, modalité: image}
signature:
  mesures:
    - contribution(t, k)             # contribution du thème t à la couche k (sonde D2)
    - capacité_utilisée(k)           # rang effectif / variance expliquée de la couche k
  motif:
    - >= 2 thèmes t1, t2 avec contribution(t, k) > seuil_haut simultanément
    - ET capacité_utilisée(k) proche du plafond (rang effectif saturé)
    - ET les deux contributions progressent en se disputant la même couche
  note: "distinction avec R-009 : ici le conflit est structurel et déjà installé ;
         R-009 détecte son émergence"
cause_probable: "couche sous-dimensionnée pour le nombre de thèmes qui la traversent"
remèdes:
  - action: "élargir la dimension de la couche k (si architecture modifiable)"
    résultat_possible: {amélioration: 0.6, stagnation: 0.3, aggravation: 0.1}
  - action: "rééquilibrer l'échantillonnage des thèmes t1, t2 dans les batchs"
    résultat_possible: {amélioration: 0.4, stagnation: 0.4, aggravation: 0.2}
  - action: "accepter le conflit et le documenter comme plafond connu"
    résultat_possible: {amélioration: 0.0, stagnation: 1.0, aggravation: 0.0}
confiance_initiale: 0.3
```

<a id="r-006--representation-gap-jepa"></a>
## R-006 — Representation gap (JEPA)

```yaml
règle: R-006 "representation gap JEPA"
contexte: {architecture: [ViT-JEPA], prétexte: "prédiction latente masquée", modalité: image}
signature:
  mesures:
    - erreur_prédiction(patch)       # distance latente prédite vs cible, par patch
    - erreur_prédiction_par_thème(t) # agrégée sur les patches appartenant au thème t
  motif:
    - erreur_prédiction_par_thème(t) > 2× la médiane tous thèmes confondus
    - ET persistante sur >= 2 époques (pas un accident d'un batch)
  note: "capteur gratuit (B6) : le predictor JEPA expose déjà son incertitude ;
         pas de sonde supplémentaire nécessaire"
  portée: "requiert le prétexte JEPA — actif en v1.x (décision Q8, pré-spec 10.1) ;
           les 9 autres règles sont actives dès la v1 supervisée"
cause_probable: "representation gap : le thème t est sous-représenté ou
                 trop variable pour être prédit dans le latent"
remèdes:
  - action: "augmenter la présence du thème t dans les données d'entraînement"
    résultat_possible: {amélioration: 0.5, stagnation: 0.4, aggravation: 0.1}
  - action: "adapter le masquage (cible le thème t plus souvent)"
    résultat_possible: {amélioration: 0.4, stagnation: 0.4, aggravation: 0.2}
  - action: "exclure le thème t du suivi (hors de portée du modèle)"
    résultat_possible: {amélioration: 0.0, stagnation: 1.0, aggravation: 0.0}
confiance_initiale: 0.35
```

<a id="r-007--déséquilibre-de-données-entre-thèmes"></a>
## R-007 — Déséquilibre de données entre thèmes

```yaml
règle: R-007 "déséquilibre de données entre thèmes"
contexte: {sondes_thèmes: active, dataset: étiqueté_par_thèmes}
signature:
  mesures:
    - performance_thème(t)           # sonde linéaire évaluée par thème, chaque époque
    - fréquence_thème(t)             # proportion du thème t dans les batchs
  motif:
    - performance_thème(t1) - performance_thème(t2) > 20 points
    - ET l'écart croît ou persiste sur >= 3 époques
    - ET fréquence_thème(t1) > 3× fréquence_thème(t2)
  note: "le troisième critère sépare le déséquilibre de données (R-007) du
         décrochage d'apprentissage (R-008) : mêmes symptômes, causes différentes"
cause_probable: "le thème t2 est trop rare dans les batchs pour être appris"
remèdes:
  - action: "rééchantillonner les batchs (sur-échantillonnage du thème t2)"
    résultat_possible: {amélioration: 0.6, stagnation: 0.3, aggravation: 0.1}
  - action: "augmentation de données ciblée sur le thème t2"
    résultat_possible: {amélioration: 0.5, stagnation: 0.4, aggravation: 0.1}
  - action: "poids de loss par thème (rebalancement pondéré)"
    résultat_possible: {amélioration: 0.4, stagnation: 0.4, aggravation: 0.2}
confiance_initiale: 0.45
```

<a id="r-008--décrochage-de-thème"></a>
## R-008 — Décrochage de thème

```yaml
règle: R-008 "décrochage de thème"
contexte: {sondes_thèmes: active, dataset: étiqueté_par_thèmes}
signature:
  mesures:
    - performance_thème(t)           # trajectoire de la sonde du thème t
    - performance_moyenne_autres     # moyenne des autres thèmes
  motif:
    - performance_thème(t) progressait (pente positive sur >= 1 époque)
    - ET stagne depuis >= 2 époques (pente ≈ 0)
    - ET performance_moyenne_autres continue de progresser
  note: "signature dynamique B4 : orientation données/équilibrage plutôt
         qu'architecture ; à croiser avec R-007 pour distinguer la cause"
cause_probable: "le modèle a atteint ce qu'il peut extraire des données
                 actuelles pour t — capacité, bruit ou rareté du thème"
remèdes:
  - action: "renvoyer au diagnostic de cause (R-007 ou R-006 selon les mesures)"
    résultat_possible: {amélioration: 0.4, stagnation: 0.4, aggravation: 0.2}
  - action: "rééchantillonnage ciblé du thème t"
    résultat_possible: {amélioration: 0.5, stagnation: 0.3, aggravation: 0.2}
  - action: "vérifier la qualité des étiquettes du thème t (bruit d'annotation)"
    résultat_possible: {amélioration: 0.3, stagnation: 0.5, aggravation: 0.2}
  note_remède: "premier exemple de règle de 2e niveau : elle ne prescrit pas
                un remède direct, elle oriente vers une autre règle"
confiance_initiale: 0.4
```

<a id="r-009--conflit-émergent-entre-thèmes"></a>
## R-009 — Conflit émergent entre thèmes

```yaml
règle: R-009 "conflit émergent entre thèmes"
contexte: {sondes_thèmes: active, dataset: étiqueté_par_thèmes}
signature:
  mesures:
    - contribution(t, k)             # contributions par thème et couche (sondes D2)
    - angle_representations(t1, t2, k)  # angle entre les directions des 2 thèmes
  motif:
    - contribution(t1, k) et contribution(t2, k) croissaient ensemble
    - ET angle_representations(t1, t2, k) commence à décroître (les vecteurs s'alignent
      puis se disputent)
    - ET le phénomène est nouveau (absent aux époques précédentes)
  note: "signature dynamique B3 : prédit un plafond de performance à venir ;
         c'est une alerte ANTICIPatoire — agir ici coûte moins qu'en R-005"
cause_probable: "deux thèmes jusqu'ici compatibles commencent à se partager
                 la même capacité ; conflit de capacité en formation"
remèdes:
  - action: "surveiller activement (passer la couche k en priorité de monitoring)"
    résultat_possible: {amélioration: 0.2, stagnation: 0.6, aggravation: 0.2}
  - action: "élargir préventivement la couche k si la tendance confirme (2 époques)"
    résultat_possible: {amélioration: 0.5, stagnation: 0.4, aggravation: 0.1}
  - action: "rééquilibrer les batchs pour ralentir la divergence"
    résultat_possible: {amélioration: 0.3, stagnation: 0.5, aggravation: 0.2}
confiance_initiale: 0.25
```

<a id="r-010--fenêtre-de-warmup-manquée"></a>
## R-010 — Fenêtre de warmup manquée

```yaml
règle: R-010 "fenêtre de warmup manquée"
contexte: {architecture: [MLP, ViT, petit-transformer], modalité: image}
signature:
  mesures:
    - norme_gradient(k)              # par couche, depuis le step 0
    - delta_poids(k)                 # déplacement effectif des poids de la couche k
  motif:
    - norme_gradient(k) des PREMIÈRES couches reste < seuil_bas
    - pendant les N premiers milliers de steps (fenêtre de warmup)
    - ET delta_poids(k) ≈ 0 sur la même fenêtre
  note: "signature dynamique B5 : sans intervention pendant la fenêtre, les
         premières couches ne décolleront probablement jamais — l'alerte est
         cadenciée par la fenêtre elle-même (coût du retard maximal si ratée)"
cause_probable: "couches profondes d'init mal calibrées, gradient qui n'atteint
                 pas les premières couches ; warmup inadapté"
remèdes:
  - action: "relancer avec init adaptée (Xavier/LeCun selon l'activation)"
    résultat_possible: {amélioration: 0.6, stagnation: 0.3, aggravation: 0.1}
  - action: "allonger le warmup et monter le lr cible"
    résultat_possible: {amélioration: 0.5, stagnation: 0.4, aggravation: 0.1}
  - action: "geler les couches hautes quelques époques pour laisser décoller
             les basses (entraînement progressif)"
    résultat_possible: {amélioration: 0.4, stagnation: 0.4, aggravation: 0.2}
confiance_initiale: 0.45
```

---

## Remarques de conception issues de la rédaction

1. **Trois règles « de sortie »** (R-004 et R-005, remède « abandonner et documenter ») matérialisent le droit de ne pas agir — elles nourissent la base de contre-exemples, aussi précieux que les confirmations.
2. **Une règle d'orientation** (R-008) ne prescrit pas de remède direct : elle renvoie vers R-006/R-007 selon les mesures. Le folding macro (G1) devra représenter ce type d'arête « orientation » — nouvelle contrainte pour Q1 si le format YAML doit l'exprimer (un champ `renvoie_vers:` suffit).
3. **Distinctions séparentes codées dans les motifs** : R-007 vs R-008 (3e critère de fréquence), R-005 vs R-009 (structurel vs émergent), R-001 vs R-002 (mort vs saturation). C'est le motif qui porte la séparation, pas une règle monolithique — G1 pourra réordonner les tests librement.
4. **Couverture v1** : les 10 règles couvrent les 6 lignes du tableau initial de `architecture.md` + les 4 signatures dynamiques ; 9 sont actives dès la v1 supervisée, R-006 s'active avec le prétexte JEPA (v1.x, Q8). Le thème « perte qui stagne globalement » n'a pas de règle dédiée : c'est un symptôme trop générique, traité par les règles de cause ci-dessus.
