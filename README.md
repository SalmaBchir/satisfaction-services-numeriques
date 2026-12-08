# Satisfaction des utilisateurs d'Amazon France : prédire et expliquer la note de satisfaction globale

Mini-projet 7 « Programmation avancée avec Python » (ISI/UVT), sujet 2. À partir d'un questionnaire (500 observations), le projet décrit
la satisfaction des utilisateurs d'Amazon France, prédit la note de satisfaction globale (de 1 à 5) avec un modèle de régression
logistique ordinale (LogisticAT), puis explique chaque prédiction avec la méthode SHAP. Une application Streamlit permet de saisir un profil
et d'obtenir la note prédite et ses principales explications.

## Sommaire

- [Résultats principaux](#résultats-principaux) : données, nettoyage et préparation, réglages, performances, comparaison des modèles, surapprentissage, figures
- [Lancer l'application](#lancer-lapplication)
- [Utiliser l'application](#utiliser-lapplication), [lire une prédiction](#lire-une-prédiction), [comprendre l'explication SHAP](#comprendre-lexplication-shap)
  et [aperçu de l'application](#aperçu-de-lapplication)
- [Chaîne de traitement](#chaîne-de-traitement) et [contenu du dépôt](#contenu-du-dépôt)
- [Rejouer les notebooks](#rejouer-les-notebooks)
- [Vérifier le code](#vérifier-le-code)
- [Technologies et bibliothèques](#technologies-et-bibliothèques)
- [Limites et perspectives](#limites-et-perspectives)
- [Versions](#versions)

## Résultats principaux

- **Données.** 501 observations du questionnaire sont collectées et 500 sont conservées après nettoyage (une observation en double est retirée).
  350 observations servent à l'apprentissage et 150 au test ; le jeu de test n'intervient qu'une seule fois, pour l'évaluation finale.
- **Variables.** Trois scénarios emboîtés sont comparés. **A** (11 variables) : le profil du répondant (âge, statut professionnel, zone de résidence, aisance numérique, abonnement Amazon Prime)
  et son usage d'Amazon (appareil le plus utilisé, fréquence d'utilisation, nombre de commandes et nombre de commandes ayant posé un problème sur 12 mois, durée d'une visite,
  récence de la dernière commande). **B** (22 variables) : A, les 9 notes de la grille d'évaluation, la note du service client (question facultative, posée à ceux qui ont déjà contacté le service client)
  et un indicateur de recours au service client, qui vaut « oui » quand cette note est renseignée.
  **C** (33 variables) : B et les indicateurs de thèmes des commentaires gardés par la sélection (11 sur 24 candidats). Le scénario B est retenu : C a une MAE un peu plus petite, mais l'écart est non concluant
  (0,623 contre 0,646) et B est plus simple.
- **Encodage.** Pour les deux variables ordinales (zone de résidence et fréquence d'utilisation), deux méthodes d'encodage ont été comparées : l'encodage
  ordinal (valeurs numériques croissantes) et le one-hot (une colonne par modalité). Pour aucun des cinq modèles, le one-hot n'a apporté de meilleure
  performance ; les cinq écarts sont non concluants. L'encodage ordinal est donc retenu pour ces deux variables ordinales, sans que cela permette de conclure à l'équivalence des deux
  méthodes d'encodage. Les trois variables nominales (statut, abonnement et équipement) sont quant à elles encodées en one-hot.
- **Modèles.** Pour la note de satisfaction globale (1 à 5) : Ridge, LogisticAT (régression logistique ordinale) et forêt peu profonde.
  Pour le niveau de satisfaction (élevée ou faible à modérée) : régression logistique pondérée et forêt peu profonde pondérée.
  Chaque objectif a sa référence, un « modèle » sans variable explicative qui sert de point de comparaison : pour la note, il prédit toujours la médiane des notes
  de satisfaction globale des 350 observations d'apprentissage (4) ; pour le niveau, toujours la classe la plus fréquente de l'apprentissage (« élevée »).
- **Choix.** **LogisticAT** (scénario B, encodage ordinal pour les variables ordinales) est retenu pour la note. Aucun modèle de classification n'est retenu pour le niveau : les quatre configurations
  examinées présentent un signe de surapprentissage. Le niveau est donc déduit de la note prédite, avec le seuil de 4.
- **Explication.** La méthode SHAP (`PermutationExplainer`) attribue à chacune des 22 variables une contribution à la note prédite,
  par rapport à une valeur de référence de 4,18 (moyenne des notes prédites sur les 350 observations d'apprentissage).

### Données et protocole d'évaluation

| Étape | Choix |
| --- | --- |
| Données | questionnaire sur Amazon France, diffusé en ligne et par partage direct, participation volontaire : 501 observations collectées, 500 conservées après nettoyage |
| Découpage | 350 observations d'apprentissage (70 %) et 150 de test (30 %), tirées une seule fois (graine 42), avec un découpage stratifié sur la note de satisfaction globale (même répartition des notes dans les deux jeux) |
| Choix des modèles et des réglages | validation croisée répétée sur les 350 observations d'apprentissage : 10 plis stratifiés, 10 répétitions |
| Critères | MAE (erreur absolue moyenne, en points de note) pour la note de satisfaction globale ; exactitude équilibrée pour le niveau de satisfaction |
| Comparaison de deux configurations | le gain de l'une sur l'autre est comparé à une marge d'incertitude de deux erreurs-types du gain ; trois verdicts : meilleure, moins bonne, écart non concluant |
| Référence | pour la note, prédire toujours 4, la médiane des notes de satisfaction globale des 350 observations d'apprentissage ; pour le niveau, prédire toujours « élevée », la classe la plus fréquente de ces 350 observations |
| Évaluation finale | une seule fois, sur les 150 observations de test, pour le modèle retenu et sa référence |

**Pourquoi ces choix.**

- **Découpage stratifié.** Les notes de satisfaction globale 1 et 2 sont rares (23 et 31 observations sur 500). Un tirage au hasard simple aurait pu en laisser très peu dans l'un des deux jeux. Le découpage est donc stratifié sur la note de satisfaction globale : chaque note garde presque la même part en apprentissage et en test (16 observations avec la note de satisfaction globale 1 en apprentissage, 7 en test). Les plis de la validation croisée sont stratifiés de la même façon.
- **MAE pour la note de satisfaction globale.** Elle mesure l'écart moyen entre la note prédite et la note réelle, en points sur l'échelle de 1 à 5 : une MAE de 0,620 signifie 0,620 point d'écart en moyenne. Elle tient compte de l'ordre des notes (prédire 4 pour une note réelle de 5 est une erreur plus petite que prédire 1), ce que ne fait pas une exactitude simple, qui compte seulement les notes exactement retrouvées. La RMSE, qui pénalise davantage les grosses erreurs, la complète sur le jeu de test.
- **Exactitude équilibrée pour le niveau de satisfaction.** 73 % des observations ont une satisfaction élevée : prédire toujours « élevée » donnerait 73 % d'exactitude simple, mais 50 % d'exactitude équilibrée (moyenne des rappels des deux niveaux). L'exactitude équilibrée ne favorise donc pas la classe la plus fréquente.

Le jeu de test n'intervient qu'à la fin : `tests/test_isolement_du_test.py` vérifie qu'aucun ajustement ni aucun choix du notebook 06 ne s'en sert avant l'évaluation finale.

### Nettoyage, préparation et réglages

**Nettoyage (notebook 03).** Il retire le moins possible d'observations, car l'échantillon est petit. Le fichier CSV brut n'est jamais modifié, et le DataFrame de départ non plus : le nettoyage s'applique à une copie du DataFrame et chaque modification est notée dans un journal. Une observation est retirée (un doublon probable : garder les deux aurait pu placer une copie en apprentissage et l'autre en test). 25 valeurs contradictoires, réparties dans 16 observations, sont rendues manquantes : aucune valeur n'est corrigée ni inventée. Un élément personnel d'un commentaire libre est masqué. Les valeurs inhabituelles mais plausibles sont conservées. La part de satisfaction élevée est la même avant et après le nettoyage (73 %) : la variable à prédire n'est pas déformée.

**Préparation (notebook 05).** Le découpage en apprentissage et en test est fait avant toute transformation apprise : tout ce qui s'apprend sur les données (minimum et maximum, médianes, indicateurs de thèmes gardés) l'est sur l'apprentissage seul, puis appliqué tel quel au test. Les commentaires libres ne sont pas utilisés en texte brut : 24 indicateurs de thèmes sont candidats (12 thèmes repérés par mots-clés, chacun en points forts et en points faibles) et seuls ceux présents dans au moins 10 des 350 observations d'apprentissage sont gardés, soit 11 sur 24 ; cette sélection est refaite à chaque entraînement, sur ses seules données d'apprentissage. Quatre variables sont très asymétriques, avec quelques valeurs très grandes (nombre de commandes, durée des sessions, nombre de problèmes, récence de la dernière commande ; la durée d'une session a pour médiane 10 minutes et pour maximum 480). Ces valeurs sont plausibles et conservées : la transformation `log(1 + x)` les rapproche des autres sans les supprimer (le « + 1 » garde les valeurs égales à 0). Les variables numériques sont ensuite mises à l'échelle Min-Max, entre 0 et 1 : elles ont des unités différentes (années, minutes, jours, notes de 1 à 5), et les modèles avec pénalisation (Ridge, régressions logistiques) y sont sensibles. Sans le logarithme, les valeurs très grandes écraseraient les autres : la médiane de la durée des sessions serait ramenée à presque 0. La note du service client non renseignée reçoit 0 (hors de l'échelle de 1 à 5), et une variable indique si cette note existe.

**Choix des hyperparamètres (notebook 06).** Ils sont choisis par validation croisée sur l'apprentissage, jamais sur le test. Pour chaque modèle, une exploration d'une grille de valeurs (par exemple de 0,001 à 1000 pour la pénalité, de 1 à « sans limite » pour la profondeur des arbres) repère la plage de bonnes valeurs ; une valeur fixe est retenue (pénalité 1, profondeur 4, 100 arbres), puis comparée à des alternatives : d'autres valeurs fixes et le réglage automatique par `GridSearchCV` (3 plis internes). Une alternative n'est retenue que si son gain dépasse la marge d'incertitude ; sinon, l'écart est non concluant et la configuration qui demande le moins de calcul est gardée. Pour les cinq modèles, aucune alternative, `GridSearchCV` compris, n'est meilleure que la valeur fixe ; ces choix sont confirmés sur les scénarios A et C. Le nombre de plis (10, stratifiés) est choisi par la même règle de comparaison ; le nombre de répétitions (10) est le plus petit qui stabilise l'incertitude du critère.

**Contrôle de fuite d'information (notebook 06).** Pour vérifier que la MAE de 0,646 vient des variables et non d'une fuite dans la procédure d'évaluation, la note de satisfaction globale est réattribuée au hasard aux observations d'apprentissage, puis LogisticAT est évalué par la même validation croisée ; l'opération est répétée 100 fois. Sans lien entre les variables et la note, LogisticAT fait moins bien que la référence (MAE moyenne de 0,872 contre 0,829), et aucune des 100 permutations n'atteint 0,646.

### Performances du modèle retenu

| Indicateur | LogisticAT | Référence (toujours 4, médiane des notes de satisfaction globale de l'apprentissage) |
| --- | --- | --- |
| MAE sur le jeu de test (150 observations), en points de note | 0,620 | 0,840 |
| RMSE sur le jeu de test, en points de note | 0,906 | 1,120 |
| MAE en validation croisée (350 observations d'apprentissage) | 0,646 | 0,829 |
| Exactitude équilibrée du niveau déduit de la note (jeu de test) | 0,692 | 0,500 |

L'erreur-type de la MAE de test est de 0,054. L'écart avec la référence dépasse la marge d'incertitude calculée pour la comparer à LogisticAT : LogisticAT fait donc mieux que la référence.

**Validation croisée et jeu de test.** Les deux MAE ont des rôles différents. La validation croisée (350 observations d'apprentissage, 10 plis, 10 répétitions) sert à choisir le modèle, le scénario et les réglages : la MAE de 0,646 est la moyenne des répétitions. Le jeu de test (150 observations) n'intervient qu'une fois, à la fin, pour le seul modèle retenu et sa référence : sa MAE de 0,620 estime l'erreur sur des observations qui n'ont servi à aucun choix. Les deux valeurs ne portent pas sur les mêmes observations et ne se comparent pas à la décimale près.

Niveau de satisfaction déduit de la note prédite, sur le jeu de test :

| Niveau réel | Observations | Précision | Rappel | F1 |
| --- | --- | --- | --- | --- |
| Faible à modérée (notes 1 à 3) | 41 | 0,750 | 0,439 | 0,554 |
| Élevée (notes 4 et 5) | 109 | 0,817 | 0,945 | 0,877 |
| Moyenne macro | — | 0,784 | 0,692 | 0,715 |

**Lecture.** Le niveau « élevée » est très bien retrouvé (rappel de 0,945) ; le niveau « faible à modérée » l'est à moins de la moitié (rappel de 0,439).
Les notes 1 à 3 reposent sur 7, 10 et 24 observations de test : leurs indicateurs par note (F1 de 0,250 à 0,286) sont très incertains.

### Comparaison des modèles et des scénarios

Tous les modèles et scénarios évalués, en un seul tableau. Le critère est la MAE pour la note de satisfaction globale (plus elle est petite, meilleur est le modèle) et l'exactitude équilibrée pour le niveau de satisfaction (plus elle est grande, meilleur est le modèle). Le jeu de test n'est utilisé que pour le modèle retenu et sa référence.

| Objectif | Modèle | Scénario | Validation croisée (350 observations) | Surapprentissage : entraînement contre validation | Jeu de test (150 observations) | Décision |
| --- | --- | --- | --- | --- | --- | --- |
| Note de satisfaction globale | **LogisticAT** | **B** | **0,646** | pas de signe net (0,587 contre 0,646) | 0,620 | **Retenue** |
| Note de satisfaction globale | LogisticAT | A | 0,831 | — | — | Non retenue : moins bonne que la configuration retenue |
| Note de satisfaction globale | LogisticAT | C | 0,623 | — | — | Non retenue : écart non concluant avec B, qui est plus simple |
| Note de satisfaction globale | Ridge | B | 0,694 | — | — | Non retenue : moins bonne que la configuration retenue |
| Note de satisfaction globale | Forêt peu profonde | B | 0,715 | — | — | Non retenue : moins bonne que la configuration retenue |
| Note de satisfaction globale | Référence (toujours 4, médiane des notes de satisfaction globale de l'apprentissage) | — | 0,829 | — | 0,840 | Point de comparaison : moins bonne que la configuration retenue |
| Niveau de satisfaction | Régression logistique pondérée | C | 0,737 | signe de surapprentissage (0,806 contre 0,737) | — | Non retenue : surapprentissage |
| Niveau de satisfaction | Régression logistique pondérée | B | 0,691 | signe de surapprentissage (0,753 contre 0,691) | — | Non retenue : surapprentissage |
| Niveau de satisfaction | Régression logistique pondérée | A | 0,591 | — | — | Non retenue : moins bonne que C |
| Niveau de satisfaction | Forêt peu profonde pondérée | C | 0,700 | signe de surapprentissage (0,851 contre 0,700) | — | Non retenue : surapprentissage |
| Niveau de satisfaction | Forêt peu profonde pondérée | B | 0,677 | signe de surapprentissage (0,856 contre 0,677) | — | Non retenue : surapprentissage |
| Niveau de satisfaction | Référence (toujours « élevée », classe la plus fréquente de l'apprentissage) | — | 0,500 | — | — | Point de comparaison |
| Niveau de satisfaction | **Niveau déduit de la note prédite par LogisticAT** | **B** | **0,653** | — | **0,692** | **Retenu pour le niveau** |

**Verdicts**, les mêmes que dans le notebook 06 : « meilleure » ou « moins bonne » quand l'écart avec la configuration retenue dépasse la marge d'incertitude (deux erreurs-types du gain) ; « écart non concluant » sinon.

Note de satisfaction globale, scénario B (22 variables), MAE en validation croisée (plus elle est petite, meilleur est le modèle) :

| Modèle | MAE en validation croisée | Comparaison avec LogisticAT |
| --- | --- | --- |
| **LogisticAT** (retenu) | **0,646** | configuration retenue |
| Ridge | 0,694 | moins bon |
| Forêt peu profonde | 0,715 | moins bonne |
| Référence (toujours 4, médiane des notes de satisfaction globale de l'apprentissage) | 0,829 | moins bonne |

Niveau de satisfaction (élevée ou non), scénario B, exactitude équilibrée en validation croisée (plus elle est grande, meilleur est le modèle) :

| Modèle | Exactitude équilibrée | Comparaison avec la régression logistique pondérée |
| --- | --- | --- |
| Régression logistique pondérée | 0,691 | configuration de départ |
| Forêt peu profonde pondérée | 0,677 | écart non concluant |
| Référence (toujours « élevée », classe la plus fréquente de l'apprentissage) | 0,500 | moins bonne |

Les trois scénarios de variables, avec le modèle de chaque objectif :

| Scénario | Variables | MAE de LogisticAT (note) | Exactitude équilibrée de la régression logistique pondérée (niveau) |
| --- | --- | --- | --- |
| A : profil du répondant et usage d'Amazon | 11 | 0,831 | 0,591 |
| **B** : A, 9 notes de la grille d'évaluation, note du service client et recours ou non au service client | 22 | **0,646** (retenu) | 0,691 |
| C : B, indicateurs de thèmes gardés par la sélection (11 sur 24) | 33 | 0,623 (écart non concluant) | 0,737 |

**Lecture.** Le scénario A ne fait pas mieux que la référence, qui prédit toujours 4 (0,831 contre 0,829) : ajouter la grille d'évaluation et la note du service client (scénario B)
fait baisser la MAE à 0,646, au-delà de la marge d'incertitude. Les indicateurs de thèmes (scénario C) l'abaissent un peu plus (0,623), mais l'écart reste dans la marge d'incertitude : B est conservé. Pour le niveau,
C arrive en tête, mais les modèles de classification sont ensuite écartés par la vérification du surapprentissage.

### Vérification du surapprentissage

Pour chaque configuration candidate, le critère est calculé sur les plis d'entraînement, puis sur le pli laissé de côté (validation). Un signe de surapprentissage est relevé
quand l'écart entre les deux dépasse sa marge d'incertitude (deux erreurs-types du critère de validation) : c'est une convention de décision, fixée avant le calcul, pas un test statistique.

| Objectif | Modèle | Scénario | Critère | Entraînement | Validation | Lecture | Décision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Note | LogisticAT | B | MAE | 0,587 | 0,646 | pas de signe net | **retenue** |
| Niveau | Régression logistique pondérée | C | exactitude équilibrée | 0,806 | 0,737 | signe de surapprentissage | écartée |
| Niveau | Régression logistique pondérée | B | exactitude équilibrée | 0,753 | 0,691 | signe de surapprentissage | écartée |
| Niveau | Forêt peu profonde pondérée | C | exactitude équilibrée | 0,851 | 0,700 | signe de surapprentissage | écartée |
| Niveau | Forêt peu profonde pondérée | B | exactitude équilibrée | 0,856 | 0,677 | signe de surapprentissage | écartée |

**Lecture.** LogisticAT est le seul modèle retenu. Aucun modèle de classification ne l'est pour le niveau : le niveau est déduit de la note prédite.
Sur le jeu de test, la MAE (0,620) n'est pas moins bonne qu'en validation croisée (0,646) : l'écart de 0,026 est inférieur à l'erreur-type de la MAE de test (0,054),
et avec 150 observations il ne permet de conclure ni à un surapprentissage ni à son absence.

### Pourquoi LogisticAT

- **Meilleure MAE en validation croisée** parmi les trois modèles de la note (0,646 contre 0,694 pour Ridge et 0,715 pour la forêt peu profonde) : les deux écarts dépassent la marge d'incertitude.
- **Pas de signe net de surapprentissage** : 0,587 à l'entraînement contre 0,646 en validation.
- **Elle respecte l'ordre des notes** sans supposer que l'écart entre deux notes successives est constant, contrairement à Ridge qui traite la note comme une quantité numérique.
- **Elle donne une probabilité pour chacune des cinq notes**, affichée par l'application ; la note prédite en est la médiane (voir [Lire une prédiction](#lire-une-prédiction)).
- **Elle fait mieux que la référence sur le jeu de test** (MAE de 0,620 contre 0,840) : l'écart dépasse la marge d'incertitude.
- **Sa limite principale** : elle suppose que l'effet d'une variable est le même quelle que soit la note considérée.

**Limites.** Les variables et la note viennent du même questionnaire : les résultats décrivent des associations, pas une satisfaction future.
La grille de thèmes du scénario C a été construite après lecture de tous les commentaires, y compris ceux du jeu de test ; la comparaison de C avec B
peut donc être légèrement favorisée (C n'est retenu pour aucun modèle). Les autres limites sont détaillées dans [Limites et perspectives](#limites-et-perspectives).

### Figures

Six figures résument le projet ; chacune est suivie de sa lecture.

**1. Répartition de la satisfaction globale (500 observations).**

![Répartition de la note de satisfaction globale](reports/figures/repartition_satisfaction_globale.png)

Les notes élevées dominent : 40,8 % des observations ont la note 5 (204) et 32,2 % la note 4 (161), soit 73,0 % de satisfaction élevée. Les notes 1 et 2 sont rares
(23 et 31 observations) : les indicateurs par note sont donc très incertains pour les notes basses.

**2. Comparaison des modèles.**

![Comparaison des modèles : MAE de la note et exactitude équilibrée du niveau](reports/figures/comparaison_modeles.png)

À gauche, LogisticAT a la plus petite MAE en validation croisée (barre bleue, 0,646) ; sur le jeu de test (barre orange), elle est de 0,620 contre 0,840 pour la référence (qui prédit toujours 4, la médiane des notes de satisfaction globale de l'apprentissage).
À droite, les deux modèles de classification du niveau sont écartés pour surapprentissage : le niveau est déduit de la note prédite (exactitude équilibrée de 0,692 sur le jeu de test).

**3. Comparaison des scénarios de variables.**

![Comparaison des scénarios A, B et C](reports/figures/comparaison_scenarios.png)

Les barres pleines sont les configurations retenues, les barres vides les autres. Ajouter les indicateurs de thèmes (C) abaisse la MAE de 0,646 à 0,623, mais cet avantage reste sous la marge
d'incertitude : B est conservé. À droite, aucune configuration de classification n'est retenue.

**4. Matrice de confusion de LogisticAT sur le jeu de test (150 observations).**

![Matrice de confusion de LogisticAT sur le jeu de test](reports/figures/matrice_confusion_test.png)

Chaque ligne est une note réelle ; la couleur donne la part de cette note dans chaque note prédite. Les notes 4 et 5 sont les mieux retrouvées (25 observations sur 48 et 36 sur 61), avec des confusions entre elles :
25 observations de note 5 sont prédites 4 et 17 observations de note 4 sont prédites 5. Les notes 1 à 3 sont rarement retrouvées : 16 des 24 observations de note 3 sont prédites 4,
et seules 6 observations de test sont prédites 1 ou 2.

**5. Contributions SHAP des variables les plus importantes.**

![Contributions SHAP des variables les plus importantes](reports/figures/contributions_shap_globales.png)

Chaque point est une observation de test ; sa position donne la contribution de la variable à la note prédite (à droite, elle la fait monter), sa couleur la valeur de la variable
(plus foncée = plus haute). Deux variables dominent : la qualité du service rendu (importance de 0,235) et le nombre de problèmes (0,234), suivies de la note du service client (0,173) et de la sécurité perçue (0,164).
Une qualité élevée fait monter la note prédite, un nombre de problèmes élevé la fait baisser.

**6. Explication d'une prédiction individuelle.**

![Explication de la prédiction la plus basse du jeu de test](reports/figures/explication_prediction_individuelle.png)

Observation de test dont la note prédite est la plus basse (prédite 1, réelle 1). Les contributions des variables s'ajoutent à la valeur de référence (4,18) : ici, une qualité du service rendu de 2 (−0,78),
quatre problèmes (−0,64) et une sécurité perçue de 2 (−0,58) pèsent le plus.

Les autres figures de `reports/figures/` :

| Figure | Contenu |
| --- | --- |
| [`profil_des_repondants.png`](reports/figures/profil_des_repondants.png) | profil des 500 répondants : statut professionnel, zone de résidence, abonnement (notebook 04) |
| [`repartition_reponses_par_question.png`](reports/figures/repartition_reponses_par_question.png) | répartition des réponses de 1 à 5 pour chaque question de la grille (notebook 04) |
| [`correlation_variables_candidates.png`](reports/figures/correlation_variables_candidates.png) | corrélation de Spearman de chaque variable candidate avec la satisfaction globale (notebook 04) |
| [`probabilites_cinq_notes.png`](reports/figures/probabilites_cinq_notes.png) | probabilités des cinq notes pour un exemple (voir [Lire une prédiction](#lire-une-prédiction)) |
| [`chaine_de_traitement.png`](reports/figures/chaine_de_traitement.png) | schéma de la chaîne de traitement (voir [Chaîne de traitement](#chaîne-de-traitement)) |

Les figures issues des notebooks sont copiées telles quelles de leurs sorties ; `python reports/generer_figures.py` les remet à jour et retrace les trois figures de comparaison et de probabilités.

### Lire les notebooks sans code

Chaque notebook est aussi exporté en Markdown, sans son code, avec ses tableaux et ses figures. Les tableaux de performances (comparaison des modèles et des scénarios, jeu de test, surapprentissage, variables importantes) sont de plus réunis dans `reports/synthese/` : `synthese_resultats.md` à lire, `metriques.json` pour un autre programme et un fichier CSV par tableau dans `tableaux/` (script `scripts/generer_rapports.py`).

| Notebook | Version Markdown sans code |
| --- | --- |
| 01 – Collecte | [01_collecte.md](reports/notebooks_md/01_collecte.md) |
| 02 – Exploration initiale | [02_exploration_initiale.md](reports/notebooks_md/02_exploration_initiale.md) |
| 03 – Nettoyage | [03_nettoyage.md](reports/notebooks_md/03_nettoyage.md) |
| 04 – Analyse descriptive | [04_analyse_descriptive.md](reports/notebooks_md/04_analyse_descriptive.md) |
| 05 – Préparation ML | [05_preparation_ml.md](reports/notebooks_md/05_preparation_ml.md) |
| 06 – Modélisation et évaluation | [06_modelisation.md](reports/notebooks_md/06_modelisation.md) |
| 07 – Explicabilité des prédictions | [07_explicabilite.md](reports/notebooks_md/07_explicabilite.md) |

## Lancer l'application

Prérequis : Python 3.12 ou 3.13 ([python.org](https://www.python.org/downloads/) ; sous Windows, cocher « Add python.exe to PATH »
pendant l'installation) et une connexion Internet pour le premier lancement.

| Poste | Lancement |
| --- | --- |
| Windows | double-clic sur `app\lancer_app.bat` |
| macOS, Linux ou Windows (terminal) | `python app/lancer_app.py` (ou `python3 app/lancer_app.py`), depuis le dossier du projet |

Aucune autre manipulation n'est nécessaire :

- au **premier lancement**, le script crée l'environnement `.venv` et y installe les bibliothèques de `requirements.txt` (3 à 5 minutes) ;
- aux lancements suivants, l'application démarre en quelques secondes ;
- le navigateur s'ouvre sur l'application (par défaut http://localhost:8501) ; pour l'arrêter, fermer la fenêtre ou taper Ctrl+C.

Le fichier brut des réponses (`data/raw/soumissions_brutes.csv`, qui contient les commentaires libres des répondants) n'est **pas nécessaire** :
le modèle (`models/modele_note_satisfaction.joblib`) et la référence de l'explication (`models/reference_explication.joblib`) sont fournis dans le dépôt,
et l'application ne lit que ces deux fichiers.

## Utiliser l'application

1. Renseigner les quatre blocs du formulaire : profil, usage d'Amazon France, évaluation des aspects (notes de 1 à 5) et service client.
   La question sur la note du service client n'apparaît que si la case « J'ai déjà contacté le service client d'Amazon » est cochée.
2. Cliquer sur « Prédire ».
3. Lire le résultat : la note de satisfaction globale prédite, la distribution des probabilités de chaque note, puis les six principales contributions
   (SHAP) à l'écart entre la note prédite pour le profil saisi et la valeur de référence du modèle, avec le détail des 22 variables.

## Lire une prédiction

Le modèle calcule d'abord une probabilité pour chacune des cinq notes. La **note prédite** est la médiane de cette distribution : la première note dont la probabilité
cumulée atteint 50 %. Elle peut donc différer de la note la plus probable. (Ne pas la confondre avec la médiane des notes de l'apprentissage, qui sert seulement à la référence.)

Exemple (une observation d'apprentissage, figure `probabilites_cinq_notes.png`) :

| Note | Probabilité | Probabilité cumulée |
| --- | --- | --- |
| 1 | 1,6 % | 1,6 % |
| 2 | 3,1 % | 4,7 % |
| 3 | 12,9 % | 17,6 % |
| 4 | 39,1 % | 56,7 % |
| 5 | 43,3 % | 100,0 % |

La note 5 est la plus probable (43,3 %), mais la probabilité cumulée atteint 50 % à la note 4 (56,7 %) : la note prédite est **4**.

![Probabilités des cinq notes pour une observation](reports/figures/probabilites_cinq_notes.png)

La note prédite s'écarte en moyenne de 0,620 point de la note réelle sur le jeu de test (MAE). Cette moyenne ne garantit pas la même précision pour chaque prédiction :
les notes basses (1 à 3) sont moins nombreuses dans les données et moins bien retrouvées. Les commentaires libres du questionnaire ne sont pas utilisés par le modèle.

## Comprendre l'explication SHAP

SHAP répond à la question : pour cette observation, de combien chaque variable fait-elle monter ou baisser la note prédite, par rapport à une valeur de référence ?

- **Valeur de référence : 4,18.** C'est la moyenne des notes prédites par le modèle sur les 350 observations d'apprentissage, pas une moyenne des notes données par les utilisateurs.
- **Additivité.** Note prédite = valeur de référence + somme des contributions des 22 variables. Le notebook 07 le vérifie sur les 150 observations de test.
- **Sens.** Une contribution positive fait monter la note prédite, une contribution négative la fait baisser (figure 6 : barre bleue, barre orange). L'application montre les six plus fortes, avec le détail des 22 variables.
- **Importance.** L'importance d'une variable est la moyenne de ses contributions en valeur absolue, sur les 150 observations de test.
- **Estimation.** Les contributions sont estimées avec 20 permutations et une graine fixe : elles se reproduisent, et les six premières variables restent les mêmes avec une autre graine.

Une contribution décrit le comportement du modèle, pas une cause : améliorer une variable ne ferait pas forcément monter la satisfaction réelle d'un utilisateur.
Des variables qui se ressemblent (qualité du service rendu, sécurité perçue, fiabilité, disponibilité) peuvent se partager une contribution.

## Aperçu de l'application

Les trois captures ci-dessous montrent un même exemple de saisie (un utilisateur plutôt satisfait) : elles ne contiennent aucune donnée personnelle
ni aucun commentaire libre du questionnaire.

### Formulaire de saisie

![Formulaire de saisie](app/screenshots/formulaire.png)

### Résultat de la prédiction

![Résultat de la prédiction](app/screenshots/prediction.png)

### Explicabilité de la prédiction

![Explications SHAP](app/screenshots/explicabilite.png)

## Chaîne de traitement

![Chaîne de traitement : du questionnaire à l'application](reports/figures/chaine_de_traitement.png)

## Contenu du dépôt

| Dossier ou fichier | Rôle |
| --- | --- |
| `app/` | application Streamlit (`app.py`), lanceur (`lancer_app.py`, `lancer_app.bat`) et captures d'écran du README (`screenshots/`) |
| `notebooks/` | analyse, de `01_collecte` à `07_explicabilite` (à exécuter dans l'ordre) |
| `reports/` | `notebooks_md/` : les sept notebooks exportés en Markdown sans code (script `exporter_notebooks.py`) ; `figures/` : figures retenues et schéma de la chaîne de traitement (script `generer_figures.py`) ; `synthese/` : tableaux de performances (CSV), synthèse des résultats et `metriques.json`, générés par `scripts/generer_rapports.py` ; `livrables/` : réservé aux documents rendus (rapport, présentation) |
| `src/` | fonctions utilisées par les notebooks et par l'application (collecte, nettoyage, préparation, modélisation, explicabilité, saisie) ; les choix et les seuils sont dans `config.py` |
| `models/` | modèle retenu et référence de l'explication, enregistrés par les notebooks 06 et 07 |
| `questionnaire/` | questionnaire, dictionnaire des variables et script de création du formulaire |
| `data/` | `raw/soumissions_anonymisees.csv` : copie anonymisée des observations (le fichier brut reste local) ; `processed/` : fichiers produits par les notebooks (non versionnés) |
| `scripts/` | `verifier_projet.py` : vérification globale en une commande (versions, données, exports, lanceur, application, tests, types ; en option, mutations) ; `generer_rapports.py` : tableaux de performances et synthèse des résultats, lus dans les notebooks ; `bilan_collecte.py` : bilan et conditions de la collecte d'un fichier CSV |
| `tests/` | tests `pytest` (`test_*.py`), un fichier par module de `src/` plus la cohérence des résultats, l'isolement du jeu de test et la cohérence du dépôt ; `conftest.py` : réglages communs |
| `requirements.txt`, `requirements-dev.txt`, `pytest.ini`, `mypy.ini` | bibliothèques de l'application et des notebooks ; en plus `pytest`, `nbconvert`, `mypy` et `typeguard` ; configuration des tests et du contrôle des types |

## Rejouer les notebooks

Les notebooks 01 à 07 lisent `data/raw/soumissions_brutes.csv`, l'export Google Sheets du questionnaire. Ce fichier n'est pas versionné
(il contient les commentaires libres) ; seule la copie anonymisée `data/raw/soumissions_anonymisees.csv` est dans le dépôt.
Les résultats des notebooks sont enregistrés dans les fichiers `.ipynb` et se lisent directement sur GitHub, sans les exécuter
(ou dans `reports/notebooks_md/`, sans le code).

Pour les rejouer : ouvrir le dossier dans VS Code, choisir l'interpréteur `.venv` (créé par le lanceur ou par `pip install -r requirements.txt`) et exécuter les
notebooks dans l'ordre. Le notebook 07 prend une dizaine de minutes (calcul des contributions SHAP de 150 observations).

### Sans le fichier brut

La copie anonymisée suffit, à condition de la copier sous le nom attendu par les notebooks (la copie est ignorée par Git) :

| Poste | Commande, depuis le dossier du projet |
| --- | --- |
| Windows (PowerShell) | `Copy-Item data\raw\soumissions_anonymisees.csv data\raw\soumissions_brutes.csv` |
| macOS ou Linux | `cp data/raw/soumissions_anonymisees.csv data/raw/soumissions_brutes.csv` |

La copie anonymisée contient les mêmes 501 observations ; l'élément personnel d'un commentaire libre y est déjà remplacé par « [supprimé] ».
Rejouer les notebooks 01 à 05 avec cette copie ne change donc que deux résultats :

- notebooks 02 et 03 : 0 élément personnel détecté puis masqué (au lieu de 1) ;
- notebook 03 : 16 observations modifiées par le nettoyage (au lieu de 17).

Le reste est identique : 500 observations après nettoyage, 350 en apprentissage et 150 en test, et tous les résultats des notebooks 04 et 05.
Sur ces mêmes 150 observations de test, le modèle enregistré obtient la même MAE (0,620).

### Régénérer les fichiers Markdown et les figures

Après avoir rejoué des notebooks, les fichiers de `reports/notebooks_md/` et les figures de `reports/figures/` se régénèrent, et la synthèse de `reports/synthese/` s'écrit (les notebooks ne sont pas modifiés) :

```
pip install -r requirements-dev.txt
python reports/exporter_notebooks.py
python scripts/generer_rapports.py
python scripts/verifier_projet.py --rapide
```

`exporter_notebooks.py` exporte les sept notebooks en Markdown sans code. `generer_rapports.py` remet d'abord à jour les figures de `reports/figures/` (il appelle `generer_figures.py`, qui copie les figures venues des notebooks et retrace les trois autres, `comparaison_modeles.png`, `comparaison_scenarios.png` et `probabilites_cinq_notes.png`, à partir des tableaux du notebook 06 et du modèle enregistré), puis écrit dans `reports/synthese/` les tableaux de performances et la synthèse des résultats. Les nombres viennent des sorties enregistrées des notebooks et du modèle enregistré, sans réentraînement ni recopie à la main ; `--sans-figures` laisse les figures de côté, `--verifier` n'écrit rien et dit si tout est à jour. `verifier_projet.py` signale tout écart restant entre les notebooks, les exports, les figures, la synthèse et les nombres du README (voir [Vérifier le code](#vérifier-le-code)).

## Vérifier le code

Une seule commande lance tous les tests, depuis le dossier du projet, avec l'environnement `.venv` activé :

```
pip install -r requirements-dev.txt
pytest
```

`pytest` se termine avec un code de sortie différent de 0 dès qu'un test échoue (0 sinon), ce qui permet de l'utiliser dans un script ou une intégration continue.
Le bilan final indique le nombre de tests réussis, ignorés et échoués ; la suite complète dure environ trois minutes.

| Commande | Effet |
| --- | --- |
| `pytest` | tous les tests |
| `pytest -m "not slow"` | sans les tests longs (comparaisons de modèles, application Streamlit complète) : moins d'une minute |
| `pytest tests/test_modelisation.py` | les tests d'un seul fichier |
| `pytest -k surapprentissage` | les tests dont le nom contient « surapprentissage » |

| Fichier | Ce qu'il vérifie |
| --- | --- |
| `test_config.py` | cohérence de `src/config.py` et concordance avec le dictionnaire des variables |
| `test_collecte.py`, `test_exploration_initiale.py`, `test_nettoyage.py` | collecte, exploration initiale et nettoyage des observations |
| `test_analyse_descriptive.py`, `test_preparation_ml.py` | analyse descriptive, préparation et découpage des données |
| `test_modelisation.py`, `test_explicabilite.py` | modèles, validation croisée, surapprentissage, évaluation sur le test, explications SHAP |
| `test_app.py` | application Streamlit (saisie, résultat, explication) et lanceurs |
| `test_resultats.py` | exports Markdown à jour, figures identiques aux sorties des notebooks, nombres et liens du README, exemple de probabilités |
| `test_scripts.py` | scripts du dossier `scripts/` : bilan de la collecte, synthèse de `reports/synthese/` à jour, fonctions de `verifier_projet.py` |
| `test_isolement_du_test.py` | le jeu de test n'est utilisé qu'à l'évaluation finale |
| `test_depot.py` | fichiers attendus, dépendances déclarées, fichier brut non versionné, README à jour |

### Vérification globale

Une seule commande lance tous les contrôles du projet, y compris ceux qui ne sont pas des tests. Elle affiche OK ou ÉCHEC pour chaque étape, puis un verdict final (code de sortie 0 si tout réussit, 1 sinon) :

```
python scripts/verifier_projet.py
```

Les étapes, de la plus rapide à la plus lente : les versions de Python et des bibliothèques (celles de `requirements*.txt` et celles du modèle enregistré) ; les conditions de la collecte ; les exports Markdown, les figures et les nombres du README ; la synthèse de `reports/synthese/` ; le lanceur ; l'application Streamlit ; les tests rapides ; les types de `src/` (`mypy`) ; les tests longs. Rien n'est réentraîné et rien n'est écrit dans le projet.

| Commande | Effet |
| --- | --- |
| `python scripts/verifier_projet.py --rapide` | sans les tests longs |
| `python scripts/verifier_projet.py --typeguard` | ajoute le contrôle des types à l'exécution : chaque valeur passée ou renvoyée par `src/` doit avoir le type annoté |
| `python scripts/verifier_projet.py --mutations` | ajoute les tests de mutation : de petites erreurs (arrondi de la note prédite, seuil de satisfaction, stratification, correction du khi-deux…) sont introduites une à une dans une copie du projet, et les tests doivent les détecter ; une mutation « survivante » montre un test manquant |
| `python scripts/verifier_projet.py --seulement-mutations` | uniquement les tests de mutation |

Les tests qui lisent le fichier brut sont **ignorés** (ligne « SKIPPED » dans le bilan) quand `data/raw/soumissions_brutes.csv` est absent : ce n'est pas une erreur.
Avec la copie anonymisée placée sous ce nom (voir [Sans le fichier brut](#sans-le-fichier-brut)), ils sont lancés et réussissent aussi.

## Technologies et bibliothèques

| Besoin | Outil |
| --- | --- |
| Collecte | Google Forms et Google Sheets (questionnaire de 4 minutes environ) |
| Données | `pandas`, `numpy` |
| Modèles et validation croisée | `scikit-learn` (Ridge, régressions logistiques, forêts aléatoires, validation croisée), `mord` (LogisticAT, régression logistique ordinale) |
| Explicabilité | `shap` (`PermutationExplainer`) |
| Figures | `matplotlib` |
| Application | `streamlit` ; modèle et référence de l'explication enregistrés avec `joblib` |
| Notebooks | Jupyter (`ipykernel`) dans VS Code ; export Markdown avec `nbconvert` |
| Tests | `pytest` ; test intégré de Streamlit (`AppTest`) pour l'interface ; `mypy` pour les types de `src/` ; `typeguard` pour les types à l'exécution (à la demande) |
| Journal | module `logging` de la bibliothèque standard : suivi technique minimal dans `src/` (lecture du CSV, nettoyage, enregistrement du modèle, calcul SHAP), silencieux tant qu'il n'est pas activé |
| Langage | Python 3.12 |

## Limites et perspectives

### Limites

- **Échantillon.** Les 500 observations viennent d'un questionnaire diffusé par trois canaux : les réseaux sociaux, les groupes et communautés en ligne, et le partage direct auprès de personnes.
  La participation était volontaire et aucun tirage aléatoire des répondants n'a été fait : l'échantillon repose sur le volontariat. Les résultats décrivent cet échantillon,
  pas l'ensemble des utilisateurs d'Amazon France.
- **Associations, pas causes.** Les variables et la note viennent du même questionnaire, remplies au même moment : les modèles et les explications décrivent des associations, pas une satisfaction future ni des causes.
- **Un petit jeu de test.** 150 observations : l'erreur-type de la MAE de test est de 0,054. Les notes 1 à 3 y comptent 7, 10 et 24 observations, donc leurs indicateurs par note sont très incertains.
- **Le niveau « faible à modérée » est mal retrouvé** : rappel de 0,439 sur le jeu de test. Un modèle de classification du niveau n'a pas pu être retenu (surapprentissage) ; le niveau est déduit de la note prédite.
- **Précision moyenne, pas individuelle.** La MAE de 0,620 est une moyenne : elle ne garantit pas la même précision pour chaque prédiction.
- **Commentaires libres.** Le modèle final ne les utilise pas. La grille de thèmes du scénario C a été construite après lecture de tous les commentaires, y compris ceux du jeu de test : la comparaison de C avec B peut être légèrement favorisée.
- **Analyse descriptive avant le découpage.** Le notebook 04 décrit les 500 observations, jeu de test compris ; le découpage intervient au notebook 05, et aucun réglage de modèle n'utilise le jeu de test (`tests/test_isolement_du_test.py`).
- **Hypothèses de LogisticAT et d'encodage.** L'effet d'une variable est supposé constant d'une note à l'autre ; les variables ordinales (zone de résidence, fréquence d'utilisation) sont codées par des nombres croissants, ce qui suppose une progression régulière.
- **SHAP.** Les contributions sont estimées (20 permutations) ; la note prédite étant un entier, une contribution individuelle varie d'environ un dixième de point selon la graine. Les contributions de variables corrélées peuvent se répartir entre elles.

### Perspectives

- Collecter davantage d'observations, auprès de répondants plus variés que les volontaires touchés par ces trois canaux, pour agrandir le jeu de test et rendre les indicateurs des notes 1 à 3 plus fiables.
- Prévoir le découpage en apprentissage et test avant toute analyse, y compris descriptive.
- Disposer de mesures à deux dates (satisfaction, puis comportement ultérieur) pour étudier autre chose que des associations.
- Compléter les commentaires libres par une analyse de texte plus riche que les mots-clés, avec une grille de thèmes fixée sur l'apprentissage seul.
- Comparer d'autres modèles pour une note ordonnée et vérifier la stabilité des résultats sur un jeu de données plus grand.

## Versions

Le modèle a été enregistré avec Python 3.12.10, scikit-learn 1.9.1, mord 0.7, pandas 3.1.1 et numpy 2.5.4. `requirements.txt` garde les mêmes numéros de
version (principal.secondaire) ; l'application signale tout écart avec le modèle enregistré.
