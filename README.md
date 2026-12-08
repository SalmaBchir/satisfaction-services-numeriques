# Satisfaction des utilisateurs d'Amazon France : prédire et expliquer la note de satisfaction globale

Mini-projet 7 « Programmation avancée avec Python » (ISI/UVT), sujet 2.

 Objectif | Réalisation |
| --- | --- |
| Données | questionnaire sur Amazon France : 501 observations collectées, 500 conservées après nettoyage |
| Prédire | la note de satisfaction globale (de 1 à 5), avec un modèle de régression logistique ordinale (`LogisticAT`) |
| Expliquer | la contribution de chaque variable à chaque prédiction, avec la méthode SHAP |
| Utiliser | une application Streamlit : saisie d'un profil, note prédite et principales explications |
| Rapport | [rapport_mini_projet_7.pdf](rapports/livrables/rapport_mini_projet_7.pdf) : démarche, résultats et limites du projet |
| Présentation | [presentation_mini_projet_7.pptx](rapports/livrables/presentation_mini_projet_7.pptx) : diaporama de l'exposé oral (12 diapositives) |

## Sommaire

| Section | Contenu |
| --- | --- |
| [Résultats principaux](#résultats-principaux) | résultats en bref, protocole, nettoyage, préparation, modèles, comparaisons, surapprentissage, SHAP, figures |
| [Lancer l'application](#lancer-lapplication) | installation et démarrage |
| [Utiliser l'application](#utiliser-lapplication) | saisie et résultat |
| [Lire une prédiction](#lire-une-prédiction) | note prédite et probabilités des cinq notes |
| [Comprendre l'explication SHAP](#comprendre-lexplication-shap) | lecture des contributions |
| [Aperçu de l'application](#aperçu-de-lapplication) | captures d'écran |
| [Chaîne de traitement](#chaîne-de-traitement) | schéma du questionnaire à l'application |
| [Contenu du dépôt](#contenu-du-dépôt) | dossiers et fichiers |
| [Rejouer les notebooks](#rejouer-les-notebooks) | exécution, régénération des exports |
| [Vérifier le code](#vérifier-le-code) | tests et vérification globale |
| [Technologies et bibliothèques](#technologies-et-bibliothèques) | outils utilisés |
| [Limites et perspectives](#limites-et-perspectives) | limites des résultats, pistes |
| [Versions](#versions) | versions du modèle enregistré |

## Résultats principaux

| Élément | Résultat |
| --- | --- |
| Données | 501 observations collectées, 500 conservées ; 350 pour l'apprentissage (70 %), 150 pour le test (30 %) |
| Variables retenues | scénario B : 22 variables |
| Modèle retenu pour la note de satisfaction globale | LogisticAT (régression logistique ordinale) |
| Niveau de satisfaction (élevée ou faible à modérée) | déduit de la note prédite, avec le seuil de 4 : aucun modèle de classification n'est retenu (surapprentissage) |
| Explication | SHAP (`PermutationExplainer`), 22 variables, valeur de référence 4,18 |

| Indicateur | LogisticAT | Référence : toujours 4, la médiane des notes de satisfaction globale de l'apprentissage |
| --- | --- | --- |
| MAE sur le jeu de test (150 observations), en points de note | 0,620 | 0,840 |
| RMSE sur le jeu de test, en points de note | 0,906 | 1,120 |
| MAE en validation croisée (350 observations d'apprentissage) | 0,646 | 0,829 |
| Exactitude équilibrée du niveau déduit de la note (jeu de test) | 0,692 | 0,500 |

**Lecture.** LogisticAT fait mieux que la référence : l'écart dépasse la marge d'incertitude (deux erreurs-types du gain). L'erreur-type de la MAE de test est de 0,054.

### Données et protocole

| Étape | Choix |
| --- | --- |
| Données | questionnaire diffusé en ligne et par partage direct, participation volontaire |
| Découpage | 350 observations d'apprentissage et 150 de test, tirées une seule fois (graine 42), stratifiées sur la note de satisfaction globale |
| Raison de la stratification | les notes 1 et 2 sont rares (23 et 31 observations sur 500) : un tirage simple aurait pu en laisser très peu dans l'un des deux jeux. Chaque note garde presque la même part en apprentissage et en test (note 1 : 16 observations en apprentissage, 7 en test). Les plis de la validation croisée sont stratifiés de la même façon |
| Choix des modèles et des réglages | validation croisée répétée sur les 350 observations d'apprentissage : 10 plis, 10 répétitions |
| Comparaison de deux configurations | le gain de l'une sur l'autre est comparé à une marge d'incertitude de deux erreurs-types du gain ; trois verdicts : « meilleure », « moins bonne », « écart non concluant » |
| Référence | un « modèle » sans variable explicative, qui sert de point de comparaison. Pour la note, il prédit toujours 4, la médiane des notes de satisfaction globale des 350 observations d'apprentissage ; pour le niveau, toujours « élevée », la classe la plus fréquente de ces 350 observations |
| Évaluation finale | une seule fois, sur les 150 observations de test, pour le modèle retenu et sa référence ; `tests/test_isolement_du_test.py` vérifie qu'aucun ajustement ni aucun choix du notebook 06 ne s'en sert avant |

| Critère | Utilisé pour | Lecture |
| --- | --- | --- |
| MAE (erreur absolue moyenne) | note de satisfaction globale | écart moyen entre la note prédite et la note réelle, en points sur l'échelle de 1 à 5 : une MAE de 0,620 est un écart moyen de 0,620 point. Plus elle est petite, meilleur est le modèle. Elle tient compte de l'ordre des notes (prédire 4 pour une note réelle de 5 est moins grave que prédire 1), ce que ne fait pas une exactitude simple |
| RMSE | note de satisfaction globale, jeu de test | comme la MAE, mais elle pénalise davantage les grosses erreurs |
| Exactitude équilibrée | niveau de satisfaction | moyenne des rappels des deux niveaux. 73 % des observations ont une satisfaction élevée : prédire toujours « élevée » donne 73 % d'exactitude simple, mais 50 % d'exactitude équilibrée, qui ne favorise donc pas la classe la plus fréquente. Plus elle est grande, meilleur est le modèle |

### Nettoyage des données

Notebook 03. Il retire le moins possible d'observations, car l'échantillon est petit. Le fichier CSV brut n'est jamais modifié ; le nettoyage s'applique à une copie du DataFrame, et chaque modification est notée dans un journal.

| Situation | Traitement |
| --- | --- |
| Observation en double (doublon probable) | une observation retirée : garder les deux aurait pu placer une copie en apprentissage et l'autre en test |
| Valeurs contradictoires | 25 valeurs, réparties dans 16 observations, rendues manquantes ; aucune valeur n'est corrigée ni inventée |
| Élément personnel dans un commentaire libre | masqué |
| Valeurs inhabituelles mais plausibles | conservées |
| Part de satisfaction élevée | 73 % avant et après le nettoyage : la variable à prédire n'est pas déformée |

### Préparation des données

Notebook 05. Le découpage en apprentissage et en test précède toute transformation apprise : les médianes, les minimums et maximums et les indicateurs de thèmes gardés sont appris sur l'apprentissage seul, puis appliqués tels quels au test.

**Valeurs manquantes** (sur les 500 observations) :

| Variable | Valeurs manquantes | Remplacement |
| --- | --- | --- |
| Nombre de commandes sur 12 mois | 9 | médiane de l'apprentissage |
| Nombre de commandes ayant posé un problème sur 12 mois | 5 | médiane de l'apprentissage |
| Récence de la dernière commande | 11 | médiane de l'apprentissage |
| Note du service client (question facultative) | 301 | 0, valeur hors de l'échelle de 1 à 5 ; la variable `a_note_assistance` (1 si la note existe, 0 sinon) garde l'information |

**Transformations :**

| Variables | Traitement |
| --- | --- |
| Nombre de commandes, nombre de commandes ayant posé un problème, durée d'une visite, récence de la dernière commande | `log(1 + x)`, puis Min-Max. Ces quatre variables ont surtout des valeurs petites et quelques valeurs très grandes, plausibles et conservées (durée d'une visite : médiane de 10 minutes, maximum de 480). Le logarithme les rapproche des autres sans les supprimer ; le « + 1 » garde les valeurs égales à 0. Sans lui, la médiane de la durée d'une visite serait ramenée à presque 0 après la mise à l'échelle |
| Âge, aisance numérique, 9 notes de la grille d'évaluation, note du service client | Min-Max |
| Recours au service client (`a_note_assistance`) | gardée en 0 et 1 |
| Statut professionnel, abonnement, équipement numérique | one-hot (une colonne par modalité ; une seule colonne pour une variable à deux modalités) |
| Zone de résidence, fréquence d'utilisation | encodage ordinal (valeurs numériques croissantes), puis Min-Max |

Min-Max ramène chaque variable numérique entre 0 et 1, avec un minimum et un maximum appris sur l'apprentissage : les unités diffèrent (années, minutes, jours, notes de 1 à 5), et les modèles avec pénalisation (Ridge, régressions logistiques) y sont sensibles.

**Encodage des deux variables ordinales.** L'encodage ordinal et le one-hot ont été comparés. Pour aucun des cinq modèles, le one-hot n'a apporté de meilleure performance : les cinq écarts sont non concluants. L'encodage ordinal est donc retenu, sans que cela permette de conclure à l'équivalence des deux encodages.

**Commentaires libres.** Ils ne sont pas utilisés en texte brut, seulement sous forme d'indicateurs de thèmes :

| Élément | Valeur |
| --- | --- |
| Thèmes repérés par mots-clés | 12 |
| Indicateurs candidats | 24 (chaque thème en point fort et en point faible) |
| Règle de sélection | indicateur présent dans au moins 10 des 350 observations d'apprentissage |
| Indicateurs gardés | 11 sur 24 |
| Sélection | refaite à chaque entraînement, sur ses seules données d'apprentissage |
| Scénario concerné | C uniquement |

### Modèles, scénarios et réglages

| Scénario | Variables | Contenu |
| --- | --- | --- |
| A | 11 variables | **profil du répondant** (âge, statut professionnel, zone de résidence, aisance numérique, abonnement Amazon Prime) et **usage d'Amazon** (appareil le plus utilisé, fréquence d'utilisation, nombre de commandes sur 12 mois, nombre de commandes ayant posé un problème, durée d'une visite, récence de la dernière commande) |
| B | 22 variables | A, les 9 notes de la grille d'évaluation, la note du service client (question facultative, posée à ceux qui ont déjà contacté le service client) et le recours ou non au service client (« oui » quand cette note est renseignée) |
| C | 33 variables | B et les 11 indicateurs de thèmes des commentaires gardés (sur 24 candidats) |

| Objectif | Modèles évalués | Critère |
| --- | --- | --- |
| Note de satisfaction globale (1 à 5) | Ridge, LogisticAT, forêt peu profonde | MAE |
| Niveau de satisfaction (élevée ou faible à modérée) | régression logistique pondérée, forêt peu profonde pondérée | exactitude équilibrée |

Les modèles et les réglages sont comparés sur le scénario B (encodage ordinal) ; un contrôle sur les scénarios A et C vérifie que les conclusions tiennent. Réglages retenus :

| Réglage | Valeur retenue | Alternatives comparées |
| --- | --- | --- |
| Pénalité (Ridge, LogisticAT, régression logistique) | 1 | 0,1 et 10 |
| Profondeur maximale des arbres | 4 | 2, 6 et sans limite |
| Nombre d'arbres | 100 | 300 et 500 |
| Plis de la validation croisée | 10 | 3 et 5 |
| Répétitions de la validation croisée | 10 | 1, 3, 5, 20 et 30 |
| Réglage automatique `GridSearchCV` | écarté | 3 plis internes, grilles de 3 à 7 valeurs pour la pénalité et pour la profondeur |

Une alternative n'est retenue que si son gain dépasse la marge d'incertitude ; sinon l'écart est non concluant et la configuration qui demande le moins de calcul est gardée. Pour les cinq modèles, aucune alternative, `GridSearchCV` compris, n'est meilleure que la valeur fixe, ce que confirment les scénarios A et C. Le nombre de plis est choisi par la même règle ; le nombre de répétitions est le plus petit qui stabilise l'incertitude du critère (le hasard du découpage en plis y ajoute moins de 2 %).

### Comparaison des modèles et des scénarios

Verdicts : « meilleure » ou « moins bonne » quand l'écart avec la configuration retenue dépasse la marge d'incertitude (deux erreurs-types du gain) ; « écart non concluant » sinon.

**Note de satisfaction globale** : MAE en validation croisée (plus elle est petite, meilleur est le modèle).

| Modèle | Scénario | MAE en validation croisée | Verdict |
| --- | --- | --- | --- |
| **LogisticAT** | **B** | **0,646** | **retenue** |
| LogisticAT | A | 0,831 | moins bonne |
| LogisticAT | C | 0,623 | écart non concluant : gain de 0,02314 pour une marge de 0,04323 ; B, plus simple, est conservé |
| Ridge | B | 0,694 | moins bon |
| Forêt peu profonde | B | 0,715 | moins bonne |
| Référence : toujours 4, la médiane des notes de satisfaction globale de l'apprentissage | — | 0,829 | moins bonne |

Le scénario A ne fait pas mieux que la référence. Ajouter la grille d'évaluation et la note du service client (scénario B) fait baisser la MAE au-delà de la marge d'incertitude ; les indicateurs de thèmes (scénario C) ne la font pas baisser assez pour la dépasser.

**Niveau de satisfaction** : exactitude équilibrée (plus elle est grande, meilleur est le modèle). Un signe de surapprentissage est relevé quand l'écart entre l'entraînement et la validation dépasse sa marge d'incertitude (deux erreurs-types du critère de validation) : c'est une convention de décision, fixée avant le calcul, pas un test statistique.

| Modèle | Scénario | Validation croisée | Entraînement | Décision |
| --- | --- | --- | --- | --- |
| Régression logistique pondérée | A | 0,591 | — | moins bonne que C |
| Régression logistique pondérée | B | 0,691 | 0,753 | écartée : signe de surapprentissage |
| Régression logistique pondérée | C | 0,737 | 0,806 | écartée : signe de surapprentissage |
| Forêt peu profonde pondérée | B | 0,677 | 0,856 | écartée : signe de surapprentissage |
| Forêt peu profonde pondérée | C | 0,700 | 0,851 | écartée : signe de surapprentissage |
| Référence : toujours « élevée », la classe la plus fréquente de l'apprentissage | — | 0,500 | — | point de comparaison |
| **Niveau déduit de la note prédite par LogisticAT** | **B** | **0,653** | — | **retenu** |

Pour la note, LogisticAT (scénario B) a une MAE de 0,587 à l'entraînement contre 0,646 en validation : pas de signe net de surapprentissage.

### Pourquoi LogisticAT

| Raison | Constat |
| --- | --- |
| Meilleure MAE en validation croisée | parmi les trois modèles de la note ; les écarts avec Ridge et avec la forêt peu profonde dépassent la marge d'incertitude |
| Pas de signe net de surapprentissage | MAE d'entraînement proche de celle de validation |
| Respect de l'ordre des notes | sans supposer que l'écart entre deux notes successives est constant, contrairement à Ridge, qui traite la note comme une quantité numérique |
| Probabilité de chacune des cinq notes | affichée par l'application ; la note prédite en est la médiane (voir [Lire une prédiction](#lire-une-prédiction)) |
| Meilleure que la référence sur le jeu de test | l'écart dépasse la marge d'incertitude |
| Limite principale | elle suppose que l'effet d'une variable est le même quelle que soit la note considérée |

### Détail des performances du modèle retenu

| | Validation croisée | Jeu de test |
| --- | --- | --- |
| Observations | 350 d'apprentissage (10 plis, 10 répétitions) | 150 |
| Sert à | choisir le modèle, le scénario et les réglages | évaluer une seule fois le modèle retenu et sa référence |

Les deux MAE ne portent pas sur les mêmes observations : elles ne se comparent pas à la décimale près. Sur le jeu de test, la MAE (0,620) n'est pas moins bonne qu'en validation croisée (0,646) ; l'écart de 0,026 est inférieur à l'erreur-type de la MAE de test (0,054), et avec 150 observations il ne permet de conclure ni à un surapprentissage ni à son absence.

**Niveau de satisfaction déduit de la note prédite**, sur le jeu de test :

| Niveau réel | Observations | Précision | Rappel | F1 |
| --- | --- | --- | --- | --- |
| Faible à modérée (notes 1 à 3) | 41 | 0,750 | 0,439 | 0,554 |
| Élevée (notes 4 et 5) | 109 | 0,817 | 0,945 | 0,877 |
| Moyenne macro | — | 0,784 | 0,692 | 0,715 |

Le niveau « élevée » est très bien retrouvé (rappel de 0,945) ; le niveau « faible à modérée » l'est à moins de la moitié (rappel de 0,439).

**Contrôle de fuite d'information.** La note de satisfaction globale est réattribuée au hasard aux observations d'apprentissage, puis LogisticAT est évalué par la même validation croisée ; l'opération est répétée 100 fois. Si la MAE de 0,646 venait d'une fuite dans la procédure d'évaluation et non des variables, ces permutations l'atteindraient.

| Élément | Résultat |
| --- | --- |
| MAE moyenne après permutation | 0,872 (de 0,831 à 0,929), donc moins bonne que la référence (0,829) |
| Permutations atteignant une MAE de 0,646 ou moins | 0 sur 100 |
| Probabilité empirique | 0,0099, la plus petite valeur possible avec 100 permutations |

### Explicabilité avec SHAP

| Élément | Valeur |
| --- | --- |
| Méthode | SHAP, `PermutationExplainer` |
| Variables expliquées | les 22 variables du scénario B, sur les 150 observations de test |
| Valeur de référence | 4,18 : moyenne des notes prédites par le modèle sur les 350 observations d'apprentissage (et non moyenne des notes données par les utilisateurs) |
| Estimation | 20 permutations, graine 42 ; avec une autre graine, les 6 premières variables restent les mêmes |
| Additivité | valeur de référence + somme des 22 contributions = note prédite, vérifiée sur les 150 observations de test |
| Importance d'une variable | moyenne de ses contributions en valeur absolue, sur les 150 observations de test |

| Variable | Importance |
| --- | --- |
| Qualité du service rendu | 0,235 |
| Nombre de problèmes | 0,234 |
| Note du service client | 0,173 |
| Sécurité perçue | 0,164 |

### Figures

Six figures résument le projet ; chacune est suivie de sa lecture.

**1. Répartition de la satisfaction globale (500 observations).**

![Répartition de la note de satisfaction globale](rapports/figures/repartition_satisfaction_globale.png)

Les notes élevées dominent : 40,8 % des observations ont la note 5 (204) et 32,2 % la note 4 (161), soit 73,0 % de satisfaction élevée. Les notes 1 et 2 sont rares (23 et 31 observations).

**2. Comparaison des modèles.**

![Comparaison des modèles : MAE de la note et exactitude équilibrée du niveau](rapports/figures/comparaison_modeles.png)

Barres bleues pleines : validation croisée du modèle retenu ; barres bleues vides : autres modèles et références ; barres orange : jeu de test (modèle retenu et sa référence seulement). À droite, les modèles de classification du niveau sont écartés pour surapprentissage : le niveau est déduit de la note prédite.

**3. Comparaison des scénarios de variables.**

![Comparaison des scénarios A, B et C](rapports/figures/comparaison_scenarios.png)

Les barres pleines sont les configurations retenues, les barres vides les autres. L'avantage de C sur B reste sous la marge d'incertitude : B est conservé. À droite, aucune configuration de classification n'est retenue.

**4. Matrice de confusion de LogisticAT sur le jeu de test (150 observations).**

![Matrice de confusion de LogisticAT sur le jeu de test](rapports/figures/matrice_confusion_test.png)

Chaque ligne est une note réelle ; la couleur donne la part de cette note dans chaque note prédite. Les notes 4 et 5 sont les mieux retrouvées (25 observations sur 48 et 36 sur 61), avec des confusions entre elles : 25 observations de note 5 sont prédites 4 et 17 observations de note 4 sont prédites 5. Les notes 1 à 3 sont rarement retrouvées : 16 des 24 observations de note 3 sont prédites 4, et seules 6 observations de test sont prédites 1 ou 2.

**5. Contributions SHAP des variables les plus importantes.**

![Contributions SHAP des variables les plus importantes](rapports/figures/contributions_shap_globales.png)

Chaque point est une observation de test ; sa position donne la contribution de la variable à la note prédite (à droite, elle la fait monter), sa couleur la valeur de la variable (plus foncée = plus haute). Une qualité élevée fait monter la note prédite, un nombre de problèmes élevé la fait baisser.

**6. Explication d'une prédiction individuelle.**

![Explication de la prédiction la plus basse du jeu de test](rapports/figures/explication_prediction_individuelle.png)

Observation de test dont la note prédite est la plus basse (prédite 1, réelle 1). Les contributions s'ajoutent à la valeur de référence (4,18) : barres orange pour une contribution négative, barre bleue pour une contribution positive. Une qualité du service rendu de 2 (−0,78), quatre problèmes (−0,64) et une sécurité perçue de 2 (−0,58) pèsent le plus.

Les autres figures de `rapports/figures/` :

| Figure | Contenu |
| --- | --- |
| [`profil_des_repondants.png`](rapports/figures/profil_des_repondants.png) | profil des 500 répondants : statut professionnel, zone de résidence, abonnement (notebook 04) |
| [`repartition_reponses_par_question.png`](rapports/figures/repartition_reponses_par_question.png) | répartition des réponses de 1 à 5 pour chaque question de la grille (notebook 04) |
| [`correlation_variables_candidates.png`](rapports/figures/correlation_variables_candidates.png) | corrélation de Spearman de chaque variable candidate avec la satisfaction globale (notebook 04) |
| [`probabilites_cinq_notes.png`](rapports/figures/probabilites_cinq_notes.png) | probabilités des cinq notes pour un exemple (voir [Lire une prédiction](#lire-une-prédiction)) |
| [`chaine_de_traitement.png`](rapports/figures/chaine_de_traitement.png) | schéma de la chaîne de traitement (voir [Chaîne de traitement](#chaîne-de-traitement)) |

Les figures issues des notebooks sont copiées telles quelles de leurs sorties ; `python rapports/generer_figures.py` les remet à jour et retrace les trois figures de comparaison et de probabilités.

### Lire les notebooks sans code

Chaque notebook est aussi exporté en Markdown, sans son code, avec ses tableaux et ses figures. Les tableaux de performances (comparaison des modèles et des scénarios, jeu de test, surapprentissage, variables importantes) sont de plus réunis dans `rapports/synthese/` : `synthese_resultats.md` à lire, `metriques.json` pour un autre programme et un fichier CSV par tableau dans `tableaux/` (script `scripts/generer_rapports.py`).

| Notebook | Version Markdown sans code |
| --- | --- |
| 01 – Collecte | [01_collecte.md](rapports/notebooks_md/01_collecte.md) |
| 02 – Exploration initiale | [02_exploration_initiale.md](rapports/notebooks_md/02_exploration_initiale.md) |
| 03 – Nettoyage | [03_nettoyage.md](rapports/notebooks_md/03_nettoyage.md) |
| 04 – Analyse descriptive | [04_analyse_descriptive.md](rapports/notebooks_md/04_analyse_descriptive.md) |
| 05 – Préparation ML | [05_preparation_ml.md](rapports/notebooks_md/05_preparation_ml.md) |
| 06 – Modélisation et évaluation | [06_modelisation.md](rapports/notebooks_md/06_modelisation.md) |
| 07 – Explicabilité des prédictions | [07_explicabilite.md](rapports/notebooks_md/07_explicabilite.md) |

## Lancer l'application

Prérequis : Python 3.12 ou 3.13 ([python.org](https://www.python.org/downloads/) ; sous Windows, cocher « Add python.exe to PATH » pendant l'installation) et une connexion Internet pour le premier lancement.

| Poste | Lancement |
| --- | --- |
| Windows | double-clic sur `application\lancer_app.bat` |
| macOS, Linux ou Windows (terminal) | `python application/lancer_app.py` (ou `python3 application/lancer_app.py`), depuis le dossier du projet |

| Moment | Ce qui se passe |
| --- | --- |
| Premier lancement | le script crée l'environnement `.venv` et y installe les bibliothèques de `requirements.txt` (3 à 5 minutes) |
| Lancements suivants | l'application démarre en quelques secondes |
| Dans le navigateur | l'application s'ouvre sur http://localhost:8501 (par défaut) ; pour l'arrêter, fermer la fenêtre ou taper Ctrl+C |

Le fichier brut des réponses (`donnees/raw/soumissions_brutes.csv`, qui contient les commentaires libres des répondants) n'est **pas nécessaire** : le modèle (`modeles/modele_note_satisfaction.joblib`) et la référence de l'explication (`modeles/reference_explication.joblib`) sont fournis dans le dépôt, et l'application ne lit que ces deux fichiers.

## Utiliser l'application

| Étape | Action |
| --- | --- |
| 1 | renseigner les quatre blocs du formulaire : profil, usage d'Amazon France, évaluation des aspects (notes de 1 à 5) et service client. La question sur la note du service client n'apparaît que si la case « J'ai déjà contacté le service client d'Amazon » est cochée |
| 2 | cliquer sur « Prédire » |
| 3 | lire le résultat : la note de satisfaction globale prédite, la probabilité de chaque note, puis les six principales contributions (SHAP) à l'écart entre la note prédite et la valeur de référence du modèle, avec le détail des 22 variables |

## Lire une prédiction

Le modèle calcule d'abord une probabilité pour chacune des cinq notes. La **note prédite** est la médiane de cette distribution : la première note dont la probabilité cumulée atteint 50 %. Elle peut donc différer de la note la plus probable. (À ne pas confondre avec la médiane des notes de l'apprentissage, qui sert seulement à la référence.)

Exemple (une observation d'apprentissage, figure `probabilites_cinq_notes.png`) :

| Note | Probabilité | Probabilité cumulée |
| --- | --- | --- |
| 1 | 1,6 % | 1,6 % |
| 2 | 3,1 % | 4,7 % |
| 3 | 12,9 % | 17,6 % |
| 4 | 39,1 % | 56,7 % |
| 5 | 43,3 % | 100,0 % |

La note 5 est la plus probable (43,3 %), mais la probabilité cumulée atteint 50 % à la note 4 (56,7 %) : la note prédite est **4**.

![Probabilités des cinq notes pour une observation](rapports/figures/probabilites_cinq_notes.png)

La note prédite s'écarte en moyenne de 0,620 point de la note réelle sur le jeu de test (MAE), sans garantir la même précision pour chaque prédiction : les notes basses (1 à 3) sont moins nombreuses dans les données et moins bien retrouvées. Les commentaires libres du questionnaire ne sont pas utilisés par le modèle.

## Comprendre l'explication SHAP

SHAP répond à la question : pour cette observation, de combien chaque variable fait-elle monter ou baisser la note prédite, par rapport à la valeur de référence (4,18) ?

| Élément | Lecture |
| --- | --- |
| Contribution positive | la variable fait monter la note prédite (figure 6 : barre bleue) |
| Contribution négative | la variable fait baisser la note prédite (figure 6 : barres orange) |
| Total | note prédite = valeur de référence + somme des contributions des 22 variables |
| Dans l'application | les six plus fortes contributions, avec le détail des 22 variables |
| Cause ou non | une contribution décrit le comportement du modèle, pas une cause : améliorer une variable ne ferait pas forcément monter la satisfaction réelle d'un utilisateur |
| Variables proches | qualité du service rendu, sécurité perçue, fiabilité et disponibilité se ressemblent : elles peuvent se partager une contribution |

## Aperçu de l'application

Les trois captures ci-dessous montrent un même exemple de saisie (un utilisateur plutôt satisfait) : elles ne contiennent aucune donnée personnelle ni aucun commentaire libre du questionnaire.

### Formulaire de saisie

![Formulaire de saisie](application/screenshots/formulaire.png)

### Résultat de la prédiction

![Résultat de la prédiction](application/screenshots/prediction.png)

### Explicabilité de la prédiction

![Explications SHAP](application/screenshots/explicabilite.png)

## Chaîne de traitement

![Chaîne de traitement : du questionnaire à l'application](rapports/figures/chaine_de_traitement.png)

## Contenu du dépôt

| Dossier ou fichier | Rôle |
| --- | --- |
| `application/` | application Streamlit (`app.py`), lanceur (`lancer_app.py`, `lancer_app.bat`) et captures d'écran du README (`screenshots/`) |
| `notebooks/` | analyse, de `01_collecte` à `07_explicabilite` (à exécuter dans l'ordre) |
| `rapports/` | `notebooks_md/` : les sept notebooks exportés en Markdown sans code (script `exporter_notebooks.py`) ; `figures/` : figures retenues et schéma de la chaîne de traitement (script `generer_figures.py`) ; `synthese/` : tableaux de performances (CSV), synthèse des résultats et `metriques.json`, générés par `scripts/generer_rapports.py` ; `livrables/` : documents rendus, dont le rapport (`rapport_mini_projet_7.pdf`) et le diaporama de l'exposé (`presentation_mini_projet_7.pptx`) |
| `sources/` | fonctions utilisées par les notebooks et par l'application (collecte, nettoyage, préparation, modélisation, explicabilité, saisie) ; les choix et les seuils sont dans `config.py` |
| `modeles/` | modèle retenu et référence de l'explication, enregistrés par les notebooks 06 et 07 |
| `questionnaire/` | questionnaire, dictionnaire des variables et script de création du formulaire |
| `donnees/` | `raw/soumissions_anonymisees.csv` : copie anonymisée des observations (le fichier brut reste local) ; `processed/` : fichiers produits par les notebooks (non versionnés) |
| `scripts/` | `verifier_projet.py` : vérification globale en une commande ; `generer_rapports.py` : tableaux de performances et synthèse des résultats, lus dans les notebooks ; `bilan_collecte.py` : bilan et conditions de la collecte d'un fichier CSV |
| `tests/` | tests `pytest` (`test_*.py`), un fichier par module de `sources/` plus la cohérence des résultats, l'isolement du jeu de test et la cohérence du dépôt ; `conftest.py` : réglages communs |
| `requirements.txt`, `requirements-dev.txt`, `pytest.ini`, `mypy.ini` | bibliothèques de l'application et des notebooks ; en plus `pytest`, `nbconvert`, `mypy` et `typeguard` ; configuration des tests et du contrôle des types |
| `.github/workflows/` | `tests.yml` : vérification automatique sur GitHub (`mypy` et `pytest` à chaque push sur `main`) |

## Rejouer les notebooks

Les notebooks 01 à 07 lisent `donnees/raw/soumissions_brutes.csv`, l'export Google Sheets du questionnaire. Ce fichier n'est pas versionné (il contient les commentaires libres) ; seule la copie anonymisée `donnees/raw/soumissions_anonymisees.csv` est dans le dépôt. Les résultats des notebooks sont enregistrés dans les fichiers `.ipynb` et se lisent directement sur GitHub, sans les exécuter (ou dans `rapports/notebooks_md/`, sans le code).

Pour les rejouer : ouvrir le dossier dans VS Code, choisir l'interpréteur `.venv` (créé par le lanceur ou par `pip install -r requirements.txt`) et exécuter les notebooks dans l'ordre. Le notebook 07 est le plus long : environ 35 minutes sur le poste utilisé, pour deux calculs SHAP de 150 observations (1051 s chacun : l'un avec la graine 42, l'autre avec la graine 43 pour vérifier la stabilité).

### Sans le fichier brut

La copie anonymisée suffit, à condition de la copier sous le nom attendu par les notebooks (la copie est ignorée par Git) :

| Poste | Commande, depuis le dossier du projet |
| --- | --- |
| Windows (PowerShell) | `Copy-Item donnees\raw\soumissions_anonymisees.csv donnees\raw\soumissions_brutes.csv` |
| macOS ou Linux | `cp donnees/raw/soumissions_anonymisees.csv donnees/raw/soumissions_brutes.csv` |

La copie anonymisée contient les mêmes 501 observations ; l'élément personnel d'un commentaire libre y est déjà remplacé par « [supprimé] ». Rejouer les notebooks 01 à 05 avec cette copie ne change donc que deux résultats :

| Notebook | Avec le fichier brut | Avec la copie anonymisée |
| --- | --- | --- |
| 02 et 03 | 1 élément personnel détecté puis masqué | 0 |
| 03 | 17 observations modifiées par le nettoyage | 16 |

Le reste est identique : 500 observations après nettoyage, 350 en apprentissage et 150 en test, et tous les résultats des notebooks 04 et 05. Sur ces mêmes 150 observations de test, le modèle enregistré obtient la même MAE (0,620).

### Régénérer les fichiers Markdown et les figures

Après avoir rejoué des notebooks, les fichiers de `rapports/notebooks_md/` et les figures de `rapports/figures/` se régénèrent, et la synthèse de `rapports/synthese/` s'écrit (les notebooks ne sont pas modifiés) :

```
pip install -r requirements-dev.txt
python rapports/exporter_notebooks.py
python scripts/generer_rapports.py
python scripts/verifier_projet.py --rapide
```

| Commande | Effet |
| --- | --- |
| `python rapports/exporter_notebooks.py` | exporte les sept notebooks en Markdown sans code |
| `python scripts/generer_rapports.py` | remet à jour les figures de `rapports/figures/` (via `generer_figures.py`, qui copie les figures venues des notebooks et retrace `comparaison_modeles.png`, `comparaison_scenarios.png` et `probabilites_cinq_notes.png`), puis écrit dans `rapports/synthese/` les tableaux de performances et la synthèse des résultats |
| `python scripts/verifier_projet.py --rapide` | signale tout écart entre les notebooks, les exports, les figures, la synthèse et les nombres du README (voir [Vérifier le code](#vérifier-le-code)) |

Les nombres viennent des sorties enregistrées des notebooks et du modèle enregistré, sans réentraînement ni recopie à la main. Options de `generer_rapports.py` : `--sans-figures` laisse les figures de côté ; `--verifier` n'écrit rien et dit si tout est à jour.

## Vérifier le code

Une seule commande lance tous les tests, depuis le dossier du projet, avec l'environnement `.venv` activé :

```
pip install -r requirements-dev.txt
pytest
```

`pytest` se termine avec un code de sortie différent de 0 dès qu'un test échoue (0 sinon), ce qui permet de l'utiliser dans un script ou une intégration continue. Le bilan final indique le nombre de tests réussis, ignorés et échoués ; la suite complète dure environ trois minutes.

| Commande | Effet |
| --- | --- |
| `pytest` | tous les tests |
| `pytest -m "not slow"` | sans les tests longs (comparaisons de modèles, application Streamlit complète) : moins d'une minute |
| `pytest tests/test_modelisation.py` | les tests d'un seul fichier |
| `pytest -k surapprentissage` | les tests dont le nom contient « surapprentissage » |

| Fichier | Ce qu'il vérifie |
| --- | --- |
| `test_config.py` | cohérence de `sources/config.py` et concordance avec le dictionnaire des variables |
| `test_collecte.py`, `test_exploration_initiale.py`, `test_nettoyage.py` | collecte, exploration initiale et nettoyage des observations |
| `test_analyse_descriptive.py`, `test_preparation_ml.py` | analyse descriptive, préparation et découpage des données |
| `test_modelisation.py`, `test_explicabilite.py` | modèles, validation croisée, surapprentissage, évaluation sur le test, explications SHAP |
| `test_app.py` | application Streamlit (saisie, résultat, explication) et lanceurs |
| `test_resultats.py` | exports Markdown à jour, figures identiques aux sorties des notebooks, nombres et liens du README, exemple de probabilités |
| `test_scripts.py` | scripts du dossier `scripts/` : bilan de la collecte, synthèse de `rapports/synthese/` à jour, fonctions de `verifier_projet.py` |
| `test_isolement_du_test.py` | le jeu de test n'est utilisé qu'à l'évaluation finale |
| `test_depot.py` | fichiers attendus, dépendances déclarées, fichier brut non versionné, README à jour |

### Vérification automatique sur GitHub

À chaque push sur `main`, GitHub Actions (`.github/workflows/tests.yml`) installe les bibliothèques sur un poste vierge (Python 3.12), puis lance `mypy` et `pytest`. Le résultat se lit dans l'onglet [Actions](https://github.com/SalmaBchir/satisfaction-services-numeriques/actions) du dépôt : une coche verte signifie que tout passe. Le fichier brut n'est pas dans le dépôt : le workflow place la copie anonymisée sous son nom (voir [Sans le fichier brut](#sans-le-fichier-brut)), si bien que tous les tests sont lancés, aucun n'est ignoré.

### Vérification globale

Une seule commande lance tous les contrôles du projet, y compris ceux qui ne sont pas des tests. Elle affiche OK ou ÉCHEC pour chaque étape, puis un verdict final (code de sortie 0 si tout réussit, 1 sinon) :

```
python scripts/verifier_projet.py
```

Les étapes, de la plus rapide à la plus lente : les versions de Python et des bibliothèques (celles de `requirements*.txt` et celles du modèle enregistré) ; les conditions de la collecte ; les exports Markdown, les figures et les nombres du README ; la synthèse de `rapports/synthese/` ; le lanceur ; l'application Streamlit ; les tests rapides ; les types de `sources/` (`mypy`) ; les tests longs. Rien n'est réentraîné et rien n'est écrit dans le projet.

| Commande | Effet |
| --- | --- |
| `python scripts/verifier_projet.py --rapide` | sans les tests longs |
| `python scripts/verifier_projet.py --typeguard` | ajoute le contrôle des types à l'exécution : chaque valeur passée ou renvoyée par `sources/` doit avoir le type annoté |
| `python scripts/verifier_projet.py --mutations` | ajoute les tests de mutation : de petites erreurs (arrondi de la note prédite, seuil de satisfaction, stratification, correction du khi-deux…) sont introduites une à une dans une copie du projet, et les tests doivent les détecter ; une mutation « survivante » montre un test manquant |
| `python scripts/verifier_projet.py --seulement-mutations` | uniquement les tests de mutation |

Les tests qui lisent le fichier brut sont **ignorés** (ligne « SKIPPED » dans le bilan) quand `donnees/raw/soumissions_brutes.csv` est absent : ce n'est pas une erreur. Avec la copie anonymisée placée sous ce nom (voir [Sans le fichier brut](#sans-le-fichier-brut)), ils sont lancés et réussissent aussi.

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
| Tests | `pytest` ; test intégré de Streamlit (`AppTest`) pour l'interface ; `mypy` pour les types de `sources/` ; `typeguard` pour les types à l'exécution (à la demande) |
| Journal | module `logging` de la bibliothèque standard : suivi technique minimal dans `sources/` (lecture du CSV, nettoyage, enregistrement du modèle, calcul SHAP), silencieux tant qu'il n'est pas activé |
| Langage | Python 3.12 |

## Limites et perspectives

### Limites

| Limite | Conséquence |
| --- | --- |
| Échantillon | les 500 observations viennent d'un questionnaire diffusé par trois canaux (réseaux sociaux, groupes et communautés en ligne, partage direct), sur la base du volontariat, sans tirage aléatoire des répondants : les résultats décrivent cet échantillon, pas l'ensemble des utilisateurs d'Amazon France |
| Associations, pas causes | les variables et la note viennent du même questionnaire, remplies au même moment : les modèles et les explications décrivent des associations, pas une satisfaction future ni des causes |
| Petit jeu de test | 150 observations : l'erreur-type de la MAE de test est de 0,054. Les notes 1 à 3 n'y comptent que 7, 10 et 24 observations : leurs indicateurs par note (F1 de 0,250 à 0,286) sont très incertains |
| Niveau « faible à modérée » mal retrouvé | rappel de 0,439 sur le jeu de test ; aucun modèle de classification du niveau n'a pu être retenu (surapprentissage), le niveau est déduit de la note prédite |
| Commentaires libres | le modèle final ne les utilise pas. La grille de thèmes du scénario C a été construite après lecture de tous les commentaires, y compris ceux du jeu de test : la comparaison de C avec B peut être légèrement favorisée (C n'est retenu pour aucun modèle) |
| Analyse descriptive avant le découpage | le notebook 04 décrit les 500 observations, jeu de test compris ; le découpage intervient au notebook 05, et aucun réglage de modèle n'utilise le jeu de test (`tests/test_isolement_du_test.py`) |
| Hypothèses de LogisticAT et d'encodage | l'effet d'une variable est supposé constant d'une note à l'autre ; la zone de résidence et la fréquence d'utilisation sont codées par des nombres croissants, ce qui suppose une progression régulière |
| SHAP | les contributions sont estimées (20 permutations) ; la note prédite étant un entier, une contribution individuelle varie d'environ un dixième de point selon la graine. Les contributions de variables corrélées peuvent se répartir entre elles |

### Perspectives

| Piste | Apport |
| --- | --- |
| Collecter davantage d'observations, auprès de répondants plus variés que les volontaires touchés par ces trois canaux | un jeu de test plus grand et des indicateurs plus fiables pour les notes 1 à 3 |
| Prévoir le découpage en apprentissage et test avant toute analyse, y compris descriptive | un jeu de test totalement indépendant des choix exploratoires |
| Disposer de mesures à deux dates (satisfaction, puis comportement ultérieur) | étudier autre chose que des associations |
| Compléter les commentaires libres par une analyse de texte plus riche que les mots-clés, avec une grille de thèmes fixée sur l'apprentissage seul | exploiter les commentaires sans favoriser la comparaison des scénarios |
| Comparer d'autres modèles pour une note ordonnée | vérifier la stabilité des résultats sur un jeu de données plus grand |

## Versions

Le modèle a été enregistré avec Python 3.12.10, scikit-learn 1.9.1, mord 0.7, pandas 3.1.1, numpy 2.5.4 et joblib 1.6.0. Pour pandas, numpy, scikit-learn et mord, `requirements.txt` garde les mêmes numéros de version (principal.secondaire) ; l'application signale tout écart avec le modèle enregistré.
