# Satisfaction des utilisateurs d'Amazon France : prédire et expliquer la note de satisfaction globale

Mini-projet 7 « Programmation avancée avec Python » (ISI/UVT), sujet 2. À partir d'un questionnaire (500 observations), le projet décrit
la satisfaction des utilisateurs d'Amazon France, prédit la note de satisfaction globale (de 1 à 5) avec un modèle de régression
logistique ordinale (LogisticAT), puis explique chaque prédiction avec la méthode SHAP. Une application Streamlit permet de saisir un profil
et d'obtenir la note prédite et ses principales explications.

## Sommaire

- [Résultats principaux](#résultats-principaux) : données, performances, comparaison des modèles, surapprentissage, figures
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
- **Variables.** Trois scénarios sont comparés : A (profil et usages, 11 variables), B (A, grille d'évaluation et service client, 22 variables)
  et C (B, indicateurs de thèmes des commentaires, 46 variables avant sélection). Le scénario B est retenu : C n'améliore pas la MAE de façon établie
  (0,623 contre 0,646).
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
| Découpage | 350 observations d'apprentissage et 150 de test, tirées une seule fois (graine 42), avec la même répartition des notes dans les deux jeux |
| Choix des modèles et des réglages | validation croisée répétée sur les 350 observations d'apprentissage : 10 plis stratifiés, 10 répétitions |
| Critères | MAE (erreur absolue moyenne, en points de note) pour la note de satisfaction globale ; exactitude équilibrée pour le niveau de satisfaction |
| Comparaison de deux configurations | le gain de l'une sur l'autre est comparé à une marge d'incertitude de deux erreurs-types du gain ; trois verdicts : meilleure, moins bonne, écart non concluant |
| Référence | pour la note, prédire toujours la note 4 (médiane des notes de l'apprentissage) ; pour le niveau, prédire toujours « élevée » (classe la plus fréquente de l'apprentissage) |
| Évaluation finale | une seule fois, sur les 150 observations de test, pour le modèle retenu et sa référence |

Le jeu de test n'intervient qu'à la fin : `tests/test_isolement_du_test.py` vérifie qu'aucun ajustement ni aucun choix du notebook 06 ne s'en sert avant l'évaluation finale.

### Performances du modèle retenu

| Indicateur | LogisticAT | Référence (toujours la note 4) |
| --- | --- | --- |
| MAE sur le jeu de test (150 observations), en points de note | 0,620 | 0,840 |
| RMSE sur le jeu de test, en points de note | 0,906 | 1,120 |
| MAE en validation croisée (350 observations d'apprentissage) | 0,646 | 0,829 |
| Exactitude équilibrée du niveau déduit de la note (jeu de test) | 0,692 | 0,500 |

L'erreur-type de la MAE de test est de 0,054. L'écart avec la référence dépasse la marge d'incertitude calculée pour la comparer à LogisticAT :
l'amélioration est établie.

Niveau de satisfaction déduit de la note prédite, sur le jeu de test :

| Niveau réel | Observations | Précision | Rappel | F1 |
| --- | --- | --- | --- | --- |
| Faible à modérée (notes 1 à 3) | 41 | 0,750 | 0,439 | 0,554 |
| Élevée (notes 4 et 5) | 109 | 0,817 | 0,945 | 0,877 |
| Moyenne macro | — | 0,784 | 0,692 | 0,715 |

**Lecture.** Le niveau « élevée » est très bien retrouvé (rappel de 0,945) ; le niveau « faible à modérée » l'est à moins de la moitié (rappel de 0,439).
Les notes 1 à 3 reposent sur 7, 10 et 24 observations de test : leurs indicateurs par note (F1 de 0,250 à 0,286) sont très incertains.

### Comparaison des modèles et des scénarios

Note de satisfaction globale, scénario B (22 variables), MAE en validation croisée (plus elle est petite, meilleur est le modèle) :

| Modèle | MAE en validation croisée | Comparaison avec LogisticAT |
| --- | --- | --- |
| **LogisticAT** (retenu) | **0,646** | configuration retenue |
| Ridge | 0,694 | moins bon, écart établi |
| Forêt peu profonde | 0,715 | moins bonne, écart établi |
| Référence (toujours la note 4, médiane de l'apprentissage) | 0,829 | moins bonne, écart établi |

Niveau de satisfaction (élevée ou non), scénario B, exactitude équilibrée en validation croisée (plus elle est grande, meilleur est le modèle) :

| Modèle | Exactitude équilibrée | Comparaison avec la régression logistique pondérée |
| --- | --- | --- |
| Régression logistique pondérée | 0,691 | configuration de départ |
| Forêt peu profonde pondérée | 0,677 | écart non concluant |
| Référence (toujours « élevée », classe la plus fréquente) | 0,500 | moins bonne, écart établi |

Les trois scénarios de variables, avec le modèle de chaque objectif :

| Scénario | Variables | MAE de LogisticAT (note) | Exactitude équilibrée de la régression logistique pondérée (niveau) |
| --- | --- | --- | --- |
| A : profil et usages | 11 | 0,831 | 0,591 |
| **B** : A, grille d'évaluation et service client | 22 | **0,646** (retenu) | 0,691 |
| C : B, indicateurs de thèmes des commentaires | 46 avant sélection | 0,623 (avantage non établi) | 0,737 |

**Lecture.** Le scénario A ne fait pas mieux que la référence qui prédit toujours la note 4 (0,831 contre 0,829) : ajouter la grille d'évaluation et la note du service client (scénario B)
fait baisser la MAE de façon établie. Les indicateurs de thèmes (scénario C) ne l'abaissent pas de façon établie : B est conservé. Pour le niveau,
C arrive en tête, mais les modèles de classification sont ensuite écartés par la vérification du surapprentissage.

### Vérification du surapprentissage

Pour chaque configuration candidate, le critère est calculé sur les plis d'entraînement, puis sur le pli laissé de côté (validation). Un signe de surapprentissage est relevé
quand l'écart entre les deux dépasse sa marge d'incertitude (deux erreurs-types du critère de validation) : c'est une convention de décision, pas un test statistique.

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

La règle de lecture est fixée avant le calcul.

### Pourquoi LogisticAT

- **Meilleure MAE en validation croisée** parmi les trois modèles de la note (0,646 contre 0,694 pour Ridge et 0,715 pour la forêt peu profonde), avec un écart établi.
- **Pas de signe net de surapprentissage** : 0,587 à l'entraînement contre 0,646 en validation.
- **Elle respecte l'ordre des notes** sans supposer que l'écart entre deux notes successives est constant, contrairement à Ridge qui traite la note comme une quantité numérique.
- **Elle donne une probabilité pour chacune des cinq notes**, affichée par l'application ; la note prédite en est la médiane (voir [Lire une prédiction](#lire-une-prédiction)).
- **Elle améliore la référence sur le jeu de test** (MAE de 0,620 contre 0,840), avec un écart établi.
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

À gauche, LogisticAT a la plus petite MAE en validation croisée (barre bleue, 0,646) ; sur le jeu de test (barre orange), elle est de 0,620 contre 0,840 pour la référence (qui prédit toujours la note 4).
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
