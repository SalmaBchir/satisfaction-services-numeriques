# Synthèse des résultats

_Fichier généré par scripts/generer_rapports.py à partir des notebooks : ne pas le modifier à la main._ Les mêmes résultats, lisibles par un programme, sont dans `metriques.json` ; chaque tableau est aussi dans `tableaux/` (CSV).

## Collecte

- Observations lues dans le CSV : 501 (avant nettoyage), 26 colonnes ; taille minimale définie 100, taille cible souhaitée 200.
- Période de collecte : du 09/11/2026 au 22/11/2026 (14 jours).
- Abonnement « avec_abonnement » : 292 observations (58%) ; proportion minimale attendue 25%.
- Abonnement « sans_abonnement » : 209 observations (42%) ; proportion minimale attendue 25%.
- Non-étudiants : 363 observations (72%) ; proportion minimale attendue 30%.
- Conditions de la collecte : toutes respectées.

## Modèle retenu

- Modèle : LogisticAT, scénario B, encodage ordinal, 22 variables d'entrée.
- Observations : 350 pour l'apprentissage, 150 pour le test.
- Sur le jeu de test : MAE de 0,620 point de note de satisfaction globale (référence « médiane » : 0,840), RMSE de 0,906.
- Versions utilisées pour l'entraînement : python 3.12.10, scikit-learn 1.9.1, mord 0.7, pandas 3.1.1, numpy 2.5.4, joblib 1.6.0.

## Note de satisfaction globale : comparaison des modèles (scénario B, validation croisée sur 350 observations)

| Modèle | Encodage | MAE moyenne en validation croisée | Écart-type entre répétitions | Gain | Marge d'incertitude du gain | Verdict par rapport à la configuration retenue |
| --- | --- | --- | --- | --- | --- | --- |
| LogisticAT | ordinal | 0,646 | 0,010 | 0,00000 | — | Configuration retenue |
| Référence (médiane) | — | 0,829 | 0,000 | -0,18257 | 0,07970 | Moins bonne que la configuration retenue |
| Ridge | ordinal | 0,694 | 0,007 | -0,04829 | 0,03641 | Moins bonne que la configuration retenue |
| Forêt peu profonde | ordinal | 0,715 | 0,017 | -0,06914 | 0,05488 | Moins bonne que la configuration retenue |

## Niveau de satisfaction (élevée ou non) : comparaison des modèles (scénario B, validation croisée sur 350 observations)

| Modèle | Encodage | Exactitude équilibrée moyenne en validation croisée | Écart-type entre répétitions | Gain | Marge d'incertitude du gain | Verdict par rapport à la configuration retenue |
| --- | --- | --- | --- | --- | --- | --- |
| Régression logistique pondérée | ordinal | 0,691 | 0,012 | 0,00000 | — | Configuration retenue |
| Référence (classe majoritaire) | — | 0,500 | 0,000 | -0,19133 | 0,05261 | Moins bonne que la configuration retenue |
| Forêt peu profonde pondérée | ordinal | 0,677 | 0,019 | -0,01464 | 0,03316 | Écart non concluant par rapport à la configuration retenue |

## Note de satisfaction globale : comparaison des scénarios A, B et C (LogisticAT, validation croisée)

| Scénario | Variables avant sélection des indicateurs de thèmes | MAE moyenne en validation croisée | Écart-type entre répétitions | Gain | Marge d'incertitude du gain | Verdict par rapport à la configuration retenue |
| --- | --- | --- | --- | --- | --- | --- |
| B (A, grille et assistance) | 22 | 0,646 | 0,010 | 0,00000 | — | Configuration retenue |
| A (profil et usages) | 11 | 0,831 | 0,009 | -0,18514 | 0,07175 | Moins bonne que la configuration retenue |
| C (B, indicateurs de thèmes) | 46 | 0,623 | 0,012 | 0,02314 | 0,04323 | Écart non concluant par rapport à la configuration retenue |

## Niveau de satisfaction (élevée ou non) : comparaison des scénarios A, B et C (régression logistique pondérée, validation croisée)

| Scénario | Variables avant sélection des indicateurs de thèmes | Exactitude équilibrée moyenne en validation croisée | Écart-type entre répétitions | Gain | Marge d'incertitude du gain | Verdict par rapport à la configuration retenue |
| --- | --- | --- | --- | --- | --- | --- |
| C (B, indicateurs de thèmes) | 46 | 0,737 | 0,012 | 0,00000 | — | Configuration retenue |
| A (profil et usages) | 11 | 0,591 | 0,007 | -0,14659 | 0,06034 | Moins bonne que la configuration retenue |
| B (A, grille et assistance) | 22 | 0,691 | 0,012 | -0,04579 | 0,03993 | Moins bonne que la configuration retenue |

## Vérification du surapprentissage : entraînement contre validation

| Objectif de prédiction | Modèle | Scénario | Critère | Critère moyen sur l'entraînement | Critère moyen sur la validation | Écart (positif si l'entraînement est meilleur) | Marge d'incertitude de l'écart | Lecture | Décision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Note de satisfaction globale | LogisticAT | B | MAE | 0,587 | 0,646 | 0,05851 | 0,08023 | Pas de signe net de surapprentissage | Retenue |
| Satisfaction élevée ou non | Régression logistique pondérée | C | Exactitude équilibrée | 0,806 | 0,737 | 0,06913 | 0,05382 | Signe de surapprentissage | Écartée |
| Satisfaction élevée ou non | Régression logistique pondérée | B | Exactitude équilibrée | 0,753 | 0,691 | 0,06187 | 0,05633 | Signe de surapprentissage | Écartée |
| Satisfaction élevée ou non | Forêt peu profonde pondérée | C | Exactitude équilibrée | 0,851 | 0,700 | 0,15104 | 0,05606 | Signe de surapprentissage | Écartée |
| Satisfaction élevée ou non | Forêt peu profonde pondérée | B | Exactitude équilibrée | 0,856 | 0,677 | 0,17920 | 0,05707 | Signe de surapprentissage | Écartée |

## Note de satisfaction globale : erreur moyenne (MAE) du modèle retenu et de la référence, sur le jeu de test

| Modèle | MAE moyenne en validation croisée (350 observations) | MAE sur le jeu de test (150 observations) | Erreur-type de la MAE de test | Gain | Marge d'incertitude du gain | Verdict par rapport à la configuration retenue |
| --- | --- | --- | --- | --- | --- | --- |
| LogisticAT | 0,646 | 0,620 | 0,054 | 0,00000 | — | Configuration retenue |
| Référence (médiane) | 0,829 | 0,840 | 0,061 | -0,22000 | 0,12673 | Moins bonne que la configuration retenue |

## Note de satisfaction globale : RMSE sur le jeu de test

| Indicateur | LogisticAT | Référence (médiane) |
| --- | --- | --- |
| RMSE (en points de note) | 0,906 | 1,120 |

## Niveau de satisfaction déduit de la note prédite : exactitude équilibrée sur le jeu de test

| Note prédite par | Exactitude équilibrée moyenne en validation croisée (350 observations) | Exactitude équilibrée sur le jeu de test (150 observations) | Erreur-type de l'exactitude équilibrée de test |
| --- | --- | --- | --- |
| LogisticAT | 0,653 | 0,692 | 0,040 |
| Référence (médiane) | 0,500 | 0,500 | 0,000 |

## Précision, rappel et F1 pour chaque note de satisfaction globale réelle, sur le jeu de test

| Note de satisfaction globale réelle | Effectif | Précision | Rappel | F1 |
| --- | --- | --- | --- | --- |
| 1 | 7 | 1,000 | 0,143 | 0,250 |
| 2 | 10 | 0,400 | 0,200 | 0,267 |
| 3 | 24 | 0,333 | 0,250 | 0,286 |
| 4 | 48 | 0,347 | 0,521 | 0,417 |
| 5 | 61 | 0,667 | 0,590 | 0,626 |
| Moyenne macro | — | 0,549 | 0,341 | 0,369 |

## Précision, rappel et F1 pour chaque niveau de satisfaction réel, sur le jeu de test

| Niveau de satisfaction réel | Effectif | Précision | Rappel | F1 |
| --- | --- | --- | --- | --- |
| Faible à modérée | 41 | 0,750 | 0,439 | 0,554 |
| Élevée | 109 | 0,817 | 0,945 | 0,877 |
| Moyenne macro | — | 0,784 | 0,692 | 0,715 |

## Précision, rappel et F1 moyens pour chaque note de satisfaction globale réelle, en validation croisée

| Note de satisfaction globale réelle | Effectif | Précision moyenne | Rappel moyen | F1 moyen |
| --- | --- | --- | --- | --- |
| 1 | 16 | 0,483 | 0,088 | 0,147 |
| 2 | 21 | 0,493 | 0,143 | 0,221 |
| 3 | 57 | 0,287 | 0,253 | 0,269 |
| 4 | 113 | 0,385 | 0,560 | 0,456 |
| 5 | 143 | 0,676 | 0,598 | 0,635 |
| Moyenne macro | — | 0,465 | 0,328 | 0,345 |

## Précision, rappel et F1 moyens pour chaque niveau de satisfaction réel, en validation croisée

| Niveau de satisfaction réel | Effectif | Précision moyenne | Rappel moyen | F1 moyen |
| --- | --- | --- | --- | --- |
| Faible à modérée | 94 | 0,624 | 0,393 | 0,481 |
| Élevée | 256 | 0,804 | 0,912 | 0,855 |
| Moyenne macro | — | 0,714 | 0,653 | 0,668 |

## Modèle expliqué et observations utilisées

| Modèle | Scénario | Encodage | Variables d'entrée | Observations d'apprentissage | Observations de test | MAE sur les 150 observations de test |
| --- | --- | --- | --- | --- | --- | --- |
| LogisticAT | B | ordinal | 22 | 350 | 150 | 0,620 |

## Variables les plus importantes pour la note de satisfaction globale prédite (valeurs SHAP, jeu de test)

| Variable | Importance (150 observations de test) | Association observée avec la satisfaction globale (500 observations) |
| --- | --- | --- |
| Qualité du service rendu | 0,235 | corrélation positive modérée (rho = 0,49) |
| Nombre de problèmes | 0,234 | corrélation négative modérée (rho = -0,32) |
| Note du service client | 0,173 | corrélation positive modérée (rho = 0,43) |
| Sécurité perçue | 0,164 | corrélation positive modérée (rho = 0,40) |
| Présence d'une note du service client | 0,128 | écart de 5,2 points entre groupes |
| Disponibilité | 0,119 | corrélation positive modérée (rho = 0,37) |
| Statut professionnel | 0,093 | écart de 2,1 points entre groupes |
| Zone de résidence | 0,092 | corrélation négative faible (rho = -0,01) |
| Équipement numérique | 0,078 | écart de 1,8 point entre groupes |
| Durée d'une session | 0,070 | corrélation positive faible (rho = 0,06) |

## Figures

![Répartition de la note de satisfaction globale (500 observations)](../figures/repartition_satisfaction_globale.png)

![Comparaison des modèles, en validation croisée et sur le jeu de test](../figures/comparaison_modeles.png)

![Comparaison des scénarios A, B et C](../figures/comparaison_scenarios.png)

![Note de satisfaction globale prédite et réelle sur le jeu de test](../figures/matrice_confusion_test.png)

![Variables les plus importantes pour la note prédite](../figures/contributions_shap_globales.png)

## Sources

Empreinte du texte et des sorties de chaque notebook au moment de la génération (elle change dès qu'un résultat change).

| Notebook | Empreinte |
| --- | --- |
| 01_collecte.ipynb | 689d7b5d828c824c |
| 02_exploration_initiale.ipynb | 62545bc2d8e5bcb7 |
| 03_nettoyage.ipynb | c9ec1f1621e4b614 |
| 04_analyse_descriptive.ipynb | a0194b6ddbada8dc |
| 05_preparation_ml.ipynb | 62829a1711a0de8d |
| 06_modelisation.ipynb | 58cda76784428cd6 |
| 07_explicabilite.ipynb | 58f083efa039803b |

Pour tout régénérer après avoir rejoué des notebooks :

```
python rapports/exporter_notebooks.py
python scripts/generer_rapports.py
```
