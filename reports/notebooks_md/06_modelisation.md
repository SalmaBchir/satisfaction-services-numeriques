<!-- Export de 06_modelisation.ipynb sans le code. Empreinte du notebook : 52d66702a242540c. -->
# 06 – Modélisation et évaluation

**Service étudié :** Amazon France (site amazon.fr et application).

**Projet :** prédire et expliquer la satisfaction des utilisateurs.

## Objectif de ce notebook

Ce notebook fait suite à la préparation des données.

Choisir les réglages de la validation croisée et des modèles, puis comparer les modèles et évaluer celui qui est retenu.

Cinq modèles sont étudiés :

- Ridge, LogisticAT et une forêt peu profonde pour prédire la note de satisfaction globale ;
- une régression logistique pondérée et une forêt peu profonde pondérée pour prédire si la satisfaction est élevée ou non.

Chaque objectif de prédiction a aussi une référence sans variable explicative : la médiane pour la note de satisfaction globale, la classe majoritaire pour le niveau de satisfaction.

Les comparaisons des modèles et le choix de leurs réglages sont effectués sur les 350 soumissions d'apprentissage. Le jeu de test (150 soumissions) est réservé à l'évaluation finale. Une limite exploratoire subsiste toutefois pour les indicateurs de thèmes du scénario C : leur grille a été construite après lecture de tous les commentaires du jeu des données.

| Section | Contenu |
|:---:|---|
| 1 | Choisir les réglages de la validation croisée et des modèles |
| 2 | Comparer les modèles et évaluer le modèle retenu |

## 1. Choisir les réglages de la validation croisée et des modèles

Trois catégories de réglages sont examinées :
- **la méthode d'évaluation** : nombre de plis, stratification et nombre de répétitions de la validation croisée ;
- **les hyperparamètres des modèles** : pénalité, profondeur des arbres et nombre d'arbres ;
- **la méthode de réglage** : valeur fixe ou GridSearchCV, avec comparaison de plusieurs nombres de plis internes.

La méthode d'évaluation est choisie en premier, car elle est commune aux cinq modèles. Les hyperparamètres sont ensuite étudiés séparément pour chaque modèle. Chaque comparaison porte sur les configurations d'un même modèle.

### 1.1 Définir le protocole d'évaluation

**Validation croisée répétée.** Le jeu d'apprentissage comprend 350 lignes de données, réparties en plusieurs plis. À chaque tour, le modèle est entraîné sur tous les plis sauf un, puis évalué sur le pli mis de côté : chaque ligne est ainsi évaluée par un modèle qui ne l'a pas utilisée pour son apprentissage. Le découpage est renouvelé plusieurs fois ; chaque nouveau découpage constitue une répétition. Pour chaque répétition, le critère est calculé une seule fois, sur l'ensemble des 350 prédictions obtenues hors pli. Le critère moyen et l'écart-type entre répétitions sont calculés sur les critères des répétitions.

**Critères de sélection.** Ils sont définis à l'avance :
- **MAE (erreur absolue moyenne)** pour prédire la note de satisfaction globale (de 1 à 5) ;
- **Exactitude équilibrée** (moyenne des rappels des deux classes) pour prédire une satisfaction élevée ou non.

**Comparaison des alternatives.** Chaque alternative est comparée à la configuration retenue sur les mêmes soumissions et avec les mêmes répétitions (et, à nombre de plis et stratification identiques, avec les mêmes découpages en plis). Son **gain** est l'amélioration moyenne de l'alternative par rapport à la configuration retenue, orientée de la même façon pour les deux critères : le gain est positif quand l'alternative fait mieux (MAE plus petite, exactitude équilibrée plus grande) et négatif quand elle fait moins bien. Avec 350 soumissions, un gain peut être dû au hasard de l'échantillon ; il est donc comparé à une **marge d'incertitude** égale à deux erreurs-types du gain (`NB_ERREURS_TYPES_MARGE` = 2). Les trois verdicts possibles sont les suivants.

| Verdict | Règle de décision |
|---|---|
| Meilleure que la configuration retenue | Le gain dépasse la marge d'incertitude : l'alternative est retenue, même si elle demande plus de calcul. |
| Moins bonne que la configuration retenue | La perte dépasse la marge d'incertitude : l'alternative est écartée. |
| Écart non concluant par rapport à la configuration retenue | L'écart reste inférieur à la marge d'incertitude : on privilégie la configuration qui demande le moins de calcul. |

Un écart non concluant ne démontre pas que les deux configurations se valent. Pour le nombre de plis, c'est le nombre le plus élevé qui est retenu dans ce cas : chaque modèle est alors entraîné sur une plus grande proportion des données (90 % avec 10 plis, contre 67 % avec 3 plis), ce qui rapproche l'évaluation des conditions du modèle final, entraîné sur les 350 lignes. Les réglages sont comparés un par un, les autres restant à leur valeur déjà retenue, afin d'isoler l'effet de chacun.

L'erreur-type du gain est estimée par un calcul apparié : l'alternative et la configuration retenue sont comparées soumission par soumission (différence des erreurs absolues pour la MAE ; différence de réussite pour l'exactitude équilibrée, étudiée séparément dans chaque classe), puis ces différences sont moyennées par soumission sur les répétitions. La marge est une règle de décision fixée avant le calcul des comparaisons, et non un intervalle de confiance formel à 95 %. Les prédictions issues de la validation croisée ne sont pas indépendantes, car les modèles partagent des données d'entraînement : la marge reste donc une estimation indicative. Elle s'applique à chaque comparaison prise séparément et ne garantit aucune couverture globale. Augmenter le nombre de répétitions ne la réduit pas, car cela ne fournit pas de nouvelles lignes de données.

**Jeux d'apprentissage et de test.** Les comparaisons des modèles et le choix de leurs réglages sont effectués sur les 350 soumissions d'apprentissage. Le jeu de test (150 soumissions) est réservé à l'évaluation finale.

**Scénarios utilisés pour les essais.** Trois scénarios emboîtés : **A** (11 variables) regroupe le profil et les usages ; **B** (22 variables) ajoute à **A** les neuf critères de la grille d'évaluation, `a_note_assistance` et `note_assistance` ; **C** ajoute à **B** les indicateurs des thèmes de commentaires suffisamment fréquents. Les comparaisons sont principalement réalisées sur le scénario B, avec un encodage ordinal. Ce scénario intermédiaire évite de devoir régler séparément chaque scénario. Un contrôle complémentaire sur les scénarios A (encodage ordinal) et C (encodage one-hot) vérifie que les conclusions restent valables dans d'autres configurations. Les réglages retenus sont ensuite appliqués à tous les scénarios afin de garantir la comparabilité de leurs résultats.

**Modèles étudiés.** Le tableau présente les cinq modèles : l'objectif de prédiction de chacun, l'hyperparamètre réglé et le critère de choix. Les deux forêts ont aussi un nombre d'arbres à choisir.

    350 données d'apprentissage ; essais sur le scénario B (22 variables), encodage ordinal.



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Objectif de prédiction</th>
      <th>Modèle</th>
      <th>Hyperparamètre réglé</th>
      <th>Critère de choix</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Note de satisfaction globale</td>
      <td>Ridge</td>
      <td>Pénalité (alpha)</td>
      <td>MAE</td>
    </tr>
    <tr>
      <td>Note de satisfaction globale</td>
      <td>LogisticAT</td>
      <td>Pénalité (alpha)</td>
      <td>MAE</td>
    </tr>
    <tr>
      <td>Note de satisfaction globale</td>
      <td>Forêt peu profonde</td>
      <td>Profondeur des arbres</td>
      <td>MAE</td>
    </tr>
    <tr>
      <td>Satisfaction élevée ou non</td>
      <td>Régression logistique pondérée</td>
      <td>Inverse de la pénalité (C)</td>
      <td>exactitude équilibrée</td>
    </tr>
    <tr>
      <td>Satisfaction élevée ou non</td>
      <td>Forêt peu profonde pondérée</td>
      <td>Profondeur des arbres</td>
      <td>exactitude équilibrée</td>
    </tr>
  </tbody>
</table>


### 1.2 Choisir les réglages de la validation croisée

Pour que les résultats des cinq modèles restent comparables, la méthode d'évaluation est la même pour tous. Chaque réglage est examiné avec la règle de comparaison définie plus haut, modèle par modèle : un tableau par modèle.

Ces comparaisons sont réalisées avec les hyperparamètres déjà définis dans `config.py` (`PENALITE` = 1, `PROFONDEUR_FORET` = 4, `NB_ARBRES` = 100), dont le choix est justifié plus loin pour chaque modèle.

#### 1.2.1 Choisir le nombre de plis et leur stratification

Le nombre de plis détermine la proportion des lignes utilisée pour entraîner chaque modèle. Avec beaucoup de plis, chaque pli de validation contient moins de lignes, notamment parmi les notes de satisfaction globale les plus rares (1 et 2).

La **stratification** consiste à répartir les soumissions de chaque note de satisfaction globale (de 1 à 5) de manière aussi équilibrée que possible entre les plis, pour les deux objectifs de prédiction : la satisfaction élevée ou non se déduit de la note de satisfaction globale (`SEUIL_SATISFACTION` = 4). Le premier tableau illustre son effet en présentant, pour chaque pli de validation, le nombre de soumissions ayant une note de satisfaction globale de 1 et de 2, sur les 10 répétitions (`NB_REPETITIONS_VALIDATION` = 10).

Les tableaux suivants comparent, modèle par modèle, les configurations testées : nombre de plis (`ALTERNATIVES_PLIS_VALIDATION` = [3 ; 5 ; 10]) et présence ou absence de stratification. La configuration retenue est de 10 plis (`NB_PLIS_VALIDATION` = 10).

    Soumissions d'apprentissage avec la note de satisfaction globale 1 : 16 ; avec la note de satisfaction globale 2 : 21.



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Plis</th>
      <th>Stratifiés</th>
      <th>Effectif par pli avec la note de satisfaction globale 1</th>
      <th>Effectif par pli avec la note de satisfaction globale 2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>3</td>
      <td>oui</td>
      <td>5 à 6</td>
      <td>7 à 7</td>
    </tr>
    <tr>
      <td>3</td>
      <td>non</td>
      <td>2 à 9</td>
      <td>3 à 11</td>
    </tr>
    <tr>
      <td>5</td>
      <td>oui</td>
      <td>3 à 4</td>
      <td>4 à 5</td>
    </tr>
    <tr>
      <td>5</td>
      <td>non</td>
      <td>0 à 6</td>
      <td>0 à 8</td>
    </tr>
    <tr>
      <td>10</td>
      <td>oui</td>
      <td>1 à 2</td>
      <td>2 à 3</td>
    </tr>
    <tr>
      <td>10</td>
      <td>non</td>
      <td>0 à 4</td>
      <td>0 à 6</td>
    </tr>
  </tbody>
</table>


    Ridge : 4 alternatives calculées en 0,6 min.
    Ridge (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>10 plis stratifiés</td>
      <td>0,694</td>
      <td>0,007</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>5</td>
    </tr>
    <tr>
      <td>3 plis stratifiés</td>
      <td>0,709</td>
      <td>0,018</td>
      <td>-0,01429</td>
      <td>0,01530</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>20</td>
    </tr>
    <tr>
      <td>5 plis stratifiés</td>
      <td>0,705</td>
      <td>0,014</td>
      <td>-0,01086</td>
      <td>0,01014</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>3</td>
    </tr>
    <tr>
      <td>10 plis non stratifiés</td>
      <td>0,696</td>
      <td>0,016</td>
      <td>-0,00171</td>
      <td>0,01107</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>5</td>
    </tr>
  </tbody>
</table>


    LogisticAT : 4 alternatives calculées en 0,3 min.
    LogisticAT (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>10 plis stratifiés</td>
      <td>0,646</td>
      <td>0,010</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>7</td>
    </tr>
    <tr>
      <td>3 plis stratifiés</td>
      <td>0,663</td>
      <td>0,022</td>
      <td>-0,01686</td>
      <td>0,01723</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>3</td>
    </tr>
    <tr>
      <td>5 plis stratifiés</td>
      <td>0,649</td>
      <td>0,020</td>
      <td>-0,00257</td>
      <td>0,01134</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>10 plis non stratifiés</td>
      <td>0,651</td>
      <td>0,005</td>
      <td>-0,00514</td>
      <td>0,01126</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>7</td>
    </tr>
  </tbody>
</table>


    Forêt peu profonde : 4 alternatives calculées en 0,5 min.
    Forêt peu profonde (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>10 plis stratifiés</td>
      <td>0,715</td>
      <td>0,017</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>11</td>
    </tr>
    <tr>
      <td>3 plis stratifiés</td>
      <td>0,732</td>
      <td>0,028</td>
      <td>-0,01714</td>
      <td>0,01569</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>5 plis stratifiés</td>
      <td>0,718</td>
      <td>0,021</td>
      <td>-0,00286</td>
      <td>0,01124</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>6</td>
    </tr>
    <tr>
      <td>10 plis non stratifiés</td>
      <td>0,719</td>
      <td>0,012</td>
      <td>-0,00429</td>
      <td>0,01104</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>11</td>
    </tr>
  </tbody>
</table>


    Régression logistique pondérée : 4 alternatives calculées en 0,3 min.
    Régression logistique pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>10 plis stratifiés</td>
      <td>0,691</td>
      <td>0,012</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>6</td>
    </tr>
    <tr>
      <td>3 plis stratifiés</td>
      <td>0,678</td>
      <td>0,017</td>
      <td>-0,01296</td>
      <td>0,01596</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>3</td>
    </tr>
    <tr>
      <td>5 plis stratifiés</td>
      <td>0,688</td>
      <td>0,017</td>
      <td>-0,00372</td>
      <td>0,01098</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>10 plis non stratifiés</td>
      <td>0,691</td>
      <td>0,009</td>
      <td>-0,00051</td>
      <td>0,00846</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>6</td>
    </tr>
  </tbody>
</table>


    Forêt peu profonde pondérée : 4 alternatives calculées en 0,6 min.
    Forêt peu profonde pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>10 plis stratifiés</td>
      <td>0,677</td>
      <td>0,019</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>14</td>
    </tr>
    <tr>
      <td>3 plis stratifiés</td>
      <td>0,672</td>
      <td>0,015</td>
      <td>-0,00518</td>
      <td>0,01247</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>5</td>
    </tr>
    <tr>
      <td>5 plis stratifiés</td>
      <td>0,676</td>
      <td>0,016</td>
      <td>-0,00034</td>
      <td>0,01198</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>8</td>
    </tr>
    <tr>
      <td>10 plis non stratifiés</td>
      <td>0,681</td>
      <td>0,018</td>
      <td>0,00426</td>
      <td>0,00968</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>13</td>
    </tr>
  </tbody>
</table>


**Résultat.** Aucune des 15 alternatives n'est meilleure que la configuration retenue (10 plis stratifiés). Treize ont un écart non concluant et deux sont moins bonnes : 5 plis stratifiés pour Ridge (gain de −0,01086, marge de 0,01014) et 3 plis stratifiés pour la forêt qui prédit la note de satisfaction globale (gain de −0,01714, marge de 0,01569). Pour les cinq modèles, le critère s'améliore lorsque le nombre de plis augmente ; en cas d'écart non concluant, le nombre de plis le plus élevé est retenu : la configuration retenue est donc de **10 plis** (`NB_PLIS_VALIDATION` = 10).

La **stratification** est également retenue. Sans elle, les 5 comparaisons ont un écart non concluant (gains de −0,00514 à +0,00426, marges de 0,00846 à 0,01126), mais certains plis de validation ne contiennent aucune soumission ayant une note de satisfaction globale de 1 ou de 2. La stratification répartit mieux ces notes de satisfaction globale rares entre les plis, sans augmenter le temps de calcul.

#### 1.2.2 Choisir le nombre de répétitions

Une répétition consiste à refaire la validation croisée avec un nouveau découpage en plis. Multiplier les répétitions permet de réduire l'influence du hasard du découpage sur les résultats, mais ne réduit pas l'incertitude liée au nombre limité de soumissions (350).

La règle de sélection est définie avant les essais : retenir le plus petit nombre de répétitions pour lequel la contribution du hasard du découpage augmente de moins de 2 % l'incertitude totale, et ce pour tous les modèles (`SEUIL_HAUSSE_INCERTITUDE` = 0,02).

Le hasard du découpage sur la moyenne est estimé en divisant l'écart-type des résultats entre les répétitions par la racine carrée du nombre de répétitions. Il se compare à l'erreur-type du critère, due au nombre limité de lignes de données. Les deux sources d'incertitude sont supposées indépendantes (approximation) : leurs variances s'additionnent, et l'incertitude totale du critère vaut √(erreur-type² + hasard du découpage²). La hausse de cette incertitude totale, exprimée en pourcentage, s'écrit donc :

**hausse = 100 × (√(1 + (hasard du découpage ÷ erreur-type du critère)²) − 1)**

Les nombres de répétitions testés sont `[1, 3, 5, 10, 20, 30]` (`ALTERNATIVES_NB_REPETITIONS`). La valeur retenue est de **10 répétitions** (`NB_REPETITIONS_VALIDATION` = 10).

L'écart-type entre répétitions est estimé à partir de 30 répétitions, en conservant le nombre de plis retenu (10). Le premier tableau présente le critère moyen obtenu selon le nombre de répétitions, avec une colonne par modèle. Le second indique, en pourcentage, la hausse de l'incertitude totale imputable au hasard du découpage.

    Ridge : 30 répétitions calculées.
    LogisticAT : 30 répétitions calculées.
    Forêt peu profonde : 30 répétitions calculées.
    Régression logistique pondérée : 30 répétitions calculées.
    Forêt peu profonde pondérée : 30 répétitions calculées.
    Critère moyen des premières répétitions.



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Répétitions</th>
      <th>Ridge (MAE)</th>
      <th>LogisticAT (MAE)</th>
      <th>Forêt peu profonde (MAE)</th>
      <th>Régression logistique pondérée (exactitude équilibrée)</th>
      <th>Forêt peu profonde pondérée (exactitude équilibrée)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>0,694</td>
      <td>0,640</td>
      <td>0,706</td>
      <td>0,677</td>
      <td>0,686</td>
    </tr>
    <tr>
      <td>3</td>
      <td>0,697</td>
      <td>0,650</td>
      <td>0,718</td>
      <td>0,686</td>
      <td>0,675</td>
    </tr>
    <tr>
      <td>5</td>
      <td>0,696</td>
      <td>0,647</td>
      <td>0,715</td>
      <td>0,689</td>
      <td>0,678</td>
    </tr>
    <tr>
      <td>10</td>
      <td>0,694</td>
      <td>0,646</td>
      <td>0,715</td>
      <td>0,691</td>
      <td>0,677</td>
    </tr>
    <tr>
      <td>20</td>
      <td>0,691</td>
      <td>0,647</td>
      <td>0,713</td>
      <td>0,690</td>
      <td>0,678</td>
    </tr>
    <tr>
      <td>30</td>
      <td>0,692</td>
      <td>0,646</td>
      <td>0,712</td>
      <td>0,690</td>
      <td>0,677</td>
    </tr>
  </tbody>
</table>


    Hausse de l'incertitude totale due au hasard du découpage (%).



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Répétitions</th>
      <th>Ridge (MAE)</th>
      <th>LogisticAT (MAE)</th>
      <th>Forêt peu profonde (MAE)</th>
      <th>Régression logistique pondérée (exactitude équilibrée)</th>
      <th>Forêt peu profonde pondérée (exactitude équilibrée)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>3,9</td>
      <td>3,5</td>
      <td>9,1</td>
      <td>6,0</td>
      <td>11,6</td>
    </tr>
    <tr>
      <td>3</td>
      <td>1,3</td>
      <td>1,2</td>
      <td>3,1</td>
      <td>2,0</td>
      <td>4,0</td>
    </tr>
    <tr>
      <td>5</td>
      <td>0,8</td>
      <td>0,7</td>
      <td>1,9</td>
      <td>1,2</td>
      <td>2,4</td>
    </tr>
    <tr>
      <td>10</td>
      <td>0,4</td>
      <td>0,4</td>
      <td>0,9</td>
      <td>0,6</td>
      <td>1,2</td>
    </tr>
    <tr>
      <td>20</td>
      <td>0,2</td>
      <td>0,2</td>
      <td>0,5</td>
      <td>0,3</td>
      <td>0,6</td>
    </tr>
    <tr>
      <td>30</td>
      <td>0,1</td>
      <td>0,1</td>
      <td>0,3</td>
      <td>0,2</td>
      <td>0,4</td>
    </tr>
  </tbody>
</table>


    Plus petit nombre de répétitions sous 2 % pour tous les modèles : 10.


**Résultat.** Le plus petit nombre de répétitions qui maintient la hausse de l'incertitude sous le seuil de 2 % pour tous les modèles est **10** : avec 5 répétitions, cette hausse atteint encore 2,4 % pour la forêt pondérée, contre 1,2 % au plus avec 10 répétitions. Avec 10 répétitions, le critère moyen reste aussi très proche de celui obtenu avec 30 répétitions (écart de 0,003 au plus). Le nombre de répétitions retenu est donc de **10** (`NB_REPETITIONS_VALIDATION` = 10).

### 1.3 Choisir les réglages de chaque modèle

Les hyperparamètres sont choisis avec la méthode d'évaluation retenue : validation croisée stratifiée à 10 plis (`NB_PLIS_VALIDATION` = 10), répétée 10 fois (`NB_REPETITIONS_VALIDATION` = 10). Chaque modèle a sa propre sous-section, avec ses essais, ses résultats et sa décision. Les cinq sous-sections suivent les mêmes étapes, avec les mêmes fonctions de calcul : ces étapes sont expliquées une seule fois ci-dessous, et chaque sous-section présente surtout ses résultats et sa décision.

**Hyperparamètres.** Chaque modèle possède un hyperparamètre principal à régler : la pénalité pour les modèles linéaires et la profondeur pour les forêts. Les deux forêts font également l'objet d'une comparaison du nombre d'arbres, qui n'est pas réglé par GridSearchCV.
- La **pénalité** (Ridge, LogisticAT et régression logistique pondérée) limite l'amplitude des coefficients du modèle afin de réduire son ajustement excessif aux particularités des 350 lignes de données d'apprentissage. Pour Ridge et LogisticAT (`alpha`), plus la valeur est élevée, plus la pénalité est forte. Pour la régression logistique (`C`), qui représente l'inverse de la pénalité, c'est l'inverse : plus la valeur est élevée, plus la pénalité est faible.
- La **profondeur des arbres** (forêts peu profondes) limite la complexité des arbres. Des arbres trop profonds risquent de s'adapter aux particularités des données d'apprentissage, tandis que des arbres trop peu profonds peuvent ne pas saisir certaines relations présentes dans les données. La valeur « sans limite » autorise les arbres à se développer sans restriction de profondeur.

**Valeur fixe ou GridSearchCV.** Deux possibilités sont comparées : fixer la valeur de l'hyperparamètre à l'avance, ou la rechercher avec GridSearchCV. GridSearchCV teste une liste de valeurs et retient celle qui donne le meilleur résultat lors d'une validation croisée interne, réalisée uniquement sur les données disponibles à chaque entraînement. Une recherche exhaustive est ici préférable à une recherche aléatoire, car il n'y a qu'un hyperparamètre à régler et un nombre limité de valeurs candidates. GridSearchCV entraîne plusieurs modèles pour chaque valeur candidate et chaque pli interne : il demande donc beaucoup plus de calcul qu'une valeur fixe (voir la colonne « Durée (s) » des tableaux de comparaison) et n'est retenu que si son amélioration est suffisante. Le nombre de plis internes est fixé à trois pour les expérimentations utilisant GridSearchCV. Ce réglage ne concerne pas les modèles finaux, qui utilisent des valeurs fixes.

**Valeurs et grilles testées.** Les tableaux suivants présentent les valeurs fixes et les grilles de GridSearchCV (définies dans `config.py`), communes aux modèles d'un même type d'hyperparamètre. La grille étendue de 7 valeurs sert à l'exploration ; la plus petite grille sert à comparer les nombres de plis internes et à contrôler le choix sur les scénarios A et C.

| Valeurs fixes | Pénalité | Profondeur des arbres |
|---|---|---|
| Valeur retenue au départ | `PENALITE` = 1 | `PROFONDEUR_FORET` = 4 |
| Valeurs comparées | `ALTERNATIVES_PENALITE` = [0,1 ; 1 ; 10] | `ALTERNATIVES_PROFONDEUR` = [2 ; 4 ; 6 ; sans limite] |

| Grilles de GridSearchCV | Pénalité | Profondeur des arbres |
|---|---|---|
| Grille de 3 valeurs (la plus petite) | 0,1 ; 1 ; 10 | 2 ; 4 ; 6 |
| Grille de 5 valeurs | 0,1 ; 0,3 ; 1 ; 3 ; 10 | 2 ; 3 ; 4 ; 5 ; 6 |
| Autre grille de 5 valeurs | 0,01 ; 0,1 ; 1 ; 10 ; 100 | — |
| Grille de 7 valeurs (la plus étendue) | 0,001 ; 0,01 ; 0,1 ; 1 ; 10 ; 100 ; 1000 | 1 ; 2 ; 3 ; 4 ; 6 ; 8 ; sans limite |

**Étapes de chaque sous-section.**
1. **Explorer les valeurs candidates.** La grille étendue de 7 valeurs est évaluée par GridSearchCV avec 3 plis internes (`NB_PLIS_REGLAGE` = 3), sur les 350 soumissions d'apprentissage. Ces essais repèrent seulement les plages de valeurs prometteuses : les mêmes données servent à comparer les valeurs et à les choisir, de sorte que ces résultats ne mesurent pas la performance du modèle.
2. **Comparer des valeurs fixes et un réglage par GridSearchCV.** La valeur fixe retenue au départ est comparée aux autres valeurs fixes et aux réglages par GridSearchCV sur des grilles de plus en plus larges.
3. **Choisir le nombre de plis internes de GridSearchCV.** Les valeurs testées sont 3, 5 et 10 (`ALTERNATIVES_PLIS_REGLAGE` = [3 ; 5 ; 10]), sur la plus petite grille de chaque hyperparamètre ; la valeur retenue est de 3 plis internes (`NB_PLIS_REGLAGE` = 3). Les plis internes sont stratifiés sur la cible du modèle, afin de répartir au mieux ses catégories entre les plis : les cinq notes de satisfaction globale pour les modèles de la note, et les deux classes de satisfaction (élevée ou non) pour les modèles de la satisfaction élevée ou non. Les plis externes sont stratifiés sur les cinq notes de satisfaction globale, pour les deux objectifs de prédiction.
4. **Vérifier la stabilité du choix sur deux autres configurations.** Les essais précédents sont réalisés sur le scénario B (encodage ordinal). La valeur fixe est donc comparée au réglage par GridSearchCV sur la plus petite grille avec le scénario A (11 variables, encodage ordinal) et avec le scénario C (22 variables du scénario B et 24 indicateurs de thèmes candidats, soit 46 variables, les indicateurs trop rares étant écartés à chaque entraînement ; encodage one-hot). Ce contrôle porte à la fois sur les variables et sur l'encodage ; il ne constitue pas un nouveau choix des hyperparamètres pour chaque scénario.
5. **Choisir le nombre d'arbres (forêts seulement).** Les valeurs testées sont 100, 300 et 500 (`ALTERNATIVES_NB_ARBRES` = [100 ; 300 ; 500]) ; la valeur retenue est de 100 arbres (`NB_ARBRES` = 100).

Chaque étape est suivie des résultats du modèle étudié et de la décision correspondante. La sous-section se termine par les réglages retenus pour ce modèle.

#### 1.3.1 Choisir les réglages de Ridge

Ridge prédit la note de satisfaction globale ; son critère de choix est la MAE. Son hyperparamètre est la pénalité (`alpha`).

**Explorer les valeurs candidates.** Le tableau donne la MAE pour chacune des 7 valeurs de la grille étendue.

    Ridge (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Pénalité (alpha)</th>
      <th>MAE</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>0,001</td>
      <td>0,703</td>
    </tr>
    <tr>
      <td>0,01</td>
      <td>0,703</td>
    </tr>
    <tr>
      <td>0,1</td>
      <td>0,706</td>
    </tr>
    <tr>
      <td>1</td>
      <td>0,715</td>
    </tr>
    <tr>
      <td>10</td>
      <td>0,720</td>
    </tr>
    <tr>
      <td>100</td>
      <td>0,820</td>
    </tr>
    <tr>
      <td>1000</td>
      <td>0,829</td>
    </tr>
  </tbody>
</table>


**Résultat.** De 0,001 à 10, la MAE varie peu (de 0,703 à 0,720) ; à partir de 100, elle se dégrade nettement (0,820 pour 100 et 0,829 pour 1000), car la pénalisation est alors si forte que le modèle exploite très peu les variables. La valeur 1 (MAE de 0,715) se situe dans la plage où la MAE varie peu, sans donner la plus petite MAE de la grille (0,703). La comparaison suivante applique la règle de décision, à partir de la valeur fixe 1 (`PENALITE` = 1).

**Comparer des valeurs fixes et un réglage par GridSearchCV.** Le tableau compare la valeur fixe 1 (`PENALITE` = 1) aux autres valeurs fixes (0,1 et 10) et aux quatre réglages par GridSearchCV.

    Ridge : 7 alternatives calculées en 6,7 min.
    Ridge (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe 1</td>
      <td>0,694</td>
      <td>0,007</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>6</td>
    </tr>
    <tr>
      <td>valeur fixe 0,1</td>
      <td>0,695</td>
      <td>0,009</td>
      <td>-0,00086</td>
      <td>0,00684</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>6</td>
    </tr>
    <tr>
      <td>valeur fixe 10</td>
      <td>0,708</td>
      <td>0,014</td>
      <td>-0,01400</td>
      <td>0,03185</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>6</td>
    </tr>
    <tr>
      <td>réglage, 3 valeurs : 0,1 ; 1 ; 10</td>
      <td>0,701</td>
      <td>0,007</td>
      <td>-0,00629</td>
      <td>0,00815</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>49</td>
    </tr>
    <tr>
      <td>réglage, 5 valeurs : 0,1 ; 0,3 ; 1 ; 3 ; 10</td>
      <td>0,695</td>
      <td>0,008</td>
      <td>-0,00029</td>
      <td>0,00655</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>99</td>
    </tr>
    <tr>
      <td>réglage, 5 valeurs : 0,01 ; 0,1 ; 1 ; 10 ; 100</td>
      <td>0,703</td>
      <td>0,006</td>
      <td>-0,00829</td>
      <td>0,00810</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>101</td>
    </tr>
    <tr>
      <td>réglage, 7 valeurs : 0,001 ; 0,01 ; 0,1 ; 1 ; 10 ; 100 ; 1000</td>
      <td>0,703</td>
      <td>0,006</td>
      <td>-0,00829</td>
      <td>0,00810</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>134</td>
    </tr>
  </tbody>
</table>


**Résultat.** Aucune des 6 alternatives n'est meilleure que la valeur fixe 1. Quatre ont un écart non concluant et deux sont moins bonnes : les deux réglages par GridSearchCV dont la grille contient la valeur 100. La valeur fixe 10 a la perte la plus grande (gain de −0,01400), mais aussi une marge plus large (0,03185) : son écart reste non concluant.

La valeur fixe **1** est donc conservée pour Ridge (`alpha` = 1, soit `PENALITE` = 1), sans réglage par GridSearchCV.

**Choisir le nombre de plis internes de GridSearchCV.** Le réglage sur la plus petite grille ([0,1 ; 1 ; 10]) est comparé avec 3, 5 et 10 plis internes.

    Ridge : 3 alternatives calculées en 7,8 min.
    Ridge (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>réglage sur 3 plis</td>
      <td>0,701</td>
      <td>0,007</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>58</td>
    </tr>
    <tr>
      <td>réglage sur 5 plis</td>
      <td>0,699</td>
      <td>0,008</td>
      <td>0,00171</td>
      <td>0,00589</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>168</td>
    </tr>
    <tr>
      <td>réglage sur 10 plis</td>
      <td>0,698</td>
      <td>0,009</td>
      <td>0,00286</td>
      <td>0,00788</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>243</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant, alors que le temps de calcul est multiplié par 1,6 avec 5 plis et par 3,0 avec 10 plis. On conserve donc **3 plis internes** (`NB_PLIS_REGLAGE` = 3).

**Vérifier la stabilité du choix sur deux autres configurations.** La valeur fixe (pénalité de 1) est comparée au réglage par GridSearchCV sur la plus petite grille, avec le scénario A (encodage ordinal) puis avec le scénario C (encodage one-hot).

    Scénario A (11 variables avant sélection des indicateurs de thèmes), encodage ordinal.
    Ridge : 2 alternatives calculées en 0,7 min.
    Ridge (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe</td>
      <td>0,843</td>
      <td>0,010</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>réglage par GridSearchCV</td>
      <td>0,846</td>
      <td>0,015</td>
      <td>-0,00343</td>
      <td>0,01427</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>38</td>
    </tr>
  </tbody>
</table>


    Scénario C (46 variables avant sélection des indicateurs de thèmes), encodage one-hot.
    Ridge : 2 alternatives calculées en 2,2 min.
    Ridge (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe</td>
      <td>0,649</td>
      <td>0,012</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>7</td>
    </tr>
    <tr>
      <td>réglage par GridSearchCV</td>
      <td>0,656</td>
      <td>0,011</td>
      <td>-0,00657</td>
      <td>0,00671</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>127</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant. Sur le scénario C, la perte du réglage par GridSearchCV (gain de −0,00657) est proche de la marge (0,00671) sans la dépasser. Le choix fait sur le scénario B reste donc valable avec les scénarios A et C : la valeur fixe est conservée.

**Réglages retenus pour Ridge.** Pénalité fixe `alpha` = 1 (`PENALITE` = 1), sans GridSearchCV.

#### 1.3.2 Choisir les réglages de LogisticAT

LogisticAT, une régression logistique ordinale, prédit la note de satisfaction globale ; son critère de choix est la MAE. Son hyperparamètre est la pénalité (`alpha`).

**Explorer les valeurs candidates.** Le tableau donne la MAE pour chacune des 7 valeurs de la grille étendue.

    LogisticAT (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Pénalité (alpha)</th>
      <th>MAE</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>0,001</td>
      <td>0,663</td>
    </tr>
    <tr>
      <td>0,01</td>
      <td>0,660</td>
    </tr>
    <tr>
      <td>0,1</td>
      <td>0,657</td>
    </tr>
    <tr>
      <td>1</td>
      <td>0,646</td>
    </tr>
    <tr>
      <td>10</td>
      <td>0,654</td>
    </tr>
    <tr>
      <td>100</td>
      <td>0,806</td>
    </tr>
    <tr>
      <td>1000</td>
      <td>0,829</td>
    </tr>
  </tbody>
</table>


**Résultat.** De 0,001 à 10, la MAE varie peu (de 0,646 à 0,663) ; à partir de 100, elle se dégrade nettement (0,806 pour 100 et 0,829 pour 1000). La valeur 1 se situe dans la plage de bons résultats et donne la plus petite MAE de la grille (0,646) : elle est la valeur fixe retenue (`PENALITE` = 1) pour la comparaison suivante.

**Comparer des valeurs fixes et un réglage par GridSearchCV.** Le tableau compare la valeur fixe 1 (`PENALITE` = 1) aux autres valeurs fixes (0,1 et 10) et aux quatre réglages par GridSearchCV.

    LogisticAT : 7 alternatives calculées en 13,2 min.
    LogisticAT (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe 1</td>
      <td>0,646</td>
      <td>0,010</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>17</td>
    </tr>
    <tr>
      <td>valeur fixe 0,1</td>
      <td>0,665</td>
      <td>0,008</td>
      <td>-0,01914</td>
      <td>0,01345</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>17</td>
    </tr>
    <tr>
      <td>valeur fixe 10</td>
      <td>0,664</td>
      <td>0,008</td>
      <td>-0,01771</td>
      <td>0,03773</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>15</td>
    </tr>
    <tr>
      <td>réglage, 3 valeurs : 0,1 ; 1 ; 10</td>
      <td>0,657</td>
      <td>0,014</td>
      <td>-0,01114</td>
      <td>0,01075</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>127</td>
    </tr>
    <tr>
      <td>réglage, 5 valeurs : 0,1 ; 0,3 ; 1 ; 3 ; 10</td>
      <td>0,647</td>
      <td>0,011</td>
      <td>-0,00086</td>
      <td>0,01099</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>171</td>
    </tr>
    <tr>
      <td>réglage, 5 valeurs : 0,01 ; 0,1 ; 1 ; 10 ; 100</td>
      <td>0,657</td>
      <td>0,014</td>
      <td>-0,01086</td>
      <td>0,01076</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>145</td>
    </tr>
    <tr>
      <td>réglage, 7 valeurs : 0,001 ; 0,01 ; 0,1 ; 1 ; 10 ; 100 ; 1000</td>
      <td>0,657</td>
      <td>0,014</td>
      <td>-0,01057</td>
      <td>0,01075</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>301</td>
    </tr>
  </tbody>
</table>


**Résultat.** Aucune des 6 alternatives n'est meilleure que la valeur fixe 1. Trois ont un écart non concluant et trois sont moins bonnes : la valeur fixe 0,1 (gain de −0,01914, marge de 0,01345) et deux réglages par GridSearchCV (la grille de 3 valeurs et la grille de 5 valeurs de 0,01 à 100). Élargir la grille n'apporte donc pas d'amélioration.

La valeur fixe **1** est donc conservée pour LogisticAT (`alpha` = 1, soit `PENALITE` = 1), sans réglage par GridSearchCV.

**Choisir le nombre de plis internes de GridSearchCV.** Le réglage sur la plus petite grille ([0,1 ; 1 ; 10]) est comparé avec 3, 5 et 10 plis internes.

    LogisticAT : 3 alternatives calculées en 12,5 min.
    LogisticAT (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>réglage sur 3 plis</td>
      <td>0,657</td>
      <td>0,014</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>136</td>
    </tr>
    <tr>
      <td>réglage sur 5 plis</td>
      <td>0,657</td>
      <td>0,013</td>
      <td>0,00000</td>
      <td>0,00898</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>215</td>
    </tr>
    <tr>
      <td>réglage sur 10 plis</td>
      <td>0,660</td>
      <td>0,008</td>
      <td>-0,00286</td>
      <td>0,01269</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>397</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant, alors que le temps de calcul est multiplié par 1,6 avec 5 plis et par 3,1 avec 10 plis. On conserve donc **3 plis internes** (`NB_PLIS_REGLAGE` = 3).

**Vérifier la stabilité du choix sur deux autres configurations.** La valeur fixe (pénalité de 1) est comparée au réglage par GridSearchCV sur la plus petite grille, avec le scénario A (encodage ordinal) puis avec le scénario C (encodage one-hot).

    Scénario A (11 variables avant sélection des indicateurs de thèmes), encodage ordinal.
    LogisticAT : 2 alternatives calculées en 1,4 min.
    LogisticAT (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe</td>
      <td>0,831</td>
      <td>0,009</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>9</td>
    </tr>
    <tr>
      <td>réglage par GridSearchCV</td>
      <td>0,838</td>
      <td>0,022</td>
      <td>-0,00714</td>
      <td>0,02233</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>75</td>
    </tr>
  </tbody>
</table>


    Scénario C (46 variables avant sélection des indicateurs de thèmes), encodage one-hot.
    LogisticAT : 2 alternatives calculées en 2,1 min.
    LogisticAT (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe</td>
      <td>0,628</td>
      <td>0,011</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>13</td>
    </tr>
    <tr>
      <td>réglage par GridSearchCV</td>
      <td>0,633</td>
      <td>0,011</td>
      <td>-0,00514</td>
      <td>0,01087</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>110</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant, sur le scénario A comme sur le scénario C. Le choix fait sur le scénario B reste donc valable avec les scénarios A et C : la valeur fixe est conservée.

**Réglages retenus pour LogisticAT.** Pénalité fixe `alpha` = 1 (`PENALITE` = 1), sans GridSearchCV.

#### 1.3.3 Choisir les réglages de la forêt peu profonde pour la note de satisfaction globale

La forêt peu profonde prédit la note de satisfaction globale ; son critère de choix est la MAE. Son hyperparamètre réglé est la profondeur des arbres ; son nombre d'arbres est choisi à la dernière étape.

**Explorer les valeurs candidates.** Le tableau donne la MAE pour chacune des 7 valeurs de la grille étendue.

    Forêt peu profonde (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Profondeur des arbres</th>
      <th>MAE</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>0,794</td>
    </tr>
    <tr>
      <td>2</td>
      <td>0,760</td>
    </tr>
    <tr>
      <td>3</td>
      <td>0,734</td>
    </tr>
    <tr>
      <td>4</td>
      <td>0,691</td>
    </tr>
    <tr>
      <td>6</td>
      <td>0,689</td>
    </tr>
    <tr>
      <td>8</td>
      <td>0,697</td>
    </tr>
    <tr>
      <td>sans limite</td>
      <td>0,714</td>
    </tr>
  </tbody>
</table>


**Résultat.** La MAE s'améliore entre les profondeurs 1 et 4 (de 0,794 à 0,691), reste proche à la profondeur 6 (0,689), puis se dégrade pour les arbres plus profonds (0,697 à la profondeur 8 et 0,714 sans limite de profondeur). Des arbres trop courts ne captent pas suffisamment les relations présentes dans les données, tandis que des arbres trop profonds risquent de s'adapter à leurs particularités. La profondeur 4 donne une MAE proche de la plus petite de la grille : elle est la valeur fixe retenue (`PROFONDEUR_FORET` = 4) pour la comparaison suivante.

**Comparer des valeurs fixes et un réglage par GridSearchCV.** Le tableau compare la profondeur fixe 4 (`PROFONDEUR_FORET` = 4) aux autres profondeurs fixes (2, 6 et sans limite) et aux trois réglages par GridSearchCV.

    Forêt peu profonde : 7 alternatives calculées en 9,7 min.
    Forêt peu profonde (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe 4</td>
      <td>0,715</td>
      <td>0,017</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>16</td>
    </tr>
    <tr>
      <td>valeur fixe 2</td>
      <td>0,787</td>
      <td>0,010</td>
      <td>-0,07171</td>
      <td>0,03805</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>13</td>
    </tr>
    <tr>
      <td>valeur fixe 6</td>
      <td>0,718</td>
      <td>0,025</td>
      <td>-0,00314</td>
      <td>0,01783</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>18</td>
    </tr>
    <tr>
      <td>valeur fixe sans limite</td>
      <td>0,737</td>
      <td>0,023</td>
      <td>-0,02143</td>
      <td>0,02840</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>27</td>
    </tr>
    <tr>
      <td>réglage, 3 valeurs : 2 ; 4 ; 6</td>
      <td>0,721</td>
      <td>0,022</td>
      <td>-0,00543</td>
      <td>0,00890</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>143</td>
    </tr>
    <tr>
      <td>réglage, 5 valeurs : 2 ; 3 ; 4 ; 5 ; 6</td>
      <td>0,722</td>
      <td>0,023</td>
      <td>-0,00686</td>
      <td>0,00965</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>182</td>
    </tr>
    <tr>
      <td>réglage, 7 valeurs : 1 ; 2 ; 3 ; 4 ; 6 ; 8 ; sans limite</td>
      <td>0,729</td>
      <td>0,028</td>
      <td>-0,01400</td>
      <td>0,01049</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>183</td>
    </tr>
  </tbody>
</table>


**Résultat.** Aucune des 6 alternatives n'est meilleure que la profondeur fixe 4. Quatre ont un écart non concluant et deux sont moins bonnes : la profondeur 2 (gain de −0,07171, marge de 0,03805), car des arbres limités à deux niveaux sont trop peu profonds, et le réglage par GridSearchCV sur la grille de 7 valeurs (gain de −0,01400, marge de 0,01049).

La profondeur fixe **4** est donc conservée pour cette forêt (`PROFONDEUR_FORET` = 4), sans réglage par GridSearchCV.

**Choisir le nombre de plis internes de GridSearchCV.** Le réglage sur la plus petite grille ([2 ; 4 ; 6]) est comparé avec 3, 5 et 10 plis internes.

    Forêt peu profonde : 3 alternatives calculées en 6,9 min.
    Forêt peu profonde (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>réglage sur 3 plis</td>
      <td>0,721</td>
      <td>0,022</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>79</td>
    </tr>
    <tr>
      <td>réglage sur 5 plis</td>
      <td>0,715</td>
      <td>0,025</td>
      <td>0,00514</td>
      <td>0,00731</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>121</td>
    </tr>
    <tr>
      <td>réglage sur 10 plis</td>
      <td>0,715</td>
      <td>0,020</td>
      <td>0,00514</td>
      <td>0,00835</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>214</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant, alors que le temps de calcul est multiplié par 1,5 avec 5 plis et par 3,3 avec 10 plis. On conserve donc **3 plis internes** (`NB_PLIS_REGLAGE` = 3).

**Vérifier la stabilité du choix sur deux autres configurations.** La valeur fixe (profondeur de 4) est comparée au réglage par GridSearchCV sur la plus petite grille, avec le scénario A (encodage ordinal) puis avec le scénario C (encodage one-hot).

    Scénario A (11 variables avant sélection des indicateurs de thèmes), encodage ordinal.
    Forêt peu profonde : 2 alternatives calculées en 0,8 min.
    Forêt peu profonde (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe</td>
      <td>0,852</td>
      <td>0,008</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>5</td>
    </tr>
    <tr>
      <td>réglage par GridSearchCV</td>
      <td>0,847</td>
      <td>0,010</td>
      <td>0,00571</td>
      <td>0,01009</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>45</td>
    </tr>
  </tbody>
</table>


    Scénario C (46 variables avant sélection des indicateurs de thèmes), encodage one-hot.
    Forêt peu profonde : 2 alternatives calculées en 1,2 min.
    Forêt peu profonde (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe</td>
      <td>0,723</td>
      <td>0,021</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>7</td>
    </tr>
    <tr>
      <td>réglage par GridSearchCV</td>
      <td>0,717</td>
      <td>0,014</td>
      <td>0,00543</td>
      <td>0,01144</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>64</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant : le gain du réglage par GridSearchCV est positif sur les deux scénarios (+0,00571 pour le scénario A, +0,00543 pour le scénario C), mais inférieur à la marge (0,01009 et 0,01144). Le choix fait sur le scénario B reste donc valable avec les scénarios A et C : la profondeur fixe est conservée.

**Choisir le nombre d'arbres.** Le tableau compare 100 arbres (`NB_ARBRES` = 100), 300 arbres et 500 arbres, avec la profondeur fixe de 4.

    Forêt peu profonde : 3 alternatives calculées en 0,6 min.
    Forêt peu profonde (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>100 arbres</td>
      <td>0,715</td>
      <td>0,017</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>7</td>
    </tr>
    <tr>
      <td>300 arbres</td>
      <td>0,719</td>
      <td>0,015</td>
      <td>-0,00371</td>
      <td>0,00618</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>12</td>
    </tr>
    <tr>
      <td>500 arbres</td>
      <td>0,719</td>
      <td>0,018</td>
      <td>-0,00371</td>
      <td>0,00669</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>16</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant : 300 et 500 arbres n'apportent pas d'amélioration nette, alors que le temps de calcul est multiplié par 2,0 avec 300 arbres et par 3,2 avec 500 arbres. On conserve donc **100 arbres** (`NB_ARBRES` = 100).

**Réglages retenus pour la forêt peu profonde.** Profondeur fixe de 4 (`PROFONDEUR_FORET` = 4) et 100 arbres (`NB_ARBRES` = 100), sans GridSearchCV.

#### 1.3.4 Choisir les réglages de la régression logistique pondérée

La régression logistique pondérée prédit si la satisfaction est élevée ou non ; son critère de choix est l'exactitude équilibrée. Son hyperparamètre est l'inverse de la pénalité (`C`).

**Explorer les valeurs candidates.** Le tableau donne l'exactitude équilibrée pour chacune des 7 valeurs de la grille étendue.

    Régression logistique pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Inverse de la pénalité (C)</th>
      <th>Exactitude équilibrée</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>0,001</td>
      <td>0,648</td>
    </tr>
    <tr>
      <td>0,01</td>
      <td>0,659</td>
    </tr>
    <tr>
      <td>0,1</td>
      <td>0,661</td>
    </tr>
    <tr>
      <td>1</td>
      <td>0,673</td>
    </tr>
    <tr>
      <td>10</td>
      <td>0,655</td>
    </tr>
    <tr>
      <td>100</td>
      <td>0,644</td>
    </tr>
    <tr>
      <td>1000</td>
      <td>0,650</td>
    </tr>
  </tbody>
</table>


**Résultat.** L'exactitude équilibrée varie peu : elle reste comprise entre 0,644 et 0,673 sur l'ensemble de la grille. Elle est la plus élevée pour la valeur 1 (0,673) et plus basse de part et d'autre (0,661 pour 0,1 et 0,655 pour 10). Comme `C` est l'inverse de la pénalité, les petites valeurs correspondent à une forte pénalisation et les grandes à une faible pénalisation. La valeur 1 (`C` = 1) est la valeur fixe retenue (`PENALITE` = 1) pour la comparaison suivante.

**Comparer des valeurs fixes et un réglage par GridSearchCV.** Le tableau compare la valeur fixe 1 (`PENALITE` = 1) aux autres valeurs fixes (0,1 et 10) et aux quatre réglages par GridSearchCV.

    Régression logistique pondérée : 7 alternatives calculées en 4,2 min.
    Régression logistique pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe 1</td>
      <td>0,691</td>
      <td>0,012</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>5</td>
    </tr>
    <tr>
      <td>valeur fixe 0,1</td>
      <td>0,697</td>
      <td>0,011</td>
      <td>0,00539</td>
      <td>0,02037</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>valeur fixe 10</td>
      <td>0,686</td>
      <td>0,016</td>
      <td>-0,00525</td>
      <td>0,01393</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>5</td>
    </tr>
    <tr>
      <td>réglage, 3 valeurs : 0,1 ; 1 ; 10</td>
      <td>0,690</td>
      <td>0,014</td>
      <td>-0,00170</td>
      <td>0,00841</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>37</td>
    </tr>
    <tr>
      <td>réglage, 5 valeurs : 0,1 ; 0,3 ; 1 ; 3 ; 10</td>
      <td>0,690</td>
      <td>0,011</td>
      <td>-0,00170</td>
      <td>0,00660</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>60</td>
    </tr>
    <tr>
      <td>réglage, 5 valeurs : 0,01 ; 0,1 ; 1 ; 10 ; 100</td>
      <td>0,688</td>
      <td>0,012</td>
      <td>-0,00302</td>
      <td>0,00886</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>60</td>
    </tr>
    <tr>
      <td>réglage, 7 valeurs : 0,001 ; 0,01 ; 0,1 ; 1 ; 10 ; 100 ; 1000</td>
      <td>0,686</td>
      <td>0,012</td>
      <td>-0,00539</td>
      <td>0,00974</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>83</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 6 comparaisons ont un écart non concluant : aucune alternative n'est meilleure ni moins bonne que la valeur fixe 1. Avec la valeur 0,1, le gain est positif (+0,00539) mais inférieur à la marge (0,02037). GridSearchCV n'est jamais meilleur que la valeur fixe, quelle que soit la largeur de la grille (gains de −0,00539 à −0,00170).

La valeur fixe **1** est donc conservée pour la régression logistique pondérée (`C` = 1, soit `PENALITE` = 1), sans réglage par GridSearchCV.

**Choisir le nombre de plis internes de GridSearchCV.** Le réglage sur la plus petite grille ([0,1 ; 1 ; 10]) est comparé avec 3, 5 et 10 plis internes.

    Régression logistique pondérée : 3 alternatives calculées en 3,5 min.
    Régression logistique pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>réglage sur 3 plis</td>
      <td>0,690</td>
      <td>0,014</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>37</td>
    </tr>
    <tr>
      <td>réglage sur 5 plis</td>
      <td>0,688</td>
      <td>0,011</td>
      <td>-0,00147</td>
      <td>0,00702</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>58</td>
    </tr>
    <tr>
      <td>réglage sur 10 plis</td>
      <td>0,691</td>
      <td>0,012</td>
      <td>0,00117</td>
      <td>0,00698</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>114</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant, alors que le temps de calcul est multiplié par 1,6 avec 5 plis et par 2,9 avec 10 plis. On conserve donc **3 plis internes** (`NB_PLIS_REGLAGE` = 3).

**Vérifier la stabilité du choix sur deux autres configurations.** La valeur fixe (pénalité de 1) est comparée au réglage par GridSearchCV sur la plus petite grille, avec le scénario A (encodage ordinal) puis avec le scénario C (encodage one-hot).

    Scénario A (11 variables avant sélection des indicateurs de thèmes), encodage ordinal.
    Régression logistique pondérée : 2 alternatives calculées en 0,4 min.
    Régression logistique pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe</td>
      <td>0,591</td>
      <td>0,007</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>3</td>
    </tr>
    <tr>
      <td>réglage par GridSearchCV</td>
      <td>0,589</td>
      <td>0,015</td>
      <td>-0,00148</td>
      <td>0,00769</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>22</td>
    </tr>
  </tbody>
</table>


    Scénario C (46 variables avant sélection des indicateurs de thèmes), encodage one-hot.
    Régression logistique pondérée : 2 alternatives calculées en 0,7 min.
    Régression logistique pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe</td>
      <td>0,726</td>
      <td>0,015</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>réglage par GridSearchCV</td>
      <td>0,720</td>
      <td>0,018</td>
      <td>-0,00624</td>
      <td>0,00737</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>36</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant. Sur le scénario C, la perte du réglage par GridSearchCV (gain de −0,00624) est proche de la marge (0,00737) sans la dépasser. Le choix fait sur le scénario B reste donc valable avec les scénarios A et C : la valeur fixe est conservée.

**Réglages retenus pour la régression logistique pondérée.** Inverse de la pénalité fixe `C` = 1 (`PENALITE` = 1), sans GridSearchCV.

#### 1.3.5 Choisir les réglages de la forêt peu profonde pondérée

La forêt peu profonde pondérée prédit si la satisfaction est élevée ou non ; son critère de choix est l'exactitude équilibrée. Son hyperparamètre réglé est la profondeur des arbres ; son nombre d'arbres est choisi à la dernière étape.

**Explorer les valeurs candidates.** Le tableau donne l'exactitude équilibrée pour chacune des 7 valeurs de la grille étendue.

    Forêt peu profonde pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Profondeur des arbres</th>
      <th>Exactitude équilibrée</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>0,694</td>
    </tr>
    <tr>
      <td>2</td>
      <td>0,688</td>
    </tr>
    <tr>
      <td>3</td>
      <td>0,688</td>
    </tr>
    <tr>
      <td>4</td>
      <td>0,674</td>
    </tr>
    <tr>
      <td>6</td>
      <td>0,660</td>
    </tr>
    <tr>
      <td>8</td>
      <td>0,673</td>
    </tr>
    <tr>
      <td>sans limite</td>
      <td>0,654</td>
    </tr>
  </tbody>
</table>


**Résultat.** L'exactitude équilibrée est la plus élevée pour la profondeur 1 (0,694) et diminue globalement lorsque les arbres deviennent plus profonds (0,674 à la profondeur 4 et 0,654 sans limite de profondeur). Des arbres plus profonds risquent de s'adapter aux particularités des données d'apprentissage plutôt que de dégager des relations générales. Cette exploration ne permet pas de savoir si l'avantage de la profondeur 1 sur la profondeur 4 est réel ou s'il vient des particularités de l'échantillon. La profondeur 4 est la valeur fixe de départ (`PROFONDEUR_FORET` = 4), commune aux deux forêts ; la comparaison suivante vérifie si une autre valeur ou un réglage par GridSearchCV fait mieux.

**Comparer des valeurs fixes et un réglage par GridSearchCV.** Le tableau compare la profondeur fixe 4 (`PROFONDEUR_FORET` = 4) aux autres profondeurs fixes (2, 6 et sans limite) et aux trois réglages par GridSearchCV.

    Forêt peu profonde pondérée : 7 alternatives calculées en 5,6 min.
    Forêt peu profonde pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe 4</td>
      <td>0,677</td>
      <td>0,019</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>6</td>
    </tr>
    <tr>
      <td>valeur fixe 2</td>
      <td>0,674</td>
      <td>0,015</td>
      <td>-0,00301</td>
      <td>0,01737</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>6</td>
    </tr>
    <tr>
      <td>valeur fixe 6</td>
      <td>0,670</td>
      <td>0,013</td>
      <td>-0,00708</td>
      <td>0,01730</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>7</td>
    </tr>
    <tr>
      <td>valeur fixe sans limite</td>
      <td>0,660</td>
      <td>0,013</td>
      <td>-0,01687</td>
      <td>0,03140</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>7</td>
    </tr>
    <tr>
      <td>réglage, 3 valeurs : 2 ; 4 ; 6</td>
      <td>0,671</td>
      <td>0,011</td>
      <td>-0,00545</td>
      <td>0,01080</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>65</td>
    </tr>
    <tr>
      <td>réglage, 5 valeurs : 2 ; 3 ; 4 ; 5 ; 6</td>
      <td>0,673</td>
      <td>0,012</td>
      <td>-0,00335</td>
      <td>0,01008</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>103</td>
    </tr>
    <tr>
      <td>réglage, 7 valeurs : 1 ; 2 ; 3 ; 4 ; 6 ; 8 ; sans limite</td>
      <td>0,670</td>
      <td>0,014</td>
      <td>-0,00715</td>
      <td>0,01371</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>142</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 6 comparaisons ont un écart non concluant : aucune alternative n'est meilleure ni moins bonne que la profondeur fixe 4. L'avantage apparent des faibles profondeurs dans l'exploration n'est donc pas confirmé : le gain de la profondeur 2 est négatif (−0,00301) et inférieur en valeur absolue à la marge (0,01737). GridSearchCV n'est jamais meilleur (gains de −0,00715 à −0,00335).

La profondeur fixe **4** est donc conservée pour cette forêt (`PROFONDEUR_FORET` = 4), sans réglage par GridSearchCV.

**Choisir le nombre de plis internes de GridSearchCV.** Le réglage sur la plus petite grille ([2 ; 4 ; 6]) est comparé avec 3, 5 et 10 plis internes.

    Forêt peu profonde pondérée : 3 alternatives calculées en 6,2 min.
    Forêt peu profonde pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>réglage sur 3 plis</td>
      <td>0,671</td>
      <td>0,011</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>64</td>
    </tr>
    <tr>
      <td>réglage sur 5 plis</td>
      <td>0,675</td>
      <td>0,013</td>
      <td>0,00396</td>
      <td>0,00980</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>104</td>
    </tr>
    <tr>
      <td>réglage sur 10 plis</td>
      <td>0,671</td>
      <td>0,016</td>
      <td>-0,00026</td>
      <td>0,01008</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>202</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant, alors que le temps de calcul est multiplié par 1,5 avec 5 plis et par 2,9 avec 10 plis. On conserve donc **3 plis internes** (`NB_PLIS_REGLAGE` = 3).

**Vérifier la stabilité du choix sur deux autres configurations.** La valeur fixe (profondeur de 4) est comparée au réglage par GridSearchCV sur la plus petite grille, avec le scénario A (encodage ordinal) puis avec le scénario C (encodage one-hot).

    Scénario A (11 variables avant sélection des indicateurs de thèmes), encodage ordinal.
    Forêt peu profonde pondérée : 2 alternatives calculées en 0,9 min.
    Forêt peu profonde pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe</td>
      <td>0,585</td>
      <td>0,014</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>5</td>
    </tr>
    <tr>
      <td>réglage par GridSearchCV</td>
      <td>0,576</td>
      <td>0,016</td>
      <td>-0,00897</td>
      <td>0,01284</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>51</td>
    </tr>
  </tbody>
</table>


    Scénario C (46 variables avant sélection des indicateurs de thèmes), encodage one-hot.
    Forêt peu profonde pondérée : 2 alternatives calculées en 1,2 min.
    Forêt peu profonde pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>valeur fixe</td>
      <td>0,695</td>
      <td>0,009</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>7</td>
    </tr>
    <tr>
      <td>réglage par GridSearchCV</td>
      <td>0,693</td>
      <td>0,014</td>
      <td>-0,00244</td>
      <td>0,00729</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>64</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant, sur le scénario A comme sur le scénario C. Le choix fait sur le scénario B reste donc valable avec les scénarios A et C : la profondeur fixe est conservée.

**Choisir le nombre d'arbres.** Le tableau compare 100 arbres (`NB_ARBRES` = 100), 300 arbres et 500 arbres, avec la profondeur fixe de 4.

    Forêt peu profonde pondérée : 3 alternatives calculées en 0,6 min.
    Forêt peu profonde pondérée (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Configuration comparée</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>100 arbres</td>
      <td>0,677</td>
      <td>0,019</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>7</td>
    </tr>
    <tr>
      <td>300 arbres</td>
      <td>0,673</td>
      <td>0,010</td>
      <td>-0,00395</td>
      <td>0,00964</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>13</td>
    </tr>
    <tr>
      <td>500 arbres</td>
      <td>0,679</td>
      <td>0,010</td>
      <td>0,00212</td>
      <td>0,01096</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>19</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les 2 comparaisons ont un écart non concluant : 300 et 500 arbres n'apportent pas d'amélioration nette, alors que le temps de calcul est multiplié par 2,1 avec 300 arbres et par 2,9 avec 500 arbres. On conserve donc **100 arbres** (`NB_ARBRES` = 100).

**Réglages retenus pour la forêt peu profonde pondérée.** Profondeur fixe de 4 (`PROFONDEUR_FORET` = 4) et 100 arbres (`NB_ARBRES` = 100), sans GridSearchCV.

### 1.4 Récapituler les réglages retenus

Trois tableaux récapitulent les réglages retenus : la méthode d'évaluation, commune aux cinq modèles, puis, pour chaque modèle, son hyperparamètre retenu et le bilan des verdicts de toutes les alternatives testées. Les valeurs retenues sont celles de `config.py`.

    Méthode d'évaluation, commune aux cinq modèles.



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Réglage</th>
      <th>Valeur retenue</th>
      <th>Alternatives essayées</th>
      <th>Bilan des verdicts</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Nombre de plis</td>
      <td>`NB_PLIS_VALIDATION` = 10</td>
      <td>3, 5 (plis stratifiés)</td>
      <td>non concluants : 8 ; meilleures : 0 ; moins bonnes : 2 (10)</td>
    </tr>
    <tr>
      <td>Stratification des plis</td>
      <td>plis stratifiés</td>
      <td>10 plis non stratifiés</td>
      <td>tous non concluants (5)</td>
    </tr>
    <tr>
      <td>Nombre de répétitions</td>
      <td>`NB_REPETITIONS_VALIDATION` = 10</td>
      <td>1, 3, 5, 20, 30</td>
      <td>plus petit nombre sous 2 % : 10</td>
    </tr>
  </tbody>
</table>


    Réglages retenus de chaque modèle.



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Modèle</th>
      <th>Hyperparamètre réglé</th>
      <th>Valeur retenue</th>
      <th>Méthode de choix</th>
      <th>Nombre d'arbres retenu</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Ridge</td>
      <td>Pénalité (alpha)</td>
      <td>`PENALITE` = 1</td>
      <td>valeur fixe, sans GridSearchCV</td>
      <td>—</td>
    </tr>
    <tr>
      <td>LogisticAT</td>
      <td>Pénalité (alpha)</td>
      <td>`PENALITE` = 1</td>
      <td>valeur fixe, sans GridSearchCV</td>
      <td>—</td>
    </tr>
    <tr>
      <td>Forêt peu profonde</td>
      <td>Profondeur des arbres</td>
      <td>`PROFONDEUR_FORET` = 4</td>
      <td>valeur fixe, sans GridSearchCV</td>
      <td>`NB_ARBRES` = 100</td>
    </tr>
    <tr>
      <td>Régression logistique pondérée</td>
      <td>Inverse de la pénalité (C)</td>
      <td>`PENALITE` = 1</td>
      <td>valeur fixe, sans GridSearchCV</td>
      <td>—</td>
    </tr>
    <tr>
      <td>Forêt peu profonde pondérée</td>
      <td>Profondeur des arbres</td>
      <td>`PROFONDEUR_FORET` = 4</td>
      <td>valeur fixe, sans GridSearchCV</td>
      <td>`NB_ARBRES` = 100</td>
    </tr>
  </tbody>
</table>


    Verdicts des alternatives testées pour chaque modèle (nombre de comparaisons entre parenthèses).



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Modèle</th>
      <th>Autres valeurs fixes</th>
      <th>Réglage par GridSearchCV</th>
      <th>Autres nombres de plis internes</th>
      <th>GridSearchCV contre valeur fixe sur les scénarios A et C</th>
      <th>Autres nombres d'arbres</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Ridge</td>
      <td>tous non concluants (2)</td>
      <td>non concluants : 2 ; meilleures : 0 ; moins bonnes : 2 (4)</td>
      <td>tous non concluants (2)</td>
      <td>tous non concluants (2)</td>
      <td>—</td>
    </tr>
    <tr>
      <td>LogisticAT</td>
      <td>non concluants : 1 ; meilleures : 0 ; moins bonnes : 1 (2)</td>
      <td>non concluants : 2 ; meilleures : 0 ; moins bonnes : 2 (4)</td>
      <td>tous non concluants (2)</td>
      <td>tous non concluants (2)</td>
      <td>—</td>
    </tr>
    <tr>
      <td>Forêt peu profonde</td>
      <td>non concluants : 2 ; meilleures : 0 ; moins bonnes : 1 (3)</td>
      <td>non concluants : 2 ; meilleures : 0 ; moins bonnes : 1 (3)</td>
      <td>tous non concluants (2)</td>
      <td>tous non concluants (2)</td>
      <td>tous non concluants (2)</td>
    </tr>
    <tr>
      <td>Régression logistique pondérée</td>
      <td>tous non concluants (2)</td>
      <td>tous non concluants (4)</td>
      <td>tous non concluants (2)</td>
      <td>tous non concluants (2)</td>
      <td>—</td>
    </tr>
    <tr>
      <td>Forêt peu profonde pondérée</td>
      <td>tous non concluants (3)</td>
      <td>tous non concluants (3)</td>
      <td>tous non concluants (2)</td>
      <td>tous non concluants (2)</td>
      <td>tous non concluants (2)</td>
    </tr>
  </tbody>
</table>


**Lecture d'ensemble.** Les réglages de la validation croisée sont les mêmes pour les cinq modèles : 10 plis stratifiés (`NB_PLIS_VALIDATION` = 10) et 10 répétitions (`NB_REPETITIONS_VALIDATION` = 10). Ridge et LogisticAT utilisent une pénalité `alpha` = 1 ; la régression logistique pondérée utilise `C` = 1, l'inverse de la pénalité ; dans les deux cas, la valeur est celle de `PENALITE` = 1. Les deux forêts utilisent une profondeur de 4 (`PROFONDEUR_FORET` = 4) et 100 arbres (`NB_ARBRES` = 100). Les modèles finaux utilisent des valeurs fixes ; aucun ne nécessite GridSearchCV.

Aucune des alternatives testées n'apporte une amélioration suffisamment nette selon la règle de comparaison. Ces résultats justifient les réglages retenus parmi ceux examinés, sans démontrer qu'ils sont optimaux. Ils ont été obtenus uniquement sur le jeu d'apprentissage.

## 2. Comparer les modèles et évaluer le modèle retenu

Les réglages retenus sont appliqués à tous les modèles : 10 plis stratifiés (`NB_PLIS_VALIDATION` = 10), 10 répétitions (`NB_REPETITIONS_VALIDATION` = 10), une pénalité de 1 (`PENALITE` = 1), une profondeur de 4 (`PROFONDEUR_FORET` = 4) et 100 arbres (`NB_ARBRES` = 100). Les modèles sont comparés, puis les scénarios de variables. Le modèle ou le scénario qui arrive en tête d'une comparaison n'est retenu qu'à titre provisoire : la décision définitive vient après la vérification de la généralisation, qui écarte les configurations présentant un signe de surapprentissage. Le modèle retenu est ensuite examiné, évalué sur le jeu de test et enregistré. Le niveau de satisfaction est évalué comme un niveau déduit de la note prédite.

### 2.1 Comparer les modèles selon l'objectif de prédiction

La règle de comparaison est celle des réglages : le gain est celui de chaque alternative par rapport à la configuration retenue (positif quand l'alternative fait mieux, négatif quand elle fait moins bien, pour la MAE comme pour l'exactitude équilibrée), comparé à une marge d'incertitude de deux erreurs-types du gain (`NB_ERREURS_TYPES_MARGE` = 2), avec trois verdicts, sur les mêmes plis pour toutes les comparaisons (`GRAINE_MODELISATION` = 42). Quatre précisions :

- **Référence.** La référence sert à vérifier que les modèles apportent une amélioration par rapport à une prédiction sans variable explicative. Elle ne participe jamais à la sélection des modèles.
- **Configuration de départ.** C'est la plus simple. Elle n'est remplacée que par une configuration « Meilleure que la configuration retenue » ; un écart non concluant la conserve, sans montrer que les deux se valent. Ordre du plus simple au plus complexe : encodage ordinal puis one-hot ; Ridge, LogisticAT puis forêt peu profonde pour la note de satisfaction globale ; régression logistique pondérée puis forêt peu profonde pondérée pour le niveau de satisfaction.
- **Critère de choix.** La MAE pour la note de satisfaction globale, l'exactitude équilibrée pour le niveau de satisfaction : **élevée** si la note de satisfaction globale est au moins égale à 4 (`SEUIL_SATISFACTION` = 4), **faible à modérée** sinon. Les autres indicateurs ne servent à aucun choix.
- **Statut du modèle retenu.** Dans cette comparaison, le modèle « retenu » est celui qui arrive en tête : ce choix est provisoire, car la vérification de la généralisation, plus loin, peut encore l'écarter.

**Encodage des variables ordinales.** Deux variables qualitatives sont ordinales : `zone_residence` et `frequence_utilisation` (`VARIABLES_QUALITATIVES_ORDINALES`, `config.py`). Elles peuvent être encodées par leur rang (**ordinal** : une colonne par variable) ou par une colonne par modalité (**one-hot** : 5 colonnes de plus). Chaque modèle est comparé à lui-même avec les deux encodages, sur le scénario B (22 variables) ; l'ordinal est conservé, sauf amélioration établie du one-hot. L'encodage de chaque modèle figure dans la colonne « Encodage » des tableaux suivants.

    Ridge : 2 configurations calculées en 0,1 min.
    LogisticAT : 2 configurations calculées en 0,2 min.
    Forêt peu profonde : 2 configurations calculées en 0,2 min.
    Régression logistique pondérée : 2 configurations calculées en 0,1 min.
    Forêt peu profonde pondérée : 2 configurations calculées en 0,2 min.
    Note de satisfaction globale (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Modèle</th>
      <th>Encodage</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Ridge</td>
      <td>ordinal</td>
      <td>0,694</td>
      <td>0,007</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>Ridge</td>
      <td>one-hot</td>
      <td>0,693</td>
      <td>0,008</td>
      <td>0,00171</td>
      <td>0,02085</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>LogisticAT</td>
      <td>ordinal</td>
      <td>0,646</td>
      <td>0,010</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>LogisticAT</td>
      <td>one-hot</td>
      <td>0,661</td>
      <td>0,016</td>
      <td>-0,01543</td>
      <td>0,02434</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>5</td>
    </tr>
    <tr>
      <td>Forêt peu profonde</td>
      <td>ordinal</td>
      <td>0,715</td>
      <td>0,017</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>6</td>
    </tr>
    <tr>
      <td>Forêt peu profonde</td>
      <td>one-hot</td>
      <td>0,720</td>
      <td>0,020</td>
      <td>-0,00457</td>
      <td>0,00469</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>6</td>
    </tr>
  </tbody>
</table>


    Satisfaction élevée ou non (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Modèle</th>
      <th>Encodage</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Régression logistique pondérée</td>
      <td>ordinal</td>
      <td>0,691</td>
      <td>0,012</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>Régression logistique pondérée</td>
      <td>one-hot</td>
      <td>0,689</td>
      <td>0,007</td>
      <td>-0,00269</td>
      <td>0,02259</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>Forêt peu profonde pondérée</td>
      <td>ordinal</td>
      <td>0,677</td>
      <td>0,019</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>7</td>
    </tr>
    <tr>
      <td>Forêt peu profonde pondérée</td>
      <td>one-hot</td>
      <td>0,669</td>
      <td>0,010</td>
      <td>-0,00798</td>
      <td>0,01276</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>7</td>
    </tr>
  </tbody>
</table>


**Résultat.** Le one-hot n'est meilleur pour aucun des cinq modèles : les cinq écarts sont non concluants (gains du one-hot de −0,01543 à +0,00171, marges de 0,00469 à 0,02434). La perte la plus proche de la marge est celle de la forêt qui prédit la note de satisfaction globale (gain de −0,00457, marge de 0,00469). L'encodage **ordinal** est donc conservé pour les cinq modèles ; ces comparaisons ne démontrent pas que les deux encodages se valent.

Les modèles de chaque objectif sont comparés sur le scénario B (22 variables), chacun avec son encodage retenu.

#### 2.1.1 Prédire la note de satisfaction globale (1 à 5)

Ridge, LogisticAT et une forêt peu profonde sont comparés. La MAE est le critère : plus elle est petite, meilleur est le modèle.

    Note de satisfaction globale : 4 configurations calculées en 0,3 min.
    Note de satisfaction globale (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Modèle</th>
      <th>Encodage</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>LogisticAT</td>
      <td>ordinal</td>
      <td>0,646</td>
      <td>0,010</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>5</td>
    </tr>
    <tr>
      <td>Référence (médiane)</td>
      <td>—</td>
      <td>0,829</td>
      <td>0,000</td>
      <td>-0,18257</td>
      <td>0,07970</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>0</td>
    </tr>
    <tr>
      <td>Ridge</td>
      <td>ordinal</td>
      <td>0,694</td>
      <td>0,007</td>
      <td>-0,04829</td>
      <td>0,03641</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>Forêt peu profonde</td>
      <td>ordinal</td>
      <td>0,715</td>
      <td>0,017</td>
      <td>-0,06914</td>
      <td>0,05488</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>7</td>
    </tr>
  </tbody>
</table>


**Résultat.** **LogisticAT** est retenu dans cette comparaison (MAE de 0,646). Ridge, le modèle de départ, et la forêt peu profonde sont moins bons que LogisticAT (gains de −0,04829 et de −0,06914, marges de 0,03641 et de 0,05488). La référence (médiane) est elle aussi moins bonne (gain de −0,18257, marge de 0,07970) : l'amélioration est établie sur le scénario B.

#### 2.1.2 Comparer les modèles candidats pour le niveau de satisfaction

Une régression logistique pondérée et une forêt peu profonde pondérée sont les modèles candidats pour prédire le niveau de satisfaction (élevée ou faible à modérée). L'exactitude équilibrée est le critère : plus elle est grande, meilleur est le modèle.

    Satisfaction élevée ou non : 3 configurations calculées en 0,2 min.
    Satisfaction élevée ou non (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Modèle</th>
      <th>Encodage</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Régression logistique pondérée</td>
      <td>ordinal</td>
      <td>0,691</td>
      <td>0,012</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>Référence (classe majoritaire)</td>
      <td>—</td>
      <td>0,500</td>
      <td>0,000</td>
      <td>-0,19133</td>
      <td>0,05261</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>1</td>
    </tr>
    <tr>
      <td>Forêt peu profonde pondérée</td>
      <td>ordinal</td>
      <td>0,677</td>
      <td>0,019</td>
      <td>-0,01464</td>
      <td>0,03316</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>7</td>
    </tr>
  </tbody>
</table>


**Résultat.** La **régression logistique pondérée** est retenue dans cette comparaison (exactitude équilibrée de 0,691), à titre provisoire : sa généralisation est vérifiée plus loin. L'écart avec la forêt peu profonde pondérée (0,677) est non concluant (gain de la forêt de −0,01464, marge de 0,03316) : la régression logistique, plus simple, est conservée. La référence (classe majoritaire) est moins bonne (gain de −0,19133, marge de 0,05261) : l'amélioration est établie sur le scénario B.

### 2.2 Comparer les scénarios de variables

Le modèle retenu dans la comparaison précédente de chaque objectif est comparé sur les trois scénarios emboîtés : A (profil et usages), B (A, évaluations de la grille et de l'assistance) et C (B, indicateurs de thèmes des commentaires). Le scénario B est le scénario de départ : C ne le remplace que s'il est « Meilleure que la configuration retenue ». A n'est pas candidat : il sert de point de comparaison, sans participer au choix entre B et C.

    LogisticAT : 3 configurations calculées en 0,2 min.
    Régression logistique pondérée : 3 configurations calculées en 0,2 min.
    Modèle de la comparaison : LogisticAT (encodage ordinal).
    Note de satisfaction globale (MAE : plus elle est petite, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Scénario</th>
      <th>Variables avant sélection des indicateurs de thèmes</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>B (A, grille et assistance)</td>
      <td>22</td>
      <td>0,646</td>
      <td>0,010</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>5</td>
    </tr>
    <tr>
      <td>A (profil et usages)</td>
      <td>11</td>
      <td>0,831</td>
      <td>0,009</td>
      <td>-0,18514</td>
      <td>0,07175</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>3</td>
    </tr>
    <tr>
      <td>C (B, indicateurs de thèmes)</td>
      <td>46</td>
      <td>0,623</td>
      <td>0,012</td>
      <td>0,02314</td>
      <td>0,04323</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
      <td>5</td>
    </tr>
  </tbody>
</table>


    Modèle de la comparaison : Régression logistique pondérée (encodage ordinal).
    Satisfaction élevée ou non (exactitude équilibrée : plus elle est grande, meilleur est le modèle)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Scénario</th>
      <th>Variables avant sélection des indicateurs de thèmes</th>
      <th>Critère moyen</th>
      <th>Écart-type entre répétitions</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
      <th>Durée (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>C (B, indicateurs de thèmes)</td>
      <td>46</td>
      <td>0,737</td>
      <td>0,012</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
      <td>4</td>
    </tr>
    <tr>
      <td>A (profil et usages)</td>
      <td>11</td>
      <td>0,591</td>
      <td>0,007</td>
      <td>-0,14659</td>
      <td>0,06034</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>3</td>
    </tr>
    <tr>
      <td>B (A, grille et assistance)</td>
      <td>22</td>
      <td>0,691</td>
      <td>0,012</td>
      <td>-0,04579</td>
      <td>0,03993</td>
      <td>Moins bonne que la configuration retenue</td>
      <td>4</td>
    </tr>
  </tbody>
</table>


**Résultat.**

- **Note de satisfaction globale (LogisticAT).** Le scénario **B** est conservé : la MAE de C (0,623) est inférieure à celle de B (0,646), mais le gain de C, de 0,02314, reste inférieur à la marge d'incertitude de 0,04323. L'amélioration apportée par C n'est donc pas établie.
- **Niveau de satisfaction (régression logistique pondérée).** Le scénario **C** obtient une exactitude équilibrée de 0,737, contre 0,691 pour B. Son avantage estimé de 0,04579 dépasse la marge d'incertitude de 0,03993, mais de peu. Cette configuration reste soumise à la vérification du surapprentissage qui suit.
- **Scénario A.** Il obtient une MAE de 0,831 pour la note de satisfaction globale et une exactitude équilibrée de 0,591 pour le niveau de satisfaction. Il permet d'examiner ce que les évaluations de la grille et de l'assistance apportent aux résultats, sans participer au choix entre B et C.

Les variables explicatives proviennent du même questionnaire que la note de satisfaction globale. Les modèles décrivent donc des associations entre réponses recueillies lors d'une même enquête ; ils ne permettent pas d'anticiper une satisfaction future. La grille de thèmes a été construite après lecture des 500 commentaires, y compris ceux du jeu de test. La comparaison de C avec B peut donc être légèrement favorisée.

**Contrôle sur les autres scénarios.** La comparaison des modèles est refaite sur A et C, avec les mêmes règles : le tableau donne le modèle arrivé en tête de chaque comparaison. C'est un contrôle, qui ne change aucun choix.

    Note de satisfaction globale : 4 configurations calculées en 0,2 min.
    Satisfaction élevée ou non : 3 configurations calculées en 0,1 min.
    Note de satisfaction globale : 4 configurations calculées en 0,3 min.
    Satisfaction élevée ou non : 3 configurations calculées en 0,2 min.



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Objectif de prédiction</th>
      <th>Scénario</th>
      <th>Modèle arrivé en tête de la comparaison</th>
      <th>Critère</th>
      <th>Critère moyen du modèle arrivé en tête</th>
      <th>Critère moyen de la référence</th>
      <th>Verdict de la référence par rapport à la configuration retenue</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Note de satisfaction globale</td>
      <td>A (profil et usages)</td>
      <td>Ridge</td>
      <td>MAE</td>
      <td>0,843</td>
      <td>0,829</td>
      <td>Écart non concluant par rapport à la configuration retenue</td>
    </tr>
    <tr>
      <td>Note de satisfaction globale</td>
      <td>B (A, grille et assistance)</td>
      <td>LogisticAT</td>
      <td>MAE</td>
      <td>0,646</td>
      <td>0,829</td>
      <td>Moins bonne que la configuration retenue</td>
    </tr>
    <tr>
      <td>Note de satisfaction globale</td>
      <td>C (B, indicateurs de thèmes)</td>
      <td>LogisticAT</td>
      <td>MAE</td>
      <td>0,623</td>
      <td>0,829</td>
      <td>Moins bonne que la configuration retenue</td>
    </tr>
    <tr>
      <td>Satisfaction élevée ou non</td>
      <td>A (profil et usages)</td>
      <td>Régression logistique pondérée</td>
      <td>Exactitude équilibrée</td>
      <td>0,591</td>
      <td>0,500</td>
      <td>Moins bonne que la configuration retenue</td>
    </tr>
    <tr>
      <td>Satisfaction élevée ou non</td>
      <td>B (A, grille et assistance)</td>
      <td>Régression logistique pondérée</td>
      <td>Exactitude équilibrée</td>
      <td>0,691</td>
      <td>0,500</td>
      <td>Moins bonne que la configuration retenue</td>
    </tr>
    <tr>
      <td>Satisfaction élevée ou non</td>
      <td>C (B, indicateurs de thèmes)</td>
      <td>Régression logistique pondérée</td>
      <td>Exactitude équilibrée</td>
      <td>0,737</td>
      <td>0,500</td>
      <td>Moins bonne que la configuration retenue</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les mêmes modèles arrivent en tête sur B et sur C, pour les deux objectifs. Sur A, c'est encore la régression logistique pondérée pour le niveau de satisfaction. Pour la note de satisfaction globale, Ridge, le modèle de départ, reste en tête (MAE de 0,843) : aucun modèle ne le dépasse de façon établie. La médiane (0,829) ne s'en distingue pas : l'écart est non concluant. Sans les évaluations de la grille et de l'assistance, aucune amélioration par rapport à la médiane n'est établie pour la note de satisfaction globale.

### 2.3 Vérifier la généralisation et examiner les erreurs

La généralisation est vérifiée avant la décision définitive. Les erreurs sont ensuite examinées sur le modèle retenu, à partir des prédictions hors pli de la validation croisée : le jeu de test n'est pas utilisé.

#### 2.3.1 Vérifier le surapprentissage

Un modèle qui fait nettement mieux sur les soumissions qui l'ont entraîné que sur des soumissions nouvelles s'adapte peut-être trop au jeu d'apprentissage. La vérification se fait dans la validation croisée, sans nouveau modèle ni nouveau découpage : à chaque pli (10 plis, 10 répétitions), le modèle ajusté sur 9 plis est mesuré sur ces 9 plis (entraînement), puis sur le pli laissé de côté (validation), avec le critère de choix de l'objectif. L'**écart** est la différence entre les deux critères, positive si l'entraînement est meilleur. Sa **marge d'incertitude** est de deux erreurs-types du critère de validation (`NB_ERREURS_TYPES_MARGE` = 2). Cette marge est distincte de celle utilisée pour comparer deux configurations : elle porte ici sur l'écart entre les performances à l'entraînement et en validation.

**Règle de lecture, fixée avant le calcul.** Un signe de surapprentissage est relevé lorsque l'écart entre l'entraînement et la validation dépasse la marge. Ce seuil est une convention de décision, non un test statistique. La lecture comporte trois cas :

- **« Signe de surapprentissage »** si l'écart dépasse la marge ;
- sinon **« Pas d'amélioration nette par rapport à la référence sur l'entraînement »** si, à l'entraînement, le modèle ne fait pas mieux que la référence de plus que la marge ;
- sinon **« Pas de signe net de surapprentissage »** : un surapprentissage plus faible que la marge n'est pas exclu.

**Décision d'exclusion, prise après coup.** La décision de faire de ce signe un critère d'exclusion a été prise après l'examen initial des résultats. Elle doit donc être considérée comme une décision méthodologique adoptée après coup, et non comme une règle fixée avant le calcul.

**Configurations examinées.** Pour la note de satisfaction globale, LogisticAT sur le scénario B. Pour le niveau de satisfaction, les deux modèles de classification, sur les scénarios B et C (quatre configurations). Seule une configuration sans signe de surapprentissage peut être retenue.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Objectif de prédiction</th>
      <th>Modèle</th>
      <th>Scénario</th>
      <th>Critère</th>
      <th>Critère moyen sur l'entraînement</th>
      <th>Critère moyen sur la validation</th>
      <th>Écart (positif si l'entraînement est meilleur)</th>
      <th>Marge d'incertitude de l'écart</th>
      <th>Lecture</th>
      <th>Décision</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Note de satisfaction globale</td>
      <td>LogisticAT</td>
      <td>B</td>
      <td>MAE</td>
      <td>0,587</td>
      <td>0,646</td>
      <td>0,05851</td>
      <td>0,08023</td>
      <td>Pas de signe net de surapprentissage</td>
      <td>Retenue</td>
    </tr>
    <tr>
      <td>Satisfaction élevée ou non</td>
      <td>Régression logistique pondérée</td>
      <td>C</td>
      <td>Exactitude équilibrée</td>
      <td>0,806</td>
      <td>0,737</td>
      <td>0,06913</td>
      <td>0,05382</td>
      <td>Signe de surapprentissage</td>
      <td>Écartée</td>
    </tr>
    <tr>
      <td>Satisfaction élevée ou non</td>
      <td>Régression logistique pondérée</td>
      <td>B</td>
      <td>Exactitude équilibrée</td>
      <td>0,753</td>
      <td>0,691</td>
      <td>0,06187</td>
      <td>0,05633</td>
      <td>Signe de surapprentissage</td>
      <td>Écartée</td>
    </tr>
    <tr>
      <td>Satisfaction élevée ou non</td>
      <td>Forêt peu profonde pondérée</td>
      <td>C</td>
      <td>Exactitude équilibrée</td>
      <td>0,851</td>
      <td>0,700</td>
      <td>0,15104</td>
      <td>0,05606</td>
      <td>Signe de surapprentissage</td>
      <td>Écartée</td>
    </tr>
    <tr>
      <td>Satisfaction élevée ou non</td>
      <td>Forêt peu profonde pondérée</td>
      <td>B</td>
      <td>Exactitude équilibrée</td>
      <td>0,856</td>
      <td>0,677</td>
      <td>0,17920</td>
      <td>0,05707</td>
      <td>Signe de surapprentissage</td>
      <td>Écartée</td>
    </tr>
  </tbody>
</table>


    Note de satisfaction globale : LogisticAT retenu (scénario B, encodage ordinal).
    Satisfaction élevée ou non : aucune configuration retenue.


**Résultat.**

- **Note de satisfaction globale.** LogisticAT (scénario B) ne présente pas de signe net de surapprentissage : l'écart de 0,05851 reste sous la marge de 0,08023. Cette configuration est **retenue**.
- **Niveau de satisfaction.** Les quatre configurations candidates présentent un signe de surapprentissage. Pour la régression logistique pondérée, l'écart dépasse la marge de peu (0,06913 pour une marge de 0,05382 sur le scénario C). Pour la forêt peu profonde pondérée, il la dépasse nettement (0,17920 pour une marge de 0,05707 sur le scénario B). **Aucune n'est donc retenue** : il n'y a pas de modèle de classification pour prédire le niveau de satisfaction.

L'exactitude équilibrée de la régression logistique pondérée en validation (0,737 sur C, 0,691 sur B) ne suffit pas à la retenir : les résultats des comparaisons précédentes restent ceux de configurations arrivées en tête à titre provisoire.

#### 2.3.2 Analyser les erreurs de prédiction de la note de satisfaction globale

La matrice de confusion croise la note réelle (en ligne) et la note prédite (en colonne). Chaque répétition en donne une sur les 350 soumissions ; la figure montre la **moyenne** des 10 répétitions : les nombres sont des **effectifs moyens** et la couleur donne la **part** de la note réelle (chaque ligne totalise 100 %).

Le premier tableau donne, pour chaque note réelle, la **précision** (part des soumissions prédites avec cette note qui l'ont réellement), le **rappel** (part des soumissions de cette note qui sont retrouvées) et le **F1** (leur moyenne harmonique), moyens sur les 10 répétitions. La **moyenne macro** donne le même poids à chaque note. Le second tableau donne la RMSE, qui pénalise davantage les erreurs de plusieurs points que la MAE. Ces indicateurs servent à analyser les erreurs : la MAE reste le critère de choix.



![png](06_modelisation_files/06_modelisation_105_0.png)




<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Note de satisfaction globale réelle</th>
      <th>Effectif</th>
      <th>Précision moyenne</th>
      <th>Rappel moyen</th>
      <th>F1 moyen</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>16</td>
      <td>0,483</td>
      <td>0,088</td>
      <td>0,147</td>
    </tr>
    <tr>
      <td>2</td>
      <td>21</td>
      <td>0,493</td>
      <td>0,143</td>
      <td>0,221</td>
    </tr>
    <tr>
      <td>3</td>
      <td>57</td>
      <td>0,287</td>
      <td>0,253</td>
      <td>0,269</td>
    </tr>
    <tr>
      <td>4</td>
      <td>113</td>
      <td>0,385</td>
      <td>0,560</td>
      <td>0,456</td>
    </tr>
    <tr>
      <td>5</td>
      <td>143</td>
      <td>0,676</td>
      <td>0,598</td>
      <td>0,635</td>
    </tr>
    <tr>
      <td>Moyenne macro</td>
      <td>—</td>
      <td>0,465</td>
      <td>0,328</td>
      <td>0,345</td>
    </tr>
  </tbody>
</table>



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Modèle</th>
      <th>RMSE moyenne (en points de note)</th>
      <th>Écart-type entre répétitions</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Référence (médiane)</td>
      <td>1,106</td>
      <td>0,000</td>
    </tr>
    <tr>
      <td>LogisticAT</td>
      <td>0,989</td>
      <td>0,012</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les notes rares sont peu retrouvées : le rappel est de 0,088 pour la note 1 et de 0,143 pour la note 2, alors que les notes 4 et 5 ont les meilleurs F1 (0,456 et 0,635). La moyenne macro du F1 (0,345) est bien plus basse, car chaque note pèse autant. Pour les notes 3, 4 et 5, les erreurs vont surtout vers les notes voisines.

La RMSE de LogisticAT (0,989) est plus petite que celle de la référence (1,106) ; elle ne sert pas à choisir.

#### 2.3.3 Examiner le niveau de satisfaction déduit de la note prédite

Aucun modèle de classification n'est retenu, mais la note prédite par LogisticAT donne un niveau de satisfaction : **faible à modérée** pour une note prédite de 1, 2 ou 3, **élevée** pour une note prédite de 4 ou 5 (`SEUIL_SATISFACTION` = 4). Ce niveau est une transformation directe des prédictions hors pli de l'analyse précédente : il n'y a ni nouvel entraînement, ni nouvelle variable, ni réglage du seuil. Le niveau réel suit la même règle sur la note de satisfaction globale réelle.

Cette évaluation est **secondaire** : elle mesure un niveau déduit de la note, non les performances d'un modèle de classification indépendant. Le premier tableau donne l'exactitude équilibrée, moyenne des rappels des deux niveaux ; la référence prédit la note médiane (4) pour toutes les soumissions, donc toujours « élevée ». Le second donne la précision, le rappel et le F1 de chaque niveau, avec leur moyenne macro ; la figure montre la matrice de confusion moyenne des 10 répétitions.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Note prédite par</th>
      <th>Exactitude équilibrée moyenne du niveau déduit</th>
      <th>Erreur-type de l'exactitude équilibrée</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>LogisticAT</td>
      <td>0,653</td>
      <td>0,027</td>
    </tr>
    <tr>
      <td>Référence (médiane)</td>
      <td>0,500</td>
      <td>0,000</td>
    </tr>
  </tbody>
</table>



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Niveau de satisfaction réel</th>
      <th>Effectif</th>
      <th>Précision moyenne</th>
      <th>Rappel moyen</th>
      <th>F1 moyen</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Faible à modérée</td>
      <td>94</td>
      <td>0,624</td>
      <td>0,393</td>
      <td>0,481</td>
    </tr>
    <tr>
      <td>Élevée</td>
      <td>256</td>
      <td>0,804</td>
      <td>0,912</td>
      <td>0,855</td>
    </tr>
    <tr>
      <td>Moyenne macro</td>
      <td>—</td>
      <td>0,714</td>
      <td>0,653</td>
      <td>0,668</td>
    </tr>
  </tbody>
</table>




![png](06_modelisation_files/06_modelisation_108_2.png)



**Résultat.** L'exactitude équilibrée du niveau déduit est de 0,653, contre 0,500 pour la référence, qui prédit toujours « élevée ». Le niveau « élevée » est bien retrouvé (rappel de 0,912), mais le niveau « faible à modérée » l'est dans moins de la moitié des cas (rappel de 0,393). Cette évaluation reste secondaire et ne justifie pas de considérer le niveau comme une prédiction aussi fiable que la note.

### 2.4 Évaluer le modèle retenu sur le jeu de test

LogisticAT (scénario B, encodage ordinal) et sa référence sont ajustés une seule fois sur les 350 soumissions d'apprentissage, puis mesurés sur les 150 soumissions du jeu de test. Aucun réglage ni aucun choix ne dépend de ces résultats.

La comparaison garde la même règle (gain, marge de deux erreurs-types du gain, mêmes verdicts), calculée sur les 150 soumissions : il n'y a qu'un seul ajustement, donc pas de répétitions. LogisticAT est la configuration retenue : le gain de la ligne « Référence (médiane) » est donc celui de la référence par rapport à LogisticAT, négatif quand la référence fait moins bien. Cette méthode est fixée avant le calcul. L'erreur-type de la MAE de test est l'incertitude due au nombre de soumissions du jeu de test. La MAE moyenne en validation croisée est rappelée pour comparaison.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Modèle</th>
      <th>MAE moyenne en validation croisée (350 lignes)</th>
      <th>MAE sur le jeu de test (150 lignes)</th>
      <th>Erreur-type de la MAE de test</th>
      <th>Gain</th>
      <th>Marge d'incertitude du gain</th>
      <th>Verdict par rapport à la configuration retenue</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>LogisticAT</td>
      <td>0,646</td>
      <td>0,620</td>
      <td>0,054</td>
      <td>0,00000</td>
      <td>—</td>
      <td>Configuration retenue</td>
    </tr>
    <tr>
      <td>Référence (médiane)</td>
      <td>0,829</td>
      <td>0,840</td>
      <td>0,061</td>
      <td>-0,22000</td>
      <td>0,12673</td>
      <td>Moins bonne que la configuration retenue</td>
    </tr>
  </tbody>
</table>


**Résultat.** Sur le jeu de test, la MAE de LogisticAT est de 0,620, contre 0,840 pour la référence. Le gain de la référence par rapport à LogisticAT est de −0,22000, pour une marge de 0,12673 : la référence fait moins bien de façon établie, donc l'amélioration apportée par LogisticAT est établie. La MAE de test n'est pas moins bonne que celle de la validation croisée (0,620 contre 0,646) : l'écart de 0,026 est inférieur à l'erreur-type de la MAE de test (0,054), et avec 150 soumissions il ne permet de conclure ni à un surapprentissage ni à son absence.

**Indicateurs complémentaires.** La matrice de confusion, la précision, le rappel et le F1 de chaque note, puis la RMSE sont mesurés sur le jeu de test, comme en validation croisée. Ils ne servent pas à choisir.



![png](06_modelisation_files/06_modelisation_114_0.png)




<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Note de satisfaction globale réelle</th>
      <th>Effectif</th>
      <th>Précision</th>
      <th>Rappel</th>
      <th>F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>7</td>
      <td>1,000</td>
      <td>0,143</td>
      <td>0,250</td>
    </tr>
    <tr>
      <td>2</td>
      <td>10</td>
      <td>0,400</td>
      <td>0,200</td>
      <td>0,267</td>
    </tr>
    <tr>
      <td>3</td>
      <td>24</td>
      <td>0,333</td>
      <td>0,250</td>
      <td>0,286</td>
    </tr>
    <tr>
      <td>4</td>
      <td>48</td>
      <td>0,347</td>
      <td>0,521</td>
      <td>0,417</td>
    </tr>
    <tr>
      <td>5</td>
      <td>61</td>
      <td>0,667</td>
      <td>0,590</td>
      <td>0,626</td>
    </tr>
    <tr>
      <td>Moyenne macro</td>
      <td>—</td>
      <td>0,549</td>
      <td>0,341</td>
      <td>0,369</td>
    </tr>
  </tbody>
</table>



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Indicateur</th>
      <th>LogisticAT</th>
      <th>Référence (médiane)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>RMSE (en points de note)</td>
      <td>0,906</td>
      <td>1,120</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les notes 4 et 5 ont à nouveau les meilleurs F1 (0,417 et 0,626), alors que les notes 1 à 3 ont des F1 de 0,250 à 0,286, pour 7, 10 et 24 soumissions de test. La précision de la note 1 (1,000) repose sur une seule prédiction. La moyenne macro du F1 est de 0,369, contre 0,345 en validation croisée. La RMSE de LogisticAT (0,906) est plus petite que celle de la référence (1,120). Avec si peu de soumissions pour les notes rares, ces indicateurs sont très incertains.

**Niveau de satisfaction déduit de la note prédite.** Le seuil de 4 (`SEUIL_SATISFACTION`) est appliqué aux notes prédites sur le jeu de test : aucun nouvel ajustement, aucun réglage. Comme en validation croisée, c'est une évaluation secondaire d'un niveau déduit de la note, et non la performance d'un modèle de classification. Le premier tableau rappelle l'exactitude équilibrée de la validation croisée ; le second donne la précision, le rappel et le F1 de chaque niveau, avec leur moyenne macro ; la figure montre la matrice de confusion.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Note prédite par</th>
      <th>Exactitude équilibrée moyenne en validation croisée (350 lignes)</th>
      <th>Exactitude équilibrée sur le jeu de test (150 lignes)</th>
      <th>Erreur-type de l'exactitude équilibrée de test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>LogisticAT</td>
      <td>0,653</td>
      <td>0,692</td>
      <td>0,040</td>
    </tr>
    <tr>
      <td>Référence (médiane)</td>
      <td>0,500</td>
      <td>0,500</td>
      <td>0,000</td>
    </tr>
  </tbody>
</table>



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Niveau de satisfaction réel</th>
      <th>Effectif</th>
      <th>Précision</th>
      <th>Rappel</th>
      <th>F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Faible à modérée</td>
      <td>41</td>
      <td>0,750</td>
      <td>0,439</td>
      <td>0,554</td>
    </tr>
    <tr>
      <td>Élevée</td>
      <td>109</td>
      <td>0,817</td>
      <td>0,945</td>
      <td>0,877</td>
    </tr>
    <tr>
      <td>Moyenne macro</td>
      <td>—</td>
      <td>0,784</td>
      <td>0,692</td>
      <td>0,715</td>
    </tr>
  </tbody>
</table>




![png](06_modelisation_files/06_modelisation_117_2.png)



**Résultat.** L'exactitude équilibrée du niveau déduit est de 0,692 sur le jeu de test (erreur-type de 0,040), contre 0,653 en validation croisée : l'écart de 0,039 est du même ordre que l'erreur-type et ne permet pas de conclure à une différence. Le profil est le même qu'en validation croisée : le niveau « élevée » est très bien retrouvé (rappel de 0,945), le niveau « faible à modérée » l'est à moins de la moitié (rappel de 0,439), avec une précision de 0,750. La référence reste à 0,500.

### 2.5 Enregistrer le modèle retenu

LogisticAT est enregistré dans le dossier `models/` (`FICHIER_MODELE_NOTE`), tel qu'il vient d'être évalué : ajusté sur les 350 soumissions d'apprentissage. Le fichier (joblib) contient le modèle complet (préparation des variables, puis modèle : une seule étape de prédiction à partir des variables brutes), les noms et l'ordre des variables d'entrée, le scénario et l'encodage, les hyperparamètres (valeurs de `config.py`), les scores du jeu de test et les versions de Python et des bibliothèques. Un modèle se recharge avec les mêmes versions.

Le fichier est rechargé, puis ses prédictions sur le jeu de test sont comparées à celles du modèle évalué.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Fichier</th>
      <th>Modèle</th>
      <th>Scénario</th>
      <th>Encodage</th>
      <th>Variables d'entrée</th>
      <th>Taille (Ko)</th>
      <th>Mêmes prédictions après rechargement</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>models/modele_note_satisfaction.joblib</td>
      <td>LogisticAT</td>
      <td>B</td>
      <td>ordinal</td>
      <td>22</td>
      <td>30</td>
      <td>oui</td>
    </tr>
  </tbody>
</table>


    Versions enregistrées avec le modèle : python 3.12.10, scikit-learn 1.9.1, mord 0.7, pandas 3.1.1, numpy 2.5.4, joblib 1.6.0.


**Résultat.** Le modèle est enregistré et redonne les mêmes prédictions après rechargement.

**Lecture d'ensemble.**

**Modèle final.** LogisticAT, scénario B et encodage ordinal, est retenu pour prédire la note de satisfaction globale. Il améliore la référence en validation croisée et sur le jeu de test, sans signe net de surapprentissage. Il est enregistré après ajustement sur les 350 soumissions d'apprentissage.

**Niveau de satisfaction.** Aucun modèle de classification indépendant n'est retenu : les quatre configurations examinées présentent un signe de surapprentissage. Le niveau est néanmoins déduit de la note prédite, avec le seuil de 4, et évalué à titre secondaire.
