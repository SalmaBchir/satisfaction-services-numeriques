<!-- Export de 07_explicabilite.ipynb sans le code. Empreinte du notebook : 8344726d1de6fa32. -->
# 07 – Explicabilité des prédictions

**Service étudié :** Amazon France (site amazon.fr et application). **Projet :** prédire et expliquer la satisfaction des utilisateurs.

## Objectif de ce notebook

Ce notebook explique les prédictions du modèle retenu pour la note de satisfaction globale (LogisticAT, scénario B), puis prépare ce dont l'application a besoin pour expliquer chaque prédiction.

La méthode SHAP attribue à chacune des 22 variables une contribution positive, négative ou nulle à la note de satisfaction globale prédite par le modèle, par rapport à une valeur de référence. Les contributions sont calculées sur les 150 observations de test ; les 350 observations d'apprentissage servent de référence.

| Section | Contenu |
|:---:|---|
| 1 | Préparer l'explication des prédictions |
| 2 | Calculer les contributions des variables |
| 3 | Interpréter les prédictions |
| 4 | Rappeler les limites et préparer l'application |

## 1. Préparer l'explication des prédictions

Cette section permet de recharger le modèle retenu, de justifier la méthode SHAP, puis de définir la quantité expliquée et la valeur de référence.

### 1.1 Recharger le modèle retenu et les données

Le modèle est rechargé depuis le fichier enregistré lors de la modélisation, avec le même découpage reproductible (350 observations d'apprentissage, 150 de test).

LogisticAT utilise l'encodage **ordinal** de la zone de résidence et de la fréquence d'utilisation : les modalités reçoivent des codes croissants, et chaque passage à la modalité suivante modifie le score du même pas. L'ordre de la zone de résidence (rural, ville moyenne, grande ville) suit la taille de l'agglomération : c'est un choix de modélisation, car ces modalités décrivent aussi des types de territoires.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Modèle</th>
      <th>Scénario</th>
      <th>Encodage</th>
      <th>Variables d'entrée</th>
      <th>Observations d'apprentissage</th>
      <th>Observations de test</th>
      <th>MAE sur les 150 observations de test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>LogisticAT</td>
      <td>B</td>
      <td>ordinal</td>
      <td>22</td>
      <td>350</td>
      <td>150</td>
      <td>0,620</td>
    </tr>
  </tbody>
</table>


### 1.2 Justifier le choix de la méthode SHAP

Le modèle retenu prédit une probabilité pour chacune des cinq notes de satisfaction globale, puis en déduit la note prédite. Ses coefficients portent sur des variables préparées (mises à l'échelle, transformées en indicatrices) et ne se lisent pas directement en points de note de satisfaction globale.

La méthode **SHAP** répond à la question de l'application : pour une observation, quelle contribution, positive ou négative, chaque variable apporte-t-elle à la note prédite, par rapport à une valeur de référence ? Elle fonctionne à partir des prédictions du modèle, explique chaque observation et mesure l'importance globale des variables (moyenne de leurs contributions en valeur absolue).

L'explicateur `shap.PermutationExplainer` ajoute les variables une à une, dans un ordre aléatoire (une permutation, parcourue aussi à l'envers), en remplaçant celles qui ne sont pas encore ajoutées par les valeurs d'observations de référence. La contribution d'une variable est la variation de la note prédite qui lui est attribuée, moyennée sur plusieurs permutations.

### 1.3 Définir la note de satisfaction globale prédite et la valeur de référence

**Quantité expliquée.** L'explication porte sur la **note de satisfaction globale prédite** (`predict`) : un entier de 1 à 5, celui que l'application affiche et dont la MAE mesure l'erreur. Pour LogisticAT, c'est la première note k dont la probabilité cumulée P(1) + … + P(k) atteint au moins 50 % (médiane de la distribution des probabilités) ; elle peut donc différer de la note la plus probable. Elle change quand cette probabilité cumulée franchit le seuil de 50 % : SHAP observe ces changements lorsque les valeurs d'une variable sont remplacées par celles des 350 observations de référence, et leur moyenne sur les permutations donne des contributions décimales, éventuellement nulles.

**Valeur de référence.** C'est la moyenne des notes de satisfaction globale prédites pour les 350 observations d'apprentissage : les notes prédites étant entières, cette moyenne est décimale et aucune observation n'a reçu cette valeur. Ce n'est pas une moyenne des notes attribuées par les utilisateurs. Chaque contribution se lit par rapport à elle :

note de satisfaction globale prédite pour une observation = valeur de référence + somme des contributions des 22 variables.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Note de satisfaction globale prédite</th>
      <th>Effectif sur les 350 observations d'apprentissage</th>
      <th>Effectif sur les 150 observations de test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>3</td>
      <td>1</td>
    </tr>
    <tr>
      <td>2</td>
      <td>7</td>
      <td>5</td>
    </tr>
    <tr>
      <td>3</td>
      <td>45</td>
      <td>18</td>
    </tr>
    <tr>
      <td>4</td>
      <td>164</td>
      <td>72</td>
    </tr>
    <tr>
      <td>5</td>
      <td>131</td>
      <td>54</td>
    </tr>
  </tbody>
</table>


    Valeur de référence du modèle (moyenne des notes prédites sur les 350 observations d'apprentissage) : 4,18.


## 2. Calculer les contributions des variables

Cette section calcule la contribution de chaque variable à la prédiction de chaque observation de test, puis vérifie que la valeur de référence et ces contributions retrouvent la note de satisfaction globale prédite.

### 2.1 Estimer les contributions pour les 150 observations de test

Deux réglages de `config.py` encadrent le calcul : le nombre de permutations par observation (`NB_PERMUTATIONS` = 20), qui précise l'estimation mais allonge le calcul, et la graine du hasard (`GRAINE_EXPLICATION` = 42), qui rend les résultats reproductibles. Les variables qualitatives sont remplacées par le rang de leur modalité le temps du calcul, puis retrouvées avant chaque prédiction : le modèle reçoit toujours les variables d'origine. Les 350 observations d'apprentissage servent toutes de référence. Le calcul prend quelques minutes.

    Contributions de 22 variables calculées pour 150 observations de test en 1051 s (20 permutations, graine 42).


### 2.2 Vérifier l'additivité des contributions

Pour chaque observation de test, la valeur de référence et la somme des contributions doivent retrouver la note de satisfaction globale prédite par le modèle, à la précision numérique près (écart inférieur à 10⁻⁹). La valeur de référence calculée par SHAP doit aussi correspondre à celle définie plus haut, soit la moyenne des notes prédites des 350 observations d'apprentissage : cela confirme que toutes servent de référence (le masqueur de SHAP n'en utilise que 100 par défaut).

    Écart maximal entre la note de satisfaction globale prédite et « valeur de référence + somme des contributions » : 4,4e-16 (sur 150 observations de test).


**Résultat.** L'égalité est vérifiée pour les 150 observations de test, à la précision numérique près : les contributions décrivent complètement l'écart entre chaque observation et la valeur de référence.

## 3. Interpréter les prédictions

Cette section lit les contributions : quelles variables comptent le plus et dans quel sens, comment se lit l'explication de trois prédictions individuelles, ce que donne la comparaison avec l'analyse descriptive, puis si le classement des variables est stable.

### 3.1 Mesurer l'importance et le sens des contributions

L'**importance** d'une variable est la moyenne, sur les 150 observations de test, de ses contributions en valeur absolue, en points de note de satisfaction globale prédite. Le graphique montre les 12 variables les plus importantes (importance entre parenthèses). Chaque point est une observation de test : à droite, la variable augmente la note prédite ; à gauche, elle la diminue ; plus la couleur est foncée, plus la valeur de la variable est élevée. Les variables qualitatives sans ordre naturel (statut professionnel, équipement numérique) et les valeurs non renseignées sont en gris.



![png](07_explicabilite_files/07_explicabilite_17_0.png)



    Part de l'importance totale portée par les 6 premières variables : 62 %.


**Résultat.** Deux variables dominent, presque à égalité : la qualité du service rendu (importance de 0,235) et le nombre de problèmes (0,234), suivies de la note du service client (0,173) et de la sécurité perçue (0,164). Les 6 premières variables portent 62 % de l'importance totale. Le sens est cohérent : une qualité du service rendu, une sécurité perçue, une disponibilité et une note du service client élevées font monter la note de satisfaction globale prédite, alors qu'un nombre de problèmes élevé la fait baisser. Les contributions négatives sont plus fortes que les positives (jusqu'à −1,12, contre +0,48 au plus). Les points forment des amas séparés : la note prédite étant un entier, elle ne change que lorsqu'une variable fait franchir un seuil de probabilité cumulée.

### 3.2 Expliquer trois prédictions individuelles

Trois observations de test montrent comment lire une explication individuelle : celle dont la note de satisfaction globale prédite est la plus basse, celle dont elle est la plus haute (avec, parmi les observations prédites à 5, la plus forte probabilité de la note 5) et celle dont elle s'écarte le plus de la note de satisfaction globale réelle (la première du jeu de test en cas d'égalité). Chaque graphique montre les 8 variables aux contributions les plus fortes, avec leur valeur pour l'observation, et regroupe les autres : en bleu, la variable fait monter la note prédite par rapport à la valeur de référence ; en orange, elle la fait baisser.



![png](07_explicabilite_files/07_explicabilite_20_0.png)





![png](07_explicabilite_files/07_explicabilite_20_1.png)





![png](07_explicabilite_files/07_explicabilite_20_2.png)



**Résultat.** Les trois observations se lisent de la même façon : la somme des contributions est l'écart entre la note de satisfaction globale prédite et la valeur de référence (4,18).

- **Note de satisfaction globale prédite la plus basse (1 ; réelle : 1).** Écart avec la valeur de référence : −3,18. Une qualité du service rendu de 2 (−0,78), 4 problèmes (−0,64), une sécurité perçue de 2 (−0,58) et une disponibilité de 3 (−0,33) tirent la note prédite vers le bas.
- **Note de satisfaction globale prédite la plus haute, avec la probabilité de la note 5 la plus forte (5 ; réelle : 5).** Écart : +0,82. Les contributions sont plus faibles que pour l'observation précédente, car la valeur de référence est déjà proche du maximum de 5. Les plus fortes sont une qualité du service rendu de 5 (+0,20), une note du service client de 5 (+0,15), une sécurité perçue de 5 (+0,12) et l'absence de problème (+0,10).
- **Plus grand écart avec la note de satisfaction globale réelle (prédite : 4 ; réelle : 1).** Deux observations ont cet écart de 3 points ; la première du jeu de test est présentée. Une qualité du service rendu de 3 (−0,35) et la présence d'une note du service client (−0,23) font baisser la note prédite ; une sécurité perçue de 5 (+0,21), l'absence de problème (+0,18) et une disponibilité de 5 (+0,12) la font monter : l'écart avec la valeur de référence n'est que de −0,18. Aucune des 22 variables ne conduit le modèle à prédire une satisfaction aussi faible : l'explication montre ce que le modèle prend en compte, pas ce qui a motivé la note de satisfaction globale réelle.

### 3.3 Comparer avec l'analyse descriptive

Trois notions sont à distinguer : l'**association observée** (analyse descriptive, variable par variable), l'**importance pour le modèle** (qui tient compte des autres variables) et la **contribution à une prédiction individuelle**. Le tableau place l'importance des 10 premières variables à côté de leur association avec la satisfaction globale (corrélation de Spearman pour les variables ordonnées, écart de part de satisfaction élevée entre groupes pour les autres), afin de voir si le modèle s'appuie sur les mêmes signaux que les données.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable</th>
      <th>Importance (150 observations de test)</th>
      <th>Association observée avec la satisfaction globale (500 observations)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Qualité du service rendu</td>
      <td>0,235</td>
      <td>corrélation positive modérée (rho = 0,49)</td>
    </tr>
    <tr>
      <td>Nombre de problèmes</td>
      <td>0,234</td>
      <td>corrélation négative modérée (rho = -0,32)</td>
    </tr>
    <tr>
      <td>Note du service client</td>
      <td>0,173</td>
      <td>corrélation positive modérée (rho = 0,43)</td>
    </tr>
    <tr>
      <td>Sécurité perçue</td>
      <td>0,164</td>
      <td>corrélation positive modérée (rho = 0,40)</td>
    </tr>
    <tr>
      <td>Présence d'une note du service client</td>
      <td>0,128</td>
      <td>écart de 5,2 points entre groupes</td>
    </tr>
    <tr>
      <td>Disponibilité</td>
      <td>0,119</td>
      <td>corrélation positive modérée (rho = 0,37)</td>
    </tr>
    <tr>
      <td>Statut professionnel</td>
      <td>0,093</td>
      <td>écart de 2,1 points entre groupes</td>
    </tr>
    <tr>
      <td>Zone de résidence</td>
      <td>0,092</td>
      <td>corrélation négative faible (rho = -0,01)</td>
    </tr>
    <tr>
      <td>Équipement numérique</td>
      <td>0,078</td>
      <td>écart de 1,8 point entre groupes</td>
    </tr>
    <tr>
      <td>Durée d'une session</td>
      <td>0,070</td>
      <td>corrélation positive faible (rho = 0,06)</td>
    </tr>
  </tbody>
</table>


**Résultat.** Les variables qui ressortent le plus dans l'analyse descriptive (qualité du service rendu, note du service client, sécurité perçue, disponibilité, nombre de problèmes) sont aussi parmi les plus importantes pour le modèle. Trois écarts méritent attention :

- le nombre de problèmes est presque à égalité avec la qualité du service rendu (0,234 contre 0,235), alors que son association observée (rho = −0,32) est plus faible que celle de cinq autres variables ;
- la fiabilité, associée à la satisfaction globale (rho = 0,38), n'a qu'une importance de 0,050, sans doute parce que d'autres perceptions du service portent déjà son information ;
- la zone de résidence (0,092) et le statut professionnel (0,093), dont l'association observée est faible (rho = −0,01 pour la zone de résidence, soit pratiquement aucune tendance ; écart de 2,1 points entre groupes pour le statut professionnel), ont une importance du même ordre que la disponibilité (0,119) : à interpréter avec prudence, comme le rappellent les limites ci-dessous.

Ces écarts ne permettent pas de conclure qu'une variable détermine la satisfaction : l'importance décrit le comportement du modèle, pas un effet réel sur les utilisateurs.

### 3.4 Contrôler la stabilité du classement des variables

Le classement des variables repose sur `NB_PERMUTATIONS` = 20 permutations et sur une graine. Pour vérifier qu'il ne dépend pas du hasard du calcul dans les conditions testées, les contributions des mêmes 150 observations de test sont recalculées avec une autre graine (`GRAINE_EXPLICATION` + 1 = 43) et le même nombre de permutations (calcul aussi long que le premier), puis les importances sont comparées.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable</th>
      <th>Importance avec la graine 42</th>
      <th>Importance avec la graine 43</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Qualité du service rendu</td>
      <td>0,235</td>
      <td>0,236</td>
    </tr>
    <tr>
      <td>Nombre de problèmes</td>
      <td>0,234</td>
      <td>0,234</td>
    </tr>
    <tr>
      <td>Note du service client</td>
      <td>0,173</td>
      <td>0,171</td>
    </tr>
    <tr>
      <td>Sécurité perçue</td>
      <td>0,164</td>
      <td>0,166</td>
    </tr>
    <tr>
      <td>Présence d'une note du service client</td>
      <td>0,128</td>
      <td>0,129</td>
    </tr>
    <tr>
      <td>Disponibilité</td>
      <td>0,119</td>
      <td>0,119</td>
    </tr>
    <tr>
      <td>Statut professionnel</td>
      <td>0,093</td>
      <td>0,091</td>
    </tr>
    <tr>
      <td>Zone de résidence</td>
      <td>0,092</td>
      <td>0,093</td>
    </tr>
    <tr>
      <td>Équipement numérique</td>
      <td>0,078</td>
      <td>0,078</td>
    </tr>
    <tr>
      <td>Durée d'une session</td>
      <td>0,070</td>
      <td>0,070</td>
    </tr>
  </tbody>
</table>


    Variables qui gardent le même rang : 20 sur 22. Écart maximal entre les deux importances : 0,0024 point. Écart sur une contribution individuelle : 0,007 point en moyenne, 0,090 point au maximum.


**Résultat.** Avec une autre graine (43) et le même nombre de permutations, 20 variables sur 22 gardent le même rang. Les deux qui changent, le statut professionnel et la zone de résidence (0,093 et 0,092), sont presque à égalité et s'échangent : les 6 premières variables restent dans le même ordre et les importances ne diffèrent que de 0,0024 au plus. Les contributions individuelles varient en moyenne de 0,007 point, d'au plus 0,090 point : le dixième de point est l'ordre de grandeur de l'incertitude sur une contribution individuelle, plus élevée que pour une note décimale parce que la note prédite est un entier. Le classement ne dépend donc pas du hasard du calcul pour ces deux réglages et ce modèle ; ce n'est pas une garantie générale de stabilité de SHAP.

## 4. Rappeler les limites et préparer l'application

Cette section permet de rappeler ce que l'explication ne dit pas, puis d'enregistrer ce dont l'application a besoin pour expliquer une nouvelle observation.

### 4.1 Rappeler les limites de l'explication

| Limite | Ce qu'elle implique |
|---|---|
| **Associations, pas causes** | Une contribution décrit le comportement du modèle. Elle ne prouve pas qu'améliorer une variable ferait augmenter la satisfaction réelle d'un utilisateur. |
| **Note entière** | SHAP explique la note prédite, un entier de 1 à 5 ; les contributions sont décimales car estimées en moyenne sur plusieurs permutations et sur les 350 observations de référence, et peuvent être nulles. Elles décrivent ce qui conduit le modèle à cette note, pas comment chaque variable déplace les probabilités des cinq notes : une variable peut les modifier sans changer la note prédite. |
| **Estimation** | `NB_PERMUTATIONS` = 20 et `GRAINE_EXPLICATION` = 42 rendent le résultat reproductible. Une autre graine ne change pas l'ordre des 6 premières variables, mais modifie les contributions individuelles de 0,090 point au plus (contrôle effectué). |
| **Variables corrélées** | Quand plusieurs variables portent une information proche (qualité du service rendu, sécurité perçue, fiabilité, disponibilité), leur contribution peut être répartie entre elles. Le calcul considère aussi des combinaisons de réponses parfois peu réalistes, car les variables sont masquées indépendamment. |
| **Petites contributions** | Celles des variables de rang bas ou d'association observée faible (zone de résidence, statut professionnel) peuvent refléter des particularités des 350 observations d'apprentissage : ne pas en tirer de conclusion. |
| **Commentaires libres** | Les indicateurs de thèmes testés dans le scénario C ne figurent pas parmi les 22 variables du modèle final. La troisième observation illustre une limite : ses variables ne suffisent pas à retrouver la note de satisfaction globale réelle. |
| **Portée** | L'explication vaut pour ce modèle (MAE de 0,620 sur le jeu de test), avec ses 22 variables et l'encodage ordinal pour les variables ordinales. |

### 4.2 Enregistrer les observations de référence

Pour expliquer une nouvelle observation, l'application a besoin du modèle, déjà enregistré, et des observations de référence. Les 22 variables d'entrée des 350 observations d'apprentissage, sans commentaire libre, sont enregistrées dans `models/reference_explication.joblib` (`FICHIER_REFERENCE_EXPLICATION`), puis rechargées pour vérifier qu'elles sont identiques.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Fichier</th>
      <th>Observations</th>
      <th>Variables d'entrée</th>
      <th>Taille (Ko)</th>
      <th>Identique après rechargement</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>models/reference_explication.joblib</td>
      <td>350</td>
      <td>22</td>
      <td>83</td>
      <td>oui</td>
    </tr>
  </tbody>
</table>


**Lecture d'ensemble.** Le modèle explique ses prédictions surtout par le nombre de problèmes et par la perception du service (qualité, sécurité, disponibilité, service client), les mêmes signaux que ceux de l'analyse descriptive. La valeur de référence et les contributions retrouvent la note de satisfaction globale prédite par le modèle, à la précision numérique près ; le calcul se reproduit avec la même graine et les 6 premières variables restent les mêmes avec une autre graine. Les contributions décrivent le modèle, pas des causes, et les contributions de faible amplitude ne doivent pas être surinterprétées. L'application chargera le modèle et les 350 observations de référence afin d'expliquer chaque nouvelle prédiction à partir des contributions des variables.
