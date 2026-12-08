<!-- Export de 02_exploration_initiale.ipynb sans le code. Empreinte du notebook : 62545bc2d8e5bcb7. -->
# 02 – Exploration initiale des données brutes

**Service étudié :** Amazon France (site amazon.fr et application). **Projet :** prédire et expliquer la satisfaction des utilisateurs.

## Objectif de ce notebook

Explorer les données brutes et repérer les anomalies et les points de vigilance, sans les modifier. Pour chaque cas, le notebook donne le nombre de lignes concernées, leur proportion dans la collecte et l'impact d'une exclusion théorique.

Les observations sont repérées par leur **index dans le DataFrame** (ligne du CSV = index + 2).

| Section | Contenu |
|:---:|---|
| 1 | Classer les variables selon leur nature |
| 2 | Repérer les anomalies |
| 3 | Signaler les points de vigilance |
| 4 | Repérer les données personnelles dans les commentaires |
| 5 | Synthétiser les points repérés et mesurer l'impact des exclusions théoriques |

Ce notebook ne corrige aucune valeur et ne supprime aucune observation : le **fichier CSV brut** et le **DataFrame** restent inchangés (les fonctions de `sources/exploration_initiale.py` travaillent sur des copies).

    501 lignes et 26 colonnes dans le DataFrame.


## 1. Classer les variables selon leur nature

Cette section **classe les variables selon leur nature** (quantitative, qualitative, ordinale, temporelle, textuelle). C'est un classement **technique**, qui indique comment lire et traiter chaque colonne : ce n'est **pas** une sélection des variables du modèle. Seules trois colonnes sont écartées des variables explicatives dès le départ (`COLONNES_EXCLUES`, `config.py`) : la variable à prédire `satisfaction_globale`, `horodateur` et `intention_reutilisation`.

    Variables du DataFrame : 26
    Variable à prédire : satisfaction_globale
    Variables facultatives du questionnaire : note_assistance, points_forts, points_faibles



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>variable</th>
      <th>nature</th>
      <th>facultative</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>horodateur</td>
      <td>temporelle</td>
      <td>non</td>
    </tr>
    <tr>
      <td>age</td>
      <td>quantitative continue</td>
      <td>non</td>
    </tr>
    <tr>
      <td>statut_professionnel</td>
      <td>qualitative nominale</td>
      <td>non</td>
    </tr>
    <tr>
      <td>zone_residence</td>
      <td>qualitative ordinale</td>
      <td>non</td>
    </tr>
    <tr>
      <td>aisance_numerique</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>abonnement</td>
      <td>qualitative nominale</td>
      <td>non</td>
    </tr>
    <tr>
      <td>satisfaction_globale</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>intention_reutilisation</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>equipement_numerique</td>
      <td>qualitative nominale</td>
      <td>non</td>
    </tr>
    <tr>
      <td>frequence_utilisation</td>
      <td>qualitative ordinale</td>
      <td>non</td>
    </tr>
    <tr>
      <td>nombre_commandes_12_mois</td>
      <td>quantitative discrète</td>
      <td>non</td>
    </tr>
    <tr>
      <td>duree_session_minutes</td>
      <td>quantitative continue</td>
      <td>non</td>
    </tr>
    <tr>
      <td>nombre_problemes_12_mois</td>
      <td>quantitative discrète</td>
      <td>non</td>
    </tr>
    <tr>
      <td>date_derniere_commande</td>
      <td>temporelle</td>
      <td>non</td>
    </tr>
    <tr>
      <td>facilite_utilisation</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>facilite_navigation</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>temps_reponse</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>disponibilite</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>design_interface</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>securite_percue</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>accessibilite</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>fiabilite</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>qualite_service</td>
      <td>ordinale (Likert)</td>
      <td>non</td>
    </tr>
    <tr>
      <td>note_assistance</td>
      <td>ordinale (Likert)</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>points_forts</td>
      <td>textuelle</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>points_faibles</td>
      <td>textuelle</td>
      <td>oui</td>
    </tr>
  </tbody>
</table>



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Nombre de variables</th>
    </tr>
    <tr>
      <th>nature</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>temporelle</th>
      <td>2</td>
    </tr>
    <tr>
      <th>quantitative continue</th>
      <td>2</td>
    </tr>
    <tr>
      <th>qualitative nominale</th>
      <td>3</td>
    </tr>
    <tr>
      <th>qualitative ordinale</th>
      <td>2</td>
    </tr>
    <tr>
      <th>ordinale (Likert)</th>
      <td>13</td>
    </tr>
    <tr>
      <th>quantitative discrète</th>
      <td>2</td>
    </tr>
    <tr>
      <th>textuelle</th>
      <td>2</td>
    </tr>
  </tbody>
</table>
</div>


## 2. Repérer les anomalies

Une **anomalie** est une valeur ou une observation qui contredit le questionnaire ou la logique des réponses (valeurs manquantes non autorisées, valeurs non convertibles, valeurs hors plage, incohérences entre colonnes, doublons probables).

### 2.1 Repérer les valeurs manquantes non autorisées

Une cellule vide du CSV est une **anomalie** dans une question **obligatoire** : le questionnaire exigeait une réponse. Elle est permise dans une question facultative.

    Valeurs manquantes non autorisées : 0, dans 0 colonne(s) du DataFrame.


### 2.2 Repérer les valeurs non convertibles

Une valeur non convertible est une cellule non vide du CSV dont le contenu ne peut pas être converti en nombre ou en date.
Exemple : « abc » dans une colonne numérique.

    Valeurs non convertibles (index des observations dans le DataFrame) :
      Aucune.


### 2.3 Repérer les valeurs hors plage

Une valeur hors plage est une valeur numérique hors des plages autorisées par le questionnaire, ou comportant des décimales alors qu'un nombre entier est attendu.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Rappel des plages autorisées par le questionnaire</th>
    </tr>
    <tr>
      <th>Colonne du DataFrame</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>age</th>
      <td>de 18 à 99</td>
    </tr>
    <tr>
      <th>nombre_commandes_12_mois</th>
      <td>de 0 à 300</td>
    </tr>
    <tr>
      <th>duree_session_minutes</th>
      <td>de 1 à 600</td>
    </tr>
    <tr>
      <th>nombre_problemes_12_mois</th>
      <td>de 0 à 300</td>
    </tr>
  </tbody>
</table>
</div>



    Aucune valeur hors plage dans le DataFrame.


### 2.4 Rechercher les incohérences entre colonnes

Une incohérence est une contradiction entre plusieurs colonnes d'une même observation.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Règle d'incohérence</th>
      <th>Nombre d'observations concernées</th>
      <th>Part des observations</th>
      <th>Index des lignes dans le DataFrame</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Date de la dernière commande &gt; Date de soumission du questionnaire</td>
      <td>2</td>
      <td>0,4 %</td>
      <td>285, 331</td>
    </tr>
    <tr>
      <td>Nombre de problèmes déclarés &gt; Nombre de commandes déclarées sur les 12 derniers mois</td>
      <td>5</td>
      <td>1,0 %</td>
      <td>56, 73, 164, 428, 495</td>
    </tr>
    <tr>
      <td>Aucune commande déclarée sur les 12 derniers mois, mais dernière commande datée dans les 12 mois précédant la soumission</td>
      <td>3</td>
      <td>0,6 %</td>
      <td>12, 117, 271</td>
    </tr>
    <tr>
      <td>Au moins une commande déclarée sur les 12 derniers mois, mais dernière commande datée de plus de 12 mois avant la soumission</td>
      <td>6</td>
      <td>1,2 %</td>
      <td>31, 262, 276, 279, 362, 451</td>
    </tr>
  </tbody>
</table>


### 2.5 Repérer les doublons probables

Deux observations sont **identiques** si toutes les colonnes du DataFrame, à l'exception de l'horodateur, sont égales. Elles forment un **doublon probable** si, en plus, au moins un **commentaire libre** est renseigné : il s'agit probablement d'un envoi répété.

    Doublons probables : 2 observations sur 501 (0,4 %), réparties en 1 ensemble d'observations identiques.
      Ensemble 1 : observations 34, 35 (index du DataFrame)


## 3. Signaler les points de vigilance

Un **point de vigilance** est théoriquement possible mais rare ou inhabituel. Il est signalé pour être examiné, sans être nécessairement une erreur.

### 3.1 Repérer les valeurs à examiner




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Rappel du seuil de vigilance préalablement défini</th>
    </tr>
    <tr>
      <th>Colonne du DataFrame</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>age</th>
      <td>80</td>
    </tr>
    <tr>
      <th>nombre_commandes_12_mois</th>
      <td>200</td>
    </tr>
    <tr>
      <th>nombre_problemes_12_mois</th>
      <td>200</td>
    </tr>
    <tr>
      <th>duree_session_minutes</th>
      <td>360</td>
    </tr>
  </tbody>
</table>
</div>



    9 valeur(s) à examiner, dans 9 ligne(s) sur 501 (1,8 %).



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>index</th>
      <th>colonne</th>
      <th>valeur</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>44</td>
      <td>age</td>
      <td>81</td>
    </tr>
    <tr>
      <td>96</td>
      <td>age</td>
      <td>84</td>
    </tr>
    <tr>
      <td>222</td>
      <td>age</td>
      <td>85</td>
    </tr>
    <tr>
      <td>250</td>
      <td>age</td>
      <td>82</td>
    </tr>
    <tr>
      <td>311</td>
      <td>age</td>
      <td>82</td>
    </tr>
    <tr>
      <td>365</td>
      <td>age</td>
      <td>82</td>
    </tr>
    <tr>
      <td>460</td>
      <td>age</td>
      <td>82</td>
    </tr>
    <tr>
      <td>175</td>
      <td>nombre_commandes_12_mois</td>
      <td>220</td>
    </tr>
    <tr>
      <td>240</td>
      <td>duree_session_minutes</td>
      <td>480</td>
    </tr>
  </tbody>
</table>


### 3.2 Repérer les grands écarts entre la satisfaction globale et l'intention de réutilisation

Une observation est signalée lorsque la satisfaction globale et l'intention de réutilisation présentent un écart important. Ce n'est pas nécessairement incohérent : on peut être satisfait d'Amazon France sans prévoir d'y commander à nouveau, ou inversement. Il peut aussi s'agir d'une faute de frappe ou d'une échelle comprise à l'envers.

    Lignes dont l'écart entre la note de satisfaction globale et l'intention de réutilisation est d'au moins 3 points : 4 sur 501 (0,8 %).
    Index dans le DataFrame : 67, 129, 153, 412


### 3.3 Repérer les observations aux neuf notes de la grille identiques

Une observation est signalée lorsque les **neuf notes de la grille d'évaluation sont identiques**. Ce profil peut traduire un manque d'attention comme une réponse sincère : c'est un point de vigilance, et non une erreur.

    Observations dont les neuf notes de la grille sont identiques : 24 sur 501 (4,8 %).
    Index dans le DataFrame : 19, 26, 95, 97, 108, 129, 147, 164, 199, 213 … (+14)


## 4. Repérer les données personnelles dans les commentaires

Les commentaires libres sont analysés à la recherche de trois types d'éléments : adresses e-mail, numéros de téléphone et liens web. Ce notebook indique leur **nombre**, leur **type** et l'**observation** concernée, mais n'affiche jamais le texte détecté.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Commentaire (colonne du DataFrame)</th>
      <th>Type de donnée personnelle</th>
      <th>Nombre d'éléments détectés</th>
      <th>Nombre d'observations concernées</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>points_forts</td>
      <td>e-mail</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <td>points_forts</td>
      <td>téléphone</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <td>points_forts</td>
      <td>lien web</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <td>points_faibles</td>
      <td>e-mail</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <td>points_faibles</td>
      <td>téléphone</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <td>points_faibles</td>
      <td>lien web</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <td>Ensemble des commentaires</td>
      <td>Tous types</td>
      <td>1</td>
      <td>1</td>
    </tr>
  </tbody>
</table>


    Éléments détectés dans les commentaires : 1.
    Observations concernées : 1 sur 501 (0,2 %).
    Index dans le DataFrame : 22


## 5. Synthétiser les points repérés et mesurer l'impact des exclusions théoriques

Chaque point repéré est classé selon sa nature (anomalie, point de vigilance ou donnée personnelle) et accompagné du nombre d'observations concernées et de leur part du total.

### 5.1 Récapituler les points repérés

    Catégories sans aucun point repéré : Valeurs manquantes non autorisées; Valeurs non convertibles ou hors plage



#### Anomalies



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Catégorie</th>
      <th>Point repéré</th>
      <th>Nombre d'observations concernées</th>
      <th>Part des observations</th>
      <th>Index des lignes dans le DataFrame</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Incohérences entre plusieurs colonnes</td>
      <td>Date de la dernière commande &gt; Date de soumission du questionnaire</td>
      <td>2</td>
      <td>0,4 %</td>
      <td>285, 331</td>
    </tr>
    <tr>
      <td>Incohérences entre plusieurs colonnes</td>
      <td>Nombre de problèmes déclarés &gt; Nombre de commandes déclarées sur les 12 derniers mois</td>
      <td>5</td>
      <td>1,0 %</td>
      <td>56, 73, 164, 428, 495</td>
    </tr>
    <tr>
      <td>Incohérences entre plusieurs colonnes</td>
      <td>Aucune commande déclarée sur les 12 derniers mois, mais dernière commande datée dans les 12 mois précédant la soumission</td>
      <td>3</td>
      <td>0,6 %</td>
      <td>12, 117, 271</td>
    </tr>
    <tr>
      <td>Incohérences entre plusieurs colonnes</td>
      <td>Au moins une commande déclarée sur les 12 derniers mois, mais dernière commande datée de plus de 12 mois avant la soumission</td>
      <td>6</td>
      <td>1,2 %</td>
      <td>31, 262, 276, 279, 362, 451</td>
    </tr>
    <tr>
      <td>Observations atypiques ou répétées</td>
      <td>Observations identiques avec au moins un commentaire libre renseigné (doublon probable)</td>
      <td>2</td>
      <td>0,4 %</td>
      <td>34, 35</td>
    </tr>
  </tbody>
</table>



#### Points de vigilance



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Catégorie</th>
      <th>Point repéré</th>
      <th>Nombre d'observations concernées</th>
      <th>Part des observations</th>
      <th>Index des lignes dans le DataFrame</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Valeurs à examiner</td>
      <td>Valeur numérique valide, mais supérieure au seuil de vigilance (valeur inhabituelle ou rare)</td>
      <td>9</td>
      <td>1,8 %</td>
      <td>44, 96, 175, 222, 240, 250, 311, 365, 460</td>
    </tr>
    <tr>
      <td>Observations atypiques ou répétées</td>
      <td>Écart d'au moins 3 points entre la satisfaction globale et l'intention de réutilisation</td>
      <td>4</td>
      <td>0,8 %</td>
      <td>67, 129, 153, 412</td>
    </tr>
    <tr>
      <td>Observations atypiques ou répétées</td>
      <td>Même note attribuée aux neuf critères de la grille d'évaluation (profil à examiner)</td>
      <td>24</td>
      <td>4,8 %</td>
      <td>19, 26, 95, 97, 108, 129, 147, 164, 199, 213 … (+14)</td>
    </tr>
  </tbody>
</table>



#### Données personnelles



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Catégorie</th>
      <th>Point repéré</th>
      <th>Nombre d'observations concernées</th>
      <th>Part des observations</th>
      <th>Index des lignes dans le DataFrame</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Données personnelles dans les commentaires</td>
      <td>Donnée personnelle dans un commentaire</td>
      <td>1</td>
      <td>0,2 %</td>
      <td>22</td>
    </tr>
  </tbody>
</table>



#### Observations distinctes concernées

Une observation présentant plusieurs points n'est comptée qu'une fois (données personnelles non comptées).



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Nombre d'observations concernées</th>
      <th>Part des observations</th>
    </tr>
    <tr>
      <th>Observations présentant</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Au moins une anomalie</th>
      <td>18</td>
      <td>3,6 %</td>
    </tr>
    <tr>
      <th>Au moins un point de vigilance</th>
      <td>35</td>
      <td>7,0 %</td>
    </tr>
    <tr>
      <th>Au moins une anomalie ou un point de vigilance</th>
      <td>52</td>
      <td>10,4 %</td>
    </tr>
  </tbody>
</table>
</div>


### 5.2 Mesurer l'impact de l'exclusion théorique de chaque point

Pour chaque point, les colonnes de satisfaction globale (de 1 à 5) indiquent le nombre d'observations qui seraient retirées et, entre parenthèses, leur part des observations ayant cette note de satisfaction globale.


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Nature</th>
      <th>Observations théoriquement retirées</th>
      <th>Note de satisfaction globale = 1</th>
      <th>2</th>
      <th>3</th>
      <th>4</th>
      <th>5</th>
    </tr>
    <tr>
      <th>Point repéré</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Avant toute exclusion (effectif de chaque note de satisfaction globale)</th>
      <td></td>
      <td>–</td>
      <td>23</td>
      <td>31</td>
      <td>81</td>
      <td>161</td>
      <td>205</td>
    </tr>
    <tr>
      <th>Date de la dernière commande &gt; Date de soumission du questionnaire</th>
      <td>Anomalie</td>
      <td>2</td>
      <td>0</td>
      <td>0</td>
      <td>2 (2,5 %)</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>Nombre de problèmes déclarés &gt; Nombre de commandes déclarées sur les 12 derniers mois</th>
      <td>Anomalie</td>
      <td>5</td>
      <td>0</td>
      <td>0</td>
      <td>2 (2,5 %)</td>
      <td>1 (0,6 %)</td>
      <td>2 (1,0 %)</td>
    </tr>
    <tr>
      <th>Aucune commande déclarée sur les 12 derniers mois, mais dernière commande datée dans les 12 mois précédant la soumission</th>
      <td>Anomalie</td>
      <td>3</td>
      <td>0</td>
      <td>0</td>
      <td>1 (1,2 %)</td>
      <td>2 (1,2 %)</td>
      <td>0</td>
    </tr>
    <tr>
      <th>Au moins une commande déclarée sur les 12 derniers mois, mais dernière commande datée de plus de 12 mois avant la soumission</th>
      <td>Anomalie</td>
      <td>6</td>
      <td>1 (4,3 %)</td>
      <td>0</td>
      <td>0</td>
      <td>2 (1,2 %)</td>
      <td>3 (1,5 %)</td>
    </tr>
    <tr>
      <th>Observations identiques avec au moins un commentaire libre renseigné (doublon probable)</th>
      <td>Anomalie</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1 (0,5 %)</td>
    </tr>
    <tr>
      <th>Valeur numérique valide, mais supérieure au seuil de vigilance (valeur inhabituelle ou rare)</th>
      <td>Point de vigilance</td>
      <td>9</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>4 (2,5 %)</td>
      <td>5 (2,4 %)</td>
    </tr>
    <tr>
      <th>Écart d'au moins 3 points entre la satisfaction globale et l'intention de réutilisation</th>
      <td>Point de vigilance</td>
      <td>4</td>
      <td>3 (13,0 %)</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1 (0,5 %)</td>
    </tr>
    <tr>
      <th>Même note attribuée aux neuf critères de la grille d'évaluation (profil à examiner)</th>
      <td>Point de vigilance</td>
      <td>24</td>
      <td>1 (4,3 %)</td>
      <td>1 (3,2 %)</td>
      <td>4 (4,9 %)</td>
      <td>8 (5,0 %)</td>
      <td>10 (4,9 %)</td>
    </tr>
  </tbody>
</table>
</div>


    Prochaine étape : le notebook 03 'nettoyage' applique les décisions de nettoyage prises après cette exploration.

