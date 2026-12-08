<!-- Export de 04_analyse_descriptive.ipynb sans le code. Empreinte du notebook : ee29480a6141bf11. -->
# 04 – Analyse descriptive

**Service étudié :** Amazon France (site amazon.fr et application). **Projet :** prédire et expliquer la satisfaction des utilisateurs.

## Objectif de ce notebook

Décrire les données **nettoyées** (le DataFrame rendu par le nettoyage du notebook 03) pour en comprendre les caractéristiques et la structure. Ces observations orientent les choix de préparation des données et de modélisation.

Une corrélation ou un écart entre groupes **décrit l'échantillon** : ce n'est pas la preuve d'une cause.

## Démarche sur les variables

Trois colonnes ne sont pas des variables explicatives : `satisfaction_globale` (variable cible), `horodateur` (métadonnée) et `intention_reutilisation` (conséquence de la satisfaction, étudiée séparément). Toutes les autres, commentaires libres compris, sont étudiées comme candidates à la prédiction de la satisfaction globale.

`config.py` les répartit en cinq catégories :

| Catégorie | Variables |
|---|---|
| Profil du répondant | `age`, `statut_professionnel`, `zone_residence`, `aisance_numerique`, `abonnement` |
| Habitudes d'usage | `equipement_numerique`, `frequence_utilisation`, `nombre_commandes_12_mois`, `duree_session_minutes`, `nombre_problemes_12_mois` et récence de la dernière commande |
| Service client | variables relatives à l'expérience avec le service client |
| Grille de satisfaction | les neuf critères évalués dans le questionnaire |
| Commentaires libres | réponses textuelles rédigées par les répondants |

**Valeurs manquantes ou invalides.** Chaque indicateur, tableau ou graphique utilise les observations dont la valeur est **valide** pour les variables concernées (une corrélation utilise celles où les deux variables sont valides). L'effectif valide (n) est affiché et les parts sont calculées sur cet effectif : elles font 100 %. Exception : pour les variables dérivées connues pour toutes les observations (`a_note_assistance`, situations des commentaires), la part est calculée sur toutes les observations, car l'absence de note du service client ou de commentaire est une information, pas une valeur manquante.

| Section | Contenu |
|:---:|---|
| 1 | Analyser la répartition des réponses aux variables mesurées par une échelle de Likert |
| 2 | Analyser le profil des répondants |
| 3 | Analyser l'usage d'Amazon par les répondants |
| 4 | Analyser la répartition des notes de satisfaction globale |
| 5 | Étudier le lien entre la satisfaction globale et la moyenne des neuf critères de la grille d'évaluation |
| 6 | Étudier les relations entre les neuf critères d'évaluation |
| 7 | Comparer la satisfaction globale selon le profil des répondants |
| 8 | Comparer la satisfaction globale selon l'usage |
| 9 | Comparer la satisfaction globale selon que la note du service client est renseignée ou non et analyser cette note |
| 10 | Étudier l'intention de réutilisation et son lien avec la satisfaction globale |
| 11 | Analyser les commentaires libres et leur apport à l'étude de la satisfaction globale |
| 12 | Étudier les relations entre les variables candidates et la satisfaction globale |
| 13 | Synthétiser les principaux constats |

    501 observations collectées, 500 après nettoyage : l'analyse porte sur ces 500 observations.
    - Colonnes exclues des variables explicatives : satisfaction_globale, horodateur, intention_reutilisation.
    - 23 variables candidates à la prédiction de la satisfaction, examinées dans ce notebook.


## 1. Analyser la répartition des réponses aux variables mesurées par une échelle de Likert

Le tableau réunit les variables évaluées sur une échelle de Likert de 1 à 5 : les neuf critères de la grille d'évaluation, `aisance_numerique`, `satisfaction_globale` (variable cible), `intention_reutilisation` et `note_assistance`. Cette dernière est facultative : la question demande de laisser la note vide si l'on n'a jamais contacté le service client.


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Répondants ayant choisi la réponse 1</th>
      <th>Répondants ayant choisi la réponse 2</th>
      <th>Répondants ayant choisi la réponse 3</th>
      <th>Répondants ayant choisi la réponse 4</th>
      <th>Répondants ayant choisi la réponse 5</th>
      <th>Nombre de valeurs manquantes</th>
      <th>Médiane des réponses</th>
      <th>Mode des réponses (la plus petite en cas d'égalité)</th>
    </tr>
    <tr>
      <th>variable</th>
      <th></th>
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
      <th>aisance_numerique</th>
      <td>6</td>
      <td>13</td>
      <td>43</td>
      <td>202</td>
      <td>236</td>
      <td>0</td>
      <td>4</td>
      <td>5</td>
    </tr>
    <tr>
      <th>satisfaction_globale</th>
      <td>23</td>
      <td>31</td>
      <td>81</td>
      <td>161</td>
      <td>204</td>
      <td>0</td>
      <td>4</td>
      <td>5</td>
    </tr>
    <tr>
      <th>intention_reutilisation</th>
      <td>28</td>
      <td>18</td>
      <td>60</td>
      <td>175</td>
      <td>219</td>
      <td>0</td>
      <td>4</td>
      <td>5</td>
    </tr>
    <tr>
      <th>facilite_utilisation</th>
      <td>2</td>
      <td>6</td>
      <td>76</td>
      <td>220</td>
      <td>196</td>
      <td>0</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>facilite_navigation</th>
      <td>1</td>
      <td>19</td>
      <td>109</td>
      <td>215</td>
      <td>156</td>
      <td>0</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>temps_reponse</th>
      <td>2</td>
      <td>7</td>
      <td>92</td>
      <td>225</td>
      <td>174</td>
      <td>0</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>disponibilite</th>
      <td>1</td>
      <td>1</td>
      <td>52</td>
      <td>216</td>
      <td>230</td>
      <td>0</td>
      <td>4</td>
      <td>5</td>
    </tr>
    <tr>
      <th>design_interface</th>
      <td>2</td>
      <td>22</td>
      <td>148</td>
      <td>217</td>
      <td>111</td>
      <td>0</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>securite_percue</th>
      <td>1</td>
      <td>22</td>
      <td>126</td>
      <td>217</td>
      <td>134</td>
      <td>0</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>accessibilite</th>
      <td>3</td>
      <td>28</td>
      <td>142</td>
      <td>237</td>
      <td>90</td>
      <td>0</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>fiabilite</th>
      <td>4</td>
      <td>11</td>
      <td>84</td>
      <td>236</td>
      <td>165</td>
      <td>0</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>qualite_service</th>
      <td>11</td>
      <td>33</td>
      <td>113</td>
      <td>208</td>
      <td>135</td>
      <td>0</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>note_assistance</th>
      <td>7</td>
      <td>26</td>
      <td>57</td>
      <td>59</td>
      <td>50</td>
      <td>301 (absence autorisée)</td>
      <td>4</td>
      <td>4</td>
    </tr>
  </tbody>
</table>
</div>




![png](04_analyse_descriptive_files/04_analyse_descriptive_5_0.png)



## 2. Analyser le profil des répondants

Cette section caractérise les répondants (âge, statut professionnel, zone de résidence, aisance numérique, abonnement) et repère les modalités peu représentées, dont les effectifs devront être pris en compte dans les comparaisons entre groupes et les choix de modélisation.

### 2.1 Décrire les variables qualitatives du profil

Le statut professionnel, la zone de résidence et l'abonnement sont décrits par l'effectif et la part de chaque modalité.


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Répartition (effectif et part)</th>
    </tr>
    <tr>
      <th>variable</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>statut_professionnel</th>
      <td>etudiant : 137 (27,4 %) ; emploi : 279 (55,8 %) ; sans_emploi_autre : 84 (16,8 %)</td>
    </tr>
    <tr>
      <th>zone_residence</th>
      <td>rural : 76 (15,2 %) ; ville_moyenne : 155 (31,0 %) ; grande_ville : 269 (53,8 %)</td>
    </tr>
    <tr>
      <th>abonnement</th>
      <td>avec_abonnement : 291 (58,2 %) ; sans_abonnement : 209 (41,8 %)</td>
    </tr>
  </tbody>
</table>
</div>




![png](04_analyse_descriptive_files/04_analyse_descriptive_9_0.png)



### 2.2 Analyser la répartition des répondants par âge

L'âge est décrit par la moyenne, la médiane, l'écart-type, les quartiles et les valeurs minimale et maximale, puis par son asymétrie : la distribution est-elle étirée vers les âges élevés ou faibles ? Les âges sont ensuite regroupés en tranches définies dans `config.py` (bornes basses incluses, bornes hautes exclues).


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Nombre de valeurs</th>
      <th>Moyenne</th>
      <th>Médiane</th>
      <th>Écart-type</th>
      <th>Minimum</th>
      <th>1er quartile (Q1)</th>
      <th>3e quartile (Q3)</th>
      <th>Maximum</th>
      <th>Asymétrie</th>
    </tr>
    <tr>
      <th>variable</th>
      <th></th>
      <th></th>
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
      <th>age</th>
      <td>500</td>
      <td>35,1</td>
      <td>31</td>
      <td>15</td>
      <td>18</td>
      <td>23</td>
      <td>44,2</td>
      <td>85</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>




![png](04_analyse_descriptive_files/04_analyse_descriptive_12_0.png)




<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Tranche d'âge</th>
      <th>Effectif</th>
      <th>Part</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>18 à 24 ans</td>
      <td>170</td>
      <td>34,0 %</td>
    </tr>
    <tr>
      <td>25 à 34 ans</td>
      <td>121</td>
      <td>24,2 %</td>
    </tr>
    <tr>
      <td>35 à 44 ans</td>
      <td>84</td>
      <td>16,8 %</td>
    </tr>
    <tr>
      <td>45 à 54 ans</td>
      <td>63</td>
      <td>12,6 %</td>
    </tr>
    <tr>
      <td>55 à 64 ans</td>
      <td>38</td>
      <td>7,6 %</td>
    </tr>
    <tr>
      <td>65 ans et plus</td>
      <td>24</td>
      <td>4,8 %</td>
    </tr>
  </tbody>
</table>




![png](04_analyse_descriptive_files/04_analyse_descriptive_14_0.png)



## 3. Analyser l'usage d'Amazon par les répondants

Cette section décrit les habitudes d'utilisation d'Amazon (`VARIABLES_USAGE`, `config.py`) : équipement utilisé, fréquence d'utilisation, nombre de commandes et de problèmes déclarés sur 12 mois, durée des sessions et temps écoulé depuis la dernière commande.

### 3.1 Décrire les variables qualitatives de l'usage

L'équipement numérique et la fréquence d'utilisation sont décrits par l'effectif et la part de chaque modalité.


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Répartition (effectif et part)</th>
    </tr>
    <tr>
      <th>variable</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>equipement_numerique</th>
      <td>smartphone : 255 (51,0 %) ; ordinateur : 109 (21,8 %) ; les_deux : 136 (27,2 %)</td>
    </tr>
    <tr>
      <th>frequence_utilisation</th>
      <td>occasionnelle : 136 (27,2 %) ; mensuelle : 130 (26,0 %) ; plusieurs_par_mois : 171 (34,2 %) ; quotidienne : 63 (12,6 %)</td>
    </tr>
  </tbody>
</table>
</div>




![png](04_analyse_descriptive_files/04_analyse_descriptive_18_0.png)



### 3.2 Analyser les variables numériques de l'usage

Le nombre de commandes, la durée des sessions et le nombre de problèmes déclarés sur 12 mois sont décrits par la moyenne, la médiane, l'écart-type, les quartiles et les valeurs minimale et maximale.

Le nombre de commandes et le nombre de problèmes sont des **comptages** (valeurs entières : variables quantitatives discrètes) ; la durée d'une session est une mesure en minutes (variable quantitative continue). La colonne « Nombre de valeurs » peut être inférieure au nombre total d'observations lorsque certaines réponses ont été neutralisées lors du nettoyage.


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Nombre de valeurs</th>
      <th>Moyenne</th>
      <th>Médiane</th>
      <th>Écart-type</th>
      <th>Minimum</th>
      <th>1er quartile (Q1)</th>
      <th>3e quartile (Q3)</th>
      <th>Maximum</th>
      <th>Asymétrie</th>
    </tr>
    <tr>
      <th>variable</th>
      <th></th>
      <th></th>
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
      <th>nombre_commandes_12_mois</th>
      <td>491</td>
      <td>13,8</td>
      <td>8</td>
      <td>20,3</td>
      <td>0</td>
      <td>3</td>
      <td>17,5</td>
      <td>220</td>
      <td>4,8</td>
    </tr>
    <tr>
      <th>duree_session_minutes</th>
      <td>500</td>
      <td>16,3</td>
      <td>10</td>
      <td>26,7</td>
      <td>2</td>
      <td>7,8</td>
      <td>20</td>
      <td>480</td>
      <td>12,2</td>
    </tr>
    <tr>
      <th>nombre_problemes_12_mois</th>
      <td>495</td>
      <td>1</td>
      <td>0</td>
      <td>1,8</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>12</td>
      <td>2,5</td>
    </tr>
  </tbody>
</table>
</div>




![png](04_analyse_descriptive_files/04_analyse_descriptive_21_0.png)



### 3.3 Construire et décrire la récence de la dernière commande

La récence est le nombre de jours entre la dernière commande et la date de soumission du questionnaire, sans tenir compte de l'heure. Elle est calculée à partir de `date_derniere_commande` et de `horodateur` : la variable obtenue, `recence_derniere_commande_jours` (`config.py`), vaut 0 si la commande date du jour de la soumission.

Sa distribution est décrite par les valeurs centrales, les quartiles et la valeur maximale. Les valeurs extrêmes (récence supérieure à Q3 + 1,5 fois l'écart interquartile) sont signalées mais conservées. Les récences sont ensuite regroupées en quatre tranches définies dans `config.py` (bornes basses incluses, bornes hautes exclues) ; la ligne « sans_tranche » regroupe les observations sans récence (valeur rendue manquante par le nettoyage).


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Valeur</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Effectif avec une récence</th>
      <td>489</td>
    </tr>
    <tr>
      <th>Effectif sans récence (valeur manquante)</th>
      <td>11</td>
    </tr>
    <tr>
      <th>Minimum</th>
      <td>0</td>
    </tr>
    <tr>
      <th>1er quartile</th>
      <td>5</td>
    </tr>
    <tr>
      <th>Médiane</th>
      <td>21</td>
    </tr>
    <tr>
      <th>3e quartile</th>
      <td>63</td>
    </tr>
    <tr>
      <th>Maximum</th>
      <td>682</td>
    </tr>
    <tr>
      <th>Seuil des valeurs extrêmes (Q3 + 1,5 fois l'écart interquartile)</th>
      <td>150</td>
    </tr>
    <tr>
      <th>Effectif dont la récence dépasse ce seuil</th>
      <td>67</td>
    </tr>
  </tbody>
</table>
</div>



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Tranche de récence</th>
      <th>Effectif</th>
      <th>Part</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>moins de 30 jours</td>
      <td>281</td>
      <td>57,5 %</td>
    </tr>
    <tr>
      <td>30 à 89 jours</td>
      <td>101</td>
      <td>20,7 %</td>
    </tr>
    <tr>
      <td>90 à 179 jours</td>
      <td>45</td>
      <td>9,2 %</td>
    </tr>
    <tr>
      <td>180 jours et plus</td>
      <td>62</td>
      <td>12,7 %</td>
    </tr>
    <tr>
      <td>sans_tranche</td>
      <td>11</td>
      <td>—</td>
    </tr>
  </tbody>
</table>




![png](04_analyse_descriptive_files/04_analyse_descriptive_25_0.png)



## 4. Analyser la répartition des notes de satisfaction globale

Cette section donne la répartition des notes de satisfaction globale (échelle de 1 à 5) et repère les notes peu fréquentes. Les notes sont aussi regroupées en deux niveaux : **satisfaction élevée** (note supérieure ou égale à 4) et **satisfaction faible à modérée** (note inférieure à 4).


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>note de satisfaction globale</th>
      <th>Niveau</th>
      <th>Effectif avec cette note de satisfaction globale</th>
      <th>Part</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>faible à modérée</td>
      <td>23</td>
      <td>4,6 %</td>
    </tr>
    <tr>
      <td>2</td>
      <td>faible à modérée</td>
      <td>31</td>
      <td>6,2 %</td>
    </tr>
    <tr>
      <td>3</td>
      <td>faible à modérée</td>
      <td>81</td>
      <td>16,2 %</td>
    </tr>
    <tr>
      <td>4</td>
      <td>élevée</td>
      <td>161</td>
      <td>32,2 %</td>
    </tr>
    <tr>
      <td>5</td>
      <td>élevée</td>
      <td>204</td>
      <td>40,8 %</td>
    </tr>
  </tbody>
</table>



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Valeur</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Effectif avec une note de satisfaction globale</th>
      <td>500</td>
    </tr>
    <tr>
      <th>Médiane de la note de satisfaction globale</th>
      <td>4</td>
    </tr>
    <tr>
      <th>Mode de la note de satisfaction globale (la plus petite note en cas d'égalité)</th>
      <td>5</td>
    </tr>
    <tr>
      <th>Niveau « élevée » (4 à 5) : effectif et part</th>
      <td>365 (73,0 %)</td>
    </tr>
    <tr>
      <th>Niveau « faible à modérée » (1 à 3) : effectif et part</th>
      <td>135 (27,0 %)</td>
    </tr>
  </tbody>
</table>
</div>




![png](04_analyse_descriptive_files/04_analyse_descriptive_28_0.png)



## 5. Étudier le lien entre la satisfaction globale et la moyenne des neuf critères de la grille d'évaluation

Cette section vérifie si les répondants qui attribuent de bonnes notes aux neuf critères de la grille donnent aussi une bonne note de satisfaction globale.

La **corrélation de Spearman** compare les rangs de deux séries de notes. Elle varie de -1 à +1 : proche de +1, les deux notes ont tendance à augmenter ensemble ; proche de -1, l'une augmente quand l'autre diminue ; proche de 0, il y a peu ou pas de relation. Sa force est qualifiée avec les seuils indicatifs de `config.py` (`SEUILS_QUALIFICATION_CORRELATION`), qui ne sont pas universels :

| Valeur absolue de la corrélation | Force |
|---|---|
| Inférieure à 0,3 | faible |
| De 0,3 à 0,5 | modérée |
| De 0,5 à 0,7 | assez forte |
| À partir de 0,7 | forte |

La moyenne des neuf critères n'est calculée que pour les observations qui ont les neuf notes de la grille, chaque critère ayant le même poids. C'est un indicateur synthétique exploratoire : il résume les neuf notes en une seule valeur, mais ne prouve pas que les neuf critères mesurent une même dimension.

Le tableau et le graphique donnent, pour chaque note de satisfaction globale (de 1 à 5), la médiane et les quartiles (Q1 et Q3) de la moyenne des neuf critères chez les répondants qui ont donné cette note.


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Valeur</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Effectif concerné</th>
      <td>500</td>
    </tr>
    <tr>
      <th>Corrélation de Spearman</th>
      <td>0,50</td>
    </tr>
    <tr>
      <th>Force (seuils indicatifs 0,3 / 0,5 / 0,7)</th>
      <td>assez forte</td>
    </tr>
    <tr>
      <th>Sens</th>
      <td>positive</td>
    </tr>
  </tbody>
</table>
</div>



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>note de satisfaction globale</th>
      <th>Effectif</th>
      <th>Q1 de la moyenne des 9 critères de la grille</th>
      <th>Médiane de la moyenne des 9 critères de la grille</th>
      <th>Q3 de la moyenne des 9 critères de la grille</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>23</td>
      <td>3,06</td>
      <td>3,33</td>
      <td>3,67</td>
    </tr>
    <tr>
      <td>2</td>
      <td>31</td>
      <td>3,33</td>
      <td>3,67</td>
      <td>3,94</td>
    </tr>
    <tr>
      <td>3</td>
      <td>81</td>
      <td>3,56</td>
      <td>3,78</td>
      <td>4,11</td>
    </tr>
    <tr>
      <td>4</td>
      <td>161</td>
      <td>3,67</td>
      <td>4</td>
      <td>4,33</td>
    </tr>
    <tr>
      <td>5</td>
      <td>204</td>
      <td>4</td>
      <td>4,33</td>
      <td>4,67</td>
    </tr>
  </tbody>
</table>




![png](04_analyse_descriptive_files/04_analyse_descriptive_32_0.png)



## 6. Étudier les relations entre les neuf critères d'évaluation

Cette section vérifie si les neuf critères se ressemblent entre eux : des critères très liés apportent presque la même information, des critères peu liés décrivent des aspects différents du service.


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>critère en colonne</th>
      <th>facilite_utilisation</th>
      <th>facilite_navigation</th>
      <th>temps_reponse</th>
      <th>disponibilite</th>
      <th>design_interface</th>
      <th>securite_percue</th>
      <th>accessibilite</th>
      <th>fiabilite</th>
      <th>qualite_service</th>
    </tr>
    <tr>
      <th>Corrélation de Spearman : critère en ligne</th>
      <th></th>
      <th></th>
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
      <th>facilite_utilisation</th>
      <td>1,00</td>
      <td>0,39</td>
      <td>0,36</td>
      <td>0,39</td>
      <td>0,33</td>
      <td>0,38</td>
      <td>0,37</td>
      <td>0,35</td>
      <td>0,24</td>
    </tr>
    <tr>
      <th>facilite_navigation</th>
      <td>0,39</td>
      <td>1,00</td>
      <td>0,38</td>
      <td>0,35</td>
      <td>0,36</td>
      <td>0,40</td>
      <td>0,35</td>
      <td>0,40</td>
      <td>0,26</td>
    </tr>
    <tr>
      <th>temps_reponse</th>
      <td>0,36</td>
      <td>0,38</td>
      <td>1,00</td>
      <td>0,39</td>
      <td>0,30</td>
      <td>0,39</td>
      <td>0,33</td>
      <td>0,32</td>
      <td>0,26</td>
    </tr>
    <tr>
      <th>disponibilite</th>
      <td>0,39</td>
      <td>0,35</td>
      <td>0,39</td>
      <td>1,00</td>
      <td>0,27</td>
      <td>0,39</td>
      <td>0,30</td>
      <td>0,41</td>
      <td>0,33</td>
    </tr>
    <tr>
      <th>design_interface</th>
      <td>0,33</td>
      <td>0,36</td>
      <td>0,30</td>
      <td>0,27</td>
      <td>1,00</td>
      <td>0,30</td>
      <td>0,34</td>
      <td>0,37</td>
      <td>0,22</td>
    </tr>
    <tr>
      <th>securite_percue</th>
      <td>0,38</td>
      <td>0,40</td>
      <td>0,39</td>
      <td>0,39</td>
      <td>0,30</td>
      <td>1,00</td>
      <td>0,34</td>
      <td>0,39</td>
      <td>0,33</td>
    </tr>
    <tr>
      <th>accessibilite</th>
      <td>0,37</td>
      <td>0,35</td>
      <td>0,33</td>
      <td>0,30</td>
      <td>0,34</td>
      <td>0,34</td>
      <td>1,00</td>
      <td>0,32</td>
      <td>0,22</td>
    </tr>
    <tr>
      <th>fiabilite</th>
      <td>0,35</td>
      <td>0,40</td>
      <td>0,32</td>
      <td>0,41</td>
      <td>0,37</td>
      <td>0,39</td>
      <td>0,32</td>
      <td>1,00</td>
      <td>0,40</td>
    </tr>
    <tr>
      <th>qualite_service</th>
      <td>0,24</td>
      <td>0,26</td>
      <td>0,26</td>
      <td>0,33</td>
      <td>0,22</td>
      <td>0,33</td>
      <td>0,22</td>
      <td>0,40</td>
      <td>1,00</td>
    </tr>
  </tbody>
</table>
</div>




![png](04_analyse_descriptive_files/04_analyse_descriptive_35_0.png)



## 7. Comparer la satisfaction globale selon le profil des répondants

Cette section vérifie si la part de satisfaction élevée change d'un groupe de répondants à l'autre selon les variables de profil (`VARIABLES_PROFIL`, `config.py`) : âge (en tranches), statut professionnel, zone de résidence, aisance numérique (une ligne par note de 1 à 5) et abonnement.

Chaque groupe est présenté avec :

- l'**effectif du groupe** ;
- la **médiane de la note de satisfaction globale** du groupe ;
- sa **part en satisfaction élevée** (notes de 4 à 5) et sa **part en satisfaction faible à modérée** (notes de 1 à 3), calculées sur les observations du groupe (elles font 100 %) ;
- la mention « oui » ou « non » de la dernière colonne : le groupe est-il **comparable** ?

Un groupe de moins de 30 observations (`EFFECTIF_MINIMAL_COMPARAISON_GROUPES` = 30, `config.py`) est trop petit pour que sa part de satisfaction élevée soit comparée à celle des autres groupes. Il reste dans le tableau avec « non » dans la colonne « Groupe comparable ? », et sa barre est en bleu clair dans le graphique. Le trait pointillé indique la part de satisfaction élevée de l'ensemble des répondants.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable qui définit les groupes</th>
      <th>Groupe (valeur ou modalité de la variable)</th>
      <th>Effectif du groupe</th>
      <th>Médiane de la note de satisfaction globale du groupe</th>
      <th>Part du groupe en satisfaction élevée (de 4 à 5)</th>
      <th>Part du groupe en satisfaction faible à modérée (de 1 à 3)</th>
      <th>Groupe comparable ? (au moins 30 observations)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>tranche_age</td>
      <td>18 à 24 ans</td>
      <td>170</td>
      <td>4</td>
      <td>75,9 %</td>
      <td>24,1 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>tranche_age</td>
      <td>25 à 34 ans</td>
      <td>121</td>
      <td>4</td>
      <td>65,3 %</td>
      <td>34,7 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>tranche_age</td>
      <td>35 à 44 ans</td>
      <td>84</td>
      <td>4</td>
      <td>76,2 %</td>
      <td>23,8 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>tranche_age</td>
      <td>45 à 54 ans</td>
      <td>63</td>
      <td>4</td>
      <td>74,6 %</td>
      <td>25,4 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>tranche_age</td>
      <td>55 à 64 ans</td>
      <td>38</td>
      <td>4</td>
      <td>73,7 %</td>
      <td>26,3 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>tranche_age</td>
      <td>65 ans et plus</td>
      <td>24</td>
      <td>4</td>
      <td>75,0 %</td>
      <td>25,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>statut_professionnel</td>
      <td>etudiant</td>
      <td>137</td>
      <td>4</td>
      <td>74,5 %</td>
      <td>25,5 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>statut_professionnel</td>
      <td>emploi</td>
      <td>279</td>
      <td>4</td>
      <td>72,4 %</td>
      <td>27,6 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>statut_professionnel</td>
      <td>sans_emploi_autre</td>
      <td>84</td>
      <td>4</td>
      <td>72,6 %</td>
      <td>27,4 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>zone_residence</td>
      <td>rural</td>
      <td>76</td>
      <td>4</td>
      <td>69,7 %</td>
      <td>30,3 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>zone_residence</td>
      <td>ville_moyenne</td>
      <td>155</td>
      <td>4</td>
      <td>73,5 %</td>
      <td>26,5 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>zone_residence</td>
      <td>grande_ville</td>
      <td>269</td>
      <td>4</td>
      <td>73,6 %</td>
      <td>26,4 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>aisance_numerique</td>
      <td>1</td>
      <td>6</td>
      <td>4,5</td>
      <td>66,7 %</td>
      <td>33,3 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>aisance_numerique</td>
      <td>2</td>
      <td>13</td>
      <td>4</td>
      <td>69,2 %</td>
      <td>30,8 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>aisance_numerique</td>
      <td>3</td>
      <td>43</td>
      <td>4</td>
      <td>86,0 %</td>
      <td>14,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>aisance_numerique</td>
      <td>4</td>
      <td>202</td>
      <td>4</td>
      <td>71,3 %</td>
      <td>28,7 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>aisance_numerique</td>
      <td>5</td>
      <td>236</td>
      <td>4</td>
      <td>72,5 %</td>
      <td>27,5 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>abonnement</td>
      <td>avec_abonnement</td>
      <td>291</td>
      <td>4</td>
      <td>71,8 %</td>
      <td>28,2 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>abonnement</td>
      <td>sans_abonnement</td>
      <td>209</td>
      <td>4</td>
      <td>74,6 %</td>
      <td>25,4 %</td>
      <td>oui</td>
    </tr>
  </tbody>
</table>


    Au moins un groupe compte moins de 30 observations : il est trop petit pour être comparé.




![png](04_analyse_descriptive_files/04_analyse_descriptive_38_0.png)



## 8. Comparer la satisfaction globale selon l'usage

Cette section vérifie si la satisfaction globale change selon la façon d'utiliser Amazon (`VARIABLES_USAGE`, `config.py`). Deux mesures sont utilisées, selon la nature de la variable :

| Mesure | Variables concernées |
|---|---|
| Comparaison entre **groupes** | équipement numérique, fréquence d'utilisation, récence de la dernière commande regroupée en tranches |
| Corrélation de Spearman | nombre de commandes, nombre de problèmes, durée d'une session, récence en nombre de jours |

La récence est la seule variable aussi regroupée en tranches dans `config.py` : elle est donc étudiée des deux façons.

### 8.1 Comparer la satisfaction globale selon l'équipement, la fréquence d'utilisation et la récence de la dernière commande

La satisfaction globale est-elle différente selon l'équipement utilisé, la fréquence d'utilisation ou l'ancienneté de la dernière commande ?


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable qui définit les groupes</th>
      <th>Groupe (valeur ou modalité de la variable)</th>
      <th>Effectif du groupe</th>
      <th>Médiane de la note de satisfaction globale du groupe</th>
      <th>Part du groupe en satisfaction élevée (de 4 à 5)</th>
      <th>Part du groupe en satisfaction faible à modérée (de 1 à 3)</th>
      <th>Groupe comparable ? (au moins 30 observations)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>equipement_numerique</td>
      <td>smartphone</td>
      <td>255</td>
      <td>4</td>
      <td>72,5 %</td>
      <td>27,5 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>equipement_numerique</td>
      <td>ordinateur</td>
      <td>109</td>
      <td>4</td>
      <td>72,5 %</td>
      <td>27,5 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>equipement_numerique</td>
      <td>les_deux</td>
      <td>136</td>
      <td>4</td>
      <td>74,3 %</td>
      <td>25,7 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>frequence_utilisation</td>
      <td>occasionnelle</td>
      <td>136</td>
      <td>4</td>
      <td>75,7 %</td>
      <td>24,3 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>frequence_utilisation</td>
      <td>mensuelle</td>
      <td>130</td>
      <td>4</td>
      <td>80,0 %</td>
      <td>20,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>frequence_utilisation</td>
      <td>plusieurs_par_mois</td>
      <td>171</td>
      <td>4</td>
      <td>69,0 %</td>
      <td>31,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>frequence_utilisation</td>
      <td>quotidienne</td>
      <td>63</td>
      <td>4</td>
      <td>63,5 %</td>
      <td>36,5 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>tranche_recence</td>
      <td>moins de 30 jours</td>
      <td>281</td>
      <td>4</td>
      <td>69,4 %</td>
      <td>30,6 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>tranche_recence</td>
      <td>30 à 89 jours</td>
      <td>101</td>
      <td>4</td>
      <td>76,2 %</td>
      <td>23,8 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>tranche_recence</td>
      <td>90 à 179 jours</td>
      <td>45</td>
      <td>4</td>
      <td>80,0 %</td>
      <td>20,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>tranche_recence</td>
      <td>180 jours et plus</td>
      <td>62</td>
      <td>5</td>
      <td>80,6 %</td>
      <td>19,4 %</td>
      <td>oui</td>
    </tr>
  </tbody>
</table>




![png](04_analyse_descriptive_files/04_analyse_descriptive_42_0.png)



### 8.2 Mesurer la corrélation de Spearman entre la satisfaction globale et les variables numériques de l'usage

Les seuils de force sont ceux de `SEUILS_QUALIFICATION_CORRELATION` (0,3 ; 0,5 ; 0,7). Pour la récence, le nombre de jours est utilisé (sans passer par les tranches) : une corrélation positive signifie que plus la dernière commande est ancienne, plus la satisfaction globale tend à être élevée.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable d'usage</th>
      <th>Effectif</th>
      <th>Corrélation de Spearman</th>
      <th>Force de la corrélation</th>
      <th>Sens de la corrélation</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>nombre_commandes_12_mois</td>
      <td>491</td>
      <td>-0,15</td>
      <td>faible</td>
      <td>négative</td>
    </tr>
    <tr>
      <td>duree_session_minutes</td>
      <td>500</td>
      <td>0,06</td>
      <td>faible</td>
      <td>positive</td>
    </tr>
    <tr>
      <td>nombre_problemes_12_mois</td>
      <td>495</td>
      <td>-0,32</td>
      <td>modérée</td>
      <td>négative</td>
    </tr>
    <tr>
      <td>recence_derniere_commande_jours</td>
      <td>489</td>
      <td>0,10</td>
      <td>faible</td>
      <td>positive</td>
    </tr>
  </tbody>
</table>


## 9. Comparer la satisfaction globale selon que la note du service client est renseignée ou non et analyser cette note

Cette section vérifie si la satisfaction globale diffère selon que la note du service client est renseignée ou non, puis examine comment ce service est évalué.

La question sur le service client (`note_assistance`) est facultative : elle s'adresse aux répondants qui l'ont déjà contacté, et aucune autre question ne porte sur ce contact. Sa répartition figure déjà avec celle des autres questions notées de 1 à 5 ; elle est ici décrite à part.

La variable dérivée `a_note_assistance` (`config.py`) vaut 1 si la note du service client est renseignée, 0 sinon. Elle ne fait qu'approcher le contact avec le service client ; `note_assistance` dit comment il est évalué. Deux règles de lecture :

- une note du service client non renseignée n'est **pas** une mauvaise note ;
- cette note n'entre **pas** dans la moyenne des neuf critères : tous les répondants ne l'évaluent pas, ce n'est donc pas un dixième critère de la grille.

Une note du service client est **élevée** si elle est au moins égale à 4 (`SEUIL_SATISFACTION` = 4, `config.py`), **faible à modérée** sinon.

### 9.1 Compter les notes du service client renseignées et non renseignées


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Situation de l'observation</th>
      <th>Effectif</th>
      <th>Part</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>note du service client renseignée</td>
      <td>199</td>
      <td>39,8 %</td>
    </tr>
    <tr>
      <td>note du service client non renseignée</td>
      <td>301</td>
      <td>60,2 %</td>
    </tr>
  </tbody>
</table>


### 9.2 Comparer la satisfaction globale selon que la note du service client est renseignée ou non

La satisfaction globale diffère-t-elle entre ces deux groupes de répondants ? Le tableau et le graphique sont présentés comme pour le profil des répondants, avec le même effectif minimal de 30 observations (`EFFECTIF_MINIMAL_COMPARAISON_GROUPES`). Un répondant qui a noté le service client a pu rencontrer un problème particulier : cela peut influencer l'écart observé.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable qui définit les groupes</th>
      <th>Groupe (valeur ou modalité de la variable)</th>
      <th>Effectif du groupe</th>
      <th>Médiane de la note de satisfaction globale du groupe</th>
      <th>Part du groupe en satisfaction élevée (de 4 à 5)</th>
      <th>Part du groupe en satisfaction faible à modérée (de 1 à 3)</th>
      <th>Groupe comparable ? (au moins 30 observations)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>a_note_assistance</td>
      <td>note du service client non renseignée</td>
      <td>301</td>
      <td>4</td>
      <td>75,1 %</td>
      <td>24,9 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>a_note_assistance</td>
      <td>note du service client renseignée</td>
      <td>199</td>
      <td>4</td>
      <td>69,8 %</td>
      <td>30,2 %</td>
      <td>oui</td>
    </tr>
  </tbody>
</table>




![png](04_analyse_descriptive_files/04_analyse_descriptive_50_0.png)



### 9.3 Décrire la note du service client quand elle est renseignée

Cette note mesure la satisfaction **envers le service client**, à distinguer de la satisfaction globale envers Amazon. Les parts sont calculées sur les seules observations où elle est renseignée.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>note du service client</th>
      <th>Niveau</th>
      <th>Effectif avec cette note du service client</th>
      <th>Part</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>faible à modérée</td>
      <td>7</td>
      <td>3,5 %</td>
    </tr>
    <tr>
      <td>2</td>
      <td>faible à modérée</td>
      <td>26</td>
      <td>13,1 %</td>
    </tr>
    <tr>
      <td>3</td>
      <td>faible à modérée</td>
      <td>57</td>
      <td>28,6 %</td>
    </tr>
    <tr>
      <td>4</td>
      <td>élevée</td>
      <td>59</td>
      <td>29,6 %</td>
    </tr>
    <tr>
      <td>5</td>
      <td>élevée</td>
      <td>50</td>
      <td>25,1 %</td>
    </tr>
  </tbody>
</table>



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Valeur</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Effectif avec une note du service client</th>
      <td>199</td>
    </tr>
    <tr>
      <th>Nombre de valeurs manquantes de la note du service client</th>
      <td>301 (absence autorisée)</td>
    </tr>
    <tr>
      <th>Médiane de la note du service client</th>
      <td>4</td>
    </tr>
    <tr>
      <th>Mode de la note du service client (la plus petite note en cas d'égalité)</th>
      <td>4</td>
    </tr>
    <tr>
      <th>Niveau « élevée » (4 à 5) : effectif et part</th>
      <td>109 (54,8 %)</td>
    </tr>
    <tr>
      <th>Niveau « faible à modérée » (1 à 3) : effectif et part</th>
      <td>90 (45,2 %)</td>
    </tr>
  </tbody>
</table>
</div>




![png](04_analyse_descriptive_files/04_analyse_descriptive_53_0.png)



## 10. Étudier l'intention de réutilisation et son lien avec la satisfaction globale

Cette section mesure dans quelle mesure les répondants disent vouloir continuer à commander sur Amazon France, et si cette intention va de pair avec leur satisfaction globale.

L'intention de réutilisation (`intention_reutilisation`) est mesurée en même temps que la satisfaction globale et en est généralement une **conséquence** : l'utiliser pour expliquer la satisfaction reviendrait à l'expliquer par l'une de ses conséquences. Elle est donc **exclue des variables explicatives** (`COLONNES_EXCLUES`, `config.py`), mais décrite ici. Dans le questionnaire, seules les deux extrémités de l'échelle sont nommées : **1 = « Certainement pas »** et **5 = « Certainement »**.

Elle est regroupée en deux niveaux avec le même seuil que la satisfaction globale (`SEUIL_SATISFACTION` = 4) : **élevée** si elle est au moins égale à 4, **faible à modérée** sinon.

Trois analyses suivent : la distribution de l'intention de réutilisation, la satisfaction globale selon cette note et la corrélation de Spearman entre les deux.

### 10.1 Décrire la distribution de la note d'intention de réutilisation


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>note d'intention de réutilisation</th>
      <th>Niveau</th>
      <th>Effectif avec cette note d'intention de réutilisation</th>
      <th>Part</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>faible à modérée</td>
      <td>28</td>
      <td>5,6 %</td>
    </tr>
    <tr>
      <td>2</td>
      <td>faible à modérée</td>
      <td>18</td>
      <td>3,6 %</td>
    </tr>
    <tr>
      <td>3</td>
      <td>faible à modérée</td>
      <td>60</td>
      <td>12,0 %</td>
    </tr>
    <tr>
      <td>4</td>
      <td>élevée</td>
      <td>175</td>
      <td>35,0 %</td>
    </tr>
    <tr>
      <td>5</td>
      <td>élevée</td>
      <td>219</td>
      <td>43,8 %</td>
    </tr>
  </tbody>
</table>



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Valeur</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Effectif avec une note d'intention de réutilisation</th>
      <td>500</td>
    </tr>
    <tr>
      <th>Médiane de la note d'intention de réutilisation</th>
      <td>4</td>
    </tr>
    <tr>
      <th>Mode de la note d'intention de réutilisation (la plus petite note en cas d'égalité)</th>
      <td>5</td>
    </tr>
    <tr>
      <th>Niveau « élevée » (4 à 5) : effectif et part</th>
      <td>394 (78,8 %)</td>
    </tr>
    <tr>
      <th>Niveau « faible à modérée » (1 à 3) : effectif et part</th>
      <td>106 (21,2 %)</td>
    </tr>
  </tbody>
</table>
</div>




![png](04_analyse_descriptive_files/04_analyse_descriptive_57_0.png)



### 10.2 Comparer la satisfaction globale selon la note d'intention de réutilisation

Les répondants qui disent vouloir continuer à commander ont-ils une satisfaction globale plus élevée ? Le tableau contient une ligne par note d'intention de réutilisation (de 1 à 5), présentée comme pour le profil des répondants. L'intention et la satisfaction sont recueillies au même moment, dans le même questionnaire : un écart ne dit pas laquelle influence l'autre.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable qui définit les groupes</th>
      <th>Groupe (valeur ou modalité de la variable)</th>
      <th>Effectif du groupe</th>
      <th>Médiane de la note de satisfaction globale du groupe</th>
      <th>Part du groupe en satisfaction élevée (de 4 à 5)</th>
      <th>Part du groupe en satisfaction faible à modérée (de 1 à 3)</th>
      <th>Groupe comparable ? (au moins 30 observations)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>intention_reutilisation</td>
      <td>1</td>
      <td>28</td>
      <td>2</td>
      <td>3,6 %</td>
      <td>96,4 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>intention_reutilisation</td>
      <td>2</td>
      <td>18</td>
      <td>3</td>
      <td>22,2 %</td>
      <td>77,8 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>intention_reutilisation</td>
      <td>3</td>
      <td>60</td>
      <td>3</td>
      <td>38,3 %</td>
      <td>61,7 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>intention_reutilisation</td>
      <td>4</td>
      <td>175</td>
      <td>4</td>
      <td>74,9 %</td>
      <td>25,1 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>intention_reutilisation</td>
      <td>5</td>
      <td>219</td>
      <td>5</td>
      <td>94,1 %</td>
      <td>5,9 %</td>
      <td>oui</td>
    </tr>
  </tbody>
</table>


    Au moins un groupe compte moins de 30 observations : il est trop petit pour être comparé.




![png](04_analyse_descriptive_files/04_analyse_descriptive_60_0.png)



### 10.3 Mesurer la corrélation de Spearman entre la satisfaction globale et la note d'intention de réutilisation

Les seuils de force sont ceux de `SEUILS_QUALIFICATION_CORRELATION` (0,3 ; 0,5 ; 0,7). Une corrélation assez forte n'est pas surprenante : elle confirme que l'intention de réutilisation **accompagne** la satisfaction, ce qui justifie de ne pas l'utiliser pour l'expliquer.


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Valeur</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Effectif concerné</th>
      <td>500</td>
    </tr>
    <tr>
      <th>Corrélation de Spearman</th>
      <td>0,63</td>
    </tr>
    <tr>
      <th>Force (seuils indicatifs 0,3 / 0,5 / 0,7)</th>
      <td>assez forte</td>
    </tr>
    <tr>
      <th>Sens</th>
      <td>positive</td>
    </tr>
  </tbody>
</table>
</div>


## 11. Analyser les commentaires libres et leur apport à l'étude de la satisfaction globale

Cette section examine qui écrit un commentaire, de quoi parlent les commentaires, si les thèmes repérés vont de pair avec une satisfaction globale plus ou moins élevée, et si ces thèmes sont déjà renseignés par une question du questionnaire.

Quatre précautions valent pour toute la section :

- un commentaire peut aborder **plusieurs thèmes** : les effectifs de thèmes ne s'additionnent pas, et les parts ne font pas 100 % ;
- un thème repéré par mot-clé n'est **pas forcément le sujet principal** du commentaire ;
- un thème « non repéré » n'a pas été **détecté** : cela ne prouve pas que le répondant n'a pas rencontré de problème ;
- les parts sont calculées **séparément pour chaque question**, sur les commentaires renseignés de cette question (l'absence de commentaire est mesurée à part, avec la participation aux questions ouvertes).

Les thèmes pourraient devenir des **variables candidates**, sous la forme d'indicateurs (par exemple `point_fort_livraison` : thème repéré dans les points forts ; `point_faible_livraison` : thème repéré dans les points faibles). Leur utilisation dans la modélisation se décide **après** cette analyse. Les commentaires et la satisfaction globale étant recueillis **au même moment**, un lien observé ne permet pas d'affirmer que les thèmes prédisent une satisfaction future.

### 11.1 Définir les douze thèmes des commentaires libres

Les douze thèmes (`THEMES_COMMENTAIRES` : 12 thèmes, `config.py`) servent à repérer de quoi parlent les commentaires. Un commentaire aborde un thème lorsqu'un des mots-clés de ce thème figure dans son texte : il peut donc aborder plusieurs thèmes.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Thème</th>
      <th>Définition</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Livraison et réception des commandes</td>
      <td>Délais et respect de la date annoncée, suivi du colis, état du colis à l'arrivée (abîmé, perdu).</td>
    </tr>
    <tr>
      <td>Qualité du service client</td>
      <td>Assistance et service après-vente : joindre quelqu'un, traitement des réclamations, retours, échanges et remboursements.</td>
    </tr>
    <tr>
      <td>Qualité des produits et fiabilité des vendeurs</td>
      <td>Conformité du produit reçu à sa description, contrefaçons et arnaques, fiabilité des vendeurs tiers de la place de marché.</td>
    </tr>
    <tr>
      <td>Variété et disponibilité des produits</td>
      <td>Étendue du choix : grand catalogue, produits variés ou introuvables ailleurs, disponibilité en stock (ruptures).</td>
    </tr>
    <tr>
      <td>Recherche et accès aux produits</td>
      <td>Trouver un produit : moteur de recherche, filtres, rapidité pour retrouver ce que l'on cherche.</td>
    </tr>
    <tr>
      <td>Qualité des avis clients</td>
      <td>Avis et commentaires laissés par les clients sur les produits : utilité, fiabilité (faux avis).</td>
    </tr>
    <tr>
      <td>Prix, promotions et frais</td>
      <td>Niveau des prix, promotions et offres, frais ajoutés à la commande, rapport qualité-prix.</td>
    </tr>
    <tr>
      <td>Abonnement Prime et services associés</td>
      <td>Abonnement Prime et ses avantages : essai gratuit, résiliation, livraison gratuite, vidéo et musique.</td>
    </tr>
    <tr>
      <td>Utilisation du site et de l'application</td>
      <td>Se servir du site ou de l'application : simplicité, interface, navigation, gain de temps.</td>
    </tr>
    <tr>
      <td>Publicités et sollicitations commerciales</td>
      <td>Publicités, produits sponsorisés, notifications, courriels promotionnels, recommandations insistantes.</td>
    </tr>
    <tr>
      <td>Confiance et sécurité des achats</td>
      <td>Se fier à Amazon pour acheter : paiement sécurisé, protection des données, hameçonnage, fiabilité, ancienneté de la relation.</td>
    </tr>
    <tr>
      <td>Impact environnemental et social d'Amazon</td>
      <td>Emballages et écologie, conditions de travail, effet sur les commerçants locaux, surconsommation.</td>
    </tr>
  </tbody>
</table>


### 11.2 Mesurer la participation aux deux questions ouvertes (points forts et points faibles)



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Commentaires renseignés dans l'observation</th>
      <th>Effectif</th>
      <th>Part</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>aucun commentaire</td>
      <td>179</td>
      <td>35,8 %</td>
    </tr>
    <tr>
      <td>points forts seulement</td>
      <td>154</td>
      <td>30,8 %</td>
    </tr>
    <tr>
      <td>points faibles seulement</td>
      <td>106</td>
      <td>21,2 %</td>
    </tr>
    <tr>
      <td>points forts et points faibles</td>
      <td>61</td>
      <td>12,2 %</td>
    </tr>
  </tbody>
</table>



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Commentaire renseigné</th>
      <th>Effectif concerné</th>
      <th>Part</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>points_forts</td>
      <td>215</td>
      <td>43,0 %</td>
    </tr>
    <tr>
      <td>points_faibles</td>
      <td>167</td>
      <td>33,4 %</td>
    </tr>
  </tbody>
</table>


### 11.3 Repérer les thèmes mentionnés et les comparer entre points forts et points faibles

Le premier tableau donne, pour chaque thème, le nombre et la part des commentaires qui l'abordent, parmi les points forts et parmi les points faibles. Le second compare ces parts pour déterminer si le thème est davantage abordé dans les points forts ou dans les points faibles : un écart inférieur à 10 points de pourcentage est considéré comme une différence faible.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Thème</th>
      <th>Nombre de commentaires « points forts » abordant ce thème</th>
      <th>Part des commentaires « points forts » abordant ce thème, par rapport à tous les commentaires « points forts » existants</th>
      <th>Nombre de commentaires « points faibles » abordant ce thème</th>
      <th>Part des commentaires « points faibles » abordant ce thème, par rapport à tous les commentaires « points faibles » existants</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Livraison et réception des commandes</td>
      <td>60</td>
      <td>27,9 %</td>
      <td>38</td>
      <td>22,8 %</td>
    </tr>
    <tr>
      <td>Qualité du service client</td>
      <td>35</td>
      <td>16,3 %</td>
      <td>25</td>
      <td>15,0 %</td>
    </tr>
    <tr>
      <td>Qualité des produits et fiabilité des vendeurs</td>
      <td>0</td>
      <td>0,0 %</td>
      <td>31</td>
      <td>18,6 %</td>
    </tr>
    <tr>
      <td>Variété et disponibilité des produits</td>
      <td>49</td>
      <td>22,8 %</td>
      <td>2</td>
      <td>1,2 %</td>
    </tr>
    <tr>
      <td>Recherche et accès aux produits</td>
      <td>1</td>
      <td>0,5 %</td>
      <td>4</td>
      <td>2,4 %</td>
    </tr>
    <tr>
      <td>Qualité des avis clients</td>
      <td>5</td>
      <td>2,3 %</td>
      <td>5</td>
      <td>3,0 %</td>
    </tr>
    <tr>
      <td>Prix, promotions et frais</td>
      <td>32</td>
      <td>14,9 %</td>
      <td>21</td>
      <td>12,6 %</td>
    </tr>
    <tr>
      <td>Abonnement Prime et services associés</td>
      <td>19</td>
      <td>8,8 %</td>
      <td>10</td>
      <td>6,0 %</td>
    </tr>
    <tr>
      <td>Utilisation du site et de l'application</td>
      <td>34</td>
      <td>15,8 %</td>
      <td>10</td>
      <td>6,0 %</td>
    </tr>
    <tr>
      <td>Publicités et sollicitations commerciales</td>
      <td>0</td>
      <td>0,0 %</td>
      <td>18</td>
      <td>10,8 %</td>
    </tr>
    <tr>
      <td>Confiance et sécurité des achats</td>
      <td>12</td>
      <td>5,6 %</td>
      <td>3</td>
      <td>1,8 %</td>
    </tr>
    <tr>
      <td>Impact environnemental et social d'Amazon</td>
      <td>0</td>
      <td>0,0 %</td>
      <td>10</td>
      <td>6,0 %</td>
    </tr>
  </tbody>
</table>



<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Thème</th>
      <th>Part des commentaires « points forts » abordant ce thème, par rapport à tous les commentaires « points forts » existants</th>
      <th>Part des commentaires « points faibles » abordant ce thème, par rapport à tous les commentaires « points faibles » existants</th>
      <th>Écart : part dans les points forts − part dans les points faibles</th>
      <th>Lecture de l'écart</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Livraison et réception des commandes</td>
      <td>27,9 %</td>
      <td>22,8 %</td>
      <td>+5,2 points</td>
      <td>cité dans les deux, à parts comparables</td>
    </tr>
    <tr>
      <td>Qualité du service client</td>
      <td>16,3 %</td>
      <td>15,0 %</td>
      <td>+1,3 points</td>
      <td>cité dans les deux, à parts comparables</td>
    </tr>
    <tr>
      <td>Qualité des produits et fiabilité des vendeurs</td>
      <td>0,0 %</td>
      <td>18,6 %</td>
      <td>-18,6 points</td>
      <td>davantage cité comme point faible</td>
    </tr>
    <tr>
      <td>Variété et disponibilité des produits</td>
      <td>22,8 %</td>
      <td>1,2 %</td>
      <td>+21,6 points</td>
      <td>davantage cité comme point fort</td>
    </tr>
    <tr>
      <td>Recherche et accès aux produits</td>
      <td>0,5 %</td>
      <td>2,4 %</td>
      <td>-1,9 points</td>
      <td>cité dans les deux, à parts comparables</td>
    </tr>
    <tr>
      <td>Qualité des avis clients</td>
      <td>2,3 %</td>
      <td>3,0 %</td>
      <td>-0,7 points</td>
      <td>cité dans les deux, à parts comparables</td>
    </tr>
    <tr>
      <td>Prix, promotions et frais</td>
      <td>14,9 %</td>
      <td>12,6 %</td>
      <td>+2,3 points</td>
      <td>cité dans les deux, à parts comparables</td>
    </tr>
    <tr>
      <td>Abonnement Prime et services associés</td>
      <td>8,8 %</td>
      <td>6,0 %</td>
      <td>+2,8 points</td>
      <td>cité dans les deux, à parts comparables</td>
    </tr>
    <tr>
      <td>Utilisation du site et de l'application</td>
      <td>15,8 %</td>
      <td>6,0 %</td>
      <td>+9,8 points</td>
      <td>cité dans les deux, à parts comparables</td>
    </tr>
    <tr>
      <td>Publicités et sollicitations commerciales</td>
      <td>0,0 %</td>
      <td>10,8 %</td>
      <td>-10,8 points</td>
      <td>davantage cité comme point faible</td>
    </tr>
    <tr>
      <td>Confiance et sécurité des achats</td>
      <td>5,6 %</td>
      <td>1,8 %</td>
      <td>+3,8 points</td>
      <td>cité dans les deux, à parts comparables</td>
    </tr>
    <tr>
      <td>Impact environnemental et social d'Amazon</td>
      <td>0,0 %</td>
      <td>6,0 %</td>
      <td>-6,0 points</td>
      <td>davantage cité comme point faible</td>
    </tr>
  </tbody>
</table>



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Nombre de thèmes</th>
    </tr>
    <tr>
      <th>Lecture de l'écart</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>davantage cité comme point fort</th>
      <td>1</td>
    </tr>
    <tr>
      <th>davantage cité comme point faible</th>
      <td>3</td>
    </tr>
    <tr>
      <th>cité dans les deux, à parts comparables</th>
      <td>8</td>
    </tr>
    <tr>
      <th>non repéré dans les commentaires</th>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>


    Écart minimal indicatif entre points forts et points faibles : 10 points de pourcentage.




![png](04_analyse_descriptive_files/04_analyse_descriptive_71_0.png)



### 11.4 Examiner la relation entre les thèmes mentionnés et la satisfaction globale

Cette section compare la satisfaction globale des répondants dont le commentaire aborde un thème à celle des répondants dont le commentaire ne l'aborde pas. Seuls les répondants qui ont **écrit un commentaire** dans la colonne concernée sont comparés : ne pas écrire n'est pas ne pas parler du thème.

Un thème cité dans peu de commentaires donne un groupe trop petit pour être comparé. Le tableau garde **toutes** les comparaisons et indique, dans la colonne « Groupe comparable ? », si le groupe compte au moins 30 commentaires (`EFFECTIF_MINIMAL_COMPARAISON_GROUPES` = 30, `config.py`). Le graphique ne trace que les comparaisons dont **les deux groupes** sont comparables.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable qui définit les groupes</th>
      <th>Groupe comparé</th>
      <th>Effectif du groupe</th>
      <th>Médiane de la note de satisfaction globale du groupe</th>
      <th>Part du groupe en satisfaction élevée (de 4 à 5)</th>
      <th>Part du groupe en satisfaction faible à modérée (de 1 à 3)</th>
      <th>Groupe comparable ? (au moins 30 observations)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Livraison et réception des commandes (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>60</td>
      <td>4</td>
      <td>90,0 %</td>
      <td>10,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Livraison et réception des commandes (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>155</td>
      <td>4</td>
      <td>84,5 %</td>
      <td>15,5 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Qualité du service client (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>35</td>
      <td>4</td>
      <td>85,7 %</td>
      <td>14,3 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Qualité du service client (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>180</td>
      <td>4</td>
      <td>86,1 %</td>
      <td>13,9 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Qualité des produits et fiabilité des vendeurs (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>0</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Qualité des produits et fiabilité des vendeurs (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>215</td>
      <td>4</td>
      <td>86,0 %</td>
      <td>14,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Variété et disponibilité des produits (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>49</td>
      <td>5</td>
      <td>85,7 %</td>
      <td>14,3 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Variété et disponibilité des produits (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>166</td>
      <td>4</td>
      <td>86,1 %</td>
      <td>13,9 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Recherche et accès aux produits (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>1</td>
      <td>5</td>
      <td>100,0 %</td>
      <td>0,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Recherche et accès aux produits (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>214</td>
      <td>4</td>
      <td>86,0 %</td>
      <td>14,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Qualité des avis clients (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>5</td>
      <td>5</td>
      <td>80,0 %</td>
      <td>20,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Qualité des avis clients (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>210</td>
      <td>4</td>
      <td>86,2 %</td>
      <td>13,8 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Prix, promotions et frais (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>32</td>
      <td>5</td>
      <td>93,8 %</td>
      <td>6,2 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Prix, promotions et frais (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>183</td>
      <td>4</td>
      <td>84,7 %</td>
      <td>15,3 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Abonnement Prime et services associés (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>19</td>
      <td>4</td>
      <td>89,5 %</td>
      <td>10,5 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Abonnement Prime et services associés (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>196</td>
      <td>4</td>
      <td>85,7 %</td>
      <td>14,3 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Utilisation du site et de l'application (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>34</td>
      <td>4</td>
      <td>94,1 %</td>
      <td>5,9 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Utilisation du site et de l'application (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>181</td>
      <td>4</td>
      <td>84,5 %</td>
      <td>15,5 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Publicités et sollicitations commerciales (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>0</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Publicités et sollicitations commerciales (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>215</td>
      <td>4</td>
      <td>86,0 %</td>
      <td>14,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Confiance et sécurité des achats (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>12</td>
      <td>4</td>
      <td>100,0 %</td>
      <td>0,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Confiance et sécurité des achats (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>203</td>
      <td>4</td>
      <td>85,2 %</td>
      <td>14,8 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Impact environnemental et social d'Amazon (points forts)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>0</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Impact environnemental et social d'Amazon (points forts)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>215</td>
      <td>4</td>
      <td>86,0 %</td>
      <td>14,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Livraison et réception des commandes (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>38</td>
      <td>3</td>
      <td>36,8 %</td>
      <td>63,2 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Livraison et réception des commandes (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>129</td>
      <td>4</td>
      <td>58,9 %</td>
      <td>41,1 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Qualité du service client (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>25</td>
      <td>3</td>
      <td>24,0 %</td>
      <td>76,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Qualité du service client (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>142</td>
      <td>4</td>
      <td>59,2 %</td>
      <td>40,8 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Qualité des produits et fiabilité des vendeurs (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>31</td>
      <td>3</td>
      <td>29,0 %</td>
      <td>71,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Qualité des produits et fiabilité des vendeurs (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>136</td>
      <td>4</td>
      <td>59,6 %</td>
      <td>40,4 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Variété et disponibilité des produits (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>2</td>
      <td>4</td>
      <td>50,0 %</td>
      <td>50,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Variété et disponibilité des produits (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>165</td>
      <td>4</td>
      <td>53,9 %</td>
      <td>46,1 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Recherche et accès aux produits (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>4</td>
      <td>3,5</td>
      <td>50,0 %</td>
      <td>50,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Recherche et accès aux produits (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>163</td>
      <td>4</td>
      <td>54,0 %</td>
      <td>46,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Qualité des avis clients (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>5</td>
      <td>3</td>
      <td>40,0 %</td>
      <td>60,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Qualité des avis clients (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>162</td>
      <td>4</td>
      <td>54,3 %</td>
      <td>45,7 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Prix, promotions et frais (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>21</td>
      <td>4</td>
      <td>57,1 %</td>
      <td>42,9 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Prix, promotions et frais (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>146</td>
      <td>4</td>
      <td>53,4 %</td>
      <td>46,6 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Abonnement Prime et services associés (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>10</td>
      <td>3,5</td>
      <td>50,0 %</td>
      <td>50,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Abonnement Prime et services associés (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>157</td>
      <td>4</td>
      <td>54,1 %</td>
      <td>45,9 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Utilisation du site et de l'application (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>10</td>
      <td>3</td>
      <td>30,0 %</td>
      <td>70,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Utilisation du site et de l'application (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>157</td>
      <td>4</td>
      <td>55,4 %</td>
      <td>44,6 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Publicités et sollicitations commerciales (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>18</td>
      <td>3</td>
      <td>33,3 %</td>
      <td>66,7 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Publicités et sollicitations commerciales (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>149</td>
      <td>4</td>
      <td>56,4 %</td>
      <td>43,6 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Confiance et sécurité des achats (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>3</td>
      <td>4</td>
      <td>66,7 %</td>
      <td>33,3 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Confiance et sécurité des achats (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>164</td>
      <td>4</td>
      <td>53,7 %</td>
      <td>46,3 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Impact environnemental et social d'Amazon (points faibles)</td>
      <td>Groupe de commentateurs qui abordent ce thème selon cette modalité</td>
      <td>10</td>
      <td>3,5</td>
      <td>50,0 %</td>
      <td>50,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Impact environnemental et social d'Amazon (points faibles)</td>
      <td>Groupe de commentateurs qui N'abordent PAS ce thème selon cette modalité</td>
      <td>157</td>
      <td>4</td>
      <td>54,1 %</td>
      <td>45,9 %</td>
      <td>oui</td>
    </tr>
  </tbody>
</table>


    Au moins un groupe compte moins de 30 observations : il est trop petit pour être comparé.


    7 comparaisons sur 24 ont deux groupes d'au moins 30 commentaires : seules celles-ci sont tracées.




![png](04_analyse_descriptive_files/04_analyse_descriptive_74_1.png)



### 11.5 Examiner la complémentarité des commentaires avec les informations du questionnaire

Cette section repère les thèmes des commentaires déjà renseignés par une question du questionnaire (note de 1 à 5, nombre de commandes, abonnement…) et ceux que seuls les commentaires apportent. Le tableau donne, pour chaque thème :

- le rappel de sa définition ;
- la part des commentaires qui l'abordent, points forts et points faibles réunis (un commentaire compte pour un) ;
- s'il est couvert par le questionnaire, en comparant la définition du thème aux questions posées : **Oui** si chaque aspect de la définition est mesuré par au moins une question (même mêlée à d'autres sujets), **Oui en partie** si au moins un aspect n'est mesuré par aucune question, **Non** si aucune question ne porte sur le thème ;
- ce qui est couvert et par quelle question, puis ce qui ne l'est pas.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Thème</th>
      <th>Rappel de la définition</th>
      <th>Part des commentaires qui abordent ce thème (points forts et points faibles réunis)</th>
      <th>Couvert par le questionnaire ?</th>
      <th>Ce qui est couvert (et où) et ce qui ne l'est pas</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Livraison et réception des commandes</td>
      <td>Délais et respect de la date annoncée, suivi du colis, état du colis à l'arrivée (abîmé, perdu).</td>
      <td>25,7 %</td>
      <td>Oui</td>
      <td>Couvert : la livraison et le suivi, notés de 1 à 5 avec les retours et les remboursements, sans que la livraison soit isolée (qualite_service) ; le retard important et le colis perdu ou abîmé, comptés dans le nombre de commandes ayant posé un problème (nombre_problemes_12_mois). Non couvert : aucun aspect de la définition.</td>
    </tr>
    <tr>
      <td>Qualité du service client</td>
      <td>Assistance et service après-vente : joindre quelqu'un, traitement des réclamations, retours, échanges et remboursements.</td>
      <td>15,7 %</td>
      <td>Oui en partie</td>
      <td>Couvert : la qualité du service client, notée de 1 à 5 à une question facultative (note_assistance) ; les retours et les remboursements, notés de 1 à 5 avec la livraison (qualite_service). Non couvert : les échanges.</td>
    </tr>
    <tr>
      <td>Qualité des produits et fiabilité des vendeurs</td>
      <td>Conformité du produit reçu à sa description, contrefaçons et arnaques, fiabilité des vendeurs tiers de la place de marché.</td>
      <td>8,1 %</td>
      <td>Oui en partie</td>
      <td>Couvert : le produit non conforme, compté dans le nombre de commandes ayant posé un problème (nombre_problemes_12_mois). Non couvert : la qualité des produits, les contrefaçons et les arnaques, la fiabilité des vendeurs tiers.</td>
    </tr>
    <tr>
      <td>Variété et disponibilité des produits</td>
      <td>Étendue du choix : grand catalogue, produits variés ou introuvables ailleurs, disponibilité en stock (ruptures).</td>
      <td>13,4 %</td>
      <td>Non</td>
      <td>Couvert : aucun aspect (le critère « Disponibilité » de la grille, disponibilite, porte sur le fonctionnement du site, pas sur le stock des produits). Non couvert : le choix du catalogue, la disponibilité en stock.</td>
    </tr>
    <tr>
      <td>Recherche et accès aux produits</td>
      <td>Trouver un produit : moteur de recherche, filtres, rapidité pour retrouver ce que l'on cherche.</td>
      <td>1,3 %</td>
      <td>Oui en partie</td>
      <td>Couvert : trouver un produit, noté de 1 à 5 avec le suivi d'une commande (facilite_navigation) ; la rapidité de la recherche, notée de 1 à 5 avec l'affichage et le paiement (temps_reponse). Non couvert : les filtres.</td>
    </tr>
    <tr>
      <td>Qualité des avis clients</td>
      <td>Avis et commentaires laissés par les clients sur les produits : utilité, fiabilité (faux avis).</td>
      <td>2,6 %</td>
      <td>Non</td>
      <td>Couvert : aucun aspect. Non couvert : l'utilité des avis, la fiabilité des avis, les faux avis.</td>
    </tr>
    <tr>
      <td>Prix, promotions et frais</td>
      <td>Niveau des prix, promotions et offres, frais ajoutés à la commande, rapport qualité-prix.</td>
      <td>13,9 %</td>
      <td>Non</td>
      <td>Couvert : aucun aspect. Non couvert : les prix, les promotions, les frais, le rapport qualité-prix.</td>
    </tr>
    <tr>
      <td>Abonnement Prime et services associés</td>
      <td>Abonnement Prime et ses avantages : essai gratuit, résiliation, livraison gratuite, vidéo et musique.</td>
      <td>7,6 %</td>
      <td>Oui en partie</td>
      <td>Couvert : le fait d'être abonné ou non à Amazon Prime (abonnement). Non couvert : l'avis sur l'abonnement, ses avantages, l'essai gratuit, la résiliation.</td>
    </tr>
    <tr>
      <td>Utilisation du site et de l'application</td>
      <td>Se servir du site ou de l'application : simplicité, interface, navigation, gain de temps.</td>
      <td>11,5 %</td>
      <td>Oui</td>
      <td>Couvert : la facilité d'utilisation, la navigation, le temps de réponse, la disponibilité du site, le design et l'interface, l'accessibilité et la fiabilité, notés chacun de 1 à 5 (facilite_utilisation, facilite_navigation, temps_reponse, disponibilite, design_interface, accessibilite, fiabilite). L'appareil, la fréquence et la durée des visites décrivent l'usage sans l'évaluer. Non couvert : aucun aspect de la définition.</td>
    </tr>
    <tr>
      <td>Publicités et sollicitations commerciales</td>
      <td>Publicités, produits sponsorisés, notifications, courriels promotionnels, recommandations insistantes.</td>
      <td>4,7 %</td>
      <td>Non</td>
      <td>Couvert : aucun aspect. Non couvert : les publicités, les produits sponsorisés, les notifications, les courriels promotionnels.</td>
    </tr>
    <tr>
      <td>Confiance et sécurité des achats</td>
      <td>Se fier à Amazon pour acheter : paiement sécurisé, protection des données, hameçonnage, fiabilité, ancienneté de la relation.</td>
      <td>3,9 %</td>
      <td>Oui en partie</td>
      <td>Couvert : la confiance dans le paiement et dans la protection des données, notée de 1 à 5 (securite_percue). Non couvert : le risque d'hameçonnage, la fiabilité d'Amazon en général, l'ancienneté de la relation.</td>
    </tr>
    <tr>
      <td>Impact environnemental et social d'Amazon</td>
      <td>Emballages et écologie, conditions de travail, effet sur les commerçants locaux, surconsommation.</td>
      <td>2,6 %</td>
      <td>Non</td>
      <td>Couvert : aucun aspect. Non couvert : les emballages et l'écologie, les conditions de travail, les commerçants locaux, la surconsommation.</td>
    </tr>
  </tbody>
</table>


    Chaque part est calculée par rapport à tous les commentaires existants : 215 commentaires « points forts » + 167 commentaires « points faibles » = 382 commentaires. Un commentaire qui aborde plusieurs thèmes est compté dans chacun : les parts ne font pas 100 %.


## 12. Étudier les relations entre les variables candidates et la satisfaction globale

Cette section repère les variables candidates (`COLONNES_CANDIDATES`, `config.py`) associées à la satisfaction globale dans l'échantillon. Chaque variable est examinée avec la mesure adaptée à sa nature :

| Nature de la variable | Mesure |
|---|---|
| Quantitative (discrète ou continue, récence comprise), note de type Likert (ordinale) ou qualitative ordinale | Corrélation de Spearman avec la satisfaction globale (elle compare les rangs des valeurs, sans supposer une relation en ligne droite) |
| Qualitative nominale (statut professionnel, abonnement, équipement) ou présence d'une note du service client (variable binaire dérivée) | Plus grand écart de part de satisfaction élevée entre deux groupes d'au moins 30 observations (`EFFECTIF_MINIMAL_COMPARAISON_GROUPES`, `config.py`) |

La colonne « Type de variable » du tableau reprend les libellés de nature de `config.py` (`NATURES_VARIABLES` et `NATURES_VARIABLES_DERIVEES`) : quantitative discrète, quantitative continue, ordinale (Likert), qualitative nominale, qualitative ordinale. « (dérivée) » signale une variable construite à partir d'autres réponses : `a_note_assistance` (à partir de `note_assistance`) et `recence_derniere_commande_jours` (à partir de `date_derniere_commande` et de `horodateur`).

Les variables sont regroupées en quatre familles :

| Famille | Variables |
|---|---|
| profil | `age`, `statut_professionnel`, `zone_residence`, `aisance_numerique`, `abonnement` |
| usage | `equipement_numerique`, `frequence_utilisation`, `nombre_commandes_12_mois`, `duree_session_minutes`, `nombre_problemes_12_mois`, `recence_derniere_commande_jours` |
| évaluations de la grille | les neuf critères de la grille d'évaluation (`VARIABLES_GRILLE_EVALUATION`) : `facilite_utilisation`, `facilite_navigation`, `temps_reponse`, `disponibilite`, `design_interface`, `securite_percue`, `accessibilite`, `fiabilite`, `qualite_service` |
| assistance | `note_assistance`, `a_note_assistance` |

Les commentaires libres sont étudiés à part ; la variable cible, `horodateur` et `intention_reutilisation` n'ont pas leur place ici (`COLONNES_EXCLUES`).

Trois règles de lecture :

- **aucune variable n'est retenue ou écartée d'après un coefficient ni d'après une p-value** : une variable peu liée à elle seule peut compter avec d'autres ;
- les qualificatifs de force (faible, modérée, assez forte, forte) reposent sur des seuils **indicatifs** : 0,3, 0,5 et 0,7 (`SEUILS_QUALIFICATION_CORRELATION`, `config.py`) ;
- toutes les réponses sont recueillies **au même moment**, dans le même questionnaire : une association n'est pas une prédiction faite avant l'expérience. Le nombre de problèmes des 12 derniers mois et la présence d'une note du service client renvoient à des expériences passées, mais elles sont **déclarées de mémoire** au moment où le répondant évalue sa satisfaction.

### 12.1 Comparer la satisfaction globale selon chaque note des neuf critères de la grille et de la note du service client


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable qui définit les groupes</th>
      <th>Groupe (valeur ou modalité de la variable)</th>
      <th>Effectif du groupe</th>
      <th>Médiane de la note de satisfaction globale du groupe</th>
      <th>Part du groupe en satisfaction élevée (de 4 à 5)</th>
      <th>Part du groupe en satisfaction faible à modérée (de 1 à 3)</th>
      <th>Groupe comparable ? (au moins 30 observations)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>facilite_utilisation</td>
      <td>1</td>
      <td>2</td>
      <td>5</td>
      <td>100,0 %</td>
      <td>0,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>facilite_utilisation</td>
      <td>2</td>
      <td>6</td>
      <td>3</td>
      <td>33,3 %</td>
      <td>66,7 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>facilite_utilisation</td>
      <td>3</td>
      <td>76</td>
      <td>4</td>
      <td>51,3 %</td>
      <td>48,7 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>facilite_utilisation</td>
      <td>4</td>
      <td>220</td>
      <td>4</td>
      <td>70,9 %</td>
      <td>29,1 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>facilite_utilisation</td>
      <td>5</td>
      <td>196</td>
      <td>5</td>
      <td>84,7 %</td>
      <td>15,3 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>facilite_navigation</td>
      <td>1</td>
      <td>1</td>
      <td>5</td>
      <td>100,0 %</td>
      <td>0,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>facilite_navigation</td>
      <td>2</td>
      <td>19</td>
      <td>3</td>
      <td>31,6 %</td>
      <td>68,4 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>facilite_navigation</td>
      <td>3</td>
      <td>109</td>
      <td>4</td>
      <td>63,3 %</td>
      <td>36,7 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>facilite_navigation</td>
      <td>4</td>
      <td>215</td>
      <td>4</td>
      <td>75,8 %</td>
      <td>24,2 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>facilite_navigation</td>
      <td>5</td>
      <td>156</td>
      <td>5</td>
      <td>80,8 %</td>
      <td>19,2 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>temps_reponse</td>
      <td>1</td>
      <td>2</td>
      <td>3</td>
      <td>50,0 %</td>
      <td>50,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>temps_reponse</td>
      <td>2</td>
      <td>7</td>
      <td>3</td>
      <td>42,9 %</td>
      <td>57,1 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>temps_reponse</td>
      <td>3</td>
      <td>92</td>
      <td>4</td>
      <td>63,0 %</td>
      <td>37,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>temps_reponse</td>
      <td>4</td>
      <td>225</td>
      <td>4</td>
      <td>69,3 %</td>
      <td>30,7 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>temps_reponse</td>
      <td>5</td>
      <td>174</td>
      <td>5</td>
      <td>84,5 %</td>
      <td>15,5 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>disponibilite</td>
      <td>1</td>
      <td>1</td>
      <td>5</td>
      <td>100,0 %</td>
      <td>0,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>disponibilite</td>
      <td>2</td>
      <td>1</td>
      <td>3</td>
      <td>0,0 %</td>
      <td>100,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>disponibilite</td>
      <td>3</td>
      <td>52</td>
      <td>3</td>
      <td>48,1 %</td>
      <td>51,9 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>disponibilite</td>
      <td>4</td>
      <td>216</td>
      <td>4</td>
      <td>65,3 %</td>
      <td>34,7 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>disponibilite</td>
      <td>5</td>
      <td>230</td>
      <td>5</td>
      <td>86,1 %</td>
      <td>13,9 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>design_interface</td>
      <td>1</td>
      <td>2</td>
      <td>3,5</td>
      <td>50,0 %</td>
      <td>50,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>design_interface</td>
      <td>2</td>
      <td>22</td>
      <td>4</td>
      <td>54,5 %</td>
      <td>45,5 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>design_interface</td>
      <td>3</td>
      <td>148</td>
      <td>4</td>
      <td>62,8 %</td>
      <td>37,2 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>design_interface</td>
      <td>4</td>
      <td>217</td>
      <td>4</td>
      <td>77,0 %</td>
      <td>23,0 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>design_interface</td>
      <td>5</td>
      <td>111</td>
      <td>5</td>
      <td>82,9 %</td>
      <td>17,1 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>securite_percue</td>
      <td>1</td>
      <td>1</td>
      <td>5</td>
      <td>100,0 %</td>
      <td>0,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>securite_percue</td>
      <td>2</td>
      <td>22</td>
      <td>3</td>
      <td>40,9 %</td>
      <td>59,1 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>securite_percue</td>
      <td>3</td>
      <td>126</td>
      <td>4</td>
      <td>55,6 %</td>
      <td>44,4 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>securite_percue</td>
      <td>4</td>
      <td>217</td>
      <td>4</td>
      <td>74,7 %</td>
      <td>25,3 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>securite_percue</td>
      <td>5</td>
      <td>134</td>
      <td>5</td>
      <td>91,8 %</td>
      <td>8,2 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>accessibilite</td>
      <td>1</td>
      <td>3</td>
      <td>5</td>
      <td>66,7 %</td>
      <td>33,3 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>accessibilite</td>
      <td>2</td>
      <td>28</td>
      <td>4</td>
      <td>67,9 %</td>
      <td>32,1 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>accessibilite</td>
      <td>3</td>
      <td>142</td>
      <td>4</td>
      <td>59,2 %</td>
      <td>40,8 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>accessibilite</td>
      <td>4</td>
      <td>237</td>
      <td>4</td>
      <td>78,9 %</td>
      <td>21,1 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>accessibilite</td>
      <td>5</td>
      <td>90</td>
      <td>5</td>
      <td>81,1 %</td>
      <td>18,9 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>fiabilite</td>
      <td>1</td>
      <td>4</td>
      <td>5</td>
      <td>100,0 %</td>
      <td>0,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>fiabilite</td>
      <td>2</td>
      <td>11</td>
      <td>2</td>
      <td>27,3 %</td>
      <td>72,7 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>fiabilite</td>
      <td>3</td>
      <td>84</td>
      <td>3</td>
      <td>47,6 %</td>
      <td>52,4 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>fiabilite</td>
      <td>4</td>
      <td>236</td>
      <td>4</td>
      <td>70,8 %</td>
      <td>29,2 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>fiabilite</td>
      <td>5</td>
      <td>165</td>
      <td>5</td>
      <td>91,5 %</td>
      <td>8,5 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>qualite_service</td>
      <td>1</td>
      <td>11</td>
      <td>2</td>
      <td>9,1 %</td>
      <td>90,9 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>qualite_service</td>
      <td>2</td>
      <td>33</td>
      <td>3</td>
      <td>33,3 %</td>
      <td>66,7 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>qualite_service</td>
      <td>3</td>
      <td>113</td>
      <td>4</td>
      <td>57,5 %</td>
      <td>42,5 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>qualite_service</td>
      <td>4</td>
      <td>208</td>
      <td>4</td>
      <td>78,4 %</td>
      <td>21,6 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>qualite_service</td>
      <td>5</td>
      <td>135</td>
      <td>5</td>
      <td>92,6 %</td>
      <td>7,4 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>note_assistance</td>
      <td>1</td>
      <td>7</td>
      <td>3</td>
      <td>28,6 %</td>
      <td>71,4 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>note_assistance</td>
      <td>2</td>
      <td>26</td>
      <td>3,5</td>
      <td>50,0 %</td>
      <td>50,0 %</td>
      <td>non</td>
    </tr>
    <tr>
      <td>note_assistance</td>
      <td>3</td>
      <td>57</td>
      <td>4</td>
      <td>61,4 %</td>
      <td>38,6 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>note_assistance</td>
      <td>4</td>
      <td>59</td>
      <td>4</td>
      <td>72,9 %</td>
      <td>27,1 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>note_assistance</td>
      <td>5</td>
      <td>50</td>
      <td>5</td>
      <td>92,0 %</td>
      <td>8,0 %</td>
      <td>oui</td>
    </tr>
  </tbody>
</table>


    Au moins un groupe compte moins de 30 observations : il est trop petit pour être comparé.




![png](04_analyse_descriptive_files/04_analyse_descriptive_80_0.png)



### 12.2 Résumer la relation de chaque variable candidate avec la satisfaction globale

Le tableau récapitulatif donne, pour chaque variable candidate :

- la **famille** (profil, usage, évaluations de la grille ou assistance) et le **type** de la variable ;
- l'**effectif concerné** et le **nombre de valeurs manquantes** de la variable ;
- la **mesure** utilisée (corrélation de Spearman, ou écart de satisfaction élevée entre groupes) ;
- l'**association observée** : force et sens de la corrélation, ou plus grand écart entre deux groupes comparables.

Une corrélation **non calculable** vient d'une variable constante (tous les répondants ont la même valeur) ou d'un effectif insuffisant. Les variables sont présentées dans l'ordre des familles, **pas du plus fort au plus faible** : l'ordre n'est pas un classement de leur intérêt pour la modélisation. Le graphique trace les corrélations de Spearman (bleu : sens positif, rouge : sens négatif) ; les traits pointillés marquent les seuils indicatifs de force.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Famille de variables</th>
      <th>Variable candidate</th>
      <th>Type de variable</th>
      <th>Effectif concerné</th>
      <th>Nombre de valeurs manquantes</th>
      <th>Mesure de la relation avec la satisfaction globale</th>
      <th>Association observée</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>profil</td>
      <td>age</td>
      <td>quantitative continue</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>aucune tendance (rho = 0,00)</td>
    </tr>
    <tr>
      <td>profil</td>
      <td>statut_professionnel</td>
      <td>qualitative nominale</td>
      <td>500</td>
      <td>0</td>
      <td>écart de satisfaction élevée entre groupes</td>
      <td>écart de 2,1 points entre etudiant (74,5 %) et emploi (72,4 %)</td>
    </tr>
    <tr>
      <td>profil</td>
      <td>zone_residence</td>
      <td>qualitative ordinale</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation négative faible (rho = -0,01)</td>
    </tr>
    <tr>
      <td>profil</td>
      <td>aisance_numerique</td>
      <td>ordinale (Likert)</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation négative faible (rho = -0,02)</td>
    </tr>
    <tr>
      <td>profil</td>
      <td>abonnement</td>
      <td>qualitative nominale</td>
      <td>500</td>
      <td>0</td>
      <td>écart de satisfaction élevée entre groupes</td>
      <td>écart de 2,8 points entre sans abonnement (74,6 %) et avec abonnement (71,8 %)</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>equipement_numerique</td>
      <td>qualitative nominale</td>
      <td>500</td>
      <td>0</td>
      <td>écart de satisfaction élevée entre groupes</td>
      <td>écart de 1,8 point entre les deux équipements (74,3 %) et ordinateur (72,5 %)</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>frequence_utilisation</td>
      <td>qualitative ordinale</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation négative faible (rho = -0,10)</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>nombre_commandes_12_mois</td>
      <td>quantitative discrète</td>
      <td>491</td>
      <td>9</td>
      <td>corrélation de Spearman</td>
      <td>corrélation négative faible (rho = -0,15)</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>duree_session_minutes</td>
      <td>quantitative continue</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive faible (rho = 0,06)</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>nombre_problemes_12_mois</td>
      <td>quantitative discrète</td>
      <td>495</td>
      <td>5</td>
      <td>corrélation de Spearman</td>
      <td>corrélation négative modérée (rho = -0,32)</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>recence_derniere_commande_jours</td>
      <td>quantitative continue (dérivée)</td>
      <td>489</td>
      <td>11</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive faible (rho = 0,10)</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>facilite_utilisation</td>
      <td>ordinale (Likert)</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive faible (rho = 0,28)</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>facilite_navigation</td>
      <td>ordinale (Likert)</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive faible (rho = 0,28)</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>temps_reponse</td>
      <td>ordinale (Likert)</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive faible (rho = 0,23)</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>disponibilite</td>
      <td>ordinale (Likert)</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive modérée (rho = 0,37)</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>design_interface</td>
      <td>ordinale (Likert)</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive faible (rho = 0,20)</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>securite_percue</td>
      <td>ordinale (Likert)</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive modérée (rho = 0,40)</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>accessibilite</td>
      <td>ordinale (Likert)</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive faible (rho = 0,26)</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>fiabilite</td>
      <td>ordinale (Likert)</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive modérée (rho = 0,38)</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>qualite_service</td>
      <td>ordinale (Likert)</td>
      <td>500</td>
      <td>0</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive modérée (rho = 0,49)</td>
    </tr>
    <tr>
      <td>assistance</td>
      <td>note_assistance</td>
      <td>ordinale (Likert)</td>
      <td>199</td>
      <td>301</td>
      <td>corrélation de Spearman</td>
      <td>corrélation positive modérée (rho = 0,43)</td>
    </tr>
    <tr>
      <td>assistance</td>
      <td>a_note_assistance</td>
      <td>qualitative nominale binaire (dérivée)</td>
      <td>500</td>
      <td>0</td>
      <td>écart de satisfaction élevée entre groupes</td>
      <td>écart de 5,2 points entre note du service client non renseignée (75,1 %) et note du service client renseignée (69,8 %)</td>
    </tr>
  </tbody>
</table>




![png](04_analyse_descriptive_files/04_analyse_descriptive_83_0.png)



### 12.3 Tester si l'association de chaque variable candidate avec la satisfaction globale se distingue du hasard

Les mesures du tableau récapitulatif décrivent des associations **observées** dans l'échantillon. Elles ne disent pas si elles pourraient n'être qu'un effet du hasard du tirage des répondants. Cette section ajoute, pour chaque variable candidate, un test sur les mêmes observations et avec la même mesure :

| Mesure de la relation | Test | Question posée |
|---|---|---|
| Corrélation de Spearman | Test de Spearman (bilatéral) | Une corrélation aussi éloignée de 0 pourrait-elle apparaître par hasard si la variable et la satisfaction globale étaient sans lien ? |
| Plus grand écart de part de satisfaction élevée entre groupes | Test du khi-deux d'indépendance (sans correction de continuité), entre les groupes d'au moins 30 observations (`EFFECTIF_MINIMAL_COMPARAISON_GROUPES`) et le niveau de satisfaction : élevée à partir de 4 (`SEUIL_SATISFACTION`) | Des parts de satisfaction élevée aussi différentes d'un groupe à l'autre pourraient-elles apparaître par hasard ? |

Chaque test donne une **p-value** : la probabilité d'observer une association au moins aussi marquée si la variable et la satisfaction globale étaient sans lien. Comme toutes les variables candidates sont testées ensemble, quelques p-values basses apparaissent par hasard : elles sont donc **corrigées** par la méthode de Benjamini-Hochberg (contrôle du taux de fausses découvertes). Une association est dite **distincte du hasard** quand sa p-value corrigée est inférieure à 0,05 (`SEUIL_PROBABILITE_TEST`, `config.py`), et **non distinguée du hasard** sinon.

Quatre précautions de lecture :

- « non distinguée du hasard » ne veut pas dire « sans association » : avec peu d'observations, une association réelle peut ne pas se voir ;
- « distincte du hasard » ne veut dire ni « cause » ni « association importante » : la force reste celle de la corrélation ou de l'écart du tableau récapitulatif, et une corrélation faible peut se distinguer du hasard avec 500 observations ;
- les répondants sont des volontaires : les tests portent sur cet échantillon et ne permettent pas de généraliser à tous les utilisateurs d'Amazon ;
- aucune variable n'est retenue ou écartée d'après ces p-values.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Famille de variables</th>
      <th>Variable candidate</th>
      <th>Test utilisé</th>
      <th>Effectif concerné</th>
      <th>Association observée</th>
      <th>p-value</th>
      <th>p-value corrigée (Benjamini-Hochberg)</th>
      <th>Lecture au seuil de 0,05</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>profil</td>
      <td>age</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>aucune tendance (rho = 0,00)</td>
      <td>0,949</td>
      <td>0,949</td>
      <td>Association non distinguée du hasard</td>
    </tr>
    <tr>
      <td>profil</td>
      <td>statut_professionnel</td>
      <td>test du khi-deux</td>
      <td>500</td>
      <td>écart de 2,1 points entre etudiant (74,5 %) et emploi (72,4 %)</td>
      <td>0,903</td>
      <td>0,949</td>
      <td>Association non distinguée du hasard</td>
    </tr>
    <tr>
      <td>profil</td>
      <td>zone_residence</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation négative faible (rho = -0,01)</td>
      <td>0,877</td>
      <td>0,949</td>
      <td>Association non distinguée du hasard</td>
    </tr>
    <tr>
      <td>profil</td>
      <td>aisance_numerique</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation négative faible (rho = -0,02)</td>
      <td>0,638</td>
      <td>0,779</td>
      <td>Association non distinguée du hasard</td>
    </tr>
    <tr>
      <td>profil</td>
      <td>abonnement</td>
      <td>test du khi-deux</td>
      <td>500</td>
      <td>écart de 2,8 points entre sans abonnement (74,6 %) et avec abonnement (71,8 %)</td>
      <td>0,484</td>
      <td>0,626</td>
      <td>Association non distinguée du hasard</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>equipement_numerique</td>
      <td>test du khi-deux</td>
      <td>500</td>
      <td>écart de 1,8 point entre les deux équipements (74,3 %) et ordinateur (72,5 %)</td>
      <td>0,927</td>
      <td>0,949</td>
      <td>Association non distinguée du hasard</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>frequence_utilisation</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation négative faible (rho = -0,10)</td>
      <td>0,019</td>
      <td>0,033</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>nombre_commandes_12_mois</td>
      <td>test de Spearman</td>
      <td>491</td>
      <td>corrélation négative faible (rho = -0,15)</td>
      <td>&lt; 0,001</td>
      <td>0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>duree_session_minutes</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation positive faible (rho = 0,06)</td>
      <td>0,217</td>
      <td>0,298</td>
      <td>Association non distinguée du hasard</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>nombre_problemes_12_mois</td>
      <td>test de Spearman</td>
      <td>495</td>
      <td>corrélation négative modérée (rho = -0,32)</td>
      <td>&lt; 0,001</td>
      <td>&lt; 0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>usage</td>
      <td>recence_derniere_commande_jours</td>
      <td>test de Spearman</td>
      <td>489</td>
      <td>corrélation positive faible (rho = 0,10)</td>
      <td>0,023</td>
      <td>0,036</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>facilite_utilisation</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation positive faible (rho = 0,28)</td>
      <td>&lt; 0,001</td>
      <td>&lt; 0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>facilite_navigation</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation positive faible (rho = 0,28)</td>
      <td>&lt; 0,001</td>
      <td>&lt; 0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>temps_reponse</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation positive faible (rho = 0,23)</td>
      <td>&lt; 0,001</td>
      <td>&lt; 0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>disponibilite</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation positive modérée (rho = 0,37)</td>
      <td>&lt; 0,001</td>
      <td>&lt; 0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>design_interface</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation positive faible (rho = 0,20)</td>
      <td>&lt; 0,001</td>
      <td>&lt; 0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>securite_percue</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation positive modérée (rho = 0,40)</td>
      <td>&lt; 0,001</td>
      <td>&lt; 0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>accessibilite</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation positive faible (rho = 0,26)</td>
      <td>&lt; 0,001</td>
      <td>&lt; 0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>fiabilite</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation positive modérée (rho = 0,38)</td>
      <td>&lt; 0,001</td>
      <td>&lt; 0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>évaluations de la grille</td>
      <td>qualite_service</td>
      <td>test de Spearman</td>
      <td>500</td>
      <td>corrélation positive modérée (rho = 0,49)</td>
      <td>&lt; 0,001</td>
      <td>&lt; 0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>assistance</td>
      <td>note_assistance</td>
      <td>test de Spearman</td>
      <td>199</td>
      <td>corrélation positive modérée (rho = 0,43)</td>
      <td>&lt; 0,001</td>
      <td>&lt; 0,001</td>
      <td>Association distincte du hasard</td>
    </tr>
    <tr>
      <td>assistance</td>
      <td>a_note_assistance</td>
      <td>test du khi-deux</td>
      <td>500</td>
      <td>écart de 5,2 points entre note du service client non renseignée (75,1 %) et note du service client renseignée (69,8 %)</td>
      <td>0,197</td>
      <td>0,289</td>
      <td>Association non distinguée du hasard</td>
    </tr>
  </tbody>
</table>



**14 variables sur 22 testées** ont une association distincte du hasard (p-value corrigée inférieure à 0,05).


**Résultat.** 14 des 22 variables candidates ont une association distincte du hasard : les neuf critères de la grille d'évaluation, la note du service client (`note_assistance`), le nombre de problèmes des 12 derniers mois, le nombre de commandes des 12 derniers mois, la fréquence d'utilisation et la récence de la dernière commande. Les huit autres ne se distinguent pas du hasard : les cinq variables de profil (âge, statut professionnel, zone de résidence, aisance numérique, abonnement), l'équipement numérique, la durée de session et la présence d'une note du service client (`a_note_assistance`).

Toutes les associations distinctes du hasard sont faibles à modérées (corrélation de Spearman de 0,10 à 0,49 en valeur absolue). Celles de la fréquence d'utilisation et de la récence de la dernière commande passent le seuil de justesse (p-values corrigées de 0,033 et 0,036) : elles sont à lire avec prudence. Ce test confirme que les neuf critères de la grille et la note du service client sont liés à la satisfaction globale, ce que la modélisation exploite ; il ne remplace ni la validation croisée ni le jeu de test pour juger de l'apport des variables à la prédiction.

## 13. Synthétiser les principaux constats

Ces phrases sont **écrites à partir des résultats calculés ci-dessus** : si les données changent, elles changent aussi.


- **Variables numériques.** La variable la plus asymétrique est la durée d'une session (asymétrie 12,2) : médiane 10,0, moyenne 16,3, maximum 480. Quelques valeurs élevées tirent la moyenne au-dessus de la médiane.
- **Satisfaction globale.** Sur 500 observations, 73,0 % donnent une satisfaction élevée (note de 4 à 5) et 27,0 % une satisfaction faible à modérée (note de 1 à 3). Les deux notes les moins fréquentes sont la note 1 (23 observations) et la note 2 (31 observations) : ensemble, 10,8 % des observations.
- **Satisfaction globale et critères.** La corrélation de Spearman entre la satisfaction globale et la moyenne des neuf critères est de 0,50 (assez forte, positive), sur 500 observations : plus la moyenne des critères est élevée, plus la satisfaction globale tend à l'être. C'est une association observée, pas une cause, et la qualification repose sur des seuils indicatifs.
- **Critères entre eux.** Entre les critères, les corrélations de Spearman calculables (36 paires) vont de 0,22 (entre l'accessibilité et la qualité du service rendu) à 0,41 (entre la disponibilité et la fiabilité) ; elles sont toutes positives. La plus forte est qualifiée de « modérée ». Aucune n'atteint 0,7 : aucun couple de critères n'est quasi redondant.
- **Satisfaction selon le profil.** Parmi les groupes d'au moins 30 observations, l'écart de satisfaction élevée le plus marqué s'observe selon l'aisance numérique : 86,0 % pour la note 3 (43 observations) contre 71,3 % pour la note 4 (202 observations), soit 14,8 points d'écart. C'est une association observée dans cet échantillon, pas une cause.
- **Satisfaction selon l'usage.** Parmi les groupes d'au moins 30 observations, l'écart de satisfaction élevée le plus marqué s'observe selon la fréquence d'utilisation : 80,0 % pour mensuelle (130 observations) contre 63,5 % pour quotidienne (63 observations), soit 16,5 points d'écart. C'est une association observée dans cet échantillon, pas une cause. Le nombre de commandes, le nombre de problèmes et la durée d'une session n'ont pas de tranches : leur lien avec la satisfaction globale est mesuré à part, par la corrélation de Spearman.
- **Récence de la dernière commande.** Sur 489 observations avec une récence calculable, la dernière commande date de 21 jours en médiane avant la soumission du questionnaire (moitié centrale de 5 jours à 63 jours, maximum 682 jours) ; 67 récences dépassent 150 jours (valeurs extrêmes au sens de Q3 + 1,5 fois l'écart interquartile), signalées et conservées ; 11 observations sans récence calculable (une des deux dates manque). La corrélation de Spearman entre la satisfaction globale et la récence de la dernière commande est de 0,10 (faible, positive), sur 489 observations : plus la dernière commande est ancienne, plus la satisfaction globale tend à être élevée. C'est une association observée, pas une cause, et la qualification repose sur des seuils indicatifs.
- **Service client.** 39,8 % des observations contiennent une note du service client (199 sur 500). Parmi les observations qui contiennent cette note, 54,8 % donnent une satisfaction élevée (note de 4 à 5) et 45,2 % une satisfaction faible à modérée (note de 1 à 3) ; la médiane est de 4 et le mode de 4. La question est facultative : une note non renseignée n'est pas comptée comme une mauvaise note.
- **Satisfaction selon la note du service client renseignée ou non.** La satisfaction globale élevée concerne 69,8 % des observations avec une note du service client renseignée (199 observations) contre 75,1 % des observations sans cette note (301 observations), soit 5,2 points d'écart ; la médiane de la satisfaction globale est de 4 avec la note et de 4 sans la note. C'est une association observée dans cet échantillon, pas une cause : les répondants qui ont noté le service client ont pu rencontrer un problème particulier.
- **Intention de réutilisation.** Sur 500 observations avec une note d'intention de réutilisation valide, 78,8 % donnent une intention de réutilisation élevée (note de 4 à 5) et 21,2 % une intention de réutilisation faible à modérée (note de 1 à 3) ; la médiane est de 4 et le mode de 5.
- **Satisfaction selon l'intention de réutilisation.** Parmi les groupes d'au moins 30 observations, l'écart de satisfaction élevée le plus marqué s'observe selon la note de l'intention de réutilisation : 94,1 % pour une intention de 5 (219 observations) contre 38,3 % pour une intention de 3 (60 observations), soit 55,7 points d'écart. C'est une association observée dans cet échantillon, pas une cause. L'intention est mesurée en même temps que la satisfaction globale : elle n'en est pas une cause prouvée.
- **Satisfaction globale et intention de réutilisation.** La corrélation de Spearman entre la satisfaction globale et l'intention de réutilisation est de 0,63 (assez forte, positive), sur 500 observations : plus l'intention de réutilisation est élevée, plus la satisfaction globale tend à l'être. C'est une association observée, pas une cause, et la qualification repose sur des seuils indicatifs.
- **Commentaires libres.** 64,2 % des observations contiennent au moins un commentaire (321 sur 500). Pour les points forts (215 commentaires), le thème le plus repéré est « Livraison et réception des commandes » (60 commentaires, 27,9 %) ; 7,4 % de ces commentaires n'ont aucun thème repéré. Pour les points faibles (167 commentaires), le thème le plus repéré est « Livraison et réception des commandes » (38 commentaires, 22,8 %) ; 23,4 % de ces commentaires n'ont aucun thème repéré. Selon l'écart entre leurs parts dans les points forts et dans les points faibles (au moins 10 points), les 12 thèmes se répartissent ainsi : 1 davantage cité comme point fort, 3 davantage cités comme points faibles et 8 cités dans les deux à parts comparables. Un thème repéré par un mot-clé n'est pas forcément le sujet principal du commentaire.
- **Satisfaction selon les thèmes des commentaires.** Parmi les groupes d'au moins 30 observations, l'écart de satisfaction élevée le plus marqué s'observe selon le thème Qualité des produits et fiabilité des vendeurs (points faibles) : 59,6 % pour les commentaires où il ne l'est pas (136 observations) contre 29,0 % pour les commentaires où le thème est repéré (31 observations), soit 30,5 points d'écart. C'est une association observée dans cet échantillon, pas une cause. La comparaison ne porte que sur les répondants qui ont écrit un commentaire dans la colonne concernée, et un thème non repéré ne veut pas dire que le répondant ne l'a pas vécu.
- **Relation des variables candidates avec la satisfaction globale.** Sur les 18 variables mesurées par une corrélation de Spearman (18 calculables), la plus forte en valeur absolue concerne la qualité du service rendu (0,49, modérée, positive) ; répartition par force : faible 12, modérée 6, assez forte 0, forte 0. Parmi les 4 variables mesurées par un écart entre groupes, le plus marqué s'observe selon la présence d'une note du service client : 75,1 % de satisfaction élevée pour le groupe « note du service client non renseignée » contre 69,8 % pour le groupe « note du service client renseignée », soit 5,2 points d'écart. Ces associations décrivent l'échantillon : ce ne sont pas des causes, les seuils de force sont indicatifs, et aucune variable n'est retenue ni écartée d'après un coefficient seul.


    Prochaine étape : le notebook 05 'préparation ML' répartit les observations en jeux d’apprentissage et de test,
    puis prépare les données pour l’entraînement et l’évaluation des modèles.

