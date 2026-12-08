<!-- Export de 05_preparation_ml.ipynb sans le code. Empreinte du notebook : 38489d095466c2ec. -->
# 05 – Préparation des données pour le machine learning

**Service étudié :** Amazon France (site amazon.fr et application). **Projet :** prédire et expliquer la satisfaction des utilisateurs.

## Objectif de ce notebook

Ce notebook fait suite à l'analyse descriptive. Il prépare les données **nettoyées** pour entraîner et évaluer des modèles : fixer les choix, séparer les données d'apprentissage et de test, sélectionner les indicateurs de thèmes, puis transformer les variables. Aucun modèle n'est entraîné ici.

| Section | Contenu |
|:---:|---|
| 1 | Présenter les choix de préparation et les modèles candidats |
| 2 | Construire les variables dérivées |
| 3 | Séparer les données en jeux d'apprentissage et de test |
| 4 | Sélectionner les indicateurs de thèmes des commentaires |
| 5 | Préparer les variables |
| 6 | Vérifier les données préparées |

    500 observations nettoyées à préparer.


## 1. Présenter les choix de préparation et les modèles candidats

### 1.1 Fixer les choix de préparation

Sauf mention contraire, les constats portent sur les 500 lignes de données.

| Choix retenu | Justification et constats |
|---|---|
| **Variable cible** : la note de satisfaction globale, de 1 à 5, traitée comme une note ordonnée. | Cinq niveaux ordonnés ; les notes 1 et 2 sont peu représentées (23 et 31 observations sur 500). |
| **Variable cible complémentaire** : satisfaction élevée (note supérieure ou égale à 4) ou faible à modérée (`SEUIL_SATISFACTION` = 4). | Les classes sont déséquilibrées : 365 observations (73,0 %) pour la satisfaction élevée et 135 (27,0 %) pour l'autre classe. |
| **Colonnes exclues des variables explicatives** : `satisfaction_globale`, `horodateur`, `intention_reutilisation`. | `satisfaction_globale` est la variable à prédire ; `horodateur` indique le moment de la soumission ; `intention_reutilisation`, renseignée dans le même questionnaire, est étroitement associée à la satisfaction globale (corrélation de Spearman : 0,63) et fournirait au modèle une information très proche de la cible. |
| **Commentaires** : seuls des indicateurs de thèmes sont retenus, pas le texte brut. | Les commentaires sont facultatifs (321 observations sur 500 en comportent au moins un). Les indicateurs sont plus synthétiques et interprétables que le texte brut, dont l'exploitation serait peu adaptée à cet effectif. |
| **Trois scénarios emboîtés** : A (11 variables), B (22 variables) et C (33 variables), détaillés dans le tableau après celui-ci. | Cette progression mesure l'apport des évaluations du service étudié (B) puis des commentaires (C). **A** ne constitue pas un véritable scénario d'anticipation : toutes les informations proviennent du même questionnaire, et les questions sur les usages sont posées après celle sur la satisfaction globale. |
| **Indicateurs de thèmes** : les douze thèmes de l'analyse descriptive, identifiés par mots-clés, donnent chacun deux indicateurs (présence dans les « points forts », présence dans les « points faibles »). Seuls ceux présents dans au moins 10 observations sur 350 sont retenus, sélection répétée dans chaque pli de validation croisée. | Un indicateur rare donne peu d'exemples au modèle. La sélection se fait uniquement sur les données d'ajustement de chaque pli, sans utiliser les données réservées à la validation. |
| **Encodage** : one-hot pour les variables nominales ; encodage ordinal **et** one-hot pour `zone_residence` et `frequence_utilisation`. | Les niveaux de ces deux variables sont ordonnés, sans garantie d'écarts égaux : la modélisation comparera les deux encodages. |
| **Valeurs manquantes** : remplacées par la médiane pour le nombre de commandes, le nombre de problèmes et la récence de la dernière commande. | Elles sont peu nombreuses (respectivement 9, 5 et 11) et la médiane est moins sensible aux valeurs extrêmes que la moyenne. |
| **Note du service client** : `note_assistance` contient la note ou prend la valeur 0 en l'absence de note ; `a_note_assistance` vaut 1 si la note est renseignée, 0 sinon. | La question est facultative : 301 observations sur 500 n'ont pas de note du service client. L'indicateur évite qu'un modèle linéaire lise l'absence de note comme une note très basse (« Très mauvaise »). |
| **Transformation `log(1 + x)`** : appliquée au nombre de commandes, à la durée des sessions, au nombre de problèmes et à la récence. Les valeurs extrêmes sont conservées. | Ces distributions sont très asymétriques dans le jeu d'apprentissage (asymétries avant transformation : 5,5 ; 13,4 ; 2,5 ; 2,7). La transformation réduit l'asymétrie et comprime les grandes valeurs, sans supprimer les valeurs extrêmes jugées plausibles. |
| **Mise à l'échelle Min-Max**, entre 0 et 1. | Les variables ont des unités et des amplitudes différentes (années, minutes, jours, notes de 1 à 5) : la mise à l'échelle les ramène sur une plage commune, ce qui convient aux modèles avec pénalisation (Ridge, logistique), sensibles à l'échelle. |
| **Aucun regroupement de réponses**, pas de tranches d'âge, aucune réduction de dimension. | Chaque modalité du statut, de la zone, de l'abonnement, de l'appareil et de la fréquence d'utilisation a été choisie au moins 63 fois : regrouper n'est pas justifié, et garder les variables séparées facilite l'interprétation. |
| **Critères principaux de comparaison** : erreur absolue moyenne (MAE) pour la note de satisfaction globale ; exactitude équilibrée pour les configurations de classification candidates. | La MAE mesure l'écart moyen entre notes prédites et réelles, en points sur l'échelle de 1 à 5. L'exactitude équilibrée évite de favoriser la classe majoritaire : prédire toujours « satisfaction élevée » donnerait 73,0 % d'exactitude classique, mais 50 % d'exactitude équilibrée. |
| **Critères complémentaires** : RMSE pour la note ; précision, rappel et F1 pour les erreurs de classification, aussi calculés pour le niveau de satisfaction déduit de la note prédite. | La RMSE pénalise davantage les erreurs importantes que la MAE. La précision, le rappel et le F1 évaluent mieux la détection de la classe « faible à modérée », minoritaire. |

| Scénario | Variables | Contenu |
|:---:|:---:|---|
| **A** | 11 | 5 caractéristiques du répondant (âge, statut professionnel, zone de résidence, aisance numérique, abonnement Amazon Prime) et 6 variables sur son usage d'Amazon (appareil le plus utilisé, fréquence d'utilisation, nombre de commandes sur 12 mois, nombre de commandes ayant posé un problème sur 12 mois, durée d'une visite, récence de la dernière commande). |
| **B** | 22 | Les 11 variables de A, plus les 9 notes de la grille d'évaluation, la note du service client (`note_assistance`, question facultative posée à ceux qui ont déjà contacté le service client) et le recours ou non au service client (`a_note_assistance`, « oui » quand cette note est renseignée). |
| **C** | 33 | Les 22 variables de B, plus 11 indicateurs de thèmes des commentaires gardés parmi les 24 candidats (indicateurs présents dans au moins 10 des 350 observations d'apprentissage ; sélection refaite à chaque entraînement). |

Tout ce qui s'apprend sur les données (médianes, minimums et maximums, indicateurs de thèmes gardés) est appris sur le **jeu d'apprentissage seul** (pendant la validation croisée, sur la partie d'apprentissage de chaque pli). Après le découpage, le jeu de test ne sert qu'à la fin. L'analyse descriptive a toutefois porté sur les 500 observations, avant le découpage, et a orienté certains choix de préparation : le jeu de test n'est pas entièrement indépendant de ces choix exploratoires.

### 1.2 Présenter les modèles candidats

Cinq éléments ont guidé le choix des modèles à comparer : un effectif d'apprentissage restreint (350 observations, soit 70 % des 500), une faible représentation des notes de satisfaction globale 1 et 2, le caractère ordinal de la satisfaction globale, des critères d'évaluation corrélés entre eux (corrélations de Spearman de 0,22 à 0,41) et le besoin de modèles dont les prédictions s'interprètent. Le notebook 06 compare ces modèles sur les différents scénarios et vérifie leur généralisation avant de décider lesquels conserver.

| Cible de prédiction | Modèle | Justification | Limites du modèle |
|---|---|---|---|
| **Note de satisfaction globale (1 à 5)** | **Modèle de référence : prédiction systématique de la médiane** | **Un modèle n'est utile que s'il fait mieux.** | **N'explique rien.** |
| Note de satisfaction globale (1 à 5) | Régression Ridge | Modèle linéaire simple, adapté aux critères corrélés grâce à la régularisation, qui stabilise les coefficients. | Suppose des écarts équivalents entre deux notes successives ; identifie difficilement l'effet propre de critères corrélés. |
| Note de satisfaction globale (1 à 5) | Régression logistique ordinale (`LogisticAT`, bibliothèque `mord`) | Prend en compte l'ordre des notes sans supposer d'écarts égaux entre deux notes successives. | Suppose que l'effet d'un critère reste constant quelle que soit la note considérée ; distingue difficilement les effets de critères corrélés. |
| Note de satisfaction globale (1 à 5) | Forêt aléatoire peu profonde | Détecte des relations non linéaires et des interactions entre variables. | Les importances des variables donnent une vision globale, mais n'expliquent pas une prédiction individuelle : une méthode complémentaire comme SHAP est nécessaire. |
| **Satisfaction élevée ou non** | **Modèle de référence : prédiction systématique de la classe majoritaire** | **Un modèle n'est utile que s'il fait mieux.** | **N'explique rien.** |
| Satisfaction élevée ou non | Régression logistique pondérée | Modèle linéaire simple, adapté à une classification en deux classes ; la pondération limite le risque de négliger la classe « faible à modérée ». | Ne capte pas seule les effets non linéaires ni les interactions entre variables. |
| Satisfaction élevée ou non | Forêt aléatoire peu profonde et pondérée | Détecte les effets non linéaires et les interactions, en tenant compte du déséquilibre entre les classes grâce à la pondération. | Même limite d'interprétation que la forêt de la note : SHAP est nécessaire pour les prédictions individuelles. |

| Modèle écarté | Justification |
|---|---|
| Plus proches voisins (kNN) | Repose sur des distances entre observations, influencées par les variables peu pertinentes ; avec peu de données, les plus proches voisins ne sont pas forcément très similaires. Peu interprétable. |
| Classification à cinq classes | Ne modélise pas l'ordre des notes de satisfaction globale ; les notes 1 et 2 sont trop rares. |
| Arbre de décision seul | Instable sur un petit échantillon : de faibles variations des données peuvent modifier fortement sa structure. La forêt aléatoire limite cette instabilité en combinant plusieurs arbres. |
| Régression linéaire sans pénalisation | Coefficients potentiellement moins stables quand plusieurs variables sont corrélées ; la régularisation de Ridge limite ce problème. |
| Lasso | Avec des variables corrélées, privilégie certaines variables au détriment des autres : la sélection varie selon l'échantillon. |
| SVM, boosting, réseaux de neurones | Nombreux réglages pour peu de données, risque de surapprentissage avec un effectif limité, interprétation moins directe. |

## 2. Construire les variables dérivées


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable</th>
      <th>Règle de construction</th>
      <th>Résultat sur les 500 observations</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>satisfaction_elevee</td>
      <td>1 si la note de satisfaction globale vaut au moins 4 (élevée), 0 sinon (faible à modérée).</td>
      <td>élevée : 365 (73,0 %) ; faible à modérée : 135 (27,0 %)</td>
    </tr>
    <tr>
      <td>a_note_assistance</td>
      <td>1 si la note du service client est renseignée et valide, 0 sinon.</td>
      <td>1 : 199 ; 0 : 301</td>
    </tr>
    <tr>
      <td>recence_derniere_commande_jours</td>
      <td>Nombre de jours entre la date de participation au questionnaire et la date de la dernière commande.</td>
      <td>489 valeurs, de 0 à 682 jours (médiane : 21) ; 11 manquantes</td>
    </tr>
    <tr>
      <td>point_fort_&lt;thème&gt; et point_faible_&lt;thème&gt;</td>
      <td>1 si le thème est repéré dans le commentaire correspondant (points forts ou points faibles), 0 sinon, y compris en l'absence de commentaire.</td>
      <td>Nous avons 24 indicateurs de thème ; seuls les indicateurs assez fréquents seront retenus pour la préparation ML.</td>
    </tr>
  </tbody>
</table>


## 3. Séparer les données en jeux d'apprentissage et de test

| Choix | Détail |
|---|---|
| **Répartition** | 70 % pour l'apprentissage (350 observations) et 30 % pour le test (150 observations). Une répartition 80/20 aurait limité le test à 100 observations, dont environ cinq avec une note de satisfaction globale de 1. |
| **Validation** | Aucun jeu de validation distinct : les modèles sont comparés par validation croisée répétée sur les 350 observations d'apprentissage (nombre de plis et de répétitions déterminés dans le notebook 06). |
| **Stratification** | Le découpage est stratifié sur la note de satisfaction globale : chaque note garde presque la même part en apprentissage et en test, notes rares comprises. |
| **Graine** | `GRAINE_DECOUPAGE` = 42, choisie pour la reproductibilité du découpage ; elle n'a pas de signification statistique particulière. |


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Note de satisfaction globale</th>
      <th>Effectif en apprentissage</th>
      <th>Part en apprentissage</th>
      <th>Effectif en test</th>
      <th>Part en test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>16</td>
      <td>4,6 %</td>
      <td>7</td>
      <td>4,7 %</td>
    </tr>
    <tr>
      <td>2</td>
      <td>21</td>
      <td>6,0 %</td>
      <td>10</td>
      <td>6,7 %</td>
    </tr>
    <tr>
      <td>3</td>
      <td>57</td>
      <td>16,3 %</td>
      <td>24</td>
      <td>16,0 %</td>
    </tr>
    <tr>
      <td>4</td>
      <td>113</td>
      <td>32,3 %</td>
      <td>48</td>
      <td>32,0 %</td>
    </tr>
    <tr>
      <td>5</td>
      <td>143</td>
      <td>40,9 %</td>
      <td>61</td>
      <td>40,7 %</td>
    </tr>
  </tbody>
</table>


    Apprentissage : 350 observations, dont 256 à satisfaction élevée (73,1 %).
    Test : 150 observations, dont 109 à satisfaction élevée (72,7 %).
    Note de satisfaction globale en apprentissage : médiane 4, note la plus fréquente 5.


## 4. Sélectionner les indicateurs de thèmes des commentaires

Les douze thèmes de l'analyse descriptive donnent 24 indicateurs candidats : un pour les commentaires « points forts » et un pour les commentaires « points faibles » de chaque thème. Un indicateur est gardé s'il est présent dans au moins 10 observations sur 350.

| Situation | Indicateurs choisis sur | Sélection appliquée à |
|---|---|---|
| Chaque pli de la validation croisée | la partie d'apprentissage du pli | la partie de validation du pli |
| Modèle final | les 350 observations d'apprentissage | le jeu de test |

Le tableau suivant montre ce que la règle donne sur les 350 observations d'apprentissage.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Thème</th>
      <th>Effectif en points forts</th>
      <th>Point fort gardé</th>
      <th>Effectif en points faibles</th>
      <th>Point faible gardé</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Livraison et réception des commandes</td>
      <td>40</td>
      <td>oui</td>
      <td>22</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Qualité du service client</td>
      <td>24</td>
      <td>oui</td>
      <td>17</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Qualité des produits et fiabilité des vendeurs</td>
      <td>0</td>
      <td>non</td>
      <td>21</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Variété et disponibilité des produits</td>
      <td>32</td>
      <td>oui</td>
      <td>2</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Recherche et accès aux produits</td>
      <td>1</td>
      <td>non</td>
      <td>4</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Qualité des avis clients</td>
      <td>5</td>
      <td>non</td>
      <td>5</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Prix, promotions et frais</td>
      <td>21</td>
      <td>oui</td>
      <td>16</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Abonnement Prime et services associés</td>
      <td>12</td>
      <td>oui</td>
      <td>7</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Utilisation du site et de l'application</td>
      <td>23</td>
      <td>oui</td>
      <td>9</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Publicités et sollicitations commerciales</td>
      <td>0</td>
      <td>non</td>
      <td>12</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Confiance et sécurité des achats</td>
      <td>9</td>
      <td>non</td>
      <td>3</td>
      <td>non</td>
    </tr>
    <tr>
      <td>Impact environnemental et social d'Amazon</td>
      <td>0</td>
      <td>non</td>
      <td>6</td>
      <td>non</td>
    </tr>
  </tbody>
</table>


    Effectifs comptés sur les 350 observations d'apprentissage.
    11 indicateurs gardés sur 24.
    Après cette sélection, le scénario C compte 33 variables
    (11 variables du scénario A + 11 variables ajoutées par le scénario B + 11 indicateurs retenus sur 24).


**Limites de la sélection des indicateurs de thèmes**

| Limite | Conséquence |
|---|---|
| La grille de thèmes et les mots-clés ont été établis après lecture de tous les commentaires du jeu de données, y compris ceux du jeu de test. | La sélection par pli ne corrige pas cette limite : les résultats du scénario C peuvent être légèrement favorisés. Les scénarios A et B ne sont pas concernés. |
| Le scénario C ne mesure que les thèmes repérés par mots-clés. | Il ne reflète pas tout ce que disent les commentaires. |

### 5.1 Compléter les valeurs manquantes

| Variable | Règle de remplacement | Raison |
|---|---|---|
| `nombre_commandes_12_mois`, `nombre_problemes_12_mois`, `recence_derniere_commande_jours` | Médiane du jeu d'apprentissage | La médiane est moins sensible aux valeurs extrêmes que la moyenne. La même médiane sert pour le jeu de test : aucune médiane n'est recalculée sur lui. |
| `note_assistance` non renseignée | 0 | Valeur hors de l'échelle de 1 à 5 : elle marque l'absence de note, et `a_note_assistance` évite qu'elle soit lue comme une note très basse. |


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable</th>
      <th>Effectif manquant en apprentissage</th>
      <th>Effectif manquant en test</th>
      <th>Valeur de remplacement</th>
      <th>Effectif manquant après préparation (les deux jeux)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>nombre_commandes_12_mois</td>
      <td>3</td>
      <td>6</td>
      <td>7</td>
      <td>0</td>
    </tr>
    <tr>
      <td>nombre_problemes_12_mois</td>
      <td>1</td>
      <td>4</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <td>recence_derniere_commande_jours</td>
      <td>4</td>
      <td>7</td>
      <td>21</td>
      <td>0</td>
    </tr>
    <tr>
      <td>note_assistance</td>
      <td>211</td>
      <td>90</td>
      <td>0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>


### 5.2 Encoder les variables qualitatives

| Variables | Encodage préparé | Raison |
|---|---|---|
| `statut_professionnel`, `abonnement`, `equipement_numerique` | One-hot seulement | Leurs modalités n'ont pas d'ordre naturel : leur donner un nombre reviendrait à inventer un ordre. |
| `zone_residence`, `frequence_utilisation` | Ordinal **et** one-hot | Leurs modalités sont ordonnées, mais rien ne garantit que l'écart est le même entre deux niveaux successifs : aucun des deux encodages n'est sûr d'être le meilleur. |

| Encodage | Avantage | Inconvénient |
|---|---|---|
| Ordinal | Respecte l'ordre et ajoute peu de colonnes, ce qui compte avec 350 observations d'apprentissage | Impose des écarts égaux |
| One-hot | N'impose ni écarts égaux ni ordre | Ajoute des colonnes (3 pour `zone_residence`, 4 pour `frequence_utilisation`, au lieu d'une chacune) |

Le choix se fera à la modélisation, en comparant les deux sur le jeu d'apprentissage.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable</th>
      <th>Encodage</th>
      <th>Colonnes obtenues</th>
      <th>Valeurs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>statut_professionnel</td>
      <td>one-hot</td>
      <td>statut_professionnel_etudiant, statut_professionnel_emploi, statut_professionnel_sans_emploi_autre</td>
      <td>0 ou 1 dans chaque colonne</td>
    </tr>
    <tr>
      <td>abonnement</td>
      <td>one-hot</td>
      <td>abonnement_avec_abonnement</td>
      <td>1 : avec Prime ; 0 : sans Prime</td>
    </tr>
    <tr>
      <td>equipement_numerique</td>
      <td>one-hot</td>
      <td>equipement_numerique_smartphone, equipement_numerique_ordinateur, equipement_numerique_les_deux</td>
      <td>0 ou 1 dans chaque colonne</td>
    </tr>
    <tr>
      <td>zone_residence</td>
      <td>ordinal</td>
      <td>zone_residence</td>
      <td>rural = 0 ; ville_moyenne = 0,5 ; grande_ville = 1</td>
    </tr>
    <tr>
      <td>zone_residence</td>
      <td>one-hot</td>
      <td>zone_residence_rural, zone_residence_ville_moyenne, zone_residence_grande_ville</td>
      <td>0 ou 1 dans chaque colonne</td>
    </tr>
    <tr>
      <td>frequence_utilisation</td>
      <td>ordinal</td>
      <td>frequence_utilisation</td>
      <td>occasionnelle = 0 ; mensuelle = 0,33 ; plusieurs_par_mois = 0,67 ; quotidienne = 1</td>
    </tr>
    <tr>
      <td>frequence_utilisation</td>
      <td>one-hot</td>
      <td>frequence_utilisation_occasionnelle, frequence_utilisation_mensuelle, frequence_utilisation_plusieurs_par_mois, frequence_utilisation_quotidienne</td>
      <td>0 ou 1 dans chaque colonne</td>
    </tr>
  </tbody>
</table>


### 5.3 Réduire l'asymétrie des variables quantitatives

| Point | Choix |
|---|---|
| Variables transformées par `log(1 + x)` | Le nombre de commandes, la durée des sessions, le nombre de problèmes et la récence de la dernière commande. |
| Pourquoi | Chacune a surtout des valeurs petites et quelques valeurs très grandes : en apprentissage, la durée d'une session a pour médiane 10 minutes et pour maximum 480. Ces valeurs très grandes sont plausibles et conservées, mais elles pèsent fortement dans les modèles linéaires (Ridge, régressions logistiques) et écrasent les autres valeurs lors de la mise à l'échelle qui suit. |
| Effet du logarithme | Il rapproche les grandes valeurs sans les supprimer. Le « + 1 » permet de garder les valeurs égales à 0, pour lesquelles le logarithme n'existe pas. |
| Variables non transformées | L'âge, moins étiré (asymétrie de 1,0), et les notes de 1 à 5, qui sont bornées. |


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable</th>
      <th>Asymétrie avant log(1 + x)</th>
      <th>Asymétrie après log(1 + x)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>nombre_commandes_12_mois</td>
      <td>5,55</td>
      <td>0,02</td>
    </tr>
    <tr>
      <td>duree_session_minutes</td>
      <td>13,38</td>
      <td>0,70</td>
    </tr>
    <tr>
      <td>nombre_problemes_12_mois</td>
      <td>2,46</td>
      <td>1,15</td>
    </tr>
    <tr>
      <td>recence_derniere_commande_jours</td>
      <td>2,66</td>
      <td>0,05</td>
    </tr>
  </tbody>
</table>


    Nombre de problèmes en apprentissage : 204 valeurs nulles sur 349.


L'asymétrie du nombre de problèmes baisse mais reste la plus forte : plus de la moitié des valeurs valent 0, et aucune transformation ne sépare des valeurs identiques.


### 5.4 Mettre les variables à l'échelle

La **mise à l'échelle Min-Max** ramène chaque variable entre 0 et 1 : la plus petite valeur devient 0 et la plus grande 1. Le minimum et le maximum sont appris sur le jeu d'apprentissage seul, et le jeu de test est transformé avec ces mêmes bornes. Sans transformation préalable, les valeurs très grandes écraseraient les autres : la médiane de la durée des sessions serait ramenée à 0,02, contre 0,26 après `log(1 + x)`.

| Variables | Traitement |
|---|---|
| Nombre de commandes, durée des sessions, nombre de problèmes, récence | `log(1 + x)` puis Min-Max ; le minimum et le maximum sont ceux des valeurs après le logarithme |
| `age` | Min-Max seulement |
| Aisance numérique et neuf critères (1 à 5) | Min-Max (ramenés entre 0 et 1) |
| Note du service client | Min-Max : elle va de 0 (non renseignée) à 1, les notes 1 à 5 devenant 0,2 à 1 |
| `a_note_assistance` et indicateurs de thèmes gardés | Inchangés (déjà en 0 ou 1) |

Le tableau suivant donne l'étendue de l'âge et des quatre variables transformées par le logarithme, avant et après préparation.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable</th>
      <th>Valeurs en apprentissage</th>
      <th>Valeurs en test</th>
      <th>Après préparation, en apprentissage</th>
      <th>Après préparation, en test</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>age</td>
      <td>18 à 85</td>
      <td>18 à 82</td>
      <td>0,00 à 1,00</td>
      <td>0,00 à 0,96</td>
    </tr>
    <tr>
      <td>nombre_commandes_12_mois</td>
      <td>0 à 220</td>
      <td>0 à 180</td>
      <td>0,00 à 1,00</td>
      <td>0,00 à 0,96</td>
    </tr>
    <tr>
      <td>duree_session_minutes</td>
      <td>2 à 480</td>
      <td>2 à 240</td>
      <td>0,00 à 1,00</td>
      <td>0,00 à 0,86</td>
    </tr>
    <tr>
      <td>nombre_problemes_12_mois</td>
      <td>0 à 12</td>
      <td>0 à 12</td>
      <td>0,00 à 1,00</td>
      <td>0,00 à 1,00</td>
    </tr>
    <tr>
      <td>recence_derniere_commande_jours</td>
      <td>0 à 682</td>
      <td>0 à 652</td>
      <td>0,00 à 1,00</td>
      <td>0,00 à 0,99</td>
    </tr>
  </tbody>
</table>


## 6. Vérifier les données préparées

Cette section permet de contrôler les trois scénarios avec les deux encodages des variables ordinales.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Scénario</th>
      <th>Encodage des variables ordinales</th>
      <th>Variables du scénario</th>
      <th>Colonnes après encodage</th>
      <th>Effectif en apprentissage</th>
      <th>Effectif en test</th>
      <th>Valeurs manquantes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>A</td>
      <td>ordinal</td>
      <td>11</td>
      <td>15</td>
      <td>350</td>
      <td>150</td>
      <td>0</td>
    </tr>
    <tr>
      <td>A</td>
      <td>one-hot</td>
      <td>11</td>
      <td>20</td>
      <td>350</td>
      <td>150</td>
      <td>0</td>
    </tr>
    <tr>
      <td>B</td>
      <td>ordinal</td>
      <td>22</td>
      <td>26</td>
      <td>350</td>
      <td>150</td>
      <td>0</td>
    </tr>
    <tr>
      <td>B</td>
      <td>one-hot</td>
      <td>22</td>
      <td>31</td>
      <td>350</td>
      <td>150</td>
      <td>0</td>
    </tr>
    <tr>
      <td>C</td>
      <td>ordinal</td>
      <td>33</td>
      <td>37</td>
      <td>350</td>
      <td>150</td>
      <td>0</td>
    </tr>
    <tr>
      <td>C</td>
      <td>one-hot</td>
      <td>33</td>
      <td>42</td>
      <td>350</td>
      <td>150</td>
      <td>0</td>
    </tr>
  </tbody>
</table>


**Lecture.** Aucune préparation ne laisse de valeur manquante. Dans le cas le plus large (scénario C, encodage one-hot), il y a à peine 8 observations d'apprentissage par colonne : ce rapport justifie de privilégier des modèles dont la complexité est maîtrisée.

    Prochaine étape : le notebook 06 compare les modèles candidats sur les trois scénarios et vérifie leur généralisation avant de déterminer lesquels peuvent être retenus.

