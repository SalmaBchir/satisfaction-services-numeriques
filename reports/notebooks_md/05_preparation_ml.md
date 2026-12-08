<!-- Export de 05_preparation_ml.ipynb sans le code. Empreinte du notebook : 8020fd5034f8a646. -->
# 05 – Préparation des données pour le machine learning

**Service étudié :** Amazon France (site amazon.fr et application).

**Projet :** prédire et expliquer la satisfaction des utilisateurs.

## Objectif de ce notebook

Ce notebook fait suite à l'analyse descriptive.

Préparer les données **nettoyées** pour entraîner et évaluer des modèles : fixer les choix, séparer les données d'apprentissage et de test, choisir les indicateurs de thèmes puis transformer les variables.

Aucun modèle n'est entraîné ici.

| Section | Contenu |
|:---:|---|
| 1 | Présenter les choix de préparation et les modèles candidats |
| 2 | Construire les variables dérivées |
| 3 | Séparer les données en jeux d'apprentissage et de test |
| 4 | Sélectionner les indicateurs de thèmes des commentaires |
| 5 | Préparer les variables |
| 6 | Vérifier les données préparées |

    500 soumissions nettoyées à préparer.


## 1. Présenter les choix de préparation et les modèles candidats

### 1.1 Fixer les choix de préparation

Sauf mention contraire, les constats portent sur les 500 lignes de données.

| Choix retenu | Constats |
|---|---|
| Variable cible : la note de satisfaction globale, de 1 à 5, traitée comme une note ordonnée. | L'échelle comporte cinq niveaux ordonnés. Les notes 1 et 2 sont peu représentées (respectivement 23 et 31 soumissions sur 500). |
| Variable cible complémentaire : satisfaction élevée >= 4 ou faible à modérée (`SEUIL_SATISFACTION` = 4). | Le seuil regroupe les notes 4 et 5 dans la classe « satisfaction élevée », et les notes 1 à 3 dans la classe « satisfaction faible à modérée ». Les classes sont déséquilibrées : 365 soumissions (73,0 %) pour la satisfaction élevée et 135 (27,0 %) pour l'autre classe. |
| Colonnes exclues des variables explicatives : `satisfaction_globale`, `horodateur`, `intention_reutilisation`. | `satisfaction_globale` est la variable à prédire. `horodateur` indique le moment de la soumission et n'est pas retenu comme caractéristique explicative. `intention_reutilisation` renseignée dans le même questionnaire, est étroitement associée à la satisfaction globale (corrélation de Spearman : 0,63) : son utilisation risquerait de fournir au modèle une information très proche de la cible. |
| Commentaires : le texte brut n'est pas utilisé directement dans les modèles ; seuls des indicateurs de thèmes sont retenus. | Les commentaires sont facultatifs : 321 soumissions sur 500 en comportent au moins un. Les indicateurs thématiques offrent une représentation plus synthétique et interprétable que le texte brut, dont l'exploitation serait peu adaptée à cet effectif. |
| Trois scénarios emboîtés : **A** (11 variables) regroupe le profil et les usages ; **B** (22 variables) ajoute à **A** les neuf critères de la grille d'évaluation, `a_note_assistance` et `note_assistance` ; **C** ajoute à **B** les indicateurs des thèmes de commentaires suffisamment fréquents. | Cette progression permet de mesurer l'apport des évaluations du service étudié et des commentaires à l'estimation de la satisfaction. Le scénario **A** repose sur le profil et les usages, sans intégrer les évaluations du service étudié. Il ne constitue toutefois pas un véritable scénario d'anticipation : toutes les informations proviennent du même questionnaire et les questions sur les usages sont posées après celle sur la satisfaction globale. Le scénario **B** permet d'évaluer l'apport des critères et de la note du service client ; le scénario **C** mesure l'apport supplémentaire des indicateurs de thèmes. |
| Indicateurs de thèmes des commentaires : Lors de l'étape d'analyse descriptive, les commentaires ont été regroupés en **douze thèmes**, identifiés à l'aide de mots-clés. Chaque thème est représenté par deux indicateurs : l'un correspondant à sa présence dans les commentaires « points forts », l'autre à sa présence dans les commentaires « points faibles ». Seuls les indicateurs présents dans au moins 10 soumissions sur 350 sont retenus. La sélection est répétée dans chaque pli de validation croisée. | Un indicateur rare donne peu d'exemples au modèle. Le seuil écarte les indicateurs considérés comme trop rares pour être retenus. La sélection est effectuée uniquement à partir des données d'ajustement de chaque pli, sans utiliser les données réservées à la validation. |
| Encodage one-hot des variables nominales ; encodage ordinal **et** one-hot pour `zone_residence` et `frequence_utilisation`. | Les niveaux de ces deux variables sont ordonnés, sans garantie d'écarts égaux : la modélisation comparera les deux encodages. |
| Valeurs manquantes remplacées par la médiane : nombre de commandes, nombre de problèmes et récence de la dernière commande. | Les valeurs manquantes sont peu nombreuses (respectivement 9, 5 et 11). La médiane est moins sensible aux valeurs extrêmes que la moyenne. |
| La variable `note_assistance` contient la note du service client ou prend la valeur 0 en l'absence de cette note. Une seconde variable `a_note_assistance` indique si cette note a été renseignée : elle vaut 1 si oui, 0 sinon. | La question du service client est facultative : 301 soumissions sur 500 ne comportent pas de note du service client. L'indicateur `a_note_assistance` évite qu'un modèle linéaire interprète l'absence de note comme une note très basse (« Très mauvaise »).|
| La transformation `log(1 + x)` appliquée au nombre de commandes, à la durée des sessions, au nombre de problèmes et à la récence. Les valeurs extrêmes sont conservées. | Les distributions sont très asymétriques dans le jeu d'apprentissage (asymétries avant transformation : 5,5 ; 13,4 ; 2,5 ; 2,7). La transformation réduit cette asymétrie et comprime les grandes valeurs, sans supprimer les valeurs extrêmes jugées plausibles. |
| Mise à l'échelle Min-Max, entre 0 et 1. | Les variables ont des unités et des amplitudes différentes (années, minutes, jours, notes de 1 à 5). Cette mise à l'échelle les ramène sur une plage commune et convient notamment aux modèles avec pénalisation (Ridge, logistique), sensibles à l'échelle des variables. |
| Aucun regroupement de réponses, pas de tranches d'âge, aucune réduction de dimension. | Pour le statut, la zone, l'abonnement, l'appareil et la fréquence d'utilisation, chaque modalité a été choisie au moins 63 fois, ce qui ne justifie pas de regrouper les catégories. Garder les variables séparées facilite l'interprétation des facteurs associés à la satisfaction. |
| Critères principaux de comparaison : erreur absolue moyenne (MAE) pour la prédiction de la note de satisfaction globale ; exactitude équilibrée pour les configurations de classification candidates. | La MAE mesure l'écart moyen entre les notes de satisfaction globale prédites et réelles, en points sur l'échelle de 1 à 5. Pour la classification, l'exactitude équilibrée évite de favoriser la classe majoritaire : prédire systématiquement « satisfaction élevée » donnerait 73,0 % d'exactitude classique, mais seulement 50 % d'exactitude équilibrée. |
| En complément : RMSE pour la prédiction de la note ; précision, rappel et F1 pour examiner les erreurs de classification. Ces indicateurs sont également calculés pour le niveau de satisfaction déduit de la note prédite. | La RMSE pénalise davantage les erreurs importantes que la MAE. La précision, le rappel et le F1 permettent de mieux évaluer la détection de la classe « faible à modérée », minoritaire dans le jeu de données. |

Tout ce qui s'apprend sur les données (médianes, minimums et maximums, indicateurs de thèmes gardés) est appris sur le **jeu d'apprentissage seul** (pendant la validation croisée, sur la partie d'apprentissage de chaque pli). Après le découpage, le jeu de test ne sert qu'à la fin. Une association observée n'est pas une cause.

L'analyse descriptive a toutefois porté sur les 500 soumissions, avant le découpage, et a orienté certains choix de préparation : le jeu de test n'est pas entièrement indépendant de ces choix exploratoires.

### 1.2 Présenter les modèles candidats

Nous avons :

* un effectif d'apprentissage restreint (350 soumissions, soit 70 % des 500) ;
* une faible représentation des notes de satisfaction globale 1 et 2 ;
* un caractère ordinal de la satisfaction globale ;
* des critères d'évaluation corrélés entre eux (corrélations de Spearman de 0,22 à 0,41) ;
* le besoin de disposer de modèles dont les prédictions peuvent être interprétées.

Ces éléments ont guidé le choix des modèles candidats à comparer.

Les expérimentations du notebook 06 permettent de comparer ces modèles sur les différents scénarios et de vérifier leur généralisation avant de décider lesquels conserver.

| Cible de prédiction | Modèle | Justification | Limites du modèle |
|---|---|---|---|
| **Note de satisfaction globale (1 à 5)** | **Modèle de référence : prédiction systématique de la médiane** | **Un modèle n'est utile que s'il fait mieux.** | **N'explique rien.** |
| Note de satisfaction globale (1 à 5) | Régression Ridge | Modèle linéaire simple, adapté aux critères corrélés grâce à la régularisation, qui stabilise les coefficients. | Suppose que les écarts entre deux notes successives sont équivalents ; rend difficile l'identification de l'effet propre de critères corrélés. |
| Note de satisfaction globale (1 à 5) | Régression logistique ordinale (`LogisticAT`, bibliothèque `mord`) | Prend en compte l'ordre des notes sans supposer que les écarts entre deux notes successives sont égaux. | Suppose que l'effet d'un critère reste constant quelle que soit la note de satisfaction considérée ; distingue difficilement les effets de critères corrélés.|
| Note de satisfaction globale (1 à 5) | Forêt aléatoire peu profonde | Permet de détecter des relations non linéaires et des interactions entre variables. | Les importances des variables donnent une vision globale, mais n'expliquent pas directement pourquoi une personne reçoit une prédiction donnée. Une méthode complémentaire comme SHAP est nécessaire.|
| **Satisfaction élevée ou non** | **Modèle de référence : prédiction systématique de la classe majoritaire** | **Un modèle n'est utile que s'il fait mieux.** | **N'explique rien.** |
| Satisfaction élevée ou non | Régression logistique pondérée | Modèle linéaire simple, adapté à une classification en deux classes. La pondération des classes limite le risque de négliger la classe « faible à modérée ». | Ne capte pas seule les effets non linéaires ni les interactions entre variables. |
| Satisfaction élevée ou non | Forêt aléatoire peu profonde et pondérée | Permet de détecter les effets non linéaires et les interactions entre variables, tout en tenant compte du déséquilibre entre les classes grâce à la pondération. | Les importances des variables donnent une vision globale, mais n'expliquent pas directement pourquoi une personne reçoit une prédiction donnée. Une méthode complémentaire comme SHAP est nécessaire pour interpréter les prédictions individuelles. |

| Modèle écarté | Justification |
|---|---|
| Plus proches voisins (kNN) | La méthode repose sur le calcul de distances entre observations, qui peuvent être influencées par des variables peu pertinentes. Avec un effectif limité, les observations les plus proches ne sont pas nécessairement suffisamment similaires. Elle offre également peu de possibilités d'interprétation des facteurs associés aux prédictions. |
| Classification à cinq classes | Elle ne modélise pas explicitement l'ordre des notes de satisfaction globale ; les notes 1 et 2 sont trop rares. |
| Arbre de décision seul | Peut être instable sur un échantillon de petite taille : de faibles variations des données peuvent modifier fortement sa structure. La forêt aléatoire limite cette instabilité en combinant plusieurs arbres. |
| Régression linéaire sans pénalisation| Donne des coefficients potentiellement moins stables lorsque plusieurs variables explicatives sont corrélées. La régularisation de Ridge permet de limiter ce problème. |
| Lasso | En présence de variables corrélées, tend à privilégier certaines variables au détriment des autres. La sélection obtenue peut donc varier selon l'échantillon. |
| SVM, boosting, réseaux de neurones | Plus de réglages pour peu de données et présentent un risque de surapprentissage avec un effectif limité. Leur interprétation est également moins directe. |

## 2. Construire les variables dérivées


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Variable</th>
      <th>Règle de construction</th>
      <th>Résultat sur les 500 soumissions</th>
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

- **Répartition :** 70 % pour l'apprentissage (350 soumissions) et 30 % pour le test (150 soumissions). Une répartition 80/20 aurait limité le test à 100 soumissions, dont environ cinq avec une note de satisfaction de 1.

- **Validation :** aucun jeu de validation distinct n'est créé. Les modèles sont comparés par validation croisée répétée sur les 350 soumissions d'apprentissage. Le nombre de plis et de répétitions est déterminé dans le notebook 06.

- **Découpage stratifié** sur la note de satisfaction globale : chaque note garde presque la même part en apprentissage et en test, y compris les notes rares.

- **Graine fixée** (`GRAINE_DECOUPAGE` = 42) : valeur choisie pour garantir la reproductibilité du découpage. Elle n'a pas de signification statistique particulière.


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


    Apprentissage : 350 soumissions, dont 256 à satisfaction élevée (73,1 %).
    Test : 150 soumissions, dont 109 à satisfaction élevée (72,7 %).
    Note de satisfaction globale en apprentissage : médiane 4, note la plus fréquente 5.


## 4. Sélectionner les indicateurs de thèmes des commentaires

Les douze thèmes identifiés lors de l'analyse descriptive donnent 24 indicateurs candidats : un pour les commentaires « points forts » et un pour les commentaires « points faibles » de chaque thème.

Un indicateur est retenu s'il est présent dans au moins 10 soumissions sur 350. Cette règle est appliquée séparément dans chaque pli de validation croisée, sur les seules données d'apprentissage du pli. Les indicateurs retenus sont ensuite appliqués à la partie de validation. Pour le modèle final, la sélection est effectuée sur les 350 soumissions d'apprentissage avant d'être appliquée au jeu de test.

Le tableau montre ce que la règle donne sur les 350 soumissions d'apprentissage.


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


    Effectifs comptés sur les 350 soumissions d'apprentissage.
    11 indicateurs gardés sur 24.
    Après cette sélection, le scénario C compte 33 variables
    (11 variables du scénario A + 11 variables ajoutées par le scénario B + 11 indicateurs retenus sur 24).


Deux limites :

- la grille de thèmes et les mots-clés ont été établis après lecture de tous les commentaires du jeu de données, y compris ceux du jeu de test. La sélection par pli ne corrige pas cette limite : les résultats du scénario C peuvent être légèrement favorisés. Les scénarios A et B ne sont pas concernés par cette limite ;
- le scénario C ne mesure que les thèmes repérés par mots-clés, pas tout ce que disent les commentaires.

## 5. Préparer les variables

### 5.1 Compléter les valeurs manquantes

- Les valeurs manquantes des variables `nombre_commandes_12_mois`, `nombre_problemes_12_mois`, `recence_derniere_commande_jours` reçoivent la médiane du jeu d'apprentissage.
- La note du service client `note_assistance` non renseignée reçoit 0, une valeur hors de l'échelle de 1 à 5.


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

**Trois variables sont encodées en one-hot seulement** : `statut_professionnel`, `abonnement` et `equipement_numerique`. Leurs modalités n'ont pas d'ordre naturel : leur donner un nombre reviendrait à inventer un ordre.

**Deux variables sont préparées avec les deux encodages** : `zone_residence` (rural, ville moyenne, grande ville) et `frequence_utilisation`. Leurs modalités sont ordonnées, mais rien ne garantit que l'écart est le même entre deux niveaux successifs. Aucun des deux encodages n'est sûr d'être le meilleur :

- l'ordinal respecte l'ordre et ajoute peu de colonnes, ce qui compte avec 350 soumissions d'apprentissage, mais il impose des écarts égaux ;
- le one-hot n'impose ni écarts égaux ni ordre, mais il ajoute des colonnes (3 pour `zone_residence`, 4 pour `frequence_utilisation`, au lieu d'une chacune).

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

La transformation `log(1 + x)` s'applique à **quatre variables** : le nombre de commandes, la durée des sessions, le nombre de problèmes et la récence de la dernière commande. Chacune a surtout des valeurs petites et quelques valeurs très grandes : en apprentissage, la durée d'une session a pour médiane 10 minutes et pour maximum 480.

Ces valeurs très grandes sont plausibles : elles sont conservées. Mais telles quelles, elles posent deux problèmes :

- elles pèsent fortement dans les modèles linéaires (Ridge, régressions logistiques) ;
- elles écrasent les autres valeurs lors de la mise à l'échelle qui suit.

Le logarithme rapproche les grandes valeurs sans les supprimer. Le « + 1 » permet de garder les valeurs égales à 0, pour lesquelles le logarithme n'existe pas.

L'âge, moins étiré (asymétrie de 1,0), et les notes de 1 à 5, qui sont bornées, ne sont pas transformés.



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

La **mise à l'échelle Min-Max** ramène chaque variable entre 0 et 1, pour qu'elles aient toutes la même échelle. Le minimum et le maximum sont appris sur le jeu d'apprentissage seul : la plus petite valeur devient 0 et la plus grande 1. Le jeu de test est transformé avec ces mêmes bornes. Sans transformation préalable, les valeurs très grandes écraseraient les autres : la médiane de la durée des sessions serait ramenée à 0,02, contre 0,26 après `log(1 + x)`.

- Le nombre de commandes, la durée des sessions, le nombre de problèmes et la récence : ces variables ont d'abord subi `log(1 + x)`, puis Min-Max. Pour ces quatre variables, le minimum et le maximum sont donc ceux des valeurs après le logarithme.
- `age` : Min-Max seulement.
- L'aisance numérique et les neuf critères (1 à 5) sont aussi ramenés entre 0 et 1.
- La note du service client va de 0 (non renseignée) à 1 : les notes 1 à 5 deviennent 0,2 à 1.
- `a_note_assistance` et les indicateurs de thèmes gardés, déjà en 0 ou 1, ne changent pas.

Le tableau donne l'étendue de l'âge et des quatre variables transformées par le logarithme, avant et après préparation.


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


Les six préparations conservent les 350 soumissions d'apprentissage et les 150 soumissions de test, sans valeur manquante. La plus large comporte 42 colonnes pour 350 soumissions d'apprentissage, ce qui justifie de privilégier des modèles dont la complexité est maîtrisée.

    Prochaine étape : le notebook 06 compare les modèles candidats sur les trois scénarios et vérifie leur généralisation avant de déterminer lesquels peuvent être retenus.

