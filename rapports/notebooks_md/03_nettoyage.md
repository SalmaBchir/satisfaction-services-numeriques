<!-- Export de 03_nettoyage.ipynb sans le code. Empreinte du notebook : c9ec1f1621e4b614. -->
# 03 – Nettoyage des données

**Service étudié :** Amazon France (site amazon.fr et application). **Projet :** prédire et expliquer la satisfaction des utilisateurs.

## Objectif de ce notebook

Appliquer au DataFrame les décisions de nettoyage prises après l'exploration initiale. La collecte compte peu d'observations : le nettoyage en retire donc **le moins possible**.

Les observations sont repérées par leur **index dans le DataFrame** (ligne du CSV = index + 2).

| Section | Contenu |
|:---:|---|
| 1 | Décider du traitement de chaque point repéré lors de l'exploration initiale |
| 2 | Appliquer le nettoyage |
| 3 | Dresser le bilan du nettoyage |
| 4 | Synthétiser le nettoyage |

Le **fichier CSV brut n'est jamais modifié**, et le **DataFrame de départ** non plus : le nettoyage s'applique à une **copie du DataFrame** et chaque modification est notée dans un **journal** (fonctions de `sources/nettoyage.py`).

    501 lignes et 26 colonnes dans le DataFrame.


## 1. Décider du traitement de chaque point repéré lors de l'exploration initiale

### 1.1 Décrire les points traités par le nettoyage


<table>
  <thead>
    <tr>
      <th class="col_heading level0 col0" >Point concerné</th>
      <th class="col_heading level0 col1" >Décision de nettoyage</th>
      <th class="col_heading level0 col2" >Justification</th>
      <th class="col_heading level0 col3" >Nombre d'observations concernées</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="data row0 col0" >Valeur numérique valide, mais supérieure au seuil de vigilance (valeur inhabituelle ou rare)</td>
      <td class="data row0 col1" >Conservation en l'état</td>
      <td class="data row0 col2" >Une valeur inhabituelle n'est pas forcément fausse.
Retirer ces observations appauvrirait un échantillon déjà petit.</td>
      <td class="data row0 col3" >9 (1,8 %)</td>
    </tr>
    <tr>
      <td class="data row1 col0" >Date de la dernière commande > Date de soumission du questionnaire</td>
      <td class="data row1 col1" >Neutralisation de la date de dernière commande
(valeur rendue manquante)</td>
      <td class="data row1 col2" >La date de la dernière commande est chronologiquement impossible. Cette information est neutralisée.</td>
      <td class="data row1 col3" >2 (0,4 %)</td>
    </tr>
    <tr>
      <td class="data row2 col0" >Nombre de problèmes déclarés > Nombre de commandes déclarées sur les 12 derniers mois</td>
      <td class="data row2 col1" >Neutralisation du nombre de problèmes
(valeur rendue manquante)</td>
      <td class="data row2 col2" >Contrairement aux cas où le nombre et la date des commandes se contredisent, l'incohérence, ici, concerne une information détaillée (le nombre de problèmes) et une information générale (le nombre total de commandes). Pour préserver l'information générale, seul le nombre de problèmes est rendu manquant. </td>
      <td class="data row2 col3" >5 (1,0 %)</td>
    </tr>
    <tr>
      <td class="data row3 col0" >Aucune commande déclarée sur les 12 derniers mois, mais dernière commande datée dans les 12 mois précédant la soumission</td>
      <td class="data row3 col1" >Neutralisation du nombre de commandes et de la date de dernière commande
(valeurs rendues manquantes)</td>
      <td class="data row3 col2" >Les deux réponses sont directement contradictoires.
On ne dispose d'aucun élément permettant de privilégier l'une des deux valeurs.</td>
      <td class="data row3 col3" >3 (0,6 %)</td>
    </tr>
    <tr>
      <td class="data row4 col0" >Au moins une commande déclarée sur les 12 derniers mois, mais dernière commande datée de plus de 12 mois avant la soumission</td>
      <td class="data row4 col1" >Neutralisation du nombre de commandes et de la date de dernière commande
(valeurs rendues manquantes)</td>
      <td class="data row4 col2" >Les deux réponses sont directement contradictoires.
On ne dispose d'aucun élément permettant de privilégier l'une des deux valeurs.</td>
      <td class="data row4 col3" >6 (1,2 %)</td>
    </tr>
    <tr>
      <td class="data row5 col0" >Écart d'au moins 3 points entre la satisfaction globale et l'intention de réutilisation</td>
      <td class="data row5 col1" >Conservation en l'état</td>
      <td class="data row5 col2" >Les deux réponses peuvent être sincères :
 on peut être peu satisfait et vouloir quand même réutiliser le service. Retirer ces observations appauvrirait un échantillon déjà petit.</td>
      <td class="data row5 col3" >4 (0,8 %)</td>
    </tr>
    <tr>
      <td class="data row6 col0" >Même note attribuée aux neuf critères de la grille d'évaluation (profil à examiner)</td>
      <td class="data row6 col1" >Conservation en l'état</td>
      <td class="data row6 col2" >Donner la même note à tous les critères est possible :
 rien ne prouve que ces réponses soient fausses. </td>
      <td class="data row6 col3" >24 (4,8 %)</td>
    </tr>
    <tr>
      <td class="data row7 col0" >Observations identiques avec au moins un commentaire libre renseigné (doublon probable)</td>
      <td class="data row7 col1" >Conservation de la première observation et retrait de la seconde</td>
      <td class="data row7 col2" >Deux observations identiques, commentaires compris, apportent deux fois la même information.
 Les garder toutes les deux risquerait de placer une copie dans les données d'entraînement et l'autre dans les données de test.</td>
      <td class="data row7 col3" >2 (0,4 %)</td>
    </tr>
    <tr>
      <td class="data row8 col0" >Donnée personnelle dans un commentaire</td>
      <td class="data row8 col1" >Remplacement des données personnelles par [supprimé] dans le commentaire</td>
      <td class="data row8 col2" >Le questionnaire est anonyme.
 Le reste du commentaire est conservé. On retire seulement l'élément.</td>
      <td class="data row8 col3" >1 (0,2 %)</td>
    </tr>
  </tbody>
</table>



### 1.2 Prévoir les situations non rencontrées dans la collecte

Le questionnaire impose certaines réponses et bloque les valeurs interdites. Les trois situations ci-dessous ne devraient pas apparaître dans la collecte.

Si l'une d'elles était détectée, le nettoyage s'arrêterait pour demander une décision avant de continuer.


<table>
  <thead>
    <tr>
      <th class="col_heading level0 col0" >Point concerné</th>
      <th class="col_heading level0 col1" >Nombre d'observations concernées</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="data row0 col0" >Valeur manquante dans une variable obligatoire du questionnaire</td>
      <td class="data row0 col1" >0 (0,0 %)</td>
    </tr>
    <tr>
      <td class="data row1 col0" >Cellule du CSV non vide, mais non convertible en nombre ou en date</td>
      <td class="data row1 col1" >0 (0,0 %)</td>
    </tr>
    <tr>
      <td class="data row2 col0" >Valeur numérique en dehors des limites autorisées par le questionnaire, ou décimale alors qu'un nombre entier est attendu</td>
      <td class="data row2 col1" >0 (0,0 %)</td>
    </tr>
  </tbody>
</table>



    Aucun de ces trois cas n'a été trouvé dans notre collecte.


## 2. Appliquer le nettoyage

Le nettoyage s'applique à une **copie du DataFrame**.

Quand une ligne est retirée, les autres gardent leur **index d'origine** : la numérotation n'est pas refaite, elle présente un trou à la place de la ligne retirée.

    DataFrame de départ : 501 lignes. DataFrame nettoyé : 500 lignes.
    Ligne(s) retirée(s) (index dans le DataFrame de départ) : 35


## 3. Dresser le bilan du nettoyage

### 3.1 Compter les observations retirées et modifiées


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Nombre de lignes</th>
    </tr>
    <tr>
      <th>Observations</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Avant nettoyage</th>
      <td>501 (100,0 %)</td>
    </tr>
    <tr>
      <th>Retirées (doublon)</th>
      <td>1 (0,2 %)</td>
    </tr>
    <tr>
      <th>Modifiées sans retrait de la ligne</th>
      <td>17 (3,4 %)</td>
    </tr>
    <tr>
      <th>Total restant après nettoyage</th>
      <td>500 (99,8 %)</td>
    </tr>
  </tbody>
</table>
</div>


### 3.2 Comparer la distribution de la satisfaction globale avant et après nettoyage

Le nettoyage ne doit pas déformer la variable à prédire. Les tableaux comparent sa distribution avant et après nettoyage selon deux niveaux de détail : pour chacune des cinq notes de satisfaction globale (de 1 à 5), puis pour les deux niveaux de satisfaction (faible à modérée : notes 1 à 3 ; élevée : notes 4 à 5).

La dernière colonne de chaque tableau indique la variation, en pourcentage, du nombre d'observations de chaque ligne après nettoyage : 0 % signifie qu'aucune observation n'a été retirée.


<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Avant nettoyage</th>
      <th>Après nettoyage</th>
      <th>Variation après nettoyage (en pourcentage)</th>
    </tr>
    <tr>
      <th>Satisfaction globale</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Note 1</th>
      <td>23</td>
      <td>23</td>
      <td>0,0 %</td>
    </tr>
    <tr>
      <th>Note 2</th>
      <td>31</td>
      <td>31</td>
      <td>0,0 %</td>
    </tr>
    <tr>
      <th>Note 3</th>
      <td>81</td>
      <td>81</td>
      <td>0,0 %</td>
    </tr>
    <tr>
      <th>Note 4</th>
      <td>161</td>
      <td>161</td>
      <td>0,0 %</td>
    </tr>
    <tr>
      <th>Note 5</th>
      <td>205</td>
      <td>204</td>
      <td>-0,5 %</td>
    </tr>
  </tbody>
</table>
</div>



<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Avant nettoyage</th>
      <th>Après nettoyage</th>
      <th>Variation après nettoyage (en pourcentage)</th>
    </tr>
    <tr>
      <th>Satisfaction globale</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Faible à modérée (note inférieure à 4)</th>
      <td>135</td>
      <td>135</td>
      <td>0,0 %</td>
    </tr>
    <tr>
      <th>Élevée (note d'au moins 4)</th>
      <td>366</td>
      <td>365</td>
      <td>-0,3 %</td>
    </tr>
  </tbody>
</table>
</div>


## 4. Synthétiser le nettoyage

    Observations conservées : 500 sur 501 (doublons probables retirés : 1).
    Valeurs contradictoires neutralisées : 25, réparties dans 16 observations sur 501 (3,2 %). Aucune valeur n'est corrigée ni inventée.
    Éléments personnels masqués dans les commentaires : 1.
    Les valeurs valides inhabituelles ou rares, les écarts importants entre la satisfaction globale et l'intention de réutilisation, ainsi que les notes uniformes sont conservés sans modification.
    Part de satisfaction élevée (note d'au moins 4) : 73,1 % avant nettoyage et 73,0 % après nettoyage.


    Prochaine étape : le notebook 04 'analyse descriptive' permet de décrire et d'analyser les données traitées.

