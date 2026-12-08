<!-- Export de 01_collecte.ipynb sans le code. Empreinte du notebook : 491ad2c64a2679d5. -->
# 01 – Collecte et chargement des données brutes

**Service étudié :** Amazon France (site amazon.fr et application).

**Projet :** prédire et expliquer la satisfaction des utilisateurs.

## Objectif de ce notebook

Charger les données brutes du fichier CSV dans un DataFrame pandas.

Effectuer les contrôles techniques nécessaires à cet import.

Dresser le bilan de la collecte au regard des conditions définies au préalable : taille de la collecte, période de collecte, concordance des réponses avec le questionnaire diffusé et diversité des profils des répondants.

| Section | Contenu |
|---|---|
| 0 | Préparer l'environnement |
| 1 | Importer le fichier CSV des données brutes |
| 2 | Dresser le bilan de la collecte |
| 3 | Synthétiser les résultats de la collecte |

Le **fichier CSV brut n'est jamais modifié**, et le **DataFrame brut** non plus : les fonctions travaillent sur des copies du DataFrame.

## 0. Préparer l'environnement

    Racine du projet : satisfaction-services-numeriques


## 1. Importer le fichier CSV des données brutes

L'import comprend la lecture du CSV et la vérification de sa structure (nombre et ordre des colonnes et conformité des en-têtes par rapport au questionnaire diffusé).

Les colonnes sont renommées dans le DataFrame avec des noms courts et les variables temporelles sont converties au format datetime.

Ces opérations sont réalisées par `src/collecte.py` : ce notebook appelle les fonctions correspondantes et présente leurs résultats. En cas d'anomalie dans la structure du CSV, le chargement s'arrête avec un message précisant le problème.

Le CSV est lu **entièrement en texte**, sans conversion automatique des types de données : toutes les colonnes du DataFrame sont d'abord des chaînes de caractères. Seules les cellules vides du CSV deviennent des valeurs manquantes (NaN) dans le DataFrame.

### 1.1 Choisir le fichier CSV

    Fichier CSV utilisé : soumissions_brutes.csv


### 1.2 Charger le fichier CSV dans un DataFrame

    501 lignes et 26 colonnes lues dans le CSV et chargées dans le DataFrame.
    Structure du CSV correcte : les en-têtes correspondent au questionnaire et respectent l'ordre attendu.


### 1.3 Afficher un aperçu du DataFrame

L'aperçu présente trois lignes du DataFrame, sans les commentaires libres susceptibles de contenir des données personnelles.




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Soumission 1</th>
      <th>Soumission 2</th>
      <th>Soumission 3</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>horodateur</th>
      <td>09/11/2026 12:36:35</td>
      <td>09/11/2026 12:41:20</td>
      <td>09/11/2026 12:47:55</td>
    </tr>
    <tr>
      <th>age</th>
      <td>18</td>
      <td>18</td>
      <td>29</td>
    </tr>
    <tr>
      <th>statut_professionnel</th>
      <td>Étudiant(e)</td>
      <td>Étudiant(e)</td>
      <td>En emploi</td>
    </tr>
    <tr>
      <th>zone_residence</th>
      <td>Dans une ville moyenne ou une petite ville</td>
      <td>Dans une ville moyenne ou une petite ville</td>
      <td>Dans une commune rurale</td>
    </tr>
    <tr>
      <th>aisance_numerique</th>
      <td>5</td>
      <td>4</td>
      <td>5</td>
    </tr>
    <tr>
      <th>abonnement</th>
      <td>Oui, j’ai un abonnement Amazon Prime</td>
      <td>Non, je n’ai pas d’abonnement Amazon Prime</td>
      <td>Oui, j’ai un abonnement Amazon Prime</td>
    </tr>
    <tr>
      <th>satisfaction_globale</th>
      <td>5</td>
      <td>2</td>
      <td>4</td>
    </tr>
    <tr>
      <th>intention_reutilisation</th>
      <td>5</td>
      <td>3</td>
      <td>5</td>
    </tr>
    <tr>
      <th>equipement_numerique</th>
      <td>Les deux à peu près autant</td>
      <td>Principalement un smartphone</td>
      <td>Principalement un ordinateur</td>
    </tr>
    <tr>
      <th>frequence_utilisation</th>
      <td>Environ une fois par mois</td>
      <td>Quelques fois par an</td>
      <td>Environ une fois par mois</td>
    </tr>
    <tr>
      <th>nombre_commandes_12_mois</th>
      <td>7</td>
      <td>3</td>
      <td>7</td>
    </tr>
    <tr>
      <th>duree_session_minutes</th>
      <td>20</td>
      <td>30</td>
      <td>20</td>
    </tr>
    <tr>
      <th>nombre_problemes_12_mois</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>date_derniere_commande</th>
      <td>27/10/2026</td>
      <td>29/09/2026</td>
      <td>24/06/2026</td>
    </tr>
    <tr>
      <th>facilite_utilisation</th>
      <td>5</td>
      <td>3</td>
      <td>4</td>
    </tr>
    <tr>
      <th>facilite_navigation</th>
      <td>5</td>
      <td>2</td>
      <td>4</td>
    </tr>
    <tr>
      <th>temps_reponse</th>
      <td>4</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>disponibilite</th>
      <td>5</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>design_interface</th>
      <td>3</td>
      <td>3</td>
      <td>4</td>
    </tr>
    <tr>
      <th>securite_percue</th>
      <td>4</td>
      <td>4</td>
      <td>3</td>
    </tr>
    <tr>
      <th>accessibilite</th>
      <td>4</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>fiabilite</th>
      <td>5</td>
      <td>4</td>
      <td>4</td>
    </tr>
    <tr>
      <th>qualite_service</th>
      <td>4</td>
      <td>4</td>
      <td>3</td>
    </tr>
    <tr>
      <th>note_assistance</th>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>



## 2. Dresser le bilan de la collecte

Cette section compare les résultats de la collecte aux conditions définies avant la diffusion du questionnaire.

### 2.1 Vérifier la taille de la collecte

    Taille de la collecte : 501 soumissions (lignes du DataFrame)
    Taille minimale définie : 100 soumissions -> atteinte
    Taille cible souhaitée : 200 soumissions -> atteinte


### 2.2 Décrire la période de collecte

    Première soumission : 09/11/2026 à 12:36
    Dernière soumission : 22/11/2026 à 01:17
    Durée de la collecte : 14 jours (premier et dernier jour inclus)




![png](01_collecte_files/01_collecte_12_1.png)



### 2.3 Vérifier la concordance des réponses avec le questionnaire diffusé

Les réponses du DataFrame sont comparées aux choix proposés dans le questionnaire diffusé.

Si des écarts sont constatés, cela peut signaler une modification du questionnaire en cours de collecte.

    Comparaison du DataFrame au questionnaire diffusé : aucune discordance


### 2.4 Vérifier la diversité des profils des répondants

Deux conditions de répartition ont été définies avant la collecte :

- Chaque groupe d'abonnement Amazon Prime doit représenter une proportion minimale de l'échantillon afin de permettre la comparaison entre abonnés et non-abonnés.
- Les non-étudiants doivent représenter une proportion minimale de l'échantillon afin de ne pas limiter celui-ci au public étudiant.

Cette section compare les proportions observées dans le DataFrame aux proportions minimales attendues, définies avant la collecte.


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Groupe</th>
      <th>Nombre de répondants</th>
      <th>Part dans l'échantillon</th>
      <th>Proportion minimale attendue</th>
      <th>Condition respectée</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Abonnement : avec_abonnement</td>
      <td>292</td>
      <td>58 %</td>
      <td>25 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Abonnement : sans_abonnement</td>
      <td>209</td>
      <td>42 %</td>
      <td>25 %</td>
      <td>oui</td>
    </tr>
    <tr>
      <td>Non-étudiants</td>
      <td>363</td>
      <td>72 %</td>
      <td>30 %</td>
      <td>oui</td>
    </tr>
  </tbody>
</table>


## 3. Synthétiser les résultats de la collecte

### 3.1 Résumer l'import du fichier CSV

    L'import du CSV des données brutes est correct.


### 3.2 Résumer le bilan de la collecte


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Élément évalué</th>
      <th>Conditions définies au préalable</th>
      <th>Résultat de la collecte</th>
      <th>Conclusion</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Taille de la collecte</td>
      <td>Taille minimale définie : 100 ; taille cible souhaitée : 200</td>
      <td>501 soumissions collectées</td>
      <td>Taille minimale et taille cible atteintes</td>
    </tr>
    <tr>
      <td>Période de collecte</td>
      <td></td>
      <td>Du 09/11/2026 au 22/11/2026 (14 jours)</td>
      <td></td>
    </tr>
    <tr>
      <td>Concordance avec le questionnaire diffusé</td>
      <td>Les réponses doivent correspondre aux choix proposés</td>
      <td>Aucun écart</td>
      <td>Conforme</td>
    </tr>
    <tr>
      <td>Diversité selon l'abonnement Amazon Prime</td>
      <td>Proportion minimale attendue : 25 % pour chaque groupe</td>
      <td>avec abonnement : 58 % ; sans abonnement : 42 %</td>
      <td>Conditions respectées</td>
    </tr>
    <tr>
      <td>Diversité selon le statut professionnel</td>
      <td>Proportion minimale attendue : 30 % de non-étudiants</td>
      <td>72 % de non-étudiants</td>
      <td>Condition respectée</td>
    </tr>
  </tbody>
</table>


### 3.3 Conclure sur la collecte

    La collecte atteint la taille minimale définie et assure une représentation suffisante des différents profils.
    La concordance avec le questionnaire diffusé est respectée.
    Prochaine étape : le notebook 02 'exploration initiale' permet de repérer les anomalies et les points de vigilance, et mesure l'effet de leur exclusion théorique.

