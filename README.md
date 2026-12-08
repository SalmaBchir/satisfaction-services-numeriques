# Satisfaction des utilisateurs d'Amazon France : prédire et expliquer la note de satisfaction globale

Mini-projet 7 « Programmation avancée avec Python » (ISI/UVT), sujet 2. À partir d'un questionnaire (500 réponses), le projet décrit
la satisfaction des utilisateurs d'Amazon France, prédit la note de satisfaction globale (de 1 à 5) avec un modèle de régression
logistique ordinale (LogisticAT), puis explique chaque prédiction avec la méthode SHAP. Une application Streamlit permet de saisir un profil
et d'obtenir la note prédite et ses principales explications.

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

## Aperçu de l'application

Les trois captures ci-dessous montrent un même profil fictif (un utilisateur plutôt satisfait) : elles ne contiennent aucune donnée réelle
ni aucun commentaire libre du questionnaire.

### Formulaire de saisie

![Formulaire de saisie](app/screenshots/formulaire.png)

### Résultat de la prédiction

![Résultat de la prédiction](app/screenshots/prediction.png)

### Explicabilité de la prédiction

![Explications SHAP](app/screenshots/explicabilite.png)

## Contenu du dépôt

| Dossier ou fichier | Rôle |
| --- | --- |
| `app/` | application Streamlit (`app.py`), lanceur (`lancer_app.py`, `lancer_app.bat`) et captures d'écran du README (`screenshots/`) |
| `notebooks/` | analyse, de `01_collecte` à `07_explicabilite` (à exécuter dans l'ordre) |
| `src/` | fonctions utilisées par les notebooks et par l'application (collecte, nettoyage, préparation, modélisation, explicabilité, saisie) ; les choix et les seuils sont dans `config.py` |
| `models/` | modèle retenu et référence de l'explication, enregistrés par les notebooks 06 et 07 |
| `questionnaire/` | questionnaire, dictionnaire des variables et script de création du formulaire |
| `data/raw/` | `soumissions_anonymisees.csv` : copie anonymisée des réponses (le fichier brut reste local) |
| `tests/` | scripts de vérification `verifier_*.py` |

## Rejouer les notebooks

Les notebooks 01 à 07 lisent `data/raw/soumissions_brutes.csv`, l'export Google Sheets du questionnaire. Ce fichier n'est pas versionné
(il contient les commentaires libres) ; seule la copie anonymisée `data/raw/soumissions_anonymisees.csv` est dans le dépôt.
Les résultats des notebooks sont enregistrés dans les fichiers `.ipynb` et se lisent directement sur GitHub, sans les exécuter.
Pour les rejouer, ouvrir le dossier dans VS Code, choisir l'interpréteur `.venv` (créé par le lanceur ou par `pip install -r requirements.txt`) et exécuter les
notebooks dans l'ordre. Le notebook 07 prend une dizaine de minutes (calcul des contributions SHAP de 150 observations).

## Vérifier le code

Depuis le dossier du projet, avec l'environnement `.venv` activé :

```
python tests/verifier_app.py
python tests/verifier_explicabilite.py
python tests/verifier_modelisation.py
```

et de même pour les autres scripts `tests/verifier_*.py`. Chaque contrôle réussi affiche une ligne « OK ». Une ligne « IGNORÉ » indique
qu'un contrôle sur le fichier brut n'a pas été lancé parce que ce fichier est absent : ce n'est pas une erreur.

## Versions

Le modèle a été enregistré avec Python 3.12.10, scikit-learn 1.9.1, mord 0.7, pandas 3.1.1 et numpy 2.5.4. `requirements.txt` garde les mêmes numéros de
version (principal.secondaire) ; l'application signale tout écart avec le modèle enregistré.
