# Prédire et expliquer la satisfaction des utilisateurs d'un service numérique : le cas d'Amazon France

Mini-projet 7 « Programmation avancée avec Python » (ISI / UVT) — Sujet 2.

## Objectif

Étudier un service numérique, **Amazon France** (le site amazon.fr et l'application Amazon) : collecter l'avis de ses utilisateurs
par questionnaire, identifier les facteurs de satisfaction, construire et comparer des modèles de Machine Learning qui prédisent
la satisfaction, puis expliquer chaque prédiction dans une application.

## Avancement

| Phase | Contenu | Livrable | Statut | Version (tag) |
| --- | --- | --- | --- | --- |
| Collecte et stockage des données | Compréhension du problème, questionnaire, collecte | `reports/livrables/` + `notebooks/01_collecte_et_description.ipynb` | en cours | `v1-collecte` |
| Analyse et visualisation | Nettoyage, analyse, visualisation | notebook 02 | à faire | `v2-analyse` |
| Modélisation prédictive | Modèles, comparaison, choix du modèle | notebook 03 | à faire | `v3-modele` |
| Interface et explicabilité | Application et explicabilité (SHAP) | `app/` | à faire | `v4-final` |

## Structure du dépôt

```text
questionnaire/   texte du questionnaire, script de création du formulaire Google, dictionnaire des variables
data/raw/        export brut du formulaire (reponses_brutes.csv)
data/processed/  données nettoyées
notebooks/       01 collecte et description · 02 nettoyage et analyse · 03 modélisation
src/             code réutilisable (configuration, chargement et contrôles, traitements, modèles)
app/             application Streamlit
reports/         figures et livrables PDF
requirements.txt, requirements-app.txt   bibliothèques Python
```

## Données

- Source : questionnaire en ligne (Google Forms), anonyme, 18 ans et plus, personnes vivant en France, cadre pédagogique.
- Construction : formulaire Google créé par `questionnaire/create_form.gs`, réponses dans Google Sheets, export CSV brut (`data/raw/`),
  puis chargement, typage et contrôles avec pandas (`src/data_io.py`, notebook `01`).
- Variables : 26 colonnes (voir `questionnaire/dictionnaire_variables.csv` : nature, rôle, encodage, normalisation, discrétisation, contrôle de chaque variable).
- Aucune donnée personnelle (nom, e-mail, téléphone) n'est collectée ni publiée.

## Licence

Projet pédagogique. Données anonymisées, usage limité à ce cadre. Projet indépendant : Amazon n'en est ni l'organisateur ni le partenaire.
