"""
exploration_initiale.py : analyse exploratoire initiale des soumissions du questionnaire.

Ce module décrit le DataFrame préparé par collecte.py.
Il repère les anomalies, les points de vigilance et les données personnelles,
puis mesure l'effet de l'exclusion théorique de chaque point repéré sur l'échantillon.

Il ne corrige rien, ne supprime aucune ligne et ne modifie jamais le DataFrame reçu.
"""

import re

import pandas as pd

from src.collecte import bilan_diversite, bilan_taille_collecte
from src.config import (
    COLONNE_CIBLE,
    COLONNES_EXCLUES,
    COLONNES_EXPLICATIVES,
    ECART_SATISFACTION_INTENTION,
    ECHELLE_MAX,
    ECHELLE_MIN,
    MOIS_COHERENCE_COMMANDE,
    MOTIFS_DONNEES_PERSONNELLES,
    NOMS_COLONNES_DATAFRAME,
    PLAGES_VALIDES,
    SEUILS_VIGILANCE,
    VARIABLES_A_ENCODER_NUMERIQUEMENT,
    VARIABLES_ENTIERES,
    VARIABLES_FACULTATIVES,
    VARIABLES_GRILLE_EVALUATION,
    VARIABLES_ORDINALES_LIKERT,
    VARIABLES_QUALITATIVES,
    VARIABLES_QUALITATIVES_NOMINALES,
    VARIABLES_QUALITATIVES_ORDINALES,
    VARIABLES_QUANTITATIVES_CONTINUES,
    VARIABLES_QUANTITATIVES_DISCRETES,
    VARIABLES_TEMPORELLES,
    VARIABLES_TEXTUELLES,
)


MOTIF_NOMBRE = r"[+-]?[0-9]+(?:[.,][0-9]+)?"

PONCTUATION_FINALE = ".,;:!?)]}»\"'…"

# Règles d'incohérence entre colonnes
LIBELLES_INCOHERENCES = {
    "derniere_commande_apres_la_soumission":
        "Date de la dernière commande > Date de soumission du questionnaire",
    "problemes_plus_nombreux_que_commandes":
        "Nombre de problèmes déclarés > Nombre de commandes déclarées "
        "sur les 12 derniers mois",
    "aucune_commande_mais_derniere_commande_recente":
        "Aucune commande déclarée sur les 12 derniers mois, mais dernière commande "
        f"datée dans les {MOIS_COHERENCE_COMMANDE} mois précédant la soumission",
    "commandes_mais_derniere_commande_ancienne":
        "Au moins une commande déclarée sur les 12 derniers mois, mais dernière commande "
        f"datée de plus de {MOIS_COHERENCE_COMMANDE} mois avant la soumission",
    "satisfaction_et_intention_opposees":
        "Satisfaction globale et intention de réutilisation opposées "
        f"(écart d'au moins {ECART_SATISFACTION_INTENTION} points)",
}

# Nature des points repérés dans la synthèse
NATURE_ANOMALIE = "Anomalie"
NATURE_VIGILANCE = "Point de vigilance"
NATURE_DONNEE_PERSONNELLE = "Donnée personnelle"
NATURE_ENSEMBLE = "Ensemble"

# Les deux ensembles d'exclusion théorique
ENSEMBLE_ANOMALIES = "Toutes les anomalies ensemble"
ENSEMBLE_ANOMALIES_ET_VIGILANCE = "Anomalies et points de vigilance ensemble"

# Situation de la taille de la collecte par rapport aux conditions définies avant la diffusion du questionnaire
TAILLE_CIBLE_ATTEINTE = "Taille minimale et cible atteintes"
TAILLE_MINIMALE_ATTEINTE = "Taille minimale atteinte, cible non atteinte"
TAILLE_MINIMALE_NON_ATTEINTE = "Taille minimale non atteinte"


# ----------------------------------------------------------------------------------------
# OUTILS INTERNES
# ----------------------------------------------------------------------------------------

def _plage_valide(colonne):
    """Renvoie les bornes valides d'une colonne numérique."""
    return PLAGES_VALIDES.get(colonne, (ECHELLE_MIN, ECHELLE_MAX))


def _classer_valeurs(valeurs, colonne):
    """Repère les valeurs hors bornes et les valeurs non entières."""
    minimum, maximum = _plage_valide(colonne)
    hors_bornes = (valeurs < minimum) | (valeurs > maximum)

    if colonne in VARIABLES_ENTIERES:
        non_entiere = valeurs.notna() & (valeurs % 1 != 0) & ~hors_bornes
    else:
        non_entiere = pd.Series(False, index=valeurs.index)

    return hors_bornes, non_entiere


def _extraire_valeurs_valides(numeriques, colonne):
    """Garde les valeurs valides d'une colonne numérique : renseignées, dans les limites et entières si un entier est attendu."""
    valeurs = numeriques[colonne]
    hors_bornes, non_entiere = _classer_valeurs(valeurs, colonne)
    return valeurs[valeurs.notna() & ~(hors_bornes | non_entiere)]


def _exiger_dates_converties(soumissions):
    """Vérifie que les dates du DataFrame ont été converties."""
    for colonne in VARIABLES_TEMPORELLES:
        if not pd.api.types.is_datetime64_any_dtype(soumissions[colonne]):
            raise ValueError(
                f"La colonne {colonne} du DataFrame n'est pas au format datetime : "
                "appliquer d'abord convertir_dates() de collecte.py."
            )


def _fusionner_valeurs_non_convertibles(soumissions, anomalies_dates):
    """Rassemble, par colonne, les valeurs non convertibles en nombre ou en date."""
    _, anomalies_numeriques = convertir_colonnes_numeriques(soumissions)
    toutes = {**anomalies_numeriques, **anomalies_dates}

    return {
        colonne: toutes[colonne]
        for colonne in NOMS_COLONNES_DATAFRAME
        if colonne in toutes
    }


def _commentaire_renseigne(texte):
    """Repère les commentaires renseignés (ni vides, ni composés d'espaces)."""
    return texte.notna() & (texte.astype("string").str.strip() != "").fillna(False)


# ----------------------------------------------------------------------------------------
# 1. NATURE ET RÔLE DES VARIABLES
# ----------------------------------------------------------------------------------------

def decrire_variables():
    """Décrit la nature, le rôle et le caractère facultatif de chaque variable."""
    familles = [
        ("temporelle", VARIABLES_TEMPORELLES),
        ("quantitative discrète", VARIABLES_QUANTITATIVES_DISCRETES),
        ("quantitative continue", VARIABLES_QUANTITATIVES_CONTINUES),
        ("ordinale (Likert)", VARIABLES_ORDINALES_LIKERT),
        ("qualitative nominale", VARIABLES_QUALITATIVES_NOMINALES),
        ("qualitative ordinale", VARIABLES_QUALITATIVES_ORDINALES),
        ("textuelle", VARIABLES_TEXTUELLES),
    ]
    nature = {
        variable: nom_famille
        for nom_famille, variables in familles
        for variable in variables
    }

    def role(variable):
        if variable == COLONNE_CIBLE:
            return "cible"
        if variable in COLONNES_EXCLUES:
            return "exclue"
        if variable in COLONNES_EXPLICATIVES:
            return "explicative"
        return "commentaire"

    return pd.DataFrame(
        {
            "variable": NOMS_COLONNES_DATAFRAME,
            "nature": [nature[variable] for variable in NOMS_COLONNES_DATAFRAME],
            "role": [role(variable) for variable in NOMS_COLONNES_DATAFRAME],
            "facultative": [
                "oui" if variable in VARIABLES_FACULTATIVES else "non"
                for variable in NOMS_COLONNES_DATAFRAME
            ],
        }
    )


# ----------------------------------------------------------------------------------------
# 2. VALEURS MANQUANTES
# ----------------------------------------------------------------------------------------

def compter_valeurs_manquantes(soumissions, anomalies_dates):
    """Compte les valeurs manquantes de chaque colonne et indique si l'absence est autorisée."""
    nombre = len(soumissions)
    lignes = []

    for variable in NOMS_COLONNES_DATAFRAME:
        manquantes = int(soumissions[variable].isna().sum())

        # Une valeur non convertible en date est NaT dans le DataFrame : ce n'est pas une cellule vide.
        if variable in VARIABLES_TEMPORELLES:
            manquantes -= len(anomalies_dates.get(variable, []))

        if manquantes == 0:
            statut = "aucune"
        elif variable in VARIABLES_FACULTATIVES:
            statut = "absence autorisée"
        else:
            statut = "absence non autorisée"

        lignes.append(
            {
                "variable": variable,
                "manquantes": manquantes,
                "part_manquantes": manquantes / nombre if nombre else 0.0,
                "statut_manquants": statut,
            }
        )

    return pd.DataFrame(lignes)


# ----------------------------------------------------------------------------------------
# 3. VALEURS NON CONVERTIBLES ET VALEURS HORS PLAGE
# ----------------------------------------------------------------------------------------

def convertir_colonnes_numeriques(soumissions):
    """Convertit les colonnes numériques en nombres, sans modifier le DataFrame reçu."""
    converti = soumissions.copy()
    anomalies = {}

    for colonne in VARIABLES_A_ENCODER_NUMERIQUEMENT:
        texte = soumissions[colonne].astype("string").str.strip()
        convertible_en_nombre = texte.str.fullmatch(MOTIF_NOMBRE).fillna(False).astype(bool)

        nombres = pd.to_numeric(
            texte.where(convertible_en_nombre).str.replace(",", ".", regex=False),
            errors="coerce",
        )
        converti[colonne] = nombres.to_numpy(dtype="float64", na_value=float("nan"))

        non_convertibles = texte.notna() & ~convertible_en_nombre
        if non_convertibles.any():
            anomalies[colonne] = soumissions.index[non_convertibles].tolist()

    return converti, anomalies


def detecter_hors_plage(soumissions):
    """Repère les valeurs numériques hors plage."""
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    lignes = []

    for colonne in VARIABLES_A_ENCODER_NUMERIQUEMENT:
        valeurs = numeriques[colonne]
        hors_bornes, non_entiere = _classer_valeurs(valeurs, colonne)

        for masque, motif in ((hors_bornes, "hors des bornes"), (non_entiere, "non entière")):
            for index, valeur in valeurs[masque].items():
                lignes.append({"index": index, "colonne": colonne, "valeur": valeur, "motif": motif})

    ordre = {colonne: rang for rang, colonne in enumerate(VARIABLES_A_ENCODER_NUMERIQUEMENT)}
    lignes.sort(key=lambda ligne: (ordre[ligne["colonne"]], ligne["index"]))

    return pd.DataFrame(lignes, columns=["index", "colonne", "valeur", "motif"])


# ----------------------------------------------------------------------------------------
# 4. VALEURS À EXAMINER
# ----------------------------------------------------------------------------------------

def detecter_valeurs_a_examiner(soumissions):
    """Repère les valeurs valides qui dépassent les seuils de vigilance."""
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    lignes = []

    for colonne, seuil in SEUILS_VIGILANCE.items():
        valeurs = numeriques[colonne]
        hors_bornes, non_entiere = _classer_valeurs(valeurs, colonne)
        a_examiner = valeurs.notna() & ~hors_bornes & ~non_entiere & (valeurs > seuil)

        for index, valeur in valeurs[a_examiner].items():
            lignes.append({"index": index, "colonne": colonne, "valeur": valeur, "seuil": seuil})

    return pd.DataFrame(lignes, columns=["index", "colonne", "valeur", "seuil"])


# ----------------------------------------------------------------------------------------
# 5. INCOHÉRENCES, SOUMISSIONS ATYPIQUES OU RÉPÉTÉES
# ----------------------------------------------------------------------------------------

def detecter_incoherences(soumissions):
    """Recherche les incohérences entre les variables d'une même soumission.

    Les dates doivent avoir été converties au préalable.
    """
    _exiger_dates_converties(soumissions)
    numeriques, _ = convertir_colonnes_numeriques(soumissions)

    commandes = numeriques["nombre_commandes_12_mois"]
    problemes = numeriques["nombre_problemes_12_mois"]
    jour_soumission = soumissions["horodateur"].dt.normalize()
    derniere_commande = soumissions["date_derniere_commande"]
    date_limite = jour_soumission - pd.DateOffset(months=MOIS_COHERENCE_COMMANDE)

    dates_convertibles = jour_soumission.notna() & derniere_commande.notna()
    commandes_convertibles = dates_convertibles & commandes.notna()

    # Seules les notes valides (entières, de 1 à 5) sont comparées.
    satisfaction = _extraire_valeurs_valides(numeriques, COLONNE_CIBLE).reindex(soumissions.index)
    intention = _extraire_valeurs_valides(numeriques, "intention_reutilisation").reindex(soumissions.index)

    masques = {
        "derniere_commande_apres_la_soumission": (
            dates_convertibles & (derniere_commande > jour_soumission)
        ),
        "problemes_plus_nombreux_que_commandes": (
            commandes.notna() & problemes.notna() & (problemes > commandes)
        ),
        "aucune_commande_mais_derniere_commande_recente": (
            commandes_convertibles
            & (commandes == 0)
            & (derniere_commande >= date_limite)
            & (derniere_commande <= jour_soumission)
        ),
        "commandes_mais_derniere_commande_ancienne": (
            commandes_convertibles & (commandes >= 1) & (derniere_commande < date_limite)
        ),
        "satisfaction_et_intention_opposees": (
            satisfaction.notna() & intention.notna()
            & ((satisfaction - intention).abs() >= ECART_SATISFACTION_INTENTION)
        ),
    }

    return {regle: soumissions.index[masques[regle]].tolist() for regle in LIBELLES_INCOHERENCES}


def detecter_soumissions_uniformes(soumissions):
    """Repère les soumissions dont les neuf notes de la grille d'évaluation sont identiques."""
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    grille = numeriques[VARIABLES_GRILLE_EVALUATION]

    uniformes = grille.notna().all(axis=1) & (grille.nunique(axis=1) == 1)

    return soumissions.index[uniformes].tolist()


def detecter_doublons(soumissions):
    """Repère les soumissions identiques et les doublons probables."""
    colonnes = [colonne for colonne in soumissions.columns if colonne != "horodateur"]

    groupes = [
        sorted(index.tolist())
        for index in soumissions.groupby(colonnes, dropna=False, sort=False).groups.values()
        if len(index) > 1
    ]
    groupes.sort(key=lambda groupe: groupe[0])

    # Les lignes d'un groupe étant identiques, la première suffit pour lire les commentaires.
    avec_commentaire = [
        groupe
        for groupe in groupes
        if _commentaire_renseigne(soumissions.loc[groupe[0], VARIABLES_TEXTUELLES]).any()
    ]

    return {"lignes_identiques": groupes, "doublons_probables": avec_commentaire}


# ----------------------------------------------------------------------------------------
# 6. DONNÉES PERSONNELLES
# ----------------------------------------------------------------------------------------

def trouver_elements_personnels(texte):
    """Repère les adresses e-mail, numéros de téléphone et liens web dans un texte."""
    trouves = []

    for type_donnee, motif in MOTIFS_DONNEES_PERSONNELLES.items():
        for correspondance in re.finditer(motif, texte):
            fin = len(correspondance.group().rstrip(PONCTUATION_FINALE)) + correspondance.start()
            trouves.append((correspondance.start(), fin, type_donnee))

    trouves.sort(key=lambda element: (element[0], -element[1], element[2]))

    elements = []
    fin_precedente = 0

    for debut, fin, type_donnee in trouves:
        if debut >= fin_precedente:
            elements.append((debut, fin, type_donnee))
            fin_precedente = fin

    return elements


def detecter_donnees_personnelles(soumissions):
    """Repère les adresses e-mail, numéros de téléphone et liens web dans les commentaires libres.

    Le texte détecté n'est jamais renvoyé.
    """
    trouvailles = []

    for colonne in VARIABLES_TEXTUELLES:
        for index, texte in soumissions[colonne].dropna().items():
            for _, _, type_donnee in trouver_elements_personnels(str(texte)):
                trouvailles.append({"index": index, "colonne": colonne, "type": type_donnee})

    return trouvailles


def compter_donnees_personnelles(soumissions):
    """Compte les données personnelles détectées dans les commentaires libres."""
    trouvailles = detecter_donnees_personnelles(soumissions)
    lignes = []

    for colonne in VARIABLES_TEXTUELLES:
        for type_donnee in MOTIFS_DONNEES_PERSONNELLES:
            index_trouves = [
                trouvaille["index"]
                for trouvaille in trouvailles
                if trouvaille["colonne"] == colonne and trouvaille["type"] == type_donnee
            ]
            lignes.append(
                {
                    "Commentaire (colonne du DataFrame)": colonne,
                    "Type de donnée personnelle": type_donnee,
                    "Nombre d'éléments détectés": len(index_trouves),
                    "Nombre de soumissions concernées": len(set(index_trouves)),
                }
            )

    lignes.append(
        {
            "Commentaire (colonne du DataFrame)": "Ensemble des commentaires",
            "Type de donnée personnelle": "Tous types",
            "Nombre d'éléments détectés": len(trouvailles),
            "Nombre de soumissions concernées": len({trouvaille["index"] for trouvaille in trouvailles}),
        }
    )

    return pd.DataFrame(lignes)


# ----------------------------------------------------------------------------------------
# 7. SYNTHÈSE ET IMPACT DES EXCLUSIONS THÉORIQUES
# ----------------------------------------------------------------------------------------

def synthese_anomalies(soumissions, anomalies_dates):
    """Résume les anomalies et points de vigilance repérés, par catégorie."""
    valeurs_non_convertibles = _fusionner_valeurs_non_convertibles(soumissions, anomalies_dates)

    # Cellule vide dans une variable obligatoire (une valeur non convertible n'est pas une cellule vide).
    manquante_obligatoire = pd.Series(False, index=soumissions.index)
    for colonne in NOMS_COLONNES_DATAFRAME:
        if colonne not in VARIABLES_FACULTATIVES:
            vide = soumissions[colonne].isna() & ~soumissions.index.isin(
                valeurs_non_convertibles.get(colonne, [])
            )
            manquante_obligatoire |= vide

    doublons = detecter_doublons(soumissions)
    incoherences = detecter_incoherences(soumissions)

    nombre = len(soumissions)

    index_probables = {index for groupe in doublons["doublons_probables"] for index in groupe}
    index_identiques = {index for groupe in doublons["lignes_identiques"] for index in groupe}

    def tableau(lignes):
        """Construit le tableau de synthèse d'une catégorie."""
        return pd.DataFrame(
            {
                "Nature": [nature for nature, _, _ in lignes],
                "Point repéré": [description for _, description, _ in lignes],
                "Nombre de soumissions concernées": [len(indices) for _, _, indices in lignes],
                "Part des soumissions": [len(indices) / nombre if nombre else 0.0 for _, _, indices in lignes],
                "Index des lignes dans le DataFrame": [indices for _, _, indices in lignes],
            }
        )

    return {
        "Valeurs manquantes": tableau([
            (
                NATURE_ANOMALIE,
                "Valeur manquante dans une variable obligatoire du questionnaire",
                soumissions.index[manquante_obligatoire].tolist(),
            ),
        ]),
        "Valeurs non convertibles ou hors plage": tableau([
            (
                NATURE_ANOMALIE,
                "Cellule du CSV non vide, mais non convertible en nombre ou en date",
                sorted({index for indices in valeurs_non_convertibles.values() for index in indices}),
            ),
            (
                NATURE_ANOMALIE,
                "Valeur numérique en dehors des limites autorisées par le questionnaire, "
                "ou décimale alors qu'un nombre entier est attendu",
                sorted(set(detecter_hors_plage(soumissions)["index"])),
            ),
        ]),
        "Valeurs à examiner": tableau([
            (
                NATURE_VIGILANCE,
                "Valeur numérique valide, mais supérieure au seuil de vigilance (à examiner)",
                sorted(set(detecter_valeurs_a_examiner(soumissions)["index"])),
            ),
        ]),
        "Incohérences entre plusieurs colonnes": tableau([
            (NATURE_ANOMALIE, LIBELLES_INCOHERENCES[regle], indices) for regle, indices in incoherences.items()
        ]),
        "Soumissions atypiques ou répétées": tableau([
            (
                NATURE_VIGILANCE,
                "Même note attribuée aux neuf critères de la grille d'évaluation (profil à examiner)",
                detecter_soumissions_uniformes(soumissions),
            ),
            (
                NATURE_VIGILANCE,
                "Soumissions identiques sur toutes les colonnes, sauf l'horodateur, "
                "sans commentaire libre renseigné",
                sorted(index_identiques - index_probables),
            ),
            (
                NATURE_ANOMALIE,
                "Soumissions identiques avec au moins un commentaire libre renseigné "
                "(doublon probable)",
                sorted(index_probables),
            ),
        ]),
        "Données personnelles dans les commentaires": tableau([
            (
                NATURE_DONNEE_PERSONNELLE,
                "Adresse e-mail, numéro de téléphone ou lien web détecté dans un commentaire libre",
                sorted({trouvaille["index"] for trouvaille in detecter_donnees_personnelles(soumissions)}),
            ),
        ]),
    }


def compter_points_par_soumission(soumissions, synthese):
    """Compte les anomalies et points de vigilance repérés pour chaque soumission.

    Les données personnelles ne sont pas comptées.
    """
    nombre = pd.Series(0, index=soumissions.index)

    for tableau in synthese.values():
        for nature, indices in zip(tableau["Nature"], tableau["Index des lignes dans le DataFrame"]):
            if nature != NATURE_DONNEE_PERSONNELLE:
                nombre += soumissions.index.isin(indices).astype(int)

    return nombre


def comparer_cible(soumissions, index_concernes):
    """Compare la satisfaction globale entre les soumissions concernées et les autres.

    Seules les notes valides sont prises en compte.
    """
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    valides = _extraire_valeurs_valides(numeriques, COLONNE_CIBLE)

    concernees = soumissions.index.isin(index_concernes)
    groupes = {
        "toutes": soumissions.index,
        "restantes": soumissions.index[~concernees],
        "concernees": soumissions.index[concernees],
    }

    lignes = {}
    for nom, index in groupes.items():
        valides_du_groupe = valides[valides.index.isin(index)]
        lignes[nom] = {
            "soumissions": len(index),
            "valeurs_valides": len(valides_du_groupe),
            "moyenne": valides_du_groupe.mean(),
            "ecart_type": valides_du_groupe.std(),
        }

    tableau = pd.DataFrame.from_dict(lignes, orient="index")
    tableau.index.name = "groupe"
    return tableau


def mesurer_groupes_de_diversite(soumissions):
    """Mesure la part de chaque groupe de répondants par rapport à sa proportion minimale attendue."""
    bilan = bilan_diversite(soumissions)
    groupes = {f"abonnement : {code}": valeurs for code, valeurs in bilan["abonnement"].items()}
    groupes["non-étudiants"] = bilan["non_etudiants"]
    return groupes


def _lister_scenarios_exclusion(synthese):
    """Liste les exclusions théoriques à simuler : chaque point, puis deux ensembles."""
    scenarios = []
    index_anomalies, index_vigilance = set(), set()

    for tableau in synthese.values():
        for nature, point, indices in zip(
            tableau["Nature"], tableau["Point repéré"], tableau["Index des lignes dans le DataFrame"]
        ):
            if nature == NATURE_ANOMALIE:
                index_anomalies.update(indices)
            elif nature == NATURE_VIGILANCE:
                index_vigilance.update(indices)
            else:
                continue
            scenarios.append((nature, point, indices))

    scenarios.append((NATURE_ENSEMBLE, ENSEMBLE_ANOMALIES, index_anomalies))
    scenarios.append((NATURE_ENSEMBLE, ENSEMBLE_ANOMALIES_ET_VIGILANCE, index_anomalies | index_vigilance))
    return scenarios


def evaluer_taille_collecte(soumissions):
    """Indique si la taille de la collecte atteint la taille minimale et la taille cible souhaitée."""
    bilan = bilan_taille_collecte(soumissions)

    if bilan["taille_cible_atteinte"]:
        return TAILLE_CIBLE_ATTEINTE
    if bilan["taille_minimale_atteinte"]:
        return TAILLE_MINIMALE_ATTEINTE
    return TAILLE_MINIMALE_NON_ATTEINTE


def mesurer_impact_exclusions(soumissions, synthese):
    """Mesure l'effet de l'exclusion théorique de chaque point repéré, puis de leur ensemble.

    Les données personnelles ne sont pas concernées.
    """
    scenarios = _lister_scenarios_exclusion(synthese)
    nombre = len(soumissions)
    moyenne_avant = comparer_cible(soumissions, []).loc["toutes", "moyenne"]

    lignes = {}
    for nature, point, indices in scenarios:
        retirees = soumissions.index.isin(list(indices))
        if not retirees.any():
            continue
        groupes = mesurer_groupes_de_diversite(soumissions[~retirees])
        restantes = comparer_cible(soumissions, list(indices)).loc["restantes"]
        lignes[point] = {
            "nature": nature,
            "soumissions_retirees": int(retirees.sum()),
            "part_retiree": retirees.sum() / nombre,
            "soumissions_restantes": int((~retirees).sum()),
            "notes_valides_restantes": int(restantes["valeurs_valides"]),
            "statut_taille": evaluer_taille_collecte(soumissions[~retirees]),
            "groupes_sous_minimum": [nom for nom, valeurs in groupes.items() if not valeurs["condition_respectee"]],
            "moyenne": restantes["moyenne"],
            "variation_moyenne": restantes["moyenne"] - moyenne_avant,
        }

    tableau = pd.DataFrame.from_dict(
        lignes,
        orient="index",
        columns=[
            "nature", "soumissions_retirees", "part_retiree", "soumissions_restantes",
            "notes_valides_restantes", "statut_taille", "groupes_sous_minimum", "moyenne", "variation_moyenne",
        ],
    )
    tableau.index.name = "point"
    return tableau


def mesurer_deplacement_composition(soumissions, synthese, nombre=5):
    """Repère les variables dont la répartition change le plus après l'exclusion théorique d'un ensemble."""
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    valides = {
        variable: _extraire_valeurs_valides(numeriques, variable)
        for variable in VARIABLES_A_ENCODER_NUMERIQUEMENT
    }

    colonnes_qualitatives = ["ensemble", "variable", "modalite", "part_avant", "part_apres", "deplacement"]
    colonnes_numeriques = ["ensemble", "variable", "moyenne_avant", "moyenne_apres", "deplacement"]

    def plus_deplacees(lignes, colonnes):
        tableau = pd.DataFrame(lignes, columns=colonnes).dropna(subset=["deplacement"])
        ordre = tableau["deplacement"].abs().sort_values(ascending=False, kind="stable").index
        return tableau.loc[ordre].head(nombre)

    morceaux_qualitatifs, morceaux_numeriques = [], []
    for nature, ensemble, indices in _lister_scenarios_exclusion(synthese):
        retirees = soumissions.index.isin(list(indices))
        if nature != NATURE_ENSEMBLE or not retirees.any():
            continue
        restantes = soumissions.index[~retirees]

        lignes_qualitatives = []
        for variable in VARIABLES_QUALITATIVES:
            part_avant = soumissions[variable].value_counts(normalize=True)
            part_apres = soumissions.loc[restantes, variable].value_counts(normalize=True)
            part_apres = part_apres.reindex(part_avant.index, fill_value=0.0)
            ecarts = (part_apres - part_avant).round(12)
            if ecarts.empty:
                continue
            modalite = ecarts.abs().idxmax()
            lignes_qualitatives.append({
                "ensemble": ensemble,
                "variable": variable,
                "modalite": modalite,
                "part_avant": part_avant[modalite],
                "part_apres": part_apres[modalite],
                "deplacement": ecarts[modalite],
            })

        lignes_numeriques = []
        for variable, valeurs in valides.items():
            moyenne_avant = valeurs.mean()
            moyenne_apres = valeurs[valeurs.index.isin(restantes)].mean()
            ecart_type = valeurs.std()
            lignes_numeriques.append({
                "ensemble": ensemble,
                "variable": variable,
                "moyenne_avant": moyenne_avant,
                "moyenne_apres": moyenne_apres,
                "deplacement": (moyenne_apres - moyenne_avant) / ecart_type if ecart_type > 0 else float("nan"),
            })

        morceaux_qualitatifs.append(plus_deplacees(lignes_qualitatives, colonnes_qualitatives))
        morceaux_numeriques.append(plus_deplacees(lignes_numeriques, colonnes_numeriques))

    return {
        "qualitatives": (
            pd.concat(morceaux_qualitatifs, ignore_index=True)
            if morceaux_qualitatifs
            else pd.DataFrame(columns=colonnes_qualitatives)
        ),
        "numeriques": (
            pd.concat(morceaux_numeriques, ignore_index=True)
            if morceaux_numeriques
            else pd.DataFrame(columns=colonnes_numeriques)
        ),
    }


def mesurer_distribution_satisfaction(soumissions, synthese):
    """Compte les soumissions de chaque note de satisfaction globale, avant puis après l'exclusion théorique des deux ensembles.

    Seules les notes valides sont comptées.
    """
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    notes = _extraire_valeurs_valides(numeriques, COLONNE_CIBLE).astype(int)

    ensembles = {
        point: indices
        for nature, point, indices in _lister_scenarios_exclusion(synthese)
        if nature == NATURE_ENSEMBLE
    }
    exclusions = {
        "avant_exclusion": [],
        "apres_anomalies": ensembles[ENSEMBLE_ANOMALIES],
        "apres_anomalies_et_vigilance": ensembles[ENSEMBLE_ANOMALIES_ET_VIGILANCE],
    }

    distribution = pd.DataFrame(index=pd.RangeIndex(ECHELLE_MIN, ECHELLE_MAX + 1, name="note"))
    for colonne, retirees in exclusions.items():
        restantes = notes[~notes.index.isin(list(retirees))]
        distribution[colonne] = restantes.value_counts().reindex(distribution.index, fill_value=0)

    return distribution


def resumer_exploration(soumissions, anomalies_dates):
    """Rassemble tous les résultats de l'exploration."""
    return {
        "variables": decrire_variables(),
        "valeurs_manquantes": compter_valeurs_manquantes(soumissions, anomalies_dates),
        "valeurs_non_convertibles": _fusionner_valeurs_non_convertibles(soumissions, anomalies_dates),
        "hors_plage": detecter_hors_plage(soumissions),
        "valeurs_a_examiner": detecter_valeurs_a_examiner(soumissions),
        "incoherences": detecter_incoherences(soumissions),
        "soumissions_uniformes": detecter_soumissions_uniformes(soumissions),
        "doublons": detecter_doublons(soumissions),
        "donnees_personnelles": detecter_donnees_personnelles(soumissions),
        "comptage_donnees_personnelles": compter_donnees_personnelles(soumissions),
        "synthese": synthese_anomalies(soumissions, anomalies_dates),
    }
