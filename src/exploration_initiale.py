"""
exploration_initiale.py : analyse exploratoire initiale des soumissions du questionnaire.

Ce module décrit le DataFrame préparé par collecte.py.
Il repère les anomalies, les points de vigilance et les données personnelles,
puis mesure l'effet de l'exclusion théorique de chaque point repéré sur la distribution de la satisfaction globale.

Il ne corrige rien, ne supprime aucune ligne et ne modifie jamais le DataFrame reçu.
"""

import re

import pandas as pd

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
}

# Point de vigilance, pas une incohérence : les deux réponses peuvent être sincères.
LIBELLE_ECART_SATISFACTION_INTENTION = (
    f"Écart d'au moins {ECART_SATISFACTION_INTENTION} points entre la satisfaction globale "
    "et l'intention de réutilisation"
)

# Anomalie dont l'exclusion théorique conserve une soumission de chaque ensemble de soumissions identiques.
POINT_DOUBLON_PROBABLE = (
    "Soumissions identiques avec au moins un commentaire libre renseigné "
    "(doublon probable)"
)

# Nature des points repérés dans la synthèse
NATURE_ANOMALIE = "Anomalie"
NATURE_VIGILANCE = "Point de vigilance"
NATURE_DONNEE_PERSONNELLE = "Donnée personnelle"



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
    }

    return {regle: soumissions.index[masques[regle]].tolist() for regle in LIBELLES_INCOHERENCES}


def detecter_ecarts_satisfaction_intention(soumissions):
    """Repère les soumissions dont la satisfaction globale et l'intention de réutilisation sont très différentes.

    Seules les notes valides sont comparées. Ce n'est pas une incohérence : les deux réponses peuvent être sincères.
    """
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    satisfaction = _extraire_valeurs_valides(numeriques, COLONNE_CIBLE).reindex(soumissions.index)
    intention = _extraire_valeurs_valides(numeriques, "intention_reutilisation").reindex(soumissions.index)

    ecart_important = (
        satisfaction.notna() & intention.notna()
        & ((satisfaction - intention).abs() >= ECART_SATISFACTION_INTENTION)
    )

    return soumissions.index[ecart_important].tolist()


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
        "Valeurs manquantes non autorisées": tableau([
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
                LIBELLE_ECART_SATISFACTION_INTENTION,
                detecter_ecarts_satisfaction_intention(soumissions),
            ),
            (
                NATURE_VIGILANCE,
                "Même note attribuée aux neuf critères de la grille d'évaluation (profil à examiner)",
                detecter_soumissions_uniformes(soumissions),
            ),
            (
                NATURE_ANOMALIE,
                POINT_DOUBLON_PROBABLE,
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


def compter_soumissions_distinctes(soumissions, synthese):
    """Compte les soumissions présentant au moins une anomalie, au moins un point de vigilance, puis l'un ou l'autre.

    Une soumission présentant plusieurs points n'est comptée qu'une fois par ligne du tableau.
    Les données personnelles ne sont pas comptées.
    """
    anomalies, vigilance = set(), set()

    for tableau in synthese.values():
        for nature, indices in zip(tableau["Nature"], tableau["Index des lignes dans le DataFrame"]):
            if nature == NATURE_ANOMALIE:
                anomalies.update(indices)
            elif nature == NATURE_VIGILANCE:
                vigilance.update(indices)

    ensembles = {
        "Au moins une anomalie": anomalies,
        "Au moins un point de vigilance": vigilance,
        "Au moins une anomalie ou un point de vigilance": anomalies | vigilance,
    }
    nombre = len(soumissions)

    return pd.DataFrame(
        {
            "Nombre de soumissions concernées": [len(indices) for indices in ensembles.values()],
            "Part des soumissions": [len(indices) / nombre if nombre else 0.0 for indices in ensembles.values()],
        },
        index=pd.Index(list(ensembles), name="Soumissions présentant"),
    )


def _indices_doublons_a_retirer(soumissions):
    """Liste les soumissions retirées parmi les doublons probables : toutes sauf la première de chaque ensemble."""
    return [
        index
        for ensemble in detecter_doublons(soumissions)["doublons_probables"]
        for index in ensemble[1:]
    ]


def _lister_exclusions_par_point(soumissions, synthese):
    """Liste les soumissions retirées par l'exclusion théorique de chaque point : anomalies d'abord, puis points de vigilance.

    Les données personnelles ne sont pas concernées (elles sont masquées, non exclues).
    Un point qui ne concerne aucune soumission n'est pas listé.
    """
    exclusions = {NATURE_ANOMALIE: [], NATURE_VIGILANCE: []}

    for tableau in synthese.values():
        for nature, point, indices in zip(
            tableau["Nature"], tableau["Point repéré"], tableau["Index des lignes dans le DataFrame"]
        ):
            if nature not in exclusions:
                continue

            # Doublon probable : on conserve une soumission de chaque ensemble et on retire les autres.
            if point == POINT_DOUBLON_PROBABLE:
                indices = _indices_doublons_a_retirer(soumissions)

            if len(indices) > 0:
                exclusions[nature].append((point, sorted(set(indices))))

    return [
        (nature, point, indices)
        for nature in (NATURE_ANOMALIE, NATURE_VIGILANCE)
        for point, indices in exclusions[nature]
    ]


def mesurer_distribution_par_point(soumissions, synthese):
    """Mesure l'effet de l'exclusion théorique de chaque point repéré, pris isolément, sur la satisfaction globale.

    Renvoie deux tableaux :
    - le nombre de soumissions de chaque note de satisfaction globale avant toute exclusion ;
    - une ligne par point concernant au moins une soumission : sa nature, le nombre de soumissions retirées
      et le nombre de soumissions retirées pour chaque note de satisfaction globale (note_1 à note_5).

    Seules les notes valides sont comptées. Pour les doublons probables, une soumission de chaque ensemble est conservée.
    """
    numeriques, _ = convertir_colonnes_numeriques(soumissions)
    notes = _extraire_valeurs_valides(numeriques, COLONNE_CIBLE).astype(int)
    echelle = pd.RangeIndex(ECHELLE_MIN, ECHELLE_MAX + 1, name="note")

    avant = notes.value_counts().reindex(echelle, fill_value=0)

    lignes = []
    points = []
    for nature, point, indices in _lister_exclusions_par_point(soumissions, synthese):
        retirees = notes[notes.index.isin(indices)].value_counts().reindex(echelle, fill_value=0)
        lignes.append(
            {
                "nature": nature,
                "soumissions_retirees": len(indices),
                **{f"note_{note}": int(retirees[note]) for note in echelle},
            }
        )
        points.append(point)

    colonnes = ["nature", "soumissions_retirees", *[f"note_{note}" for note in echelle]]
    retirees_par_point = pd.DataFrame(lignes, index=pd.Index(points, name="point"), columns=colonnes)

    return avant, retirees_par_point


def resumer_exploration(soumissions, anomalies_dates):
    """Rassemble tous les résultats de l'exploration."""
    return {
        "variables": decrire_variables(),
        "valeurs_manquantes": compter_valeurs_manquantes(soumissions, anomalies_dates),
        "valeurs_non_convertibles": _fusionner_valeurs_non_convertibles(soumissions, anomalies_dates),
        "hors_plage": detecter_hors_plage(soumissions),
        "valeurs_a_examiner": detecter_valeurs_a_examiner(soumissions),
        "incoherences": detecter_incoherences(soumissions),
        "ecarts_satisfaction_intention": detecter_ecarts_satisfaction_intention(soumissions),
        "soumissions_uniformes": detecter_soumissions_uniformes(soumissions),
        "doublons": detecter_doublons(soumissions),
        "donnees_personnelles": detecter_donnees_personnelles(soumissions),
        "comptage_donnees_personnelles": compter_donnees_personnelles(soumissions),
        "synthese": synthese_anomalies(soumissions, anomalies_dates),
    }
