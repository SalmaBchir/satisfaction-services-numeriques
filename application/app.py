"""
app.py : application de prédiction de la note de satisfaction globale d'un utilisateur d'Amazon France.

Lancement : double-clic sur application/lancer_app.bat (Windows) ou « python application/lancer_app.py » (tous postes) : le lanceur prépare l'environnement
au premier lancement, puis démarre l'application avec « streamlit run application/app.py ».

L'application suit le parcours : formulaire -> contrôles -> prédiction -> explication. Elle recharge le modèle retenu (notebook 06) et la
référence de l'explication (notebook 07) ; elle n'entraîne rien et n'enregistre aucune réponse. Les calculs sont dans sources/saisie.py
(saisie, contrôles, observation) et sources/explicabilite.py (contributions SHAP) ; ce fichier ne contient que l'interface.
"""

import sys
from datetime import date
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from sources.collecte import formater_decimal, formater_pourcentage  # noqa: E402
from sources.config import (  # noqa: E402
    CODES_REPONSES,
    FICHIER_MODELE_NOTE,
    FICHIER_REFERENCE_EXPLICATION,
    PLAGES_VALIDES,
)
from sources.explicabilite import calculer_contributions, charger_reference, nom_variable  # noqa: E402
from sources.modelisation import charger_modele  # noqa: E402
from sources.saisie import (  # noqa: E402
    CLE_CONTACT_SERVICE_CLIENT,
    CLE_DATE_DERNIERE_COMMANDE,
    COLONNE_NOTE_ASSISTANCE,
    DATE_MINIMALE,
    NOTES_POSSIBLES,
    choisir_observation_initiale,
    construire_observation,
    intitule_question,
    saisie_depuis_observation,
    texte_valeur,
    variables_de_la_grille,
    verifier_ressources,
    verifier_saisie,
    verifier_versions,
)

# Première commande Streamlit du script : la configuration de la page précède tout affichage.
st.set_page_config(page_title="Satisfaction globale – Amazon France", layout="centered")

NB_FACTEURS_AFFICHES = 6  # nombre de variables nommées dans le graphique des contributions ; les autres sont réunies

DESCRIPTIONS_MODELES = {"LogisticAT": "régression logistique ordinale"}

# Palette des notebooks : une teinte bleue pour les valeurs ordonnées ; bleu et orange pour les contributions qui font monter ou baisser
# la note de satisfaction globale prédite.
COULEUR_PROBABILITE = "#86b6ef"
COULEUR_PROBABILITE_MAXIMALE = "#2a78d6"
COULEUR_COURBE = "#104281"
COULEUR_SEUIL = "#8c8b86"
COULEUR_HAUSSE = "#2a78d6"
COULEUR_BAISSE = "#eb6834"
COULEUR_TEXTE = "#0b0b0b"
COULEUR_TEXTE_SECONDAIRE = "#52514e"
COULEUR_QUADRILLAGE = "#e6e5e1"
STYLE_GRAPHIQUES = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": COULEUR_QUADRILLAGE,
    "axes.labelcolor": COULEUR_TEXTE_SECONDAIRE,
    "xtick.color": COULEUR_TEXTE_SECONDAIRE,
    "ytick.color": COULEUR_TEXTE_SECONDAIRE,
    "text.color": COULEUR_TEXTE,
    "axes.titlecolor": COULEUR_TEXTE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.grid": False,
    "font.size": 9,
    "figure.dpi": 110,
}
GRADUATIONS = FuncFormatter(lambda valeur, _: formater_decimal(valeur, 2).replace("-", "−"))  # virgule décimale, vrai signe moins


# ----------------------------------------------------------------------------------------
# 1. CHARGEMENT DU MODÈLE ET DE LA RÉFÉRENCE
# ----------------------------------------------------------------------------------------

@st.cache_resource(show_spinner="Chargement du modèle…")
def charger_ressources():
    """Charge une seule fois le modèle retenu et la référence de l'explication, et vérifie qu'ils vont ensemble."""
    modele_enregistre = charger_modele(FICHIER_MODELE_NOTE)
    reference_enregistree = charger_reference(FICHIER_REFERENCE_EXPLICATION)
    verifier_ressources(modele_enregistre, reference_enregistree)
    return modele_enregistre, reference_enregistree


# ----------------------------------------------------------------------------------------
# 2. FORMULAIRE
# ----------------------------------------------------------------------------------------

def _choix(variable, initiale):
    """Affiche la question à choix d'une variable qualitative, avec les réponses du questionnaire."""
    reponses = list(CODES_REPONSES[variable])
    return st.selectbox(intitule_question(variable), reponses, index=reponses.index(initiale[variable]), key=variable)


def _nombre(variable, initiale):
    """Affiche la question d'un nombre entier, dans les bornes du questionnaire."""
    minimum, maximum = PLAGES_VALIDES[variable]
    return st.number_input(
        intitule_question(variable), min_value=minimum, max_value=maximum, value=initiale[variable], step=1, key=variable
    )


def _note(variable, initiale, aide=None):
    """Affiche une échelle de 1 à 5."""
    return st.slider(intitule_question(variable), min(NOTES_POSSIBLES), max(NOTES_POSSIBLES), initiale[variable], key=variable, help=aide)


def afficher_formulaire(initiale, aujourdhui):
    """Affiche le formulaire (quatre blocs) et donne : le bouton « Prédire » vient-il d'être cliqué ?, et la saisie.

    Les widgets sont ordinaires (sans st.form) : la question sur la note du service client apparaît dès que la case est cochée. Chaque
    réponse garde sa valeur d'une exécution à l'autre (clé du widget) ; le calcul n'a lieu qu'au clic sur « Prédire ».
    Les questions suivent l'ordre du questionnaire (dictionnaire des variables).
    """
    saisie = {}
    st.subheader("1. Profil")
    saisie["age"] = _nombre("age", initiale)
    saisie["statut_professionnel"] = _choix("statut_professionnel", initiale)
    saisie["zone_residence"] = _choix("zone_residence", initiale)
    saisie["aisance_numerique"] = _note("aisance_numerique", initiale, "1 : pas du tout à l'aise ; 5 : très à l'aise")

    st.subheader("2. Usage d'Amazon France")
    saisie["abonnement"] = _choix("abonnement", initiale)
    saisie["equipement_numerique"] = _choix("equipement_numerique", initiale)
    saisie["frequence_utilisation"] = _choix("frequence_utilisation", initiale)
    saisie["nombre_commandes_12_mois"] = _nombre("nombre_commandes_12_mois", initiale)
    saisie["duree_session_minutes"] = _nombre("duree_session_minutes", initiale)
    saisie["nombre_problemes_12_mois"] = _nombre("nombre_problemes_12_mois", initiale)
    saisie[CLE_DATE_DERNIERE_COMMANDE] = st.date_input(
        intitule_question(CLE_DATE_DERNIERE_COMMANDE),
        value=initiale[CLE_DATE_DERNIERE_COMMANDE],
        min_value=DATE_MINIMALE,
        max_value=aujourdhui,
        format="DD/MM/YYYY",
        key=CLE_DATE_DERNIERE_COMMANDE,
    )
    st.caption(f"La récence de la dernière commande est calculée à partir de la date du jour ({aujourdhui:%d/%m/%Y}).")

    st.subheader("3. Évaluation des aspects d'Amazon France")
    st.caption("Notez chaque aspect de 1 à 5.")
    for variable in variables_de_la_grille():
        saisie[variable] = _note(variable, initiale)

    st.subheader("4. Service client")
    saisie[CLE_CONTACT_SERVICE_CLIENT] = st.checkbox(
        "J'ai déjà contacté le service client d'Amazon (chat, téléphone ou e-mail)",
        value=initiale[CLE_CONTACT_SERVICE_CLIENT],
        key=CLE_CONTACT_SERVICE_CLIENT,
    )
    if saisie[CLE_CONTACT_SERVICE_CLIENT]:
        notes = list(NOTES_POSSIBLES)
        note_initiale = initiale[COLONNE_NOTE_ASSISTANCE]
        saisie[COLONNE_NOTE_ASSISTANCE] = st.selectbox(
            intitule_question(COLONNE_NOTE_ASSISTANCE),
            notes,
            index=None if note_initiale is None else notes.index(note_initiale),
            placeholder="Choisir une note de 1 à 5",
            help="Obligatoire : choisissez une note de 1 à 5.",
            key=COLONNE_NOTE_ASSISTANCE,
        )
    else:
        saisie[COLONNE_NOTE_ASSISTANCE] = None  # aucun contact : la question n'est pas posée

    envoye = st.button("Prédire", type="primary")
    return envoye, saisie


# ----------------------------------------------------------------------------------------
# 3. GRAPHIQUES
# ----------------------------------------------------------------------------------------

def tracer_probabilites(probabilites, classes, classe_predite):
    """Trace la distribution prédite : une barre par note (probabilité), la courbe des probabilités cumulées et le seuil de 50 %.

    La note prédite par le modèle est la première note dont la probabilité cumulée atteint 50 % : sa barre est en bleu moyen et un
    repère entoure son point sur la courbe.
    """
    cumulees = probabilites.cumsum()
    position_predite = classes.index(classe_predite)
    with plt.rc_context(STYLE_GRAPHIQUES):
        fig, ax = plt.subplots(figsize=(7.0, 3.9), layout="constrained")
        couleurs = [COULEUR_PROBABILITE_MAXIMALE if classe == classe_predite else COULEUR_PROBABILITE for classe in classes]
        ax.bar(range(len(classes)), probabilites, color=couleurs, width=0.62, zorder=2)
        ax.axhline(0.5, color=COULEUR_SEUIL, linestyle="--", linewidth=1.2, zorder=3)
        ax.plot(range(len(classes)), cumulees, color=COULEUR_COURBE, linewidth=1.6, marker="o", markersize=4, zorder=4)
        ax.plot(
            [position_predite],
            [cumulees[position_predite]],
            linestyle="none",
            marker="o",
            markersize=11,
            markerfacecolor="none",
            markeredgecolor=COULEUR_COURBE,
            markeredgewidth=1.8,
            zorder=5,
        )
        ax.text(
            position_predite - 0.14,
            cumulees[position_predite] + 0.06,
            f"cumulée : {formater_pourcentage(cumulees[position_predite])}",
            ha="right",
            va="center",
            fontsize=8,
            color=COULEUR_COURBE,
            zorder=6,
        )
        # La probabilité de chaque note est écrite sous son numéro, pour ne pas gêner la courbe.
        ax.set_xticks(range(len(classes)), [f"{classe}\n{formater_pourcentage(probabilite)}" for classe, probabilite in zip(classes, probabilites)])
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda valeur, _: f"{round(100 * valeur)} %"))
        ax.set_xlabel("Note de satisfaction globale (et probabilité de cette note)")
        ax.set_ylabel("Probabilité")
        ax.set_title("Distribution des probabilités et note prédite")
        fig.legend(
            handles=[
                Patch(color=COULEUR_PROBABILITE, label="Probabilité de chaque note"),
                Patch(color=COULEUR_PROBABILITE_MAXIMALE, label=f"Note prédite : {classe_predite}"),
                Line2D([], [], color=COULEUR_COURBE, linewidth=1.6, marker="o", markersize=4, label="Probabilité cumulée"),
                Line2D([], [], color=COULEUR_SEUIL, linestyle="--", linewidth=1.2, label="Seuil de 50 %"),
            ],
            loc="outside lower center",
            ncol=2,
            frameon=False,
        )
    return fig


def tracer_contributions(contribution, observation, valeur_reference, note_predite):
    """Trace les contributions des NB_FACTEURS_AFFICHES variables les plus fortes, puis celles des autres variables réunies.

    Les contributions expliquent la note de satisfaction globale prédite (note_predite, un entier de 1 à 5) à partir de la valeur de référence du modèle.
    """
    principales = contribution.reindex(contribution.abs().sort_values(ascending=False, kind="stable").index)[:NB_FACTEURS_AFFICHES]
    barres = [*principales, contribution.drop(principales.index).sum()]
    etiquettes = [f"{nom_variable(variable)} = {texte_valeur(variable, observation[variable])}" for variable in principales.index]
    etiquettes.append(f"Autres variables ({len(contribution) - NB_FACTEURS_AFFICHES})")

    with plt.rc_context(STYLE_GRAPHIQUES):
        fig, ax = plt.subplots(figsize=(8.2, 3.9), layout="constrained")
        ax.barh(range(len(barres)), barres, color=[COULEUR_HAUSSE if barre >= 0 else COULEUR_BAISSE for barre in barres], height=0.62)
        for position, barre in enumerate(barres):
            ax.text(
                barre,
                position,
                f" {texte_contribution(barre, 2)} ",
                ha="left" if barre >= 0 else "right",
                va="center",
                fontsize=8,
            )
        ax.axvline(0, color=COULEUR_TEXTE_SECONDAIRE, linewidth=0.8)
        ax.set_yticks(range(len(barres)), etiquettes)
        ax.invert_yaxis()
        ax.margins(x=0.14)
        ax.xaxis.set_major_formatter(GRADUATIONS)
        ax.set_xlabel("Contribution à la note de satisfaction globale prédite")
        ax.set_title(
            f"Note de satisfaction globale prédite : {int(note_predite)} (profil saisi) ; "
            f"valeur de référence du modèle : {formater_decimal(valeur_reference, 2)}"
        )
        fig.legend(
            handles=[
                Patch(color=COULEUR_HAUSSE, label="Fait monter la note prédite"),
                Patch(color=COULEUR_BAISSE, label="Fait baisser la note prédite"),
            ],
            loc="outside lower center",
            ncol=2,
            frameon=False,
        )
    return fig


def afficher_graphique(fig):
    """Affiche une figure, puis la ferme pour ne pas encombrer la mémoire à chaque prédiction."""
    st.pyplot(fig)
    plt.close(fig)


def texte_contribution(valeur, decimales):
    """Écrit une contribution avec son signe, la virgule décimale et le vrai signe moins (« +0,12 », « −0,05 »)."""
    arrondie = round(valeur, decimales) + 0  # un zéro ne s'écrit jamais « -0,00 »
    return f"{'+' if arrondie > 0 else ''}{formater_decimal(arrondie, decimales)}".replace("-", "−")


# ----------------------------------------------------------------------------------------
# 4. RÉSULTAT
# ----------------------------------------------------------------------------------------

def afficher_resultat(modele_enregistre, reference, saisie, aujourdhui):
    """Contrôle la saisie, puis affiche la prédiction, ses probabilités et l'explication de la prédiction."""
    erreurs = verifier_saisie(saisie, aujourdhui)
    if erreurs:
        for erreur in erreurs:
            st.error(erreur)
        st.warning("Corrigez la saisie, puis cliquez de nouveau sur « Prédire » : aucune prédiction n'est calculée tant qu'elle est incorrecte.")
        return

    modele = modele_enregistre["modele"]
    variables = modele_enregistre["variables"]
    observation = construire_observation(saisie, aujourdhui, variables)
    probabilites = modele.predict_proba(observation)[0]
    classe_predite = int(modele.predict(observation)[0])
    with st.spinner("Calcul de l'explication de la prédiction…"):
        contributions, valeur_reference = calculer_contributions(modele, variables, reference, observation)
    contribution = contributions.iloc[0]
    valeurs = observation.iloc[0]

    st.divider()
    st.header("Résultat")
    st.metric("Note de satisfaction globale prédite", f"{classe_predite} sur 5")
    nom_modele = modele_enregistre["nom_modele"]
    st.caption(f"Prédite par le modèle {nom_modele} ({DESCRIPTIONS_MODELES.get(nom_modele, 'modèle de classification')}).")
    classes = list(modele.classes_)
    afficher_graphique(tracer_probabilites(probabilites, classes, classe_predite))
    plus_probable = classes[int(probabilites.argmax())]
    if plus_probable != classe_predite:
        cumulee = float(probabilites[: classes.index(classe_predite) + 1].sum())
        st.caption(
            f"La note {plus_probable} a la probabilité individuelle la plus élevée ({formater_pourcentage(probabilites.max())}). Cependant, "
            f"les probabilités des notes 1 à {classe_predite} totalisent {formater_pourcentage(cumulee)}. "
            f"Le modèle retient donc la note {classe_predite}."
        )
    st.caption(
        "Pour déterminer la note prédite, le modèle additionne les probabilités en partant de la note 1. Il retient la première note pour "
        "laquelle leur somme atteint au moins 50 %. Cette note correspond à la médiane de la distribution des probabilités. Elle peut donc "
        "être différente de celle qui présente la probabilité individuelle la plus élevée. C'est cette règle qui est utilisée pour calculer "
        "l'erreur absolue moyenne du modèle."
    )

    st.subheader(f"Les six principales contributions parmi les {len(variables)} variables utilisées par le modèle")
    st.markdown(
        "Le graphique présente les six variables qui contribuent le plus à l'écart entre la **note de satisfaction globale prédite "
        f"pour le profil saisi** ({classe_predite} sur 5) et la **valeur de référence du modèle**.\n\n"
        "La valeur de référence correspond à la moyenne des notes prédites par le modèle sur les "
        f"{len(reference)} observations d'apprentissage. Elle sert de point de comparaison pour expliquer la prédiction du profil saisi.\n\n"
        "Une contribution positive (bleu) indique que la variable augmente la note prédite du profil saisi par rapport à la "
        "valeur de référence. Une contribution négative (orange) indique qu'elle la diminue."
    )
    afficher_graphique(tracer_contributions(contribution, valeurs, valeur_reference, classe_predite))
    st.caption(
        "Les valeurs affichées à côté des six variables correspondent aux réponses saisies dans le formulaire actuel. La récence de la dernière commande "
        "et l'indicateur de contact avec le service client sont déduits des réponses au formulaire. "
        f"Les contributions des {len(variables)} variables, positives ou négatives, expliquent l'écart de "
        f"{texte_contribution(classe_predite - valeur_reference, 2)} point entre la note prédite et la valeur de référence du modèle. "
        "Elles décrivent le fonctionnement du modèle et non des relations de cause à effet."
    )

    tableau = pd.DataFrame(
        {
            "Variable": [nom_variable(variable) for variable in variables],
            "Valeur transmise au modèle": [texte_valeur(variable, valeurs[variable]) for variable in variables],
            "Contribution à la note prédite": [contribution[variable] for variable in variables],
        }
    )
    tableau = tableau.reindex(tableau["Contribution à la note prédite"].abs().sort_values(ascending=False, kind="stable").index)
    tableau["Contribution à la note prédite"] = [texte_contribution(valeur, 3) for valeur in tableau["Contribution à la note prédite"]]
    with st.expander(f"Voir les {len(variables)} variables : valeurs transmises au modèle et contributions"):
        st.dataframe(tableau, hide_index=True)

    mae = formater_decimal(modele_enregistre["metriques_test"]["mae"], 3)
    st.info(
        f"**Performance du modèle.** Erreur absolue moyenne (MAE) : {mae} point sur le jeu de test. Cela signifie que les notes prédites "
        f"s'écartent en moyenne de {mae} point des notes réellement attribuées par les utilisateurs. Cette mesure est calculée sur des "
        "observations qui n'ont pas servi à entraîner le modèle. Elle décrit une performance moyenne et ne garantit pas la même précision "
        "pour chaque prédiction. Les commentaires libres du questionnaire ne sont pas utilisés par le modèle."
    )


# ----------------------------------------------------------------------------------------
# 5. APPLICATION
# ----------------------------------------------------------------------------------------

def main():
    st.title("Prédire la note de satisfaction globale d'un utilisateur d'Amazon France")
    aujourdhui = date.today()

    try:
        modele_enregistre, reference_enregistree = charger_ressources()
    except (FileNotFoundError, ValueError) as erreur:
        st.error(str(erreur))
        st.stop()
    reference = reference_enregistree["reference"]

    nom_modele = modele_enregistre["nom_modele"]
    st.markdown(
        "Cette application estime la note de satisfaction globale d'un utilisateur d'Amazon France, sur une échelle de 1 à 5, à partir des "
        f"réponses fournies dans le formulaire. Elle utilise les {len(modele_enregistre['variables'])} variables retenues lors de la "
        "modélisation pour prédire cette note.\n\n"
        f"Le modèle retenu est {nom_modele} ({DESCRIPTIONS_MODELES.get(nom_modele, 'modèle de classification')}). La méthode SHAP permet "
        "ensuite d'expliquer chaque prédiction en mettant en évidence la contribution des différentes variables.\n\n"
        "Les réponses saisies sont utilisées uniquement pour calculer la prédiction et son explication. Elles ne sont pas sauvegardées "
        "par l'application."
    )
    for message in verifier_versions(modele_enregistre["versions"]):
        st.warning(f"{message} Les résultats peuvent différer de ceux des notebooks.")

    initiale = saisie_depuis_observation(choisir_observation_initiale(modele_enregistre["variables"], reference, aujourdhui), aujourdhui)
    st.caption("Les valeurs initiales du formulaire sont celles d'une observation réelle proche du profil médian des observations de référence.")
    envoye, saisie = afficher_formulaire(initiale, aujourdhui)
    if envoye:
        afficher_resultat(modele_enregistre, reference, saisie, aujourdhui)


main()
