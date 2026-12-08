"""
bilan_collecte.py : affiche le bilan de la collecte d'un fichier CSV de soumissions (taille, période, structure, diversité).

Ce n'est pas un test : le script ne vérifie rien, il écrit le bilan de la collecte dans le terminal. Les contrôles automatiques
de la collecte sont dans tests/test_collecte.py.

Utilisation, depuis le dossier du projet, avec l'environnement du projet :
    python scripts/bilan_collecte.py                              (fichier brut : data/raw/soumissions_brutes.csv)
    python scripts/bilan_collecte.py data/raw/soumissions_anonymisees.csv
"""

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from src.collecte import (  # noqa: E402
    bilan_diversite,
    bilan_taille_collecte,
    charger_soumissions_brutes,
    convertir_dates,
    detecter_ecarts_choix_questionnaire,
    periode_collecte,
    renommer_colonnes_dataframe,
)
from src.config import FICHIER_SOUMISSIONS_BRUTES  # noqa: E402


def afficher_bilan_collecte(fichier):
    """Affiche le bilan de la collecte du CSV indiqué (calculé sur le DataFrame)."""
    brutes = charger_soumissions_brutes(fichier)
    brutes_initiales = brutes.copy(deep=True)

    print(f"\nFichier CSV : {fichier}")
    print(
        f"Soumissions lues dans le CSV : {brutes.shape[0]} | "
        f"Colonnes lues dans le CSV : {brutes.shape[1]}"
    )
    print(
        "Valeurs manquantes dans le DataFrame (cellules vides du CSV) : "
        f"{int(brutes.isna().sum().sum())}"
    )
    print(
        "Types des colonnes du DataFrame à la lecture :",
        sorted({str(type_) for type_ in brutes.dtypes})
    )

    soumissions_renommees = renommer_colonnes_dataframe(brutes)

    print("\nStructure du DataFrame :")
    print("  En-têtes du CSV vérifiés ; colonnes du DataFrame renommées.")
    print(
        "  Colonnes du DataFrame :",
        ", ".join(soumissions_renommees.columns[:4]),
        "...",
        soumissions_renommees.columns[-1]
    )

    converties, anomalies = convertir_dates(soumissions_renommees)

    print(
        "  Valeurs du CSV non convertibles en date (index du DataFrame ; ligne du CSV = index + 2) :",
        anomalies if anomalies else "aucune"
    )

    print("\nBilan de la collecte (calculé sur le DataFrame) :")

    bilan_taille = bilan_taille_collecte(soumissions_renommees)

    print(
        f"  Taille de la collecte : {bilan_taille['taille_collecte']} soumissions (lignes du DataFrame) | "
        f"Taille minimale définie : {bilan_taille['taille_minimale']} "
        f"({'atteinte' if bilan_taille['taille_minimale_atteinte'] else 'non atteinte'}) | "
        f"Taille cible souhaitée : {bilan_taille['taille_cible']} "
        f"({'atteinte' if bilan_taille['taille_cible_atteinte'] else 'non atteinte'})"
    )
    print(
        f"  Soumissions manquantes pour atteindre la taille cible souhaitée : "
        f"{bilan_taille['manque_pour_taille_cible']}"
    )

    periode = periode_collecte(converties)

    print(
        f"  Période de collecte : du {periode['debut']:%d/%m/%Y} "
        f"au {periode['fin']:%d/%m/%Y} "
        f"({periode['nb_jours']} jours)"
    )

    ecarts_choix = detecter_ecarts_choix_questionnaire(soumissions_renommees)

    print(
        "  Comparaison du DataFrame au questionnaire diffusé :",
        ecarts_choix if ecarts_choix else "aucune discordance"
    )

    diversite = bilan_diversite(soumissions_renommees)

    print("  Répartition par abonnement :")

    for code, valeurs in diversite["abonnement"].items():
        print(
            f"    {code} : {valeurs['nombre']} soumissions "
            f"({valeurs['part']:.0%}) | "
            f"Proportion minimale attendue : {valeurs['part_minimale']:.0%} "
            f"({'condition respectée' if valeurs['condition_respectee'] else 'condition non respectée'})"
        )

    non_etudiants = diversite["non_etudiants"]

    print(
        f"  Non-étudiants : {non_etudiants['nombre']} soumissions "
        f"({non_etudiants['part']:.0%}) | "
        f"Proportion minimale attendue : {non_etudiants['part_minimale']:.0%} "
        f"({'condition respectée' if non_etudiants['condition_respectee'] else 'condition non respectée'})"
    )

    print(
        "\nDataFrame brut inchangé en mémoire :",
        brutes.equals(brutes_initiales)
    )


def main():
    fichier = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(FICHIER_SOUMISSIONS_BRUTES)
    if not fichier.exists():
        sys.exit(f"Fichier absent : {fichier}. Indiquer un CSV : python scripts/bilan_collecte.py data/raw/soumissions_anonymisees.csv")
    afficher_bilan_collecte(fichier)


if __name__ == "__main__":
    main()
