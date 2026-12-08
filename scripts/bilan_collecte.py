"""
bilan_collecte.py : bilan de la collecte d'un fichier CSV d'observations (taille, période, structure, diversité).

Le bilan est calculé par `calculer_bilan_collecte` (il renvoie des valeurs, rien ne s'affiche) ; ce script l'affiche dans le terminal, et
`scripts/generer_rapports.py` s'en sert pour la synthèse des résultats. Les contrôles automatiques des fonctions de la collecte
sont dans tests/test_collecte.py ; ce script vérifie, lui, les conditions de la collecte sur le fichier de données.

Utilisation, depuis le dossier du projet, avec l'environnement du projet :
    python scripts/bilan_collecte.py                              (fichier brut : donnees/raw/soumissions_brutes.csv ; à défaut, la copie anonymisée)
    python scripts/bilan_collecte.py donnees/raw/soumissions_anonymisees.csv

Code de sortie : 0 si toutes les conditions de la collecte sont respectées, 1 sinon, 2 si le fichier est introuvable.
"""

import logging
import sys
from pathlib import Path
from typing import Any

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from sources.collecte import (  # noqa: E402
    bilan_diversite,
    bilan_taille_collecte,
    charger_soumissions_brutes,
    convertir_dates,
    detecter_ecarts_choix_questionnaire,
    periode_collecte,
    renommer_colonnes_dataframe,
)
from sources.config import FICHIER_SOUMISSIONS_BRUTES  # noqa: E402

logger = logging.getLogger(__name__)

FICHIER_ANONYMISE = RACINE / "donnees" / "raw" / "soumissions_anonymisees.csv"


def calculer_bilan_collecte(fichier: Path | str) -> dict[str, Any]:
    """Calcule le bilan de la collecte du CSV indiqué (sur le DataFrame) et le renvoie, sans rien afficher.

    Les conditions non respectées sont listées dans « conditions_non_respectees » : taille minimale, valeurs du CSV non convertibles en date,
    discordances avec le questionnaire diffusé, proportions minimales des abonnements et des non-étudiants. La taille cible souhaitée
    est un objectif, pas une condition : son écart est dans « taille ».
    """
    brutes = charger_soumissions_brutes(fichier)
    brutes_initiales = brutes.copy(deep=True)
    renommees = renommer_colonnes_dataframe(brutes)
    converties, anomalies = convertir_dates(renommees)
    taille = bilan_taille_collecte(renommees)
    periode = periode_collecte(converties)
    ecarts = detecter_ecarts_choix_questionnaire(renommees)
    diversite = bilan_diversite(renommees)

    non_respectees: list[str] = []
    if not taille["taille_minimale_atteinte"]:
        non_respectees.append(f"taille minimale non atteinte ({taille['taille_collecte']} observations pour {taille['taille_minimale']})")
    if anomalies:
        non_respectees.append("valeurs du CSV non convertibles en date")
    if ecarts:
        non_respectees.append("discordances entre le DataFrame et le questionnaire diffusé")
    for code, valeurs in diversite["abonnement"].items():
        if not valeurs["condition_respectee"]:
            non_respectees.append(f"proportion minimale non respectée pour l'abonnement « {code} »")
    if not diversite["non_etudiants"]["condition_respectee"]:
        non_respectees.append("proportion minimale de non-étudiants non respectée")

    logger.info("Bilan de la collecte de %s : %d observation(s), %d condition(s) non respectée(s)", Path(fichier).name, brutes.shape[0], len(non_respectees))
    return {
        "fichier": str(fichier),
        "nb_observations": int(brutes.shape[0]),
        "nb_colonnes": int(brutes.shape[1]),
        "valeurs_manquantes": int(brutes.isna().sum().sum()),
        "types_colonnes": sorted({str(type_) for type_ in brutes.dtypes}),
        "colonnes": [str(colonne) for colonne in renommees.columns],
        "anomalies_dates": anomalies,
        "taille": taille,
        "periode": periode,
        "ecarts_questionnaire": ecarts,
        "diversite": diversite,
        "brut_inchange": bool(brutes.equals(brutes_initiales)),
        "conditions_non_respectees": non_respectees,
    }


def afficher_bilan_collecte(fichier: Path | str) -> bool:
    """Affiche le bilan de la collecte du CSV indiqué ; renvoie True quand toutes les conditions de la collecte sont respectées."""
    bilan = calculer_bilan_collecte(fichier)
    colonnes = bilan["colonnes"]

    print(f"\nFichier CSV : {fichier}")
    print(f"Observations lues dans le CSV : {bilan['nb_observations']} | Colonnes lues dans le CSV : {bilan['nb_colonnes']}")
    print(f"Valeurs manquantes dans le DataFrame (cellules vides du CSV) : {bilan['valeurs_manquantes']}")
    print("Types des colonnes du DataFrame à la lecture :", bilan["types_colonnes"])

    print("\nStructure du DataFrame :")
    print("  En-têtes du CSV vérifiés ; colonnes du DataFrame renommées.")
    print("  Colonnes du DataFrame :", ", ".join(colonnes[:4]), "...", colonnes[-1])
    print(
        "  Valeurs du CSV non convertibles en date (index du DataFrame ; ligne du CSV = index + 2) :",
        bilan["anomalies_dates"] if bilan["anomalies_dates"] else "aucune",
    )

    taille = bilan["taille"]
    periode = bilan["periode"]
    print("\nBilan de la collecte (calculé sur le DataFrame) :")
    print(
        f"  Taille de la collecte : {taille['taille_collecte']} observations (lignes du DataFrame) | "
        f"Taille minimale définie : {taille['taille_minimale']} "
        f"({'atteinte' if taille['taille_minimale_atteinte'] else 'non atteinte'}) | "
        f"Taille cible souhaitée : {taille['taille_cible']} "
        f"({'atteinte' if taille['taille_cible_atteinte'] else 'non atteinte'})"
    )
    print(f"  Observations manquantes pour atteindre la taille cible souhaitée : {taille['manque_pour_taille_cible']}")
    print(f"  Période de collecte : du {periode['debut']:%d/%m/%Y} au {periode['fin']:%d/%m/%Y} ({periode['nb_jours']} jours)")
    print("  Comparaison du DataFrame au questionnaire diffusé :", bilan["ecarts_questionnaire"] if bilan["ecarts_questionnaire"] else "aucune discordance")

    print("  Répartition par abonnement :")
    for code, valeurs in bilan["diversite"]["abonnement"].items():
        print(
            f"    {code} : {valeurs['nombre']} observations "
            f"({valeurs['part']:.0%}) | "
            f"Proportion minimale attendue : {valeurs['part_minimale']:.0%} "
            f"({'condition respectée' if valeurs['condition_respectee'] else 'condition non respectée'})"
        )
    non_etudiants = bilan["diversite"]["non_etudiants"]
    print(
        f"  Non-étudiants : {non_etudiants['nombre']} observations "
        f"({non_etudiants['part']:.0%}) | "
        f"Proportion minimale attendue : {non_etudiants['part_minimale']:.0%} "
        f"({'condition respectée' if non_etudiants['condition_respectee'] else 'condition non respectée'})"
    )

    print("\nDataFrame brut inchangé en mémoire :", bilan["brut_inchange"])
    if bilan["conditions_non_respectees"]:
        print("\nConditions de la collecte NON respectées :")
        for condition in bilan["conditions_non_respectees"]:
            print(f"  - {condition}")
    else:
        print("\nConditions de la collecte : toutes respectées.")
    return not bilan["conditions_non_respectees"]


def choisir_fichier(arguments: list[str]) -> Path | None:
    """Fichier à examiner : celui qui est indiqué ; sinon le fichier brut ; à défaut, la copie anonymisée (None si rien n'existe)."""
    if arguments:
        return Path(arguments[0])
    brut = Path(FICHIER_SOUMISSIONS_BRUTES)
    if brut.exists():
        return brut
    if FICHIER_ANONYMISE.exists():
        print(f"Le fichier brut est absent ({brut}) : le bilan porte sur la copie anonymisée, qui contient les mêmes observations.")
        return FICHIER_ANONYMISE
    return None


def main(arguments: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s : %(message)s")
    fichier = choisir_fichier(sys.argv[1:] if arguments is None else arguments)
    if fichier is None or not fichier.exists():
        print(f"Fichier absent : {fichier or Path(FICHIER_SOUMISSIONS_BRUTES)}. Indiquer un CSV : python scripts/bilan_collecte.py donnees/raw/soumissions_anonymisees.csv")
        return 2
    return 0 if afficher_bilan_collecte(fichier) else 1


if __name__ == "__main__":
    sys.exit(main())
