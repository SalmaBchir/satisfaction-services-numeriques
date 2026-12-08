"""
verifier_projet.py : vérification globale du projet en une commande, avec un verdict clair (réussi ou échoué pour chaque étape).

Étapes, de la plus rapide à la plus lente :
  1. versions de Python et des bibliothèques (requirements*.txt) et concordance avec celles du modèle enregistré ;
  2. données : bilan et conditions de la collecte (scripts/bilan_collecte.py) sur la copie anonymisée ;
  3. exports Markdown et figures à jour, nombres du README (tests/test_resultats.py) ;
  4. synthèse des résultats à jour (scripts/generer_rapports.py --verifier) ;
  5. lanceur : fichiers, fins de ligne, Python et bibliothèques de l'environnement, port libre ;
  6. application Streamlit (tests/test_app.py : saisie, résultat, explication, démarrage réel) ;
  7. tests rapides (tous les autres tests, sans les marqués « slow ») ;
  8. types (mypy, selon mypy.ini) ;
  9. tests longs (marqués « slow » : validation croisée, SHAP, constats).
Étapes à part, à demander (elles ne tournent jamais sans l'option) :
  --typeguard   les tests rapides rejoués en vérifiant à l'exécution que chaque valeur renvoyée par sources/ a le type annoté ;
  --mutations   tests de mutation : de petites erreurs sont introduites une à une dans une COPIE du projet, et les tests doivent les
                détecter (une mutation « survivante » montre un test manquant). Le projet lui-même n'est jamais modifié.

Rien n'est réentraîné et rien n'est écrit dans le projet.

Utilisation, depuis le dossier du projet, avec l'environnement du projet (pip install -r requirements-dev.txt) :
    python scripts/verifier_projet.py                  vérification complète
    python scripts/verifier_projet.py --rapide         sans les tests longs (moins de deux minutes)
    python scripts/verifier_projet.py --mutations      vérification complète, puis les tests de mutation
    python scripts/verifier_projet.py --seulement-mutations
    python scripts/verifier_projet.py --typeguard      ajoute le contrôle des types à l'exécution

Code de sortie : 0 si toutes les étapes lancées réussissent, 1 sinon.
"""

import argparse
import importlib.metadata
import importlib.util
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
for _dossier in (RACINE, RACINE / "scripts"):
    if str(_dossier) not in sys.path:
        sys.path.insert(0, str(_dossier))

logger = logging.getLogger(__name__)

OK, ECHEC, IGNORE, ATTENTION = "OK", "ÉCHEC", "IGNORÉ", "ATTENTION"
LARGEUR_NOM = 66
DELAI_PYTEST = 1800  # secondes : au-delà, l'étape est déclarée en échec plutôt que d'attendre sans fin
BIBLIOTHEQUES_DU_MODELE = {"scikit-learn": "scikit-learn", "mord": "mord", "pandas": "pandas", "numpy": "numpy", "joblib": "joblib"}
COMMANDE_REEXPORT = "python rapports/exporter_notebooks.py, puis python scripts/generer_rapports.py"


@dataclass
class Resultat:
    """Verdict d'une étape : OK, ÉCHEC, IGNORÉ ou ATTENTION (non bloquant), une ligne de détail, des lignes d'explication et un conseil."""

    statut: str
    detail: str = ""
    lignes: list[str] = field(default_factory=list)
    conseil: str = ""


# ----------------------------------------------------------------------------------------
# 1. OUTILS
# ----------------------------------------------------------------------------------------

def environnement_enfant() -> dict[str, str]:
    """Environnement des commandes lancées : sortie en UTF-8 même sous Windows."""
    return {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def lancer(commande: list[str], dossier: Path = RACINE, delai: int = DELAI_PYTEST, env: dict[str, str] | None = None) -> tuple[int, str]:
    """Lance la commande et renvoie (code de sortie, sortie standard et d'erreur). Un délai dépassé donne le code 124."""
    logger.info("Commande : %s", " ".join(commande))
    try:
        fin = subprocess.run(commande, cwd=dossier, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=delai, env=env or environnement_enfant())
    except subprocess.TimeoutExpired:
        return 124, f"Délai de {delai} s dépassé."
    return fin.returncode, fin.stdout + fin.stderr


def lancer_pytest(arguments: list[str], dossier: Path = RACINE, typeguard: bool = False) -> tuple[int, str]:
    """Lance pytest (en silence, sans cache) ; avec typeguard, les annotations de sources/ sont vérifiées à l'exécution."""
    options = ["-q", "--no-header", "-p", "no:cacheprovider", "--tb=short"]
    if typeguard:
        code = "import sys; from typeguard import install_import_hook; install_import_hook('sources'); import pytest; sys.exit(pytest.main(sys.argv[1:]))"
        return lancer([sys.executable, "-c", code, *options, *arguments], dossier)
    return lancer([sys.executable, "-m", "pytest", *options, *arguments], dossier)


def compter(sortie: str) -> dict[str, int]:
    """Nombres de la dernière ligne du bilan de pytest : {« passed »: 175, « skipped »: 5, …}."""
    for ligne in reversed(sortie.splitlines()):
        if re.search(r"\d+ (passed|failed|error|skipped|deselected)", ligne) and " in " in ligne:
            return {mot: int(nombre) for nombre, mot in re.findall(r"(\d+) (passed|failed|errors?|skipped|deselected|xfailed|xpassed)", ligne)}
    return {}


def verdict_pytest(code: int, sortie: str, conseil: str = "") -> Resultat:
    """Verdict d'une exécution de pytest : détail chiffré, tests échoués, explication des tests ignorés."""
    nombres = compter(sortie)
    reussis, ignores = nombres.get("passed", 0), nombres.get("skipped", 0)
    detail = f"{reussis} réussi(s)"
    if ignores:
        brut_absent = "soumissions_brutes.csv est absent" in sortie
        detail += f", {ignores} ignoré(s)" + (" (fichier brut absent : normal)" if brut_absent else "")
    if code == 0:
        return Resultat(OK, detail)
    if code == 5:
        return Resultat(OK, "aucun test à lancer pour cette étape")
    echoues = [ligne for ligne in sortie.splitlines() if ligne.startswith(("FAILED ", "ERROR "))]
    if code == 124:
        return Resultat(ECHEC, "délai dépassé", [sortie.strip()], conseil)
    if not echoues:
        echoues = [ligne for ligne in sortie.splitlines() if ligne.strip()][-15:]
    return Resultat(ECHEC, f"{nombres.get('failed', 0) + nombres.get('error', 0) + nombres.get('errors', 0)} échec(s), {detail}", echoues[:25], conseil)


# ----------------------------------------------------------------------------------------
# 2. ÉTAPES
# ----------------------------------------------------------------------------------------

def version_en_nombres(texte: str) -> tuple[int, ...]:
    """« 1.9.1 » donne (1, 9, 1) ; ce qui suit la partie numérique (« rc1 », « .post2 », « +local ») est ignoré."""
    correspondance = re.match(r"\s*(\d+(?:\.\d+)*)", texte)
    return tuple(int(n) for n in correspondance.group(1).split(".")) if correspondance else ()


def respecte(installee: str, operateur: str, demandee: str) -> bool:
    """La version installée respecte-t-elle « opérateur demandée » (>=, <=, ==, !=, <, >, ~=) ?"""
    a, b = version_en_nombres(installee), version_en_nombres(demandee)
    taille = max(len(a), len(b))
    a, b = a + (0,) * (taille - len(a)), b + (0,) * (taille - len(b))
    return {">=": a >= b, "<=": a <= b, "==": a == b, "!=": a != b, "<": a < b, ">": a > b, "~=": a >= b}[operateur]


def lire_exigences(fichier: Path) -> list[tuple[str, list[tuple[str, str]]]]:
    """(paquet, [(opérateur, version), …]) de chaque ligne d'un fichier requirements ; les lignes « -r » et les commentaires sont ignorés."""
    exigences = []
    for ligne in fichier.read_text(encoding="utf-8").splitlines():
        ligne = ligne.split("#")[0].strip()
        if not ligne or ligne.startswith("-"):
            continue
        correspondance = re.match(r"^([A-Za-z0-9_.\-]+)\s*(.*)$", ligne)
        if correspondance:
            contraintes = re.findall(r"(>=|<=|==|!=|~=|<|>)\s*([0-9][0-9A-Za-z.]*)", correspondance.group(2))
            exigences.append((correspondance.group(1), contraintes))
    return exigences


def verifier_versions(options: argparse.Namespace) -> Resultat:
    """Python 3.12 ou 3.13, bibliothèques conformes à requirements*.txt, modèle enregistré avec les mêmes versions (principale.secondaire)."""
    lignes: list[str] = []
    version_python = sys.version_info[:3]
    if version_python[:2] < (3, 12):
        lignes.append(f"Python {'.'.join(map(str, version_python))} est trop ancien : le projet demande Python 3.12 ou 3.13.")
    avertissements = []
    if version_python[:2] > (3, 13):
        avertissements.append("Python au-delà de 3.13 : version non testée pour ce projet.")
    controles = 1
    for fichier in ("requirements.txt", "requirements-dev.txt"):
        for paquet, contraintes in lire_exigences(RACINE / fichier):
            controles += 1
            try:
                installee = importlib.metadata.version(paquet)
            except importlib.metadata.PackageNotFoundError:
                lignes.append(f"{paquet} n'est pas installé ({fichier}) : pip install -r requirements-dev.txt")
                continue
            for operateur, demandee in contraintes:
                if not respecte(installee, operateur, demandee):
                    lignes.append(f"{paquet} {installee} installé, mais {fichier} demande {operateur}{demandee}.")
    fichier_modele = RACINE / "modeles" / "modele_note_satisfaction.joblib"
    if fichier_modele.exists():
        import joblib

        versions = joblib.load(fichier_modele)["versions"]
        for paquet, enregistree in versions.items():
            if paquet == "python" or paquet not in BIBLIOTHEQUES_DU_MODELE:
                continue
            controles += 1
            installee = importlib.metadata.version(paquet)
            if version_en_nombres(installee)[:2] != version_en_nombres(enregistree)[:2]:
                lignes.append(f"Le modèle a été enregistré avec {paquet} {enregistree} ; {installee} est installé : rejouer le notebook 06.")
    else:
        lignes.append("modeles/modele_note_satisfaction.joblib est absent : exécuter le notebook 06.")
    if lignes:
        return Resultat(ECHEC, f"{len(lignes)} écart(s)", lignes, "pip install -r requirements-dev.txt dans l'environnement .venv activé")
    return Resultat(ATTENTION if avertissements else OK, f"Python {'.'.join(map(str, version_python))}, {controles} contrôles" + (f" ; {avertissements[0]}" if avertissements else ""))


def verifier_collecte(options: argparse.Namespace) -> Resultat:
    """Les conditions de la collecte sont respectées sur la copie anonymisée (taille, dates, questionnaire, diversité)."""
    from bilan_collecte import FICHIER_ANONYMISE, calculer_bilan_collecte

    if not FICHIER_ANONYMISE.exists():
        return Resultat(ECHEC, "donnees/raw/soumissions_anonymisees.csv est absent")
    bilan = calculer_bilan_collecte(FICHIER_ANONYMISE)
    if bilan["conditions_non_respectees"]:
        return Resultat(ECHEC, f"{len(bilan['conditions_non_respectees'])} condition(s) non respectée(s)", bilan["conditions_non_respectees"], "python scripts/bilan_collecte.py")
    return Resultat(OK, f"{bilan['nb_observations']} observations, conditions de la collecte respectées")


def verifier_exports(options: argparse.Namespace) -> Resultat:
    """Exports Markdown, figures et nombres du README identiques aux sorties des notebooks."""
    code, sortie = lancer_pytest(["tests/test_resultats.py", "-m", "not slow"])
    return verdict_pytest(code, sortie, f"Rejouer les notebooks concernés puis lancer : {COMMANDE_REEXPORT}")


def verifier_synthese(options: argparse.Namespace) -> Resultat:
    """rapports/synthese/ correspond aux résultats actuels des notebooks."""
    code, sortie = lancer([sys.executable, str(RACINE / "scripts" / "generer_rapports.py"), "--verifier", "--sans-figures"])
    lignes = [ligne for ligne in sortie.splitlines() if ligne.strip()]
    if code == 0:
        return Resultat(OK, lignes[-1] if lignes else "à jour")
    return Resultat(ECHEC, lignes[0] if lignes else "échec", lignes[1:20], "python scripts/generer_rapports.py")


def verifier_lanceur(options: argparse.Namespace) -> Resultat:
    """Lanceur Windows (.bat) et lanceur Python : fichiers du modèle, Python accepté, bibliothèques, port libre."""
    problemes: list[str] = []
    fichier_bat = RACINE / "application" / "lancer_app.bat"
    fichier_python = RACINE / "application" / "lancer_app.py"
    if not fichier_bat.exists() or not fichier_python.exists():
        return Resultat(ECHEC, "application/lancer_app.bat ou application/lancer_app.py est absent")
    contenu = fichier_bat.read_bytes()
    if b"\r\n" not in contenu or b"\n" in contenu.replace(b"\r\n", b""):
        problemes.append("application/lancer_app.bat doit avoir des fins de ligne Windows (CRLF) partout.")
    texte = contenu.decode("ascii", errors="replace")
    for attendu in ("py -3 application\\lancer_app.py", "python application\\lancer_app.py", "pause"):
        if attendu not in texte:
            problemes.append(f"application/lancer_app.bat doit contenir « {attendu} ».")
    specification = importlib.util.spec_from_file_location("lancer_app", fichier_python)
    if specification is None or specification.loader is None:
        return Resultat(ECHEC, "application/lancer_app.py est illisible")
    lanceur = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(lanceur)
    manquants = lanceur.fichiers_manquants()
    if manquants:
        problemes.append(f"Fichiers du modèle absents : {', '.join(manquants)} (exécuter les notebooks 06 et 07).")
    message = lanceur.message_python(sys.version_info[:3])
    if message:
        problemes.append(message)
    if not lanceur.bibliotheques_presentes(sys.executable):
        problemes.append("Une bibliothèque de l'application manque dans cet environnement : pip install -r requirements.txt")
    port = lanceur.choisir_port()
    if problemes:
        return Resultat(ECHEC, f"{len(problemes)} problème(s)", problemes)
    return Resultat(OK, f"fichiers du modèle présents, Python accepté, bibliothèques présentes, port {port} libre")


def verifier_application(options: argparse.Namespace) -> Resultat:
    """Application Streamlit : tests de saisie, de résultat, d'explication et, sans --rapide, démarrage réel."""
    arguments = ["tests/test_app.py"] + (["-m", "not slow"] if options.rapide else [])
    code, sortie = lancer_pytest(arguments)
    return verdict_pytest(code, sortie)


def verifier_tests_rapides(options: argparse.Namespace) -> Resultat:
    code, sortie = lancer_pytest(["-m", "not slow", "--ignore=tests/test_resultats.py", "--ignore=tests/test_app.py"])
    return verdict_pytest(code, sortie)


def verifier_types(options: argparse.Namespace) -> Resultat:
    """mypy sur sources/ (réglages dans mypy.ini : toute fonction de sources/ doit avoir ses types)."""
    if importlib.util.find_spec("mypy") is None:
        return Resultat(ECHEC, "mypy n'est pas installé", [], "pip install -r requirements-dev.txt")
    code, sortie = lancer([sys.executable, "-m", "mypy", "--no-incremental", "--no-color-output", "--no-error-summary"])
    erreurs = [ligne for ligne in sortie.splitlines() if ": error:" in ligne]
    if code == 0 and not erreurs:
        nombre_fonctions = sum(len(re.findall(r"^\s*def ", fichier.read_text(encoding="utf-8"), flags=re.M)) for fichier in (RACINE / "sources").glob("*.py"))
        return Resultat(OK, f"aucune erreur, {nombre_fonctions} fonctions de sources/ typées")
    return Resultat(ECHEC, f"{len(erreurs)} erreur(s)", erreurs[:25] or sortie.splitlines()[-10:])


def verifier_tests_longs(options: argparse.Namespace) -> Resultat:
    if options.rapide:
        return Resultat(IGNORE, "option --rapide")
    code, sortie = lancer_pytest(["-m", "slow", "--ignore=tests/test_resultats.py", "--ignore=tests/test_app.py"])
    return verdict_pytest(code, sortie)


def verifier_typeguard(options: argparse.Namespace) -> Resultat:
    """Tests rapides rejoués en contrôlant, à l'exécution, que chaque valeur passée ou renvoyée par sources/ a le type annoté."""
    if importlib.util.find_spec("typeguard") is None:
        return Resultat(ECHEC, "typeguard n'est pas installé", [], "pip install -r requirements-dev.txt")
    code, sortie = lancer_pytest(["-m", "not slow", "--ignore=tests/test_resultats.py", "--ignore=tests/test_app.py"], typeguard=True)
    resultat = verdict_pytest(code, sortie)
    if resultat.statut == OK:
        resultat.detail += ", types vérifiés à l'exécution"
    return resultat


# ----------------------------------------------------------------------------------------
# 3. TESTS DE MUTATION (étape à part)
# ----------------------------------------------------------------------------------------
# Chaque mutation remplace un texte exact de sources/ par une version fausse, dans une copie du projet ; les tests indiqués doivent alors échouer.

@dataclass(frozen=True)
class Mutation:
    description: str
    fichier: str
    avant: str
    apres: str
    tests: str


MUTATIONS: list[Mutation] = [
    Mutation("note prédite : arrondi à l'entier le plus proche remplacé par la troncature", "sources/modelisation.py",
             "notes = np.floor(self.regresseur_.predict(X) + 0.5)", "notes = np.floor(self.regresseur_.predict(X))", "tests/test_modelisation.py"),
    Mutation("niveau « élevée » : seuil >= remplacé par >", "sources/modelisation.py",
             "return (notes >= SEUIL_SATISFACTION).astype(int)", "return (notes > SEUIL_SATISFACTION).astype(int)", "tests/test_modelisation.py"),
    Mutation("validation croisée : même graine pour toutes les répétitions", "sources/modelisation.py",
             "GRAINE_MODELISATION + repetition", "GRAINE_MODELISATION", "tests/test_modelisation.py"),
    Mutation("cible permutée : p-value sans la correction « +1 »", "sources/modelisation.py",
             "(1 + au_moins_aussi_bon) / (1 + nb_permutations)", "au_moins_aussi_bon / nb_permutations", "tests/test_modelisation.py"),
    Mutation("indicateurs de thèmes : effectif minimal arrondi à l'entier inférieur", "sources/preparation_ml.py",
             "return math.ceil(EFFECTIF_MINIMAL_INDICATEUR_THEME * effectif / EFFECTIF_REFERENCE_INDICATEUR_THEME)",
             "return math.floor(EFFECTIF_MINIMAL_INDICATEUR_THEME * effectif / EFFECTIF_REFERENCE_INDICATEUR_THEME)", "tests/test_preparation_ml.py"),
    Mutation("découpage apprentissage/test : stratification supprimée", "sources/preparation_ml.py",
             "stratify=donnees[COLONNE_CIBLE]", "stratify=None", "tests/test_preparation_ml.py"),
    Mutation("exploration : la première ligne de chaque groupe est comptée avec les autres", "sources/exploration_initiale.py",
             "for index in ensemble[1:]", "for index in ensemble[:-1]", "tests/test_exploration_initiale.py"),
    Mutation("exploration : seuil de groupe décalé (> 1 devient > 2)", "sources/exploration_initiale.py",
             "if len(index) > 1", "if len(index) > 2", "tests/test_exploration_initiale.py"),
    Mutation("application : « plus de problèmes que de commandes » devient « au moins autant »", "sources/saisie.py",
             "problemes > commandes", "problemes >= commandes", "tests/test_app.py"),
    Mutation("application : ancienneté de la dernière commande avec le signe inversé", "sources/saisie.py",
             "return (aujourdhui - derniere_commande).days", "return (derniere_commande - aujourdhui).days", "tests/test_app.py"),
    Mutation("analyse descriptive : pluriel appliqué dès une observation", "sources/analyse_descriptive.py",
             "{'s' if nombre > 1 else ''}", "{'s' if nombre >= 1 else ''}", "tests/test_analyse_descriptive.py"),
    Mutation("analyse descriptive : cumul décroissant avec le mauvais minimum", "sources/analyse_descriptive.py",
             ".cummin()[::-1]", ".cummax()[::-1]", "tests/test_analyse_descriptive.py"),
    Mutation("analyse descriptive : test du khi-deux avec la correction de continuité", "sources/analyse_descriptive.py",
             "correction=False", "correction=True", "tests/test_analyse_descriptive.py"),
    Mutation("configuration : seuil de satisfaction 4 remplacé par 3", "sources/config.py",
             "SEUIL_SATISFACTION = 4", "SEUIL_SATISFACTION = 3", "tests/test_modelisation.py"),
    Mutation("nettoyage : variation en pourcentage multipliée par 10 au lieu de 100", "sources/nettoyage.py",
             "variation = round(100 * _part(apres.loc[ligne] - avant.loc[ligne], avant.loc[ligne]), 1)",
             "variation = round(10 * _part(apres.loc[ligne] - avant.loc[ligne], avant.loc[ligne]), 1)", "tests/test_nettoyage.py"),
]


def copier_projet(destination: Path) -> None:
    """Copie le projet sans Git, sans environnement virtuel et sans caches (les mutations ne touchent jamais l'original)."""
    shutil.copytree(
        RACINE, destination, ignore=shutil.ignore_patterns(".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", "*.pyc")
    )


def tester_mutations(options: argparse.Namespace) -> Resultat:
    """Introduit chaque mutation dans une copie du projet : les tests ciblés doivent échouer (mutation « tuée »)."""
    options_pytest = ["-x", "-m", "not slow"]
    lignes: list[str] = []
    survivantes: list[str] = []
    inapplicables: list[str] = []
    with tempfile.TemporaryDirectory(prefix="mutations_", ignore_cleanup_errors=True) as racine_temporaire:
        copie = Path(racine_temporaire) / "projet"
        copier_projet(copie)
        env = {**environnement_enfant(), "PYTHONDONTWRITEBYTECODE": "1"}
        for tests in sorted({mutation.tests for mutation in MUTATIONS}):
            code, sortie = lancer([sys.executable, "-m", "pytest", tests, "-q", "--no-header", "-p", "no:cacheprovider", "--tb=line", *options_pytest], copie, env=env)
            if code != 0:
                return Resultat(ECHEC, f"{tests} échoue déjà sans mutation", sortie.splitlines()[-8:], "Corriger d'abord les tests, puis relancer les mutations.")
        for numero, mutation in enumerate(MUTATIONS, start=1):
            chemin = copie / mutation.fichier
            with open(chemin, encoding="utf-8", newline="") as fichier:
                original = fichier.read()
            if original.count(mutation.avant) != 1:
                inapplicables.append(mutation.description)
                lignes.append(f"[{numero:2d}/{len(MUTATIONS)}] NON APPLICABLE  {mutation.description} (le code de {mutation.fichier} a changé : mettre à jour MUTATIONS)")
                continue
            chemin.write_text(original.replace(mutation.avant, mutation.apres), encoding="utf-8", newline="")
            try:
                code, sortie = lancer([sys.executable, "-m", "pytest", mutation.tests, "-q", "--no-header", "-p", "no:cacheprovider", "--tb=line", *options_pytest], copie, env=env)
            finally:
                chemin.write_text(original, encoding="utf-8", newline="")
            if code == 0:
                survivantes.append(mutation.description)
                lignes.append(f"[{numero:2d}/{len(MUTATIONS)}] SURVIVANTE      {mutation.description}  (aucun test de {mutation.tests} ne l'a vue)")
            else:
                tuant = next((ligne.split(" - ")[0].replace("FAILED ", "") for ligne in sortie.splitlines() if ligne.startswith("FAILED")), mutation.tests)
                lignes.append(f"[{numero:2d}/{len(MUTATIONS)}] tuée            {mutation.description}  (par {tuant})")
    tuees = len(MUTATIONS) - len(survivantes) - len(inapplicables)
    detail = f"{tuees} mutation(s) sur {len(MUTATIONS)} détectée(s) par les tests"
    if survivantes or inapplicables:
        return Resultat(ECHEC, f"{detail} ; {len(survivantes)} survivante(s), {len(inapplicables)} non applicable(s)", lignes, "Une mutation survivante signale un cas que les tests ne vérifient pas encore.")
    return Resultat(OK, detail, lignes)


# ----------------------------------------------------------------------------------------
# 4. AFFICHAGE ET POINT D'ENTRÉE
# ----------------------------------------------------------------------------------------

Etape = tuple[str, Callable[[argparse.Namespace], Resultat]]

ETAPES_COURANTES: list[Etape] = [
    ("Versions de Python et des bibliothèques", verifier_versions),
    ("Données : conditions de la collecte", verifier_collecte),
    ("Exports Markdown, figures et nombres du README à jour", verifier_exports),
    ("Synthèse des résultats (rapports/synthese/) à jour", verifier_synthese),
    ("Lanceur de l'application", verifier_lanceur),
    ("Application Streamlit (tests/test_app.py)", verifier_application),
    ("Tests rapides", verifier_tests_rapides),
    ("Types de sources/ (mypy)", verifier_types),
    ("Tests longs (validation croisée, SHAP, constats)", verifier_tests_longs),
]
ETAPE_TYPEGUARD: Etape = ("Types de sources/ vérifiés à l'exécution (typeguard)", verifier_typeguard)
ETAPE_MUTATIONS: Etape = ("Tests de mutation (copie du projet)", tester_mutations)


def durée(secondes: float) -> str:
    return f"{secondes:5.1f} s".replace(".", ",")


def executer(etapes: list[Etape], options: argparse.Namespace) -> list[tuple[str, Resultat, float]]:
    """Lance les étapes l'une après l'autre en écrivant chaque verdict dès qu'il est connu."""
    resultats = []
    for numero, (nom, verification) in enumerate(etapes, start=1):
        titre = f"[{numero}/{len(etapes)}] {nom} "
        print(titre.ljust(LARGEUR_NOM, "."), end=" ", flush=True)
        debut = time.perf_counter()
        try:
            resultat = verification(options)
        except Exception as erreur:  # une vérification qui plante est un échec, pas un arrêt du script
            logger.exception("Étape %s")
            resultat = Resultat(ECHEC, f"erreur inattendue : {type(erreur).__name__} : {erreur}")
        temps = time.perf_counter() - debut
        print(f"{resultat.statut:<9}{durée(temps)}  {resultat.detail}", flush=True)
        resultats.append((nom, resultat, temps))
    return resultats


def afficher_bilan(resultats: list[tuple[str, Resultat, float]]) -> int:
    """Détail des étapes en échec ou à voir, puis verdict final ; renvoie le code de sortie."""
    for nom, resultat, _ in resultats:
        if resultat.statut in (ECHEC, ATTENTION) and (resultat.lignes or resultat.conseil):
            print(f"\n--- {nom} : {resultat.statut} ---")
            for ligne in resultat.lignes:
                print(f"  {ligne}")
            if resultat.conseil:
                print(f"  -> {resultat.conseil}")
    statuts = [resultat.statut for _, resultat, _ in resultats]
    echecs = [nom for nom, resultat, _ in resultats if resultat.statut == ECHEC]
    duree_totale = sum(temps for _, _, temps in resultats)
    print("\n" + "=" * 78)
    if echecs:
        print(f"RÉSULTAT : ÉCHEC — {len(echecs)} étape(s) en échec sur {len(resultats)} : " + " ; ".join(echecs))
    else:
        print(f"RÉSULTAT : TOUT EST BON — {statuts.count(OK) + statuts.count(ATTENTION)} étape(s) réussie(s), {statuts.count(IGNORE)} ignorée(s)")
    print(f"Durée totale : {durée(duree_totale).strip()}")
    print("=" * 78)
    return 1 if echecs else 0


def main(arguments: list[str] | None = None) -> int:
    analyseur = argparse.ArgumentParser(description="Vérifie le projet : versions, données, exports, lanceur, application, tests, types, mutations.")
    analyseur.add_argument("--rapide", action="store_true", help="ne pas lancer les tests longs (marqués « slow »)")
    analyseur.add_argument("--mutations", action="store_true", help="ajouter les tests de mutation (étape à part, sur une copie du projet)")
    analyseur.add_argument("--seulement-mutations", action="store_true", help="lancer uniquement les tests de mutation")
    analyseur.add_argument("--typeguard", action="store_true", help="ajouter le contrôle des types à l'exécution (typeguard)")
    analyseur.add_argument("--verbeux", action="store_true", help="afficher les commandes lancées")
    options = analyseur.parse_args(arguments)
    logging.basicConfig(level=logging.INFO if options.verbeux else logging.WARNING, format="%(levelname)s %(name)s : %(message)s")
    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(encoding="utf-8", errors="replace")

    if options.seulement_mutations:
        etapes = [ETAPE_MUTATIONS]
    else:
        etapes = list(ETAPES_COURANTES) + ([ETAPE_TYPEGUARD] if options.typeguard else []) + ([ETAPE_MUTATIONS] if options.mutations else [])
    print(f"Vérification du projet : {RACINE}")
    print(f"Python {sys.version.split()[0]} ({sys.executable})\n")
    return afficher_bilan(executer(etapes, options))


if __name__ == "__main__":
    sys.exit(main())
