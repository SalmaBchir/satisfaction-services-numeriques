"""
test_depot.py : vérifie la cohérence du dépôt lui-même (fichiers attendus, dépendances déclarées, fichier brut non publié, README à jour).

Ces contrôles ne lisent aucun résultat : ils protègent la livraison (un dépôt cloné doit s'installer et se tester avec les seules instructions du README).
"""

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parent.parent
FICHIER_README = RACINE / "README.md"
DOSSIERS_DE_CODE = ["sources", "application", "rapports", "scripts", "tests", "questionnaire"]
# Nom d'un module importé -> nom du paquet à installer, quand les deux diffèrent.
PAQUET_DU_MODULE = {"sklearn": "scikit-learn", "PIL": "pillow", "IPython": "ipykernel"}  # IPython est installé avec ipykernel
FICHIERS_ATTENDUS = [
    "README.md",
    "requirements.txt",
    "requirements-dev.txt",
    "pytest.ini",
    "mypy.ini",
    ".gitignore",
    ".gitattributes",
    "application/app.py",
    "application/lancer_app.py",
    "application/lancer_app.bat",
    "sources/config.py",
    "tests/conftest.py",
    "rapports/exporter_notebooks.py",
    "rapports/generer_figures.py",
    "scripts/bilan_collecte.py",
    "scripts/generer_rapports.py",
    "scripts/verifier_projet.py",
    "donnees/raw/soumissions_anonymisees.csv",
    "modeles/modele_note_satisfaction.joblib",
    "modeles/reference_explication.joblib",
    "questionnaire/questionnaire.md",
    "questionnaire/dictionnaire_variables.csv",
]


def normaliser(nom):
    return re.sub(r"[-_.]+", "-", nom.strip().lower())


def paquets_declares(fichier):
    """Noms des paquets d'un fichier requirements (sans version), et fichiers inclus par « -r »."""
    paquets, inclus = set(), []
    for ligne in (RACINE / fichier).read_text(encoding="utf-8").splitlines():
        ligne = ligne.split("#")[0].strip()
        if ligne.startswith("-r"):
            inclus.append(ligne[2:].strip())
        elif ligne:
            paquets.add(normaliser(re.split(r"[<>=!~;\[ ]", ligne)[0]))
    for autre in inclus:
        paquets |= paquets_declares(autre)
    return paquets


def modules_importes(code):
    """Noms (premier niveau) des modules que le code importe, hors imports relatifs."""
    modules = set()
    for noeud in ast.walk(ast.parse(code)):
        if isinstance(noeud, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in noeud.names}
        elif isinstance(noeud, ast.ImportFrom) and noeud.level == 0 and noeud.module:
            modules.add(noeud.module.split(".")[0])
    return modules


def codes_du_depot():
    """(origine, code) de chaque fichier Python et de chaque cellule de code de notebook du dépôt."""
    for dossier in DOSSIERS_DE_CODE:
        for fichier in sorted((RACINE / dossier).rglob("*.py")):
            yield str(fichier.relative_to(RACINE)), fichier.read_text(encoding="utf-8")
    for notebook in sorted((RACINE / "notebooks").glob("*.ipynb")):
        for numero, cellule in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"]):
            if cellule["cell_type"] == "code":
                code = "".join(l for l in cellule["source"] if not l.lstrip().startswith(("%", "!")))
                yield f"{notebook.name}, cellule {numero}", code


def modules_locaux():
    """Modules et dossiers du projet que les fichiers importent par leur nom (sources, application, rapports, tests…)."""
    noms = {fichier.stem for dossier in DOSSIERS_DE_CODE for fichier in (RACINE / dossier).rglob("*.py")}
    return noms | set(DOSSIERS_DE_CODE)


# ----------------------------------------------------------------------------------------
# Fichiers et dépendances
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("fichier", FICHIERS_ATTENDUS)
def test_fichier_attendu(fichier):
    assert (RACINE / fichier).is_file(), f"Fichier attendu absent du dépôt : {fichier}."


def test_sept_notebooks_numerotes():
    noms = [notebook.stem for notebook in sorted((RACINE / "notebooks").glob("*.ipynb"))]
    assert [nom[:2] for nom in noms] == [f"{i:02d}" for i in range(1, 8)], f"Notebooks numérotés de 01 à 07 : {noms}."


def test_dependances_declarees():
    """Tout module tiers importé par le code, les tests ou les notebooks est déclaré dans requirements.txt ou requirements-dev.txt."""
    declares = paquets_declares("requirements-dev.txt")
    assert paquets_declares("requirements.txt") <= declares, "requirements-dev.txt reprend requirements.txt (ligne « -r requirements.txt »)."
    locaux = modules_locaux()
    manquants = {}
    for origine, code in codes_du_depot():
        for module in modules_importes(code):
            if module in sys.stdlib_module_names or module in locaux:
                continue
            if normaliser(PAQUET_DU_MODULE.get(module, module)) not in declares:
                manquants.setdefault(module, origine)
    assert not manquants, f"Modules importés mais absents des fichiers requirements (module : premier fichier) : {manquants}."


def test_pytest_dans_les_dependances_de_developpement():
    assert "pytest" in paquets_declares("requirements-dev.txt") and "pytest" not in paquets_declares("requirements.txt"), (
        "pytest est une dépendance de développement : requirements-dev.txt, pas requirements.txt."
    )


def test_nbconvert_dans_les_dependances_de_developpement():
    """rapports/exporter_notebooks.py a besoin de nbconvert : le README ne doit pas demander une installation à part."""
    assert "nbconvert" in paquets_declares("requirements-dev.txt")


def test_versions_du_readme_et_de_requirements():
    """requirements.txt garde le numéro principal.secondaire des versions annoncées dans la section « Versions » du README."""
    readme = FICHIER_README.read_text(encoding="utf-8")
    versions = readme[readme.index("## Versions"):]
    annoncees = {normaliser(nom): version for nom, version in re.findall(r"(scikit-learn|pandas|numpy|mord) (\d+\.\d+(?:\.\d+)?)", versions)}
    assert {"scikit-learn", "pandas", "numpy", "mord"} <= set(annoncees), f"Versions annoncées : {annoncees}."
    lignes = (RACINE / "requirements.txt").read_text(encoding="utf-8").splitlines()
    for nom, version in annoncees.items():
        ligne = next(l for l in lignes if normaliser(re.split(r"[<>=!~]", l)[0]) == nom)
        principal_secondaire = ".".join(version.split(".")[:2])
        assert principal_secondaire in ligne, f"{nom} : README {version} contre requirements.txt « {ligne} »."


# ----------------------------------------------------------------------------------------
# Données et Git
# ----------------------------------------------------------------------------------------


def test_gitignore():
    contenu = (RACINE / ".gitignore").read_text(encoding="utf-8").splitlines()
    for motif in ("__pycache__/", ".venv/", ".pytest_cache/", "donnees/raw/*.csv", "!donnees/raw/soumissions_anonymisees.csv"):
        assert motif in contenu, f".gitignore doit contenir « {motif} »."


def test_fichier_brut_non_versionne():
    """Le fichier brut (commentaires libres) n'est pas suivi par Git ; seule la copie anonymisée l'est."""
    if shutil.which("git") is None or not (RACINE / ".git").exists():
        pytest.skip("Dépôt Git absent : le suivi des fichiers ne peut pas être vérifié.")
    suivis = subprocess.run(["git", "ls-files"], cwd=RACINE, capture_output=True, text=True, check=True).stdout.splitlines()
    assert "donnees/raw/soumissions_brutes.csv" not in suivis, "Le fichier brut ne doit pas être suivi par Git."
    assert "donnees/raw/soumissions_anonymisees.csv" in suivis, "La copie anonymisée doit être suivie par Git."
    assert not [f for f in suivis if f.endswith((".pyc", ".joblib.bak")) or "__pycache__" in f or ".pytest_cache" in f], "Fichiers générés suivis."


def test_copie_anonymisee_sans_coordonnees():
    """La copie anonymisée ne contient ni adresse électronique ni numéro de téléphone."""
    texte = (RACINE / "donnees" / "raw" / "soumissions_anonymisees.csv").read_text(encoding="utf-8")
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", texte), "Une adresse électronique figure dans la copie anonymisée."
    assert not re.search(r"(?<!\d)(?:\+?33|0)\s?[1-9](?:[\s.-]?\d{2}){4}(?!\d)", texte), "Un numéro de téléphone figure dans la copie anonymisée."


# ----------------------------------------------------------------------------------------
# Tests et README
# ----------------------------------------------------------------------------------------


def test_fichiers_du_dossier_tests():
    """Le dossier tests/ ne contient que des fichiers test_*.py, conftest.py et l'outil de génération de l'exemple factice."""
    autorises = {"conftest.py", "generer_exemple_factice.py", "__init__.py"}
    inattendus = [f.name for f in sorted((RACINE / "tests").glob("*.py")) if not f.name.startswith("test_") and f.name not in autorises]
    assert not inattendus, f"Fichiers de tests/ qui ne sont pas collectés par pytest : {inattendus}."


def test_plus_de_scripts_verifier():
    """Les anciens scripts verifier_*.py (un par module) ont été remplacés par les tests pytest ; seule exception : scripts/verifier_projet.py,
    la commande globale qui lance pytest, mypy et les autres contrôles. Aucun autre script de ce nom ne subsiste, aucun texte n'en cite un."""
    commande_globale = "scripts/verifier_projet.py"
    restants = [
        chemin
        for chemin in (f.relative_to(RACINE).as_posix() for f in sorted(RACINE.rglob("verifier_*.py")) if ".venv" not in f.parts)
        if chemin != commande_globale
    ]
    assert not restants, f"Anciens scripts à supprimer : {restants}."
    citent = []
    for fichier in [FICHIER_README, *sorted((RACINE / "sources").glob("*.py")), *sorted((RACINE / "tests").glob("*.py")), *sorted((RACINE / "notebooks").glob("*.ipynb"))]:
        if any(nom != "verifier_projet.py" for nom in re.findall(r"verifier_[a-z_]+\.py", fichier.read_text(encoding="utf-8"))):
            citent.append(fichier.name)
    assert not citent, f"Textes qui citent encore un script verifier_*.py (autre que verifier_projet.py) : {citent}."


def test_readme_explique_les_tests():
    readme = FICHIER_README.read_text(encoding="utf-8")
    assert "pip install -r requirements-dev.txt" in readme, "Le README donne l'installation des dépendances de test."
    assert re.search(r"^pytest$", readme, flags=re.M), "Le README donne la commande « pytest »."
    assert 'pytest -m "not slow"' in readme, "Le README donne la commande des tests rapides."


def test_dossiers_du_depot_decrits_dans_le_readme():
    """Chaque dossier du dépôt est décrit dans le tableau « Contenu du dépôt » du README."""
    readme = FICHIER_README.read_text(encoding="utf-8")
    tableau = readme[readme.index("## Contenu du dépôt"):]
    tableau = tableau[: tableau.index("\n## ", 5)]
    dossiers = [d.name for d in sorted(RACINE.iterdir()) if d.is_dir() and not d.name.startswith(".") and d.name != "__pycache__"]
    absents = [d for d in dossiers if f"`{d}/`" not in tableau]
    assert not absents, f"Dossiers absents du tableau « Contenu du dépôt » : {absents}."


def test_marqueur_slow_declare_et_utilise():
    """Le marqueur « slow » est déclaré dans pytest.ini et sert à au moins un test (les tests rapides se lancent avec -m \"not slow\")."""
    assert "slow" in (RACINE / "pytest.ini").read_text(encoding="utf-8")
    assert any("pytest.mark.slow" in f.read_text(encoding="utf-8") for f in sorted((RACINE / "tests").glob("test_*.py")))
