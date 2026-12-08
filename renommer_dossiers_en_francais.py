"""Renomme en français les dossiers du dépôt et met à jour tous les fichiers qui les citent.

    src/ -> sources/      app/ -> application/      data/ -> donnees/      models/ -> modeles/      reports/ -> rapports/

(notebooks/, scripts/, tests/ et questionnaire/ gardent leur nom ; les sous-dossiers ne changent pas.)

À lancer depuis la racine du dépôt, après un commit, avec le .venv activé :
    python "$HOME\\Downloads\\renommer_dossiers_en_francais.py"

Étapes : renommage avec « git mv » (l'historique est conservé), mise à jour des chemins dans les fichiers texte suivis par Git,
puis régénération des exports Markdown des notebooks, de la synthèse et des figures (leurs empreintes et le schéma citent les anciens noms).
Pour tout annuler avant le commit : git reset --hard HEAD
"""
import re
import subprocess
import sys
from pathlib import Path

RACINE = Path.cwd()
NOUVEAUX_NOMS = {"src": "sources", "app": "application", "data": "donnees", "models": "modeles", "reports": "rapports"}
ANCIENS = "|".join(NOUVEAUX_NOMS)
EXTENSIONS_IGNOREES = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".joblib", ".csv", ".zip", ".pkl"}


def nouveau(match: re.Match[str], groupe: int = 1) -> str:
    return NOUVEAUX_NOMS[match.group(groupe)]


# (motif, remplacement) appliqués dans l'ordre à chaque fichier texte.
REGLES = [
    # Chemins avec « / » : src/config.py, data/raw/..., `app/`, reports/figures...
    (re.compile(rf"(?<![\w/.\-])({ANCIENS})/"), lambda m: f"{nouveau(m)}/"),
    # Chemins Windows : app\lancer_app.bat, data\raw\...
    (re.compile(r"(?<![\w/.\-])(app|data)(\\+)(?=lancer_app|raw\b)"), lambda m: f"{nouveau(m)}{m.group(2)}"),
    # Chemins construits en Python : RACINE / "reports" / "figures" (et leur forme échappée dans les notebooks)
    (re.compile(rf'(/ \\?")({ANCIENS})(\\?")'), lambda m: f"{m.group(1)}{nouveau(m, 2)}{m.group(3)}"),
    # Le paquet Python : from src.config import ..., import src.config, "src.modelisation", [mypy-src.*]
    (re.compile(r"(?<![\w/.\-])src(?=\.[a-z_*])"), lambda m: "sources"),
]
TEXTES_EXACTS = [
    ("install_import_hook('src')", "install_import_hook('sources')"),
    ("pythonpath = . app reports scripts tests", "pythonpath = . application rapports scripts tests"),
    ('["src", "app", "reports", "scripts", "tests", "questionnaire"]', '["sources", "application", "rapports", "scripts", "tests", "questionnaire"]'),
    ("(src, app, reports, tests…)", "(sources, application, rapports, tests…)"),
]
LIGNE_MYPY = re.compile(r"^files = src$", flags=re.M)
# Mots qui doivent avoir disparu ; ce qui reste est affiché pour relecture (« data » est trop courant pour être cherché seul).
RESTES = re.compile(r"(?<![\w/.\-])(src|app|models|reports)(?![\w\-]|\.(?!\s|$))|(?<![\w/.\-])data[/\\]")


def git(*arguments: str, binaire: bool = False):
    resultat = subprocess.run(["git", *arguments], cwd=RACINE, capture_output=True)
    if resultat.returncode != 0:
        sys.exit(f"Erreur de git ({' '.join(arguments)}) : {resultat.stderr.decode('utf-8', 'replace').strip()}")
    return resultat.stdout if binaire else resultat.stdout.decode("utf-8", "replace")


def verifier_depart() -> None:
    if not (RACINE / "README.md").exists() or not (RACINE / "src" / "config.py").exists():
        sys.exit("Lance ce script depuis la racine du dépôt (le dossier qui contient README.md et src/).")
    deja = [nouveau_nom for nouveau_nom in NOUVEAUX_NOMS.values() if (RACINE / nouveau_nom).exists()]
    if deja:
        sys.exit(f"Dossier(s) déjà présent(s) : {deja}. Le renommage a-t-il déjà été fait ?")
    manquants = [ancien for ancien in NOUVEAUX_NOMS if not (RACINE / ancien).is_dir()]
    if manquants:
        sys.exit(f"Dossier(s) introuvable(s) : {manquants}.")
    if git("status", "--porcelain").strip():
        sys.exit("Des modifications ne sont pas encore enregistrées dans Git : fais d'abord un commit (ou un « git stash »), puis relance.\n" + git("status", "--short"))


def renommer_les_dossiers() -> None:
    for ancien, nouveau_nom in NOUVEAUX_NOMS.items():
        try:
            git("mv", ancien, nouveau_nom)
        except SystemExit as erreur:
            sys.exit(f"{erreur}\nFerme VS Code, les notebooks et les terminaux qui utilisent le dossier, puis annule avec « git reset --hard HEAD » et relance.")
        print(f"dossier renommé : {ancien}/ -> {nouveau_nom}/")


def mettre_a_jour_les_textes() -> list[str]:
    modifies = []
    for chemin in git("ls-files", "-z", binaire=True).decode("utf-8").split("\0"):
        fichier = RACINE / chemin
        if not chemin or fichier.suffix.lower() in EXTENSIONS_IGNOREES or not fichier.is_file():
            continue
        try:
            avant = fichier.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue
        apres = avant
        for motif, remplacement in REGLES:
            apres = motif.sub(remplacement, apres)
        for ancien, nouveau_texte in TEXTES_EXACTS:
            apres = apres.replace(ancien, nouveau_texte)
        apres = LIGNE_MYPY.sub("files = sources", apres)
        if apres != avant:
            fichier.write_bytes(apres.encode("utf-8"))  # les fins de ligne (LF, ou CRLF du .bat) ne sont pas touchées
            modifies.append(chemin)
    return modifies


def lister_les_restes() -> list[str]:
    restes = []
    for chemin in git("ls-files", "-z", binaire=True).decode("utf-8").split("\0"):
        fichier = RACINE / chemin
        if not chemin or fichier.suffix.lower() in EXTENSIONS_IGNOREES or not fichier.is_file():
            continue
        try:
            lignes = fichier.read_text(encoding="utf-8").split("\n")
        except UnicodeDecodeError:
            continue
        for numero, ligne in enumerate(lignes, start=1):
            for correspondance in RESTES.finditer(ligne):
                debut = max(0, correspondance.start() - 40)
                restes.append(f"{chemin}:{numero}: …{ligne[debut:correspondance.end() + 40].strip()}…")
    return restes


def lancer(*commande: str) -> None:
    print("\n$", " ".join(commande))
    resultat = subprocess.run([sys.executable, *commande], cwd=RACINE)
    if resultat.returncode != 0:
        sys.exit(f"La commande a échoué (code {resultat.returncode}). Corrige, puis relance-la à la main.")


def main() -> None:
    verifier_depart()
    renommer_les_dossiers()
    modifies = mettre_a_jour_les_textes()
    print(f"\n{len(modifies)} fichier(s) texte mis à jour.")
    restes = lister_les_restes()
    if restes:
        print(f"\nÀ relire ({len(restes)} occurrence(s) des anciens noms) :")
        print("\n".join(restes))
    # Les exports Markdown portent l'empreinte des notebooks, la synthèse et le schéma de la chaîne citent les dossiers : on les régénère.
    lancer("rapports/exporter_notebooks.py")
    lancer("scripts/generer_rapports.py")
    print("\nTerminé. Étape suivante : pytest -m \"not slow\"")


if __name__ == "__main__":
    main()
