"""Exporte chaque notebook en Markdown, sans son code, dans rapports/notebooks_md/.

Les notebooks ne sont pas modifiés : leurs textes, tableaux et figures enregistrés sont repris tels quels.
Chaque fichier Markdown se lit directement sur GitHub, sans ouvrir le notebook.

Commande (nbconvert n'est pas dans requirements.txt) :
    pip install nbconvert
    python rapports/exporter_notebooks.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_NOTEBOOKS = RACINE / "notebooks"
DOSSIER_SORTIE = RACINE / "rapports" / "notebooks_md"

# Les styles et les identifiants aléatoires des tableaux pandas changent à chaque export : les retirer garde des fichiers stables.
BLOC_STYLE = re.compile(r"<style\b.*?</style>\s*", flags=re.DOTALL)
IDENTIFIANT_TABLEAU = re.compile(r'\s+id="T_[0-9a-f]+(?:_[a-z0-9_]+)?"')
EN_TETE = "<!-- Export de {nom}.ipynb sans le code. Empreinte du notebook : {empreinte}. -->"


def empreinte(notebook):
    """Empreinte du texte et des sorties du notebook, sans ses métadonnées : elle change dès qu'un résultat change."""
    cellules = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    contenu = [(c["cell_type"], c["source"], c.get("outputs", [])) for c in cellules]
    return hashlib.sha256(json.dumps(contenu, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def nettoyer_markdown(texte):
    """Retire les styles et les identifiants aléatoires des tableaux, qui changent à chaque export."""
    texte = BLOC_STYLE.sub("", texte)
    texte = IDENTIFIANT_TABLEAU.sub("", texte)
    return "\n".join(ligne.rstrip() for ligne in texte.splitlines()) + "\n"


def exporter(notebook, dossier_sortie):
    """Écrit le Markdown du notebook et ses figures dans dossier_sortie."""
    from nbconvert import MarkdownExporter
    from nbconvert.writers import FilesWriter

    exporteur = MarkdownExporter(exclude_input=True, exclude_input_prompt=True, exclude_output_prompt=True)
    nom = notebook.stem
    corps, ressources = exporteur.from_filename(
        str(notebook), resources={"output_files_dir": f"{nom}_files", "unique_key": nom}
    )
    en_tete = EN_TETE.format(nom=nom, empreinte=empreinte(notebook))
    FilesWriter(build_directory=str(dossier_sortie)).write(
        f"{en_tete}\n{nettoyer_markdown(corps)}", ressources, notebook_name=nom
    )


def main():
    try:
        import nbconvert  # noqa: F401
    except ImportError:
        sys.exit("nbconvert est absent : pip install nbconvert")

    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    for notebook in sorted(DOSSIER_NOTEBOOKS.glob("*.ipynb")):
        exporter(notebook, DOSSIER_SORTIE)
        print(f"OK : {notebook.name} -> rapports/notebooks_md/{notebook.stem}.md")


if __name__ == "__main__":
    main()
