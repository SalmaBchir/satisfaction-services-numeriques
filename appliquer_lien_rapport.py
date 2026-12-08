"""Ajoute dans README.md le lien vers le rapport PDF (tableau d'en-tête et ligne « livrables/ »).

À lancer depuis la racine du dépôt : python chemin\\vers\\appliquer_lien_rapport.py
Sans danger si relancé : ne change rien si le lien est déjà là.
"""
import re
import sys
from pathlib import Path

README = Path.cwd() / "README.md"
PDF = "rapports/livrables/rapport_mini_projet_7.pdf"
LIGNE_RAPPORT = f"| Rapport | [rapport_mini_projet_7.pdf]({PDF}) : démarche, résultats et limites du projet |"
ANCIEN_LIVRABLES = "`livrables/` : réservé aux documents rendus (rapport, présentation)"
NOUVEAU_LIVRABLES = "`livrables/` : documents rendus, dont le rapport (`rapport_mini_projet_7.pdf`)"

if not README.exists():
    sys.exit("README.md introuvable : lance le script depuis la racine du dépôt.")
if not (Path.cwd() / PDF).exists():
    sys.exit(f"{PDF} introuvable : copie d'abord le PDF dans rapports/livrables/.")

texte = README.read_text(encoding="utf-8")
sauts = "\r\n" if "\r\n" in texte else "\n"
texte = texte.replace("\r\n", "\n")
modifie = False

if PDF not in texte:
    lignes = texte.split("\n")
    positions = [i for i, ligne in enumerate(lignes) if re.match(r"^\| Utiliser \|", ligne)]
    if len(positions) != 1:
        sys.exit("Ligne « Utiliser » du tableau d'en-tête introuvable (ou en double) : README non modifié.")
    lignes.insert(positions[0] + 1, LIGNE_RAPPORT)
    texte = "\n".join(lignes)
    modifie = True

if ANCIEN_LIVRABLES in texte:
    texte = texte.replace(ANCIEN_LIVRABLES, NOUVEAU_LIVRABLES)
    modifie = True

if modifie:
    README.write_text(texte.replace("\n", sauts), encoding="utf-8", newline="")
    print("README.md modifié : lien ajouté dans le tableau d'en-tête et dans « Contenu du dépôt ».")
else:
    print("README.md déjà à jour : rien à faire.")
