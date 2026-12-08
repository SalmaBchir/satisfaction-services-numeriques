"""
lancer_app.py : lance l'application de prédiction sur n'importe quel poste (Windows, macOS, Linux), sans préparation manuelle.

Commande : python application/lancer_app.py   (sous Windows : double-clic sur application\\lancer_app.bat)

Le script s'occupe de tout, y compris au premier lancement :
  1. il vérifie la version de Python et la présence du modèle et de la référence de l'explication (dossier modeles/) ;
  2. il crée l'environnement .venv s'il n'existe pas, puis y installe requirements.txt si une bibliothèque manque ;
  3. il démarre l'application Streamlit et ouvre le navigateur dès qu'elle répond.
Le fichier brut des réponses (donnees/raw/soumissions_brutes.csv) n'est pas nécessaire : l'application ne lit que le dossier modeles/.
Ce script n'utilise que la bibliothèque standard de Python : il fonctionne avant l'installation des autres bibliothèques.
"""

import socket
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_VENV = RACINE / ".venv"
FICHIER_EXIGENCES = RACINE / "requirements.txt"
FICHIER_APPLICATION = RACINE / "application" / "app.py"

PYTHON_MINIMAL = (3, 12)  # numpy et shap, dans les versions de requirements.txt, ne s'installent pas avec un Python plus ancien
PYTHON_DERNIERE_VERSION_TESTEE = (3, 13)
FICHIERS_DU_MODELE = ["modeles/modele_note_satisfaction.joblib", "modeles/reference_explication.joblib"]
BIBLIOTHEQUES = ["streamlit", "shap", "mord", "sklearn", "pandas", "numpy", "scipy", "matplotlib", "joblib"]
PORT_INITIAL = 8501
NB_PORTS_ESSAYES = 20
DELAI_OUVERTURE_NAVIGATEUR = 90  # secondes d'attente maximale avant d'abandonner l'ouverture automatique du navigateur


def message_python(version):
    """Donne le message d'erreur si la version de Python (tuple) est trop ancienne, sinon une chaîne vide."""
    if tuple(version[:2]) < PYTHON_MINIMAL:
        installee = ".".join(str(numero) for numero in version[:3])
        minimale = ".".join(str(numero) for numero in PYTHON_MINIMAL)
        return f"Python {installee} est trop ancien : l'application demande Python {minimale} ou plus récent (https://www.python.org/downloads/)."
    return ""


def avertissement_python(version):
    """Donne un avertissement (sans blocage) si Python est plus récent que les versions testées, sinon une chaîne vide."""
    if tuple(version[:2]) > PYTHON_DERNIERE_VERSION_TESTEE:
        testee = ".".join(str(numero) for numero in PYTHON_DERNIERE_VERSION_TESTEE)
        return f"Attention : l'application a été testée avec Python 3.12 et {testee} ; avec une version plus récente, l'installation peut échouer."
    return ""


def fichiers_manquants(racine=RACINE):
    """Liste les fichiers du modèle et de la référence de l'explication absents du dossier modeles/."""
    return [fichier for fichier in FICHIERS_DU_MODELE if not (Path(racine) / fichier).exists()]


def python_de_venv(dossier_venv=DOSSIER_VENV):
    """Chemin de l'interpréteur Python de l'environnement (Scripts\\python.exe sous Windows, bin/python ailleurs)."""
    dossier_venv = Path(dossier_venv)
    if sys.platform == "win32":
        return dossier_venv / "Scripts" / "python.exe"
    return dossier_venv / "bin" / "python"


def bibliotheques_presentes(python):
    """Vérifie que l'interpréteur donné sait importer toutes les bibliothèques de l'application."""
    try:
        resultat = subprocess.run([str(python), "-c", "import " + ", ".join(BIBLIOTHEQUES)], capture_output=True)
    except OSError:  # interpréteur introuvable ou inutilisable
        return False
    return resultat.returncode == 0


def preparer_environnement():
    """Crée .venv et installe requirements.txt si nécessaire. Donne l'interpréteur à utiliser, ou None en cas d'échec."""
    python = python_de_venv()
    if not python.exists():
        print("Premier lancement : création de l'environnement .venv (une seule fois)...")
        try:
            venv.create(DOSSIER_VENV, with_pip=True)
        except (subprocess.CalledProcessError, OSError) as erreur:
            print(f"La création de l'environnement .venv a échoué : {erreur}")
            print("Sous Ubuntu ou Debian, installez d'abord le module : sudo apt install python3-venv")
            return None
    if not bibliotheques_presentes(python):
        print("Installation des bibliothèques nécessaires (3 à 5 minutes, une seule fois ; connexion Internet requise)...")
        resultat = subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", str(FICHIER_EXIGENCES)])
        if resultat.returncode != 0 or not bibliotheques_presentes(python):
            print("L'installation des bibliothèques a échoué. Vérifiez la connexion Internet, puis relancez.")
            return None
    return python


def port_libre(port):
    """Vrai si rien n'écoute sur ce port de l'ordinateur."""
    with socket.socket() as connexion:
        connexion.settimeout(0.5)
        return connexion.connect_ex(("127.0.0.1", port)) != 0


def choisir_port(debut=PORT_INITIAL, nombre=NB_PORTS_ESSAYES):
    """Premier port libre à partir de `debut` (l'application peut déjà tourner dans une autre fenêtre)."""
    for port in range(debut, debut + nombre):
        if port_libre(port):
            return port
    raise RuntimeError(f"Aucun port libre entre {debut} et {debut + nombre - 1}.")


def ouvrir_navigateur(url, delai_max=DELAI_OUVERTURE_NAVIGATEUR):
    """Attend que l'application réponde, puis ouvre le navigateur sur son adresse."""
    fin = time.time() + delai_max
    while time.time() < fin:
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=2) as reponse:
                if reponse.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            pass
        time.sleep(1)


def lancer():
    """Prépare l'environnement, démarre l'application et attend sa fermeture. Donne 0 si tout s'est bien passé."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # un terminal Windows ancien ne doit pas bloquer sur un accent

    erreur = message_python(sys.version_info)
    if erreur:
        print(erreur)
        return 1
    if avertissement_python(sys.version_info):
        print(avertissement_python(sys.version_info))

    absents = fichiers_manquants()
    if absents:
        print("Fichiers introuvables : " + ", ".join(absents))
        print("Ils sont fournis dans le dépôt ; sinon, exécutez les notebooks 06 (modélisation) puis 07 (explicabilité).")
        return 1

    python = preparer_environnement()
    if python is None:
        return 1

    port = choisir_port()
    url = f"http://localhost:{port}"
    print(f"Démarrage de l'application : le navigateur s'ouvre dans quelques secondes ({url}).")
    print("L'application reste ouverte tant que cette fenêtre l'est (Ctrl+C pour l'arrêter).")
    threading.Thread(target=ouvrir_navigateur, args=(url,), daemon=True).start()
    commande = [str(python), "-m", "streamlit", "run", str(FICHIER_APPLICATION), "--server.headless", "true", "--server.port", str(port)]
    try:
        return subprocess.call(commande, cwd=RACINE)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(lancer())
