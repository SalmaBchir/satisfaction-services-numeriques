@echo off
rem Lance l'application de prediction (Streamlit) depuis le dossier du projet.
rem Double-clic sur ce fichier : il active l'environnement .venv, demarre l'application et ouvre le navigateur.
rem Pour arreter l'application : fermer cette fenetre (ou Ctrl+C).

cd /d "%~dp0.."

if not exist ".venv\Scripts\activate.bat" (
    echo L'environnement .venv est introuvable dans %CD%.
    echo Creez-le d'abord : python -m venv .venv, puis pip install -r requirements.txt
    pause
    exit /b 1
)
if not exist "models\modele_note_satisfaction.joblib" (
    echo Le modele est introuvable : executez d'abord le notebook 06 ^(modelisation^).
    pause
    exit /b 1
)
if not exist "models\reference_explication.joblib" (
    echo La reference de l'explication est introuvable : executez d'abord le notebook 07 ^(explicabilite^).
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"

echo Demarrage de l'application : le navigateur s'ouvre dans quelques secondes.
echo L'application reste ouverte tant que cette fenetre l'est.
start "" /min cmd /c "ping -n 6 127.0.0.1 >nul & start http://localhost:8501"
python -m streamlit run app\app.py --server.headless true --server.port 8501
pause
