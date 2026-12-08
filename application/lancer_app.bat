@echo off
rem Lance l'application de prediction (Streamlit) : double-clic sur ce fichier.
rem Au premier lancement, le script prepare tout seul l'environnement (.venv) et installe les bibliotheques ;
rem les lancements suivants sont immediats. Pour arreter l'application : fermer cette fenetre.

cd /d "%~dp0.."

where py >nul 2>nul
if not errorlevel 1 (
    py -3 application\lancer_app.py
    goto fin
)
where python >nul 2>nul
if not errorlevel 1 (
    python application\lancer_app.py
    goto fin
)
echo Python est introuvable. Installez Python 3.12 ou 3.13 depuis https://www.python.org/downloads/
echo ^(cochez "Add python.exe to PATH" pendant l'installation^), puis double-cliquez de nouveau sur ce fichier.

:fin
pause
