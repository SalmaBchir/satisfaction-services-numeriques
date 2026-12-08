"""
conftest.py : réglages communs à tous les tests (lancés par la commande « pytest », depuis le dossier du projet).
"""

import pytest

from sources.modelisation import masquer_avertissement_mord


@pytest.fixture(autouse=True)
def avertissement_mord_masque():
    """Rétablit, avant chaque test, le filtre que sources/modelisation.py pose à l'import : pytest remet à zéro les filtres d'avertissements."""
    masquer_avertissement_mord()
