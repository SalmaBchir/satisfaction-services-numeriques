# -*- coding: utf-8 -*-
"""
Chargement, typage et contrôles de base des réponses du questionnaire.

Les titres de colonnes de l'export Google Sheets reprennent le texte des questions. Ils sont remplacés par des noms courts
(src/config.py) d'après la POSITION des colonnes, ce qui reste valable même si le libellé d'une question est retouché.
Si le nombre de colonnes change, une erreur explicite est levée.
"""
import hashlib
import platform
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

CHEMIN_DONNEES = Path("data/raw/reponses_brutes.csv")
CHEMIN_DICO = Path("questionnaire/dictionnaire_variables.csv")


# ------------------------------------------------------------------ chargement
def trouver_fichier():
    """Retourne le chemin de l'export des réponses (data/raw/reponses_brutes.csv) ou explique ce qui manque."""
    if CHEMIN_DONNEES.exists():
        return CHEMIN_DONNEES
    raise FileNotFoundError(
        "Fichier introuvable : " + CHEMIN_DONNEES.as_posix() + ".\n"
        "L'export de l'onglet des réponses de Google Sheets (format CSV) doit être placé dans le dossier data/raw du projet, "
        "sous le nom reponses_brutes.csv.")


def charger_brut(chemin):
    """Lit le CSV et renomme les colonnes d'après leur position. Retourne (tableau, titres_originaux)."""
    df = pd.read_csv(chemin, encoding="utf-8-sig")
    if df.shape[1] != len(C.COLUMNS):
        raise ValueError(
            f"Le fichier a {df.shape[1]} colonnes mais {len(C.COLUMNS)} sont attendues.\n"
            "Cause probable : le questionnaire a été modifié (question ajoutée, supprimée ou déplacée) ou le fichier "
            "n'est pas l'export de l'onglet des réponses. La liste COLUMNS de src/config.py doit alors être mise à jour.\n"
            "Colonnes trouvées :\n- " + "\n- ".join(str(c) for c in df.columns))
    originaux = list(df.columns)
    df.columns = C.COLUMNS
    return df, originaux


def charger_dictionnaire():
    """Lit le dictionnaire des variables (nature, rôle, encodage...)."""
    return pd.read_csv(CHEMIN_DICO, encoding="utf-8-sig")


def _en_nombre(serie):
    """Convertit en nombres (accepte la virgule décimale « 7,5 »). Ce qui n'est pas un nombre devient vide."""
    texte = serie.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(texte, errors="coerce").astype("float64")


def typer_colonnes(df, jour_en_premier=True):
    """Donne à chaque colonne son type (date, nombre, texte) et retourne une copie.

    jour_en_premier=True : dates de type 25/11/2026 (Google Sheets en français) ; False : dates de type 11/25/2026
    (Google Sheets en anglais américain).
    Deux sortes de dates : l'horodateur (date et heure d'envoi, écrites par Google) et la date de la dernière commande
    (choisie par le répondant). Une date illisible devient vide ; elle est comptée par controle_qualite().
    """
    out = df.copy()
    out["horodateur"] = pd.to_datetime(out["horodateur"], dayfirst=jour_en_premier, errors="coerce")
    for col in C.DATE_COLS:
        out[col] = pd.to_datetime(out[col], dayfirst=jour_en_premier, errors="coerce")
    for col in C.LIKERT_COLS + C.NUM_COLS:
        out[col] = _en_nombre(out[col])
    for col in C.CATEGORIELLES + C.TEXT_COLS:
        texte = out[col].astype("string").str.strip()
        out[col] = texte.mask(texte.fillna("") == "")
    return out


def coder(df):
    """Remplace les libellés des questions à choix par leurs codes courts (voir CODES dans config.py).
    Un libellé inattendu devient vide : il est signalé par controle_modalites()."""
    out = df.copy()
    for col, table in C.CODES.items():
        out[col] = out[col].map(table)
    return out


def tranche_age(ages):
    """Discrétise l'âge en tranches (18-24, 25-34, ...) : utile pour comparer des groupes et pour les graphiques."""
    t = C.TRANCHES_AGE
    return pd.cut(ages, bins=t["bornes"], labels=t["etiquettes"], right=False)


# ------------------------------------------------------------------ contrôles
def controle_modalites(df):
    """Libellés observés qui ne figurent pas dans la liste attendue (faute de frappe, question modifiée...)."""
    inattendus = {}
    for col, attendus in C.MODALITES.items():
        obs = df[col].dropna()
        mauvais = obs[~obs.isin(attendus)]
        if len(mauvais):
            inattendus[col] = mauvais.value_counts().to_dict()
    return inattendus


def coordonnees_possibles(df):
    """Repère les textes qui ressemblent à une adresse e-mail ou à un numéro de téléphone (à relire manuellement).
    Retourne {numéro de ligne dans Google Sheets : [colonnes concernées]} ; la ligne 1 de la feuille est l'en-tête."""
    motif = r"[\w.+-]+@[\w-]+\.[\w.-]+|(?:\+?\d[ .\-]?){9,}"
    trouvees = {}
    for col in C.TEXT_COLS:
        masque = df[col].astype("string").str.contains(motif, regex=True, na=False)
        for i in df.index[masque]:
            trouvees.setdefault(int(i) + 2, []).append(col)
    return trouvees


def commentaires_a_relire(df):
    """Commentaires libres à relire à la main : les réponses où au moins un des deux commentaires est rempli, avec le numéro
    de leur ligne dans Google Sheets (la ligne 1 de la feuille est l'en-tête). La lecture sert à repérer un nom, une adresse
    e-mail, un numéro de téléphone ou tout détail identifiant ; coordonnees_possibles() ne repère que les e-mails et les téléphones."""
    c = df[C.TEXT_COLS].copy()               # pandas : ne garde que les deux colonnes de commentaires
    c.index = c.index + 2                    # ligne 0 du tableau = ligne 2 de la feuille Google
    c.index.name = "ligne_dans_Sheets"
    return c.dropna(how="all")               # pandas : écarte les réponses sans aucun commentaire


def incoherences_commandes(df):
    """Lignes où le nombre de commandes problématiques dépasse le nombre de commandes : impossible logiquement.
    Ces lignes sont traitées lors du nettoyage (correction, exclusion ou valeur manquante, avec justification)."""
    masque = df["nb_problemes_12m"] > df["nb_commandes_12m"]
    sortie = df.loc[masque, ["nb_commandes_12m", "nb_problemes_12m"]].copy()
    sortie.insert(0, "ligne_dans_Sheets", sortie.index + 2)
    return sortie.reset_index(drop=True)


def jours_depuis_derniere_commande(df):
    """Nombre de jours entre la dernière commande (réponse du répondant) et le jour d'envoi du formulaire (horodateur).
    Une date ne peut pas entrer telle quelle dans un modèle : on la remplace par ce nombre de jours.
    Une valeur négative veut dire « dernière commande dans le futur » : impossible, à traiter lors du nettoyage."""
    return (df["horodateur"].dt.normalize() - df["date_derniere_commande"]).dt.days


def incoherences_dates(df):
    """Lignes où la date de la dernière commande est impossible ou contredit le nombre de commandes des 12 derniers mois.
    Trois cas : (1) date dans le futur ; (2) au moins une commande sur 12 mois, mais dernière commande plus ancienne
    que 365 jours ; (3) aucune commande sur 12 mois, mais dernière commande datant de 365 jours ou moins.
    Ces lignes sont traitées lors du nettoyage (correction, exclusion ou valeur manquante, avec justification)."""
    jours = jours_depuis_derniere_commande(df)
    fenetre = C.FENETRE_COMMANDES_JOURS
    cas = pd.Series(pd.NA, index=df.index, dtype="object")
    cas[jours < 0] = "date dans le futur"
    cas[(df["nb_commandes_12m"] >= 1) & (jours > fenetre)] = "dernière commande trop ancienne (commandes sur 12 mois)"
    cas[(df["nb_commandes_12m"] == 0) & (jours >= 0) & (jours <= fenetre)] = "dernière commande récente (aucune commande sur 12 mois)"
    masque = cas.notna().to_numpy()
    sortie = pd.DataFrame({
        "ligne_dans_Sheets": df.index[masque] + 2,
        "date_derniere_commande": df.loc[masque, "date_derniere_commande"].dt.strftime("%d/%m/%Y").to_numpy(),
        "jours_ecoules": jours[masque].to_numpy(),
        "nb_commandes_12m": df.loc[masque, "nb_commandes_12m"].to_numpy(),
        "probleme": cas[masque].to_numpy(),
    })
    return sortie.reset_index(drop=True)


def valeurs_a_examiner(df):
    """Valeurs plausibles mais inhabituelles (au-dessus des seuils de config.SEUILS_A_EXAMINER) : à examiner lors du nettoyage.
    Ce ne sont pas forcément des erreurs : un utilisateur très actif existe vraiment."""
    lignes = []
    for col, seuil in C.SEUILS_A_EXAMINER.items():
        for i in df.index[df[col] > seuil]:
            lignes.append({"ligne_dans_Sheets": int(i) + 2, "variable": col, "valeur": df.at[i, col], "seuil": seuil})
    return pd.DataFrame(lignes, columns=["ligne_dans_Sheets", "variable", "valeur", "seuil"])


def controle_qualite(df):
    """Contrôles rapides de qualité (la correction relève du nettoyage)."""
    sans_horodateur = df.drop(columns=["horodateur"])

    def hors_echelle(s):
        v = s.dropna()
        return int(((v < C.LIKERT_MIN) | (v > C.LIKERT_MAX) | (v % 1 != 0)).sum())

    def hors_intervalle(s, lo, hi):
        v = s.dropna()
        return int(((v < lo) | (v > hi)).sum())

    def non_entieres(s):
        v = s.dropna()
        return int((v % 1 != 0).sum())

    hors_likert = {c: hors_echelle(df[c]) for c in C.LIKERT_COLS}
    hors_plage = {c: hors_intervalle(df[c], lo, hi) for c, (lo, hi) in C.PLAGES.items()}
    decimaux = {c: non_entieres(df[c]) for c in ("age", "nb_commandes_12m", "nb_problemes_12m")}
    uniformes = int((df[C.CRITERES].nunique(axis=1) == 1).sum())
    return {
        "reponses": len(df),
        "doublons_exacts": int(sans_horodateur.duplicated().sum()),
        "textes_avec_coordonnees_possibles": coordonnees_possibles(df),
        "dates_invalides": int(df["horodateur"].isna().sum()),
        "dates_derniere_commande_invalides": int(df["date_derniere_commande"].isna().sum()),
        "dates_derniere_commande_incoherentes": len(incoherences_dates(df)),
        "valeurs_likert_hors_echelle": {c: n for c, n in hors_likert.items() if n},
        "valeurs_numeriques_hors_plage": {c: n for c, n in hors_plage.items() if n},
        "comptages_non_entiers": {c: n for c, n in decimaux.items() if n},
        "problemes_superieurs_aux_commandes": len(incoherences_commandes(df)),
        "valeurs_inhabituelles_a_examiner": len(valeurs_a_examiner(df)),
        "lignes_aux_9_criteres_identiques": uniformes,
        "manquants_par_variable": df.isna().sum()[lambda s: s > 0].sort_values(ascending=False).to_dict(),
    }


def fiche_identite(chemin, df):
    """Fiche d'identité du fichier de réponses : taille, période, empreinte SHA-256, versions des outils.
    L'empreinte change si une seule case du fichier change : elle prouve quel fichier a été analysé."""
    chemin = Path(chemin)
    contenu = chemin.read_bytes()
    debut, fin = df["horodateur"].min(), df["horodateur"].max()

    def jour(t):
        return f"{t:%d/%m/%Y %H:%M}" if pd.notna(t) else "inconnue"

    return {
        "service_etudie": C.SERVICE,
        "fichier": chemin.as_posix(),
        "taille_ko": round(len(contenu) / 1024, 1),
        "reponses_lignes": len(df),
        "variables_colonnes": df.shape[1],
        "premiere_reponse": jour(debut),
        "derniere_reponse": jour(fin),
        "empreinte_sha256_16": hashlib.sha256(contenu).hexdigest()[:16],
        "date_du_controle": date.today().strftime("%d/%m/%Y"),
        "python": platform.python_version(),
        "pandas": pd.__version__,
    }


# ------------------------------------------------------------------ description
def variables_explicatives():
    """Variables qui serviront à prédire la satisfaction : toutes sauf la cible et celles écartées du modèle (config.py)."""
    return [c for c in C.COLUMNS if c not in C.EXCLUES_DU_MODELE and c != C.CIBLE]


def resume_variables(df, dico):
    """Une ligne par variable : nature, rôle, valeurs valides/manquantes, statistiques simples."""
    lignes = []
    for var in C.COLUMNS:
        s = df[var]
        d = dico.loc[dico["variable"] == var].iloc[0]
        ligne = {
            "variable": var,
            "nature": str(d["nature"]).split(" (")[0],
            "role": str(d["role"]).split(" (")[0],
            "n_valides": int(s.notna().sum()),
            "n_manquants": int(s.isna().sum()),
            "n_distincts": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            ligne.update(min=s.min(), max=s.max(), moyenne=round(float(s.mean()), 2), asymetrie=round(float(s.skew()), 2))
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def statistiques_numpy(df, colonnes):
    """Indicateurs statistiques calculés avec NumPy (moyenne, écart-type, quartiles...)."""
    lignes = []
    for col in colonnes:
        x = df[col].dropna().to_numpy(dtype=float)
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        lignes.append({"variable": col, "n": len(x), "moyenne": np.mean(x), "ecart_type": np.std(x, ddof=1),
                       "min": np.min(x), "Q1": q1, "mediane": med, "Q3": q3, "max": np.max(x)})
    return pd.DataFrame(lignes).round(2)


def distribution_likert(df, colonnes=None):
    """Pourcentage de réponses pour chaque note de 1 à 5, une ligne par variable."""
    colonnes = colonnes or C.LIKERT_COLS
    notes = list(range(C.LIKERT_MIN, C.LIKERT_MAX + 1))
    out = {c: df[c].value_counts(normalize=True).reindex(notes, fill_value=0.0).astype(float) for c in colonnes}
    return (pd.DataFrame(out).astype(float).T * 100).round(1)


def seuils_satisfaction(df):
    """Pour chaque seuil possible, part de satisfaits : aide à choisir où couper la cible (discrétisation)."""
    s = df[C.CIBLE].dropna()
    lignes = []
    for seuil in (3, 4, 5):
        part = float((s >= seuil).mean() * 100)
        lignes.append({"definition": f"satisfait = note >= {seuil}", "satisfaits_%": round(part, 1),
                       "non_satisfaits_%": round(100 - part, 1),
                       "classe_minoritaire_%": round(min(part, 100 - part), 1),
                       "equilibre_ok(>=25%)": "oui" if min(part, 100 - part) >= 25 else "non"})
    return pd.DataFrame(lignes)


def satisfaction_par_tranche_age(df):
    """Effectif, note moyenne et part de satisfaits par tranche d'âge (aperçu de la discrétisation de l'âge)."""
    t = df.assign(tranche_age=tranche_age(df["age"]))
    return (t.groupby("tranche_age", observed=False)
             .agg(effectif=(C.CIBLE, "size"), note_moyenne=(C.CIBLE, "mean"),
                  pct_satisfaits=(C.CIBLE, lambda s: 100 * (s.dropna() >= C.SEUIL_SATISFAIT).mean()))
             .round({"note_moyenne": 2, "pct_satisfaits": 1}).reset_index())


def suivi_collecte(df):
    """Compare la collecte aux objectifs fixés dans config.OBJECTIFS et décrit la composition de l'échantillon."""
    obj = C.OBJECTIFS
    codes = coder(df).assign(tranche_age=tranche_age(df["age"]))
    n = len(df)
    statut = codes["statut"].dropna()
    prime = codes["abonne_prime"].dropna()
    non_etudiants = float((statut != "etudiant").mean() * 100) if len(statut) else 0.0
    part_prime = float((prime == "prime").mean() * 100) if len(prime) else 0.0
    plus_petit_groupe = min(part_prime, 100 - part_prime) if len(prime) else 0.0
    lignes = [
        ("Réponses : objectif", obj["total"], n),
        ("Réponses : minimum", obj["minimum"], n),
        ("Part de non-étudiants (%)", round(obj["part_non_etudiants"] * 100), round(non_etudiants, 1)),
        ("Part du plus petit groupe (avec ou sans Prime) (%)", round(obj["part_min_par_formule"] * 100),
         round(plus_petit_groupe, 1)),
    ]
    objectifs = pd.DataFrame(lignes, columns=["objectif", "cible", "actuel"])
    objectifs["atteint"] = np.where(objectifs["actuel"] >= objectifs["cible"], "oui", "non")
    compo = {}
    for col in ["statut", "tranche_age", "zone_habitation", "abonne_prime", "appareil_principal", "frequence_utilisation"]:
        t = codes[col].value_counts(dropna=False).rename("n").to_frame()
        t["pourcentage"] = (t["n"] / max(n, 1) * 100).round(1)
        compo[col] = t.sort_index() if col == "tranche_age" else t
    return objectifs, compo


def _fr(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def synthese_collecte(df):
    """Synthèse rédigée de la collecte : taille, période et composition de l'échantillon. Tous les chiffres sont calculés sur les données."""
    codes = coder(df)
    n = len(df)
    debut, fin = df["horodateur"].min(), df["horodateur"].max()
    nb_num = len(C.LIKERT_COLS) + len(C.NUM_COLS)
    obligatoires = [c for c in C.COLUMNS if c not in ("assistance_support", "points_forts", "points_faibles")]
    complets = float(df[obligatoires].notna().all(axis=1).mean() * 100)
    pct = lambda col, val: float((codes[col] == val).mean() * 100)
    sat = df[C.CIBLE].dropna()
    part_sat = float((sat >= C.SEUIL_SATISFAIT).mean() * 100)
    comm = int(df["points_forts"].notna().sum()), int(df["points_faibles"].notna().sum())
    ages = df["age"].dropna()
    return (
        f"Les données ont été collectées du {debut:%d/%m/%Y} au {fin:%d/%m/%Y} au moyen d'un questionnaire en ligne "
        f"(Google Forms) portant sur {C.SERVICE} ; les réponses sont stockées automatiquement dans Google Sheets puis exportées en CSV. "
        f"Le jeu de données brut compte {n} réponses et {df.shape[1]} variables : {nb_num} numériques ou ordinales "
        f"codées en nombres, {len(C.CATEGORIELLES)} catégorielles, {len(C.TEXT_COLS)} textuelles, "
        f"{len(C.DATE_COLS)} date saisie par le répondant (dernière commande) et un horodateur. "
        f"{_fr(complets)} % des réponses sont complètes sur les questions obligatoires. "
        f"Âge moyen : {_fr(ages.mean())} ans (de {int(ages.min())} à {int(ages.max())} ans). "
        f"Répartition des répondants : {_fr(pct('statut', 'etudiant'), 0)} % d'étudiants, "
        f"{_fr(pct('abonne_prime', 'prime'), 0)} % d'abonnés Amazon Prime, "
        f"{_fr(pct('zone_habitation', 'grande_ville'), 0)} % vivant dans une grande ville. "
        f"La satisfaction globale moyenne est de {_fr(sat.mean(), 2)} sur 5 (écart-type {_fr(sat.std(), 2)}) et "
        f"{_fr(part_sat)} % des répondants se déclarent satisfaits (note supérieure ou égale à {C.SEUIL_SATISFAIT}). "
        f"Commentaires libres : {comm[0]} sur les points forts et {comm[1]} sur les points faibles."
    )
