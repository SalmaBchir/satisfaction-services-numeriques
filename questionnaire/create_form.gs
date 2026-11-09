/**
 * Création du questionnaire « Satisfaction des utilisateurs d'Amazon France » (Google Forms).
 *
 * Script Google Apps Script : la fonction creerQuestionnaire() crée le formulaire (17 questions sur 5 pages),
 * le publie et crée la feuille Google Sheets qui reçoit les réponses (26 colonnes, horodateur compris).
 * Les liens du formulaire et de la feuille sont écrits dans le journal d'exécution.
 *
 * Partie 1 : contenu du questionnaire. Partie 2 : moteur de création.
 * L'ordre et le nombre des questions déterminent l'ordre des colonnes de l'export (voir COLUMNS dans src/config.py) :
 * ils ne changent plus après la diffusion du formulaire.
 */

// =====================================================================================
//  1. CONTENU DU QUESTIONNAIRE
// =====================================================================================
var TITRE = "Enquête – Satisfaction des utilisateurs d’Amazon France";
var DESCRIPTION = "Bonjour, et merci de prendre quelques minutes pour répondre à cette enquête.\n\nElle porte sur votre satisfaction vis-à-vis d’Amazon France : le site amazon.fr et l’application Amazon. Durée : environ 4 minutes.\n\n• Enquête réservée aux personnes de 18 ans et plus qui vivent en France et qui ont déjà passé au moins une commande sur Amazon France.\n• Elle est réalisée dans le cadre d’un mini-projet universitaire (Programmation avancée avec Python) et elle est indépendante : Amazon n’en est ni l’organisateur ni le partenaire.\n• Elle est anonyme : aucun nom, e-mail ou numéro de téléphone n’est demandé. Merci de ne pas en écrire dans les commentaires.\n• Les réponses servent uniquement à ce projet, sous forme de statistiques et d’un jeu de données anonymisé.\n• Il n’y a pas de bonne ou de mauvaise réponse : seule votre expérience compte.\n\nEn envoyant le formulaire, vous acceptez de participer à l’enquête.";
var MESSAGE_FIN = "Merci beaucoup pour votre participation ! Vos réponses sont enregistrées. Si vous le souhaitez, vous pouvez transmettre ce questionnaire à deux ou trois personnes de votre entourage qui vivent en France et utilisent Amazon.";
var NOM_FEUILLE = "Réponses – Satisfaction Amazon France";

// Une partie = une page du formulaire. Types de question : choix, echelle, texte, nombre, date, paragraphe, grille.
var PARTIES = [
  {
    titre: "Partie 1 sur 5 – Votre profil",
    aide: "Ces informations servent uniquement à comparer des groupes d’utilisateurs.",
    questions: [
      {
        variable: "age",
        type: "nombre",
        titre: "Quel est votre âge ?",
        aide: "Nombre entier, en années (18 ou plus).",
        obligatoire: true,
        min: 18,
        max: 99,
        aide_validation: "Indiquez votre âge en années, entre 18 et 99."
      },
      {
        variable: "statut",
        type: "choix",
        titre: "Quelle est votre situation actuelle ?",
        obligatoire: true,
        choix: ["Étudiant(e)", "En emploi", "Sans emploi, retraité(e) ou autre"]
      },
      {
        variable: "zone_habitation",
        type: "choix",
        titre: "Où habitez-vous ?",
        obligatoire: true,
        choix: [
          "Dans une grande ville ou son agglomération (plus de 100 000 habitants)",
          "Dans une ville moyenne ou une petite ville",
          "Dans une commune rurale"
        ]
      },
      {
        variable: "aisance_numerique",
        type: "echelle",
        titre: "À quel point êtes-vous à l’aise avec les outils numériques (smartphone, applications, sites web) ?",
        obligatoire: true,
        etiquettes: ["Pas du tout à l’aise", "Très à l’aise"]
      }
    ]
  },
  {
    titre: "Partie 2 sur 5 – Amazon France et votre avis général",
    aide: "Toutes les questions suivantes portent sur Amazon France : le site amazon.fr et l’application Amazon.",
    questions: [
      {
        variable: "abonne_prime",
        type: "choix",
        titre: "Êtes-vous abonné(e) à Amazon Prime ?",
        obligatoire: true,
        choix: [
          "Oui, j’ai un abonnement Amazon Prime",
          "Non, je n’ai pas d’abonnement Amazon Prime"
        ]
      },
      {
        variable: "satisfaction_globale",
        type: "echelle",
        titre: "Globalement, quel est votre niveau de satisfaction vis-à-vis d’Amazon France ?",
        obligatoire: true,
        etiquettes: ["Pas du tout satisfait(e)", "Très satisfait(e)"]
      },
      {
        variable: "intention_reutilisation",
        type: "echelle",
        titre: "Si vous aviez le choix, continueriez-vous à commander sur Amazon France dans les 6 prochains mois ?",
        obligatoire: true,
        etiquettes: ["Certainement pas", "Certainement"]
      }
    ]
  },
  {
    titre: "Partie 3 sur 5 – Votre usage d’Amazon France",
    aide: "",
    questions: [
      {
        variable: "appareil_principal",
        type: "choix",
        titre: "Avec quel appareil utilisez-vous le plus souvent Amazon France ?",
        obligatoire: true,
        choix: [
          "Principalement un smartphone",
          "Principalement un ordinateur",
          "Les deux à peu près autant"
        ]
      },
      {
        variable: "frequence_utilisation",
        type: "choix",
        titre: "À quelle fréquence utilisez-vous Amazon France (pour chercher, comparer ou commander) ?",
        obligatoire: true,
        choix: [
          "Presque tous les jours",
          "Plusieurs fois par mois",
          "Environ une fois par mois",
          "Quelques fois par an"
        ]
      },
      {
        variable: "nb_commandes_12m",
        type: "nombre",
        titre: "Combien de commandes avez-vous passées sur Amazon France au cours des 12 derniers mois ?",
        aide: "Estimation, en nombre entier. Écrivez 0 si vous n’avez rien commandé.",
        obligatoire: true,
        min: 0,
        max: 300,
        aide_validation: "Indiquez un nombre entier entre 0 et 300."
      },
      {
        variable: "duree_session_min",
        type: "nombre",
        titre: "En moyenne, combien de minutes dure une visite sur Amazon France (site ou application) ?",
        aide: "Estimation approximative, en nombre entier (exemple : 15).",
        obligatoire: true,
        min: 1,
        max: 600,
        aide_validation: "Indiquez un nombre de minutes entre 1 et 600."
      },
      {
        variable: "nb_problemes_12m",
        type: "nombre",
        titre: "Parmi ces commandes, combien ont posé un problème (retard important, colis perdu ou abîmé, produit non conforme, remboursement difficile) ?",
        aide: "Nombre entier, qui ne peut pas dépasser votre nombre de commandes. Écrivez 0 si aucune commande n’a posé de problème.",
        obligatoire: true,
        min: 0,
        max: 300,
        aide_validation: "Indiquez un nombre entier entre 0 et 300."
      },
      {
        variable: "date_derniere_commande",
        type: "date",
        titre: "À quelle date environ avez-vous passé votre dernière commande sur Amazon France ?",
        aide: "Une date approximative suffit (jour, mois, année). Si c’était il y a plus d’un an, indiquez-la quand même.",
        obligatoire: true
      }
    ]
  },
  {
    titre: "Partie 4 sur 5 – Votre évaluation détaillée",
    aide: "Notez chaque aspect de 1 à 5 : 1 = très mauvais · 2 = mauvais · 3 = moyen · 4 = bon · 5 = excellent.",
    questions: [
      {
        type: "grille",
        titre: "Comment évaluez-vous les aspects suivants d’Amazon France ?",
        aide: "1 = très mauvais · 2 = mauvais · 3 = moyen · 4 = bon · 5 = excellent",
        obligatoire: true,
        lignes: [
          "Facilité d’utilisation",
          "Facilité de navigation (trouver un produit, suivre une commande)",
          "Temps de réponse (rapidité d’affichage, de la recherche et du paiement)",
          "Disponibilité (le site ou l’application fonctionne quand j’en ai besoin)",
          "Design et interface (clarté, esthétique)",
          "Sécurité perçue (confiance dans le paiement et la protection des données)",
          "Accessibilité (lisibilité, aide à la navigation, compatibilité mobile)",
          "Fiabilité (peu de bugs ou d’erreurs)",
          "Qualité du service rendu (livraison, suivi, retours et remboursements)"
        ],
        colonnes: ["1", "2", "3", "4", "5"],
        variables: [
          "facilite_utilisation",
          "facilite_navigation",
          "temps_reponse",
          "disponibilite",
          "design_interface",
          "securite_percue",
          "accessibilite",
          "fiabilite",
          "qualite_service"
        ]
      },
      {
        variable: "assistance_support",
        type: "echelle",
        titre: "Si vous avez déjà contacté le service client d’Amazon (chat, téléphone ou e-mail), comment évaluez-vous sa qualité ?",
        aide: "Laissez vide si vous ne l’avez jamais contacté.",
        obligatoire: false,
        etiquettes: ["Très mauvaise", "Excellente"]
      }
    ]
  },
  {
    titre: "Partie 5 sur 5 – En quelques mots",
    aide: "Ces deux questions sont facultatives, mais elles nous aident beaucoup. Merci de n’écrire aucune information personnelle.",
    questions: [
      {
        variable: "points_forts",
        type: "paragraphe",
        titre: "Qu’appréciez-vous le plus sur Amazon France ?",
        aide: "Une ou deux phrases, en français si possible.",
        obligatoire: false
      },
      {
        variable: "points_faibles",
        type: "paragraphe",
        titre: "Qu’est-ce qui vous gêne le plus, ou que faudrait-il améliorer en priorité ?",
        aide: "Une ou deux phrases, en français si possible.",
        obligatoire: false
      }
    ]
  }
];

// =====================================================================================
//  2. MOTEUR DE CRÉATION
// =====================================================================================

/** Fonction à exécuter : crée le formulaire, la feuille des réponses, et affiche les liens. */
function creerQuestionnaire() {
  var form = FormApp.create(TITRE);
  form.setDescription(DESCRIPTION);
  form.setConfirmationMessage(MESSAGE_FIN);
  form.setCollectEmail(false);            // aucune adresse e-mail collectée : enquête anonyme
  form.setAllowResponseEdits(false);
  form.setShowLinkToRespondAgain(false);
  form.setProgressBar(true);
  form.setShuffleQuestions(false);

  var variables = ['horodateur'];         // ordre attendu des colonnes dans Google Sheets
  var nbQuestions = 0;

  PARTIES.forEach(function (partie, i) {
    var entete = (i === 0) ? form.addSectionHeaderItem() : form.addPageBreakItem();
    entete.setTitle(partie.titre);
    if (partie.aide) { entete.setHelpText(partie.aide); }
    partie.questions.forEach(function (q) {
      ajouterQuestion_(form, q);
      nbQuestions++;
      if (q.type === 'grille') {
        q.variables.forEach(function (v) { variables.push(v); });
      } else {
        variables.push(q.variable);
      }
    });
  });

  // Depuis 2026, Google Forms demande de « publier » un formulaire pour qu'il accepte des réponses.
  // Selon la version de l'API, la méthode peut ne pas exister : on l'appelle seulement si elle existe.
  var f = /** @type {any} */ (form);
  if (typeof f.setPublished === 'function') { f.setPublished(true); }
  form.setAcceptingResponses(true);

  // Feuille Google Sheets qui reçoit les réponses (si la création échoue, la destination se choisit depuis l'onglet Réponses du formulaire)
  var urlFeuille = '(non créée : à lier depuis l\'onglet Réponses du formulaire)';
  try {
    var feuille = SpreadsheetApp.create(NOM_FEUILLE);
    try {   // dates en jour/mois/année et heure de Paris : c'est le format que lit le notebook
      feuille.setSpreadsheetLocale('fr_FR');
      feuille.setSpreadsheetTimeZone('Europe/Paris');
    } catch (e2) {
      Logger.log('Paramètres régionaux de la feuille non appliqués (à régler dans les paramètres de la feuille) : ' + e2.message);
    }
    form.setDestination(FormApp.DestinationType.SPREADSHEET, feuille.getId());
    urlFeuille = feuille.getUrl();
    Logger.log('Feuille : paramètres régionaux ' + feuille.getSpreadsheetLocale() + ' | fuseau horaire ' + feuille.getSpreadsheetTimeZone());
  } catch (e) {
    Logger.log('Feuille non créée automatiquement : ' + e.message);
  }

  Logger.log('Questions affichées : ' + nbQuestions + ' | colonnes attendues dans la feuille : ' + variables.length + ' (horodateur compris)');
  Logger.log('Ordre des colonnes : ' + variables.join(', '));
  if (typeof f.isPublished === 'function') { Logger.log('Formulaire publié : ' + f.isPublished()); }
  Logger.log('LIEN À PARTAGER : ' + form.getPublishedUrl());
  Logger.log('LIEN D\'ÉDITION : ' + form.getEditUrl());
  Logger.log('FEUILLE DES RÉPONSES : ' + urlFeuille);
}

/** Ajoute une question au formulaire selon son type (fonction privée : le « _ » la masque du menu Exécuter). */
function ajouterQuestion_(form, q) {
  var item;
  if (q.type === 'choix') {
    item = form.addMultipleChoiceItem().setChoiceValues(q.choix);
  } else if (q.type === 'echelle') {
    item = form.addScaleItem().setBounds(1, 5).setLabels(q.etiquettes[0], q.etiquettes[1]);
  } else if (q.type === 'texte') {
    item = form.addTextItem();
  } else if (q.type === 'nombre') {
    item = form.addTextItem();
    item.setValidation(
      FormApp.createTextValidation()
        .setHelpText(q.aide_validation)
        .requireNumberBetween(q.min, q.max)
        .build());
  } else if (q.type === 'date') {
    item = form.addDateItem().setIncludesYear(true);     // sélecteur jour / mois / année
  } else if (q.type === 'paragraphe') {
    item = form.addParagraphTextItem();
  } else if (q.type === 'grille') {
    item = form.addGridItem().setRows(q.lignes).setColumns(q.colonnes);
  } else {
    throw new Error('Type de question inconnu : ' + q.type);
  }
  item.setTitle(q.titre);
  item.setRequired(q.obligatoire);
  if (q.aide) { item.setHelpText(q.aide); }
  return item;
}
