# Questionnaire – Satisfaction des utilisateurs d'Amazon France

> Outil : Google Forms · réponses enregistrées dans Google Sheets · durée estimée : environ 4 minutes  
> 17 questions affichées (dont une grille de 9 critères) = 26 colonnes dans le jeu de données (horodateur compris)  

## Texte d'introduction du formulaire

> Bonjour, et merci de prendre quelques minutes pour répondre à cette enquête.
>
> Elle porte sur votre satisfaction vis-à-vis d’Amazon France : le site amazon.fr et l’application Amazon. Durée : environ 4 minutes.
>
> • Enquête réservée aux personnes de 18 ans et plus qui vivent en France et qui ont déjà passé au moins une commande sur Amazon France.
> • Elle est réalisée dans le cadre d’un mini-projet universitaire (Programmation avancée avec Python) et elle est indépendante : Amazon n’en est ni l’organisateur ni le partenaire.
> • Elle est anonyme : aucun nom, e-mail ou numéro de téléphone n’est demandé. Merci de ne pas en écrire dans les commentaires.
> • Les réponses servent uniquement à ce projet, sous forme de statistiques et d’un jeu de données anonymisé.
> • Il n’y a pas de bonne ou de mauvaise réponse : seule votre expérience compte.
>
> En envoyant le formulaire, vous acceptez de participer à l’enquête.

## Partie 1 sur 5 – Votre profil

*Ces informations servent uniquement à comparer des groupes d’utilisateurs.*

**1. Quel est votre âge ?** *(nombre entre 18 et 99, obligatoire — variable `age`)*

Nombre entier, en années (18 ou plus).

**2. Quelle est votre situation actuelle ?** *(choix unique, obligatoire — variable `statut_professionnel`)*

- Étudiant(e)
- En emploi
- Sans emploi, retraité(e) ou autre

**3. Où habitez-vous ?** *(choix unique, obligatoire — variable `type_zone_residence`)*

- Dans une grande ville ou son agglomération (plus de 100 000 habitants)
- Dans une ville moyenne ou une petite ville
- Dans une commune rurale

**4. À quel point êtes-vous à l’aise avec les outils numériques (smartphone, applications, sites web) ?** *(échelle de 1 à 5, obligatoire — variable `aisance_numerique`)*

1 = Pas du tout à l’aise … 5 = Très à l’aise

## Partie 2 sur 5 – Amazon France et votre avis général

*Toutes les questions suivantes portent sur Amazon France : le site amazon.fr et l’application Amazon.*

**5. Êtes-vous abonné(e) à Amazon Prime ?** *(choix unique, obligatoire — variable `abonne_prime`)*

- Oui, j’ai un abonnement Amazon Prime
- Non, je n’ai pas d’abonnement Amazon Prime

**6. Globalement, quel est votre niveau de satisfaction vis-à-vis d’Amazon France ?** *(échelle de 1 à 5, obligatoire — variable `satisfaction_globale`)*

1 = Pas du tout satisfait(e) … 5 = Très satisfait(e)

**7. Si vous aviez le choix, continueriez-vous à commander sur Amazon France dans les 6 prochains mois ?** *(échelle de 1 à 5, obligatoire — variable `intention_reutilisation`)*

1 = Certainement pas … 5 = Certainement

## Partie 3 sur 5 – Votre usage d’Amazon France

**8. Avec quel appareil utilisez-vous le plus souvent Amazon France ?** *(choix unique, obligatoire — variable `equipement_numerique`)*

- Principalement un smartphone
- Principalement un ordinateur
- Les deux à peu près autant

**9. À quelle fréquence utilisez-vous Amazon France (pour chercher, comparer ou commander) ?** *(choix unique, obligatoire — variable `frequence_utilisation`)*

- Presque tous les jours
- Plusieurs fois par mois
- Environ une fois par mois
- Quelques fois par an

**10. Combien de commandes avez-vous passées sur Amazon France au cours des 12 derniers mois ?** *(nombre entre 0 et 300, obligatoire — variable `nombre_commandes_12_mois`)*

Estimation, en nombre entier. Écrivez 0 si vous n’avez rien commandé.

**11. En moyenne, combien de minutes dure une visite sur Amazon France (site ou application) ?** *(nombre entre 1 et 600, obligatoire — variable `duree_session_minutes`)*

Estimation approximative, en nombre entier (exemple : 15).

**12. Parmi ces commandes, combien ont posé un problème (retard important, colis perdu ou abîmé, produit non conforme, remboursement difficile) ?** *(nombre entre 0 et 300, obligatoire — variable `nombre_problemes_12_mois`)*

Nombre entier, qui ne peut pas dépasser votre nombre de commandes. Écrivez 0 si aucune commande n’a posé de problème.

**13. À quelle date environ avez-vous passé votre dernière commande sur Amazon France ?** *(date (jour, mois, année), obligatoire — variable `date_derniere_commande`)*

Une date approximative suffit (jour, mois, année). Si c’était il y a plus d’un an, indiquez-la quand même.

## Partie 4 sur 5 – Votre évaluation détaillée

*Notez chaque aspect de 1 à 5 : 1 = très mauvais · 2 = mauvais · 3 = moyen · 4 = bon · 5 = excellent.*

**14. Comment évaluez-vous les aspects suivants d’Amazon France ?** *(grille, obligatoire)*

Colonnes : 1, 2, 3, 4, 5 (1 = très mauvais · 2 = mauvais · 3 = moyen · 4 = bon · 5 = excellent)

- Facilité d’utilisation *(variable `facilite_utilisation`)*
- Facilité de navigation (trouver un produit, suivre une commande) *(variable `facilite_navigation`)*
- Temps de réponse (rapidité d’affichage, de la recherche et du paiement) *(variable `temps_reponse`)*
- Disponibilité (le site ou l’application fonctionne quand j’en ai besoin) *(variable `disponibilite`)*
- Design et interface (clarté, esthétique) *(variable `design_interface`)*
- Sécurité perçue (confiance dans le paiement et la protection des données) *(variable `securite_percue`)*
- Accessibilité (lisibilité, aide à la navigation, compatibilité mobile) *(variable `accessibilite`)*
- Fiabilité (peu de bugs ou d’erreurs) *(variable `fiabilite`)*
- Qualité du service rendu (livraison, suivi, retours et remboursements) *(variable `qualite_service_global`)*

**15. Si vous avez déjà contacté le service client d’Amazon (chat, téléphone ou e-mail), comment évaluez-vous sa qualité ?** *(échelle de 1 à 5, facultative — variable `note_service_client`)*

Laissez vide si vous ne l’avez jamais contacté.

1 = Très mauvaise … 5 = Excellente

## Partie 5 sur 5 – En quelques mots

*Ces deux questions sont facultatives, mais elles nous aident beaucoup. Merci de n’écrire aucune information personnelle.*

**16. Qu’appréciez-vous le plus sur Amazon France ?** *(réponse longue, facultative — variable `points_forts_amazon`)*

Une ou deux phrases, en français si possible.

**17. Qu’est-ce qui vous gêne le plus, ou que faudrait-il améliorer en priorité ?** *(réponse longue, facultative — variable `points_faibles_amazon`)*

Une ou deux phrases, en français si possible.

## Message de fin

> Merci beaucoup pour votre participation ! Vos réponses sont enregistrées. Si vous le souhaitez, vous pouvez transmettre ce questionnaire à deux ou trois personnes de votre entourage qui vivent en France et utilisent Amazon.