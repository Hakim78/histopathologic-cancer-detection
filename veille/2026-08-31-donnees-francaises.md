# Veille — Le Health Data Hub est-il une voie d'accès à des lames françaises pour Pathos Pro ?
## 31 août 2026 — Requête distincte : question d'accès aux données, pas suivi concurrentiel

Cette note répond à une question posée par Hakim Djaalal en vue de sa soutenance de M2 (mi-septembre
2026) : après avoir trouvé la page https://www.health-data-hub.fr/contact, est-ce une voie réaliste
pour obtenir de vraies lames françaises de ganglion sentinelle mammaire, sachant qu'il valide
aujourd'hui sur CAMELYON16/17 (lames néerlandaises), avec 16 Go de disque libres et une connexion
lente. Aucune note antérieure dans `veille/` ne traite ce sujet.

**Avertissement méthodologique.** Toutes les recherches d'aujourd'hui ont été faites par outils de
recherche web et de récupération de page automatisés, sans navigateur et sans exécution de
JavaScript. Plusieurs pages du Health Data Hub utilisent des filtres dynamiques (rendu côté client)
que ces outils ne peuvent pas activer : certaines listes complètes n'ont donc pas pu être obtenues.
Chaque affirmation ci-dessous est marquée « confirmé par lecture directe » ou « résumé de recherche,
non lu directement » selon la manière dont je l'ai obtenue, conformément à la règle du projet.

---

## CONCLUSION EN PREMIER (trois lignes demandées)

Non : le Health Data Hub n'est pas une voie pertinente pour Pathos Pro à court terme. Son circuit
documenté (avis du CESREES puis autorisation CNIL puis mise à disposition) affiche des délais
mesurés de plusieurs mois à plus de deux ans selon la Cour des comptes, structurellement
incompatibles avec une soutenance mi-septembre 2026, et aucune base de ganglion sentinelle mammaire
n'y est référencée.

Le catalogue référence une seule base de lames entières de sein identifiée aujourd'hui, APRIORICS
(CHU de Toulouse, environ 9 000 lames), mais elle porte sur la tumeur primitive et l'immunohistochimie,
pas sur le ganglion, et rien dans sa fiche n'indique qu'elle soit librement accessible à un porteur
extérieur.

Pour la slide de réserve « accès aux données françaises » : présenter le HDH comme identifié et
écarté pour des raisons de délai et de statut documentées (pas par méconnaissance du sujet), rappeler
que CAMELYON16/17 reste la validation retenue pour la soutenance, et citer les voies réalistes de
lames françaises (stage en CHU ou chez un éditeur, appel à projets) comme des pistes documentées pour
l'après-soutenance, pas pour maintenant.

---

## 1. Le Health Data Hub, la réalité

**Nature et données hébergées.** Confirmé par lecture directe de la page d'accueil
(https://www.health-data-hub.fr/) : le Health Data Hub (Plateforme des données de santé) est un
groupement d'intérêt public créé par la loi du 24 juillet 2019, guichet unique d'accès aux données
de santé françaises. Ce qu'il héberge ou référence, confirmé par lecture directe : le **SNDS
historique** (SNIIRAM, PMSI, CépiDC), les **entrepôts de données de santé (EDS)** hospitaliers
versés volontairement par des établissements, et un **répertoire national des bases de données de
santé**. Le « Catalogue du SNDS » proprement dit (bases complémentaires à la base principale,
22 bases selon un résumé de recherche non lu sur une page unique aujourd'hui) est un dispositif
distinct, encadré par arrêté ministériel.

**Le répertoire national des bases de données de santé.** Confirmé par lecture directe
(https://www.health-data-hub.fr/repertoire-national-des-bases-de-donnees-de-sante) : 43 bases
recensées au jour de la consultation, filtrables par domaine médical, dont un filtre
**« Anatomie cytologie (11 bases) »**. Je n'ai pas pu obtenir la liste complète de ces 11 bases : le
filtre est rendu en JavaScript et mon outil de récupération de page ne l'exécute pas. Un exemple pris
au hasard dans le répertoire, EDSh CHU Limoges (https://health-data-hub.fr/repertoire-national-des-bases-de-donnees-de-sante/edsh-chu-limoges,
confirmé par lecture directe), montre qu'un EDS hospitalier « anatomie cytologie » désigne le plus
souvent des données de dossiers médicaux structurées et indexées, sans que le format exact (image
numérisée ou seulement compte rendu texte) soit précisé sur la fiche elle-même.

**Réponse ferme à la question posée : oui, le catalogue référence au moins une base avec des images
de lames entières.** Confirmé par lecture directe de sa fiche
(https://www.health-data-hub.fr/catalogue-de-donnees/apriorics-apprentissage-profond-renforce-pour-limmunohistochimie-pour-la) :

- **Nom : APRIORICS** (Apprentissage Profond Renforcé pour l'ImmunohistOchimie pour la
  Requalification d'Images de Cancers du Sein).
- **Porteur : CHU de Toulouse, Institut Universitaire du Cancer de Toulouse (IUCT-Oncopole)**,
  responsable scientifique Dr Camille Franchet.
- **Contenu : lames virtuelles appariées, coloration standard (HES) et immunohistochimie**, cancer
  du sein de stade précoce, chirurgie première et chirurgie après chimiothérapie néoadjuvante.
- **Volume : 1 263 patients cible, 9 000 lames pseudonymisées numérisées**, période de collecte
  2018-2021 (figée, pas de collecte en cours).
- **Aucune mention de ganglion sentinelle** sur la fiche : le sujet est la tumeur primitive et la
  requalification par IHC, pas la détection de métastase ganglionnaire.
- **Accessibilité non établie** : la fiche précise que « le CHU de Toulouse n'a aujourd'hui pas
  d'objectif d'appariement de cette base avec le SNDS », et aucune procédure d'accès externe n'y est
  décrite. La base est répertoriée comme versée à « l'Entrepôt de la PDS », mais rien ne confirme
  qu'elle soit ouverte à la demande d'un tiers en l'état.

Deux autres entrées « sein » trouvées dans une recherche croisée (ISIS, Institut de cancérologie de
l'Ouest ; e-SIS, dépistage organisé Gard-Lozère) sont des bases cliniques ou de registre, sans mention
d'imagerie de lames dans ce que j'ai pu lire aujourd'hui.

**Antécédent HDH en anatomopathologie, hors sein.** Confirmé par lecture directe
(https://www.health-data-hub.fr/actualites/ouverture-dalgorithmes-de-deep-learning-sur-des-lames-virtuelles-de-biopsies,
18 décembre 2020) : la Société Française de Pathologie, le Grand Défi et le Health Data Hub ont
coorganisé en 2020 un data challenge sur des lames de biopsies et conisations du col de l'utérus
(« des milliers de lames », 547 compétiteurs). À l'époque, seuls les algorithmes de trois des quatre
lauréats ont été publiés en open source ; l'article ne dit pas si les lames elles-mêmes étaient alors
accessibles (voir section 3 pour leur publication ultérieure).

**La page de contact que Hakim a trouvée.** Confirmé par lecture directe
(https://www.health-data-hub.fr/contact) : c'est un formulaire structuré par profil (porteur de
projet, responsable de données, citoyen, candidat, journaliste) avec une catégorie explicite
« Demande sur les procédures d'accès aux données », plus un lien vers la FAQ et un forum d'entraide
(https://entraide.health-data-hub.fr/). C'est un point d'entrée légitime pour poser une question
avant de déposer un dossier, pas un raccourci qui contourne le circuit décrit en section 2.

---

## 2. Procédure d'accès

**Circuit général**, confirmé par lecture directe (https://www.health-data-hub.fr/demarches-reglementaires) :
trois voies selon le cas. Recherche interne sans formalité CNIL ; procédures simplifiées sans
autorisation CNIL si conformité à une méthodologie de référence (MR) ; ou autorisation CNIL complète,
avec avis du CESREES pour la réutilisation de données existantes (le cas de Pathos Pro) ou avis d'un
Comité de Protection des Personnes pour un recueil de données nouveau. Cette page elle-même ne donne
aucun délai chiffré.

**Étapes et délais théoriques** (résumé de recherche recoupant plusieurs pages du site HDH, non lu
sur une page unique aujourd'hui, mais cohérent avec la description qualitative ci-dessus) : dossier
transmis complet au CESREES sous 7 jours ouvrés ; avis du CESREES sous 1 mois ; autorisation CNIL
sous 2 mois renouvelable une fois ; mise à disposition effective des données estimée ensuite à
2 mois indicatifs après signature de convention. **Ce sont des délais affichés, pas des délais
mesurés : voir ci-dessous pour les chiffres réels documentés.**

**Délais réels documentés, à privilégier sur les délais théoriques.**

- Cour des comptes, rapport sur la CNIL, publié début juin (année exacte non confirmée aujourd'hui) :
  « le délai entre la demande d'autorisation et la mise à disposition effective des données [de
  santé] aux chercheurs est excessivement long, pouvant dépasser deux années », en raison de « la
  superposition de trois procédures : l'avis du comité d'éthique et scientifique, l'autorisation de
  la Cnil, puis la mise à disposition par la Cnam ». Pour la seule étape CNIL en 2024 : délai moyen
  63 jours, mais supérieur à 4 mois dans 15 % des cas d'autorisations simples. Confirmé par lecture
  directe de l'article qui cite ce rapport : https://www.ticpharma.com/story?ID=3288 (rapport
  lui-même non ouvert directement).
- Cour des comptes, Rapport annuel sur l'application des lois de financement de la sécurité sociale
  (RALFSS), publié le 29 mai (année suggérée 2024 par le contexte, non confirmée avec certitude) : au
  31 décembre 2023, **110 projets déjà autorisés par la CNIL depuis au moins un an attendaient encore
  l'accès effectif au SNDS**, certains avec un délai supérieur à deux ans et demi. Confirmé par
  lecture directe : https://www.ticpharma.com/story?ID=2611 (rapport lui-même non ouvert directement).
- Le Health Data Hub a publié son bilan d'activité 2024 le 12 mars 2025 **sans aucun chiffre de délai
  moyen d'accès**. Confirmé par lecture directe : https://www.ticpharma.com/story?ID=2859. Ce silence
  chiffré, après les critiques répétées de la Cour des comptes, est notable en soi.
- Un chiffre « délai moyen 18 mois », un objectif « 7 mois en 2025 pour les projets avec appariement
  multi-sources », et une comparaison internationale (Finlande 6 à 11 mois, Allemagne moins de 3 mois,
  UK Biobank moins de 4 mois en 2022) circulent dans un article de blog non institutionnel
  (reagjir-idf.fr, 7 novembre 2025) **sans aucune source primaire citée dans l'article lui-même**.
  **Je ne peux pas confirmer ces chiffres et j'interdis explicitement leur citation en l'état.**

**Qui peut déposer, et un M2 seul est-il recevable.** Aucune réponse binaire trouvée dans un texte
unique et général. Éléments convergents rassemblés aujourd'hui :

- Un cahier des charges d'appel à projets du Health Data Hub (résumé de recherche, PDF non ouvert
  directement aujourd'hui, probablement l'AAP GD4H ou DAtAE) indique explicitement que « le porteur
  de projet doit être une personne morale enregistrée en France », avec une liste de structures
  éligibles (établissement de santé public ou privé, société savante rattachée à un Conseil National
  Professionnel, groupement de coopération sanitaire, structure labellisée Institut
  Hospitalo-Universitaire) ; un porteur individuel (coordinateur scientifique) n'y est possible
  qu'adossé par convention à l'une de ces structures ; la structure coordinatrice doit en outre
  disposer d'un entrepôt de données de santé conforme CNIL, ou s'y engager sous 12 mois.
- Confirmé par lecture directe de https://www.health-data-hub.fr/projets : les filtres de type
  d'organisation porteuse affichés (« Etablissement public de santé », « Université, école, structure
  de recherches », « Entreprise du médicament », etc.) ne comportent aucune catégorie « personne
  physique ».
- La doctrine générale de la CNIL sur le « responsable de traitement » en recherche
  (https://www.cnil.fr/fr/recherches-sante-quelles-formalites, confirmé par lecture directe) traite
  la question au cas par cas et n'exclut pas en toutes lettres un chercheur indépendant sans
  rattachement institutionnel, mais n'en clarifie pas non plus les conséquences pratiques ni n'en
  donne d'exemple.
- **Constat factuel** : aucun texte lu aujourd'hui n'autorise ni n'interdit explicitement, noir sur
  blanc, un porteur M2 sans aucune structure d'adossement. Mais aucun exemple positif d'un tel porteur
  solo n'a non plus été trouvé, et la structure même du site (catégories de porteurs, exigence de
  personne morale dans le cahier des charges consulté) indique une voie non prévue pour ce cas de
  figure. Un adossement institutionnel (école, laboratoire d'accueil, structure hospitalière) semble
  nécessaire en pratique, sans que je puisse citer un texte l'affirmant de façon absolue et générale.

**Coûts.** Aucun frais de dossier explicite trouvé pour le dépôt CNIL ou CESREES (procédure
administrative publique). Un chiffre isolé, « coût complet d'une bulle sécurisée environ
300 000 euros », est apparu dans un résumé de recherche (croisant un PDF d'appel à projets et la page
« offre technologique » du HDH, non ouverts directement aujourd'hui) sans préciser qui supporte cette
somme (le HDH, l'institution porteuse, ou le projet lui-même). À ne pas présenter comme un coût
facturé à un porteur individuel sans vérification supplémentaire.

---

## 3. Un jeu public français de lames de sein ou de ganglion sentinelle, téléchargeable : la réponse est NON

- **TissueNet** (col utérin, pas sein) : publié en open data sur data.gouv.fr depuis janvier 2025,
  1 272 lames au total selon un résumé de recherche croisant data.gouv.fr, le HDH et la SFP (non
  recompté ligne à ligne par moi), format TIF pyramidal compressé JPEG Q=75, porté par SFP + Grand
  Défi + HDH. URL de la fiche : https://www.data.gouv.fr/datasets/tissuenet-detect-lesions-in-uterine-cervix-specimens-open-data-set
  (non ouverte directement par moi aujourd'hui, à vérifier avant citation dans un mémoire).
- **VisioMel** (mélanome, pas sein), confirmé par lecture directe
  (https://www.sfpathol.org/actions-data-challenges.html) : 2023, 1 900 lames histopathologiques,
  541 compétiteurs, 637 algorithmes soumis, données publiées en open data.
- **Aucun troisième data challenge SFP dédié au sein ou au ganglion** n'a été trouvé, ni en cours ni
  annoncé, après lecture directe de sfpathol.org/actions-data-challenges.html et de
  sfpathol.org/actions-pathologie-numerique-intelligence-artificielle-et-recherche.html.
- **Scoping review indépendante**, confirmée par lecture directe
  (« Publicly available datasets of breast histopathology H&E whole-slide images: A scoping review »,
  PMC10884505) : recense **17 jeux publics de WSI de sein en H&E, 10 385 lames au total**, origines
  États-Unis (TCGA-BRCA, CPTAC-BRCA, GTEx-Breast, SLN-Breast, IMPRESS, DRYAD), Pays-Bas (Camelyon16,
  Camelyon17, TIGER), Portugal (BACH, HEROHE), Italie (BRACS), Suède (ACROBAT), Espagne (ANHIR),
  Chine (BCNB), Canada (Post-NAT-BRCA), Royaume-Uni (HER2-Warwick). **Aucun jeu français dans cette
  liste.** Le seul jeu spécifiquement dédié au ganglion axillaire est SLN-Breast (États-Unis,
  130 WSI H&E de ganglions axillaires).
- Recherche directe sur data.gouv.fr pour « anatomopathologie » : **tentative infructueuse
  aujourd'hui** (le fetch a atterri sur la page d'accueil générique du moteur de recherche sans
  afficher les résultats de recherche eux-mêmes). À refaire manuellement dans un navigateur avant de
  conclure de façon définitive à l'absence totale d'un tel jeu sur data.gouv.fr.
- APRIORICS (section 1) reste le seul jeu français de lames de sein identifié dans un catalogue
  institutionnel aujourd'hui, et il ne porte ni sur le ganglion, ni n'est confirmé librement
  téléchargeable.

**Conclusion de cette section, en toutes lettres : à la date d'aujourd'hui, aucun jeu public
français de lames entières de ganglion sentinelle mammaire, librement téléchargeable, n'a été
trouvé.** L'absence de la SFP sur ce terrain précis, après deux data challenges réussis et publiés en
open data (col utérin, mélanome), est elle-même une information exploitable : le mécanisme
organisationnel existe et fonctionne (SFP + Grand Défi + HDH savent produire ce type de jeu), mais il
n'a pas encore été appliqué au sein ni au ganglion.

---

## 4. Voies réalistes pour un jeune diplômé

**Stage ou alternance chez un éditeur.**

- **Owkin** : une offre de stage de 6 mois, « Software Engineering / Machine Learning Engineering
  Intern », équipe K Pro, portant explicitement sur Pathology Explorer (microservice de lames
  entières) et des pipelines d'apprentissage multi-instance, PyTorch et vision par ordinateur,
  trouvée active en août 2026 (résumé de recherche d'une annonce Glassdoor, non ouverte directement,
  à vérifier avant toute candidature). Une seconde offre, « Medical Imaging Data Scientist Intern »,
  est mentionnée dans les mêmes résultats.
- **Tribun Health** : a racheté Keen Eye Technologies, annoncé en même temps que sa levée de série B
  de 15 millions d'euros (septembre 2023) ; Keen Eye avait été en redressement judiciaire à l'été 2022
  puis en liquidation judiciaire en octobre 2022. Les investisseurs de ce tour incluent Bpifrance
  (Fonds Patient Autonome), LBO France, **Owkin** et Vivalto Family (résumé de recherche croisant
  ticsante.com, Crunchbase et un communiqué Bpifrance, non ouverts directement aujourd'hui). Aucune
  offre de stage précise trouvée aujourd'hui : à rechercher directement sur tribun.health.
- **Primaa** : recrute activement (data scientists, data engineers, équipes commerciales et support),
  avec une mention d'un recrutement de labellisateurs et de « missions IA » en juillet 2024 (résumé de
  recherche, non ouvert directement, à vérifier sur primaalab.com et
  welcometothejungle.com/companies/primaa).
- Le mécanisme est le même dans les trois cas : rejoindre la structure donne un accès de travail à ses
  données propriétaires, mais celles-ci restent la propriété de l'éditeur ou de ses partenaires
  hospitaliers. Ce n'est pas un accès personnel exportable pour un usage indépendant type Pathos Pro.

**Partenariat CHU via un encadrant.** Le CHU de Toulouse / IUCT-Oncopole, avec Dr Camille Franchet
comme responsable scientifique nommée d'APRIORICS, est un point d'entrée documenté et actif sur le
sein en histopathologie numérique en France (fait établi via la fiche catalogue HDH, pas une
recommandation de contact de ma part). D'autres structures actives en numérisation de
l'anatomopathologie, trouvées aujourd'hui via résumé de recherche non ouvert directement : un
consortium régional Île-de-France (Kremlin-Bicêtre, 100 % numérique depuis 2018, premier site pilote
français) et un consortium Sud (AP-HM, CHU de Nice, Institut Paoli-Calmettes, Centre Antoine
Lacassagne).

**Appels à projets.** Le programme « IA pour la santé » de l'institut ANITI (Toulouse), confirmé par
lecture directe (https://aniti.univ-toulouse.fr/en/2025/09/10/programme-ia-pour-la-sante-appel-a-projet-stage-master-2-2025-2026/) :
finance des stages M2 de 6 mois (gratification légale minimale, environ 600 euros pour 2025), mais la
candidature du cycle 2025-2026 était close depuis le **21 septembre 2025** (donc inutilisable pour la
soutenance de mi-septembre 2026, et le stage financé se déroulerait de toute façon après). Thématiques
listées : « cancérologie, gérosciences, maladies infectieuses émergentes, exposomique », sans sujet
anapath ou sein détaillé dans cette annonce précise ; condition de réalisation dans un laboratoire de
la région Occitanie ; aucun lien explicite avec le CHU de Toulouse mentionné sur cette fiche. Un
4ᵉ appel est plausible à la rentrée 2026 vu le rythme observé (3 éditions déjà recensées), mais rien
n'est confirmé aujourd'hui. D'autres dispositifs croisés dans les recherches (AAP GD4H, AAP DAtAE,
PEPR Santé Numérique, un projet lauréat nommé « PathoCarto » mentionné une seule fois) n'ont été vus
que via résumé de recherche, jamais ouverts directement : leur portée exacte sur le sein ou le
ganglion n'est pas confirmée, à ne pas citer sans lecture directe.

Aucun délai type documenté aujourd'hui pour une convention de stage ou d'alternance en tant que telle
(démarche RH standard, hors du périmètre réglementaire HDH/CNIL) : je n'invente pas d'ordre de
grandeur faute de source.

---

## Chiffres nouveaux — tableau de synthèse avec statut de vérification

| Chiffre | n / protocole | Source | Statut |
|---|---|---|---|
| APRIORICS : 9 000 lames pseudonymisées, 1 263 patients cible, 2018-2021 | Sein, lames appariées HES + IHC, CHU Toulouse/IUCT-Oncopole | Fiche catalogue HDH | Confirmé par lecture directe |
| Répertoire national des bases de santé : 43 bases, dont 11 en « Anatomie cytologie » | Répertoire HDH, au jour de la consultation | health-data-hub.fr/repertoire-national-des-bases-de-donnees-de-sante | Confirmé par lecture directe pour le total et le filtre ; liste complète des 11 non obtenue (rendu JavaScript) |
| Circuit théorique : CESREES 7 jours ouvrés + 1 mois d'avis ; CNIL 2 mois renouvelable une fois ; mise à disposition 2 mois indicatifs | Circuit standard affiché | Résumé de recherche recoupant plusieurs pages HDH | Non lu sur une page unique aujourd'hui, cohérent avec la description qualitative confirmée ailleurs |
| CNIL 2024 : délai moyen 63 jours, supérieur à 4 mois dans 15 % des autorisations simples | Autorisations CNIL, année 2024 | Rapport Cour des comptes sur la Cnil, cité par TICpharma | Confirmé par lecture directe de l'article ; rapport lui-même non ouvert |
| Délai autorisation → mise à disposition : peut dépasser 2 ans | Qualitatif, superposition CESREES + CNIL + CNAM | Rapport Cour des comptes sur la Cnil (TICpharma) | Confirmé par lecture directe de l'article ; rapport non ouvert ; année de publication non confirmée avec certitude |
| SNDS : 110 projets autorisés depuis un an ou plus toujours en attente au 31/12/2023, certains à plus de 2,5 ans | RALFSS, données arrêtées au 31 décembre 2023 | Cour des comptes, RALFSS publié le 29 mai (année suggérée 2024), cité par TICpharma | Confirmé par lecture directe de l'article ; rapport non ouvert |
| Bilan HDH 2024 publié le 12 mars 2025 sans chiffre de délai moyen | — | TICpharma | Confirmé par lecture directe |
| « 18 mois » de délai moyen, objectif « 7 mois » en 2025, comparaisons Finlande/Allemagne/UK Biobank | Non sourcé dans l'article lui-même | Blog reagjir-idf.fr, 7 novembre 2025 | **Non vérifié, aucune source primaire dans l'article. Citation interdite en l'état.** |
| Coût « bulle sécurisée » environ 300 000 euros | Non précisé (payeur non identifié) | Résumé de recherche (PDF d'AAP + page offre technologique HDH) | Non lu directement, à vérifier avant toute citation |
| TissueNet : 1 272 lames au total, ouvert sur data.gouv.fr depuis janvier 2025 | Col utérin, 5 sous-jeux détaillés | Résumé de recherche (data.gouv.fr, HDH, sfpathol.org) | Répartition par sous-jeu non recomptée directement par moi |
| VisioMel : 1 900 lames, 541 compétiteurs, 637 algorithmes | Mélanome, 2023 | sfpathol.org/actions-data-challenges.html | Confirmé par lecture directe |
| 17 jeux publics de WSI de sein en H&E, 10 385 lames, aucun français | Revue de portée, sources multiples | PMC10884505 | Confirmé par lecture directe |
| SLN-Breast : 130 WSI H&E de ganglions axillaires | États-Unis | PMC10884505 | Confirmé par lecture directe (mention dans la revue) ; fiche source elle-même non ouverte séparément |

---

## Ce que je n'ai pas pu vérifier

- La liste complète des 11 bases classées « Anatomie cytologie » dans le répertoire HDH, au-delà
  d'APRIORICS trouvée par un autre chemin : le filtre est rendu en JavaScript, mon outil de
  récupération de page ne l'exécute pas.
- L'année exacte de publication du rapport de la Cour des comptes sur la CNIL cité par TICpharma
  (ID=3288) : l'article dit « début juin » sans année claire dans ce que j'ai pu lire.
- Le nom exact et l'échéance de l'appel à projets HDH dont provient la règle « porteur de projet =
  personne morale enregistrée en France » : probablement l'AAP GD4H ou DAtAE, PDF non ouvert
  directement aujourd'hui.
- Le chiffre « délai moyen 18 mois » et la comparaison internationale du blog reagjir-idf.fr : aucune
  source primaire trouvée, ne pas citer.
- Le résultat de la recherche « anatomopathologie » sur data.gouv.fr : le fetch a atterri sur la page
  d'accueil générique sans afficher les résultats de recherche eux-mêmes ; à refaire manuellement
  dans un navigateur.
- L'existence ou non d'un frais de dossier, ou d'une facturation à un porteur individuel, pour
  l'environnement sécurisé HDH : aucun chiffre trouvé qui réponde directement à ce cas de figure.
- Le contenu détaillé et les conditions exactes d'éligibilité de toute offre de stage actuellement
  ouverte chez Tribun Health ou Primaa, et l'existence d'une offre CHU de Toulouse en lien direct avec
  APRIORICS : pages identifiées mais non ouvertes directement aujourd'hui.
- Si un 4ᵉ appel à projets ANITI « IA pour la santé » sera ouvert à la rentrée 2026, et ses dates
  exactes.
- La portée exacte du projet nommé « PathoCarto », mentionné une seule fois dans un résumé de
  recherche sur les lauréats du PEPR Santé Numérique.

---

## Recommandation

Une seule, méthodologique, pas une décision produit. Avant la soutenance, ne pas engager de démarche
HDH : le délai documenté, de plusieurs mois à plus de deux ans selon la Cour des comptes, rend toute
tentative structurellement incompatible avec une échéance mi-septembre 2026. Si Hakim veut sécuriser
la slide de réserve « accès aux données françaises », la vérification la plus utile qui reste à faire,
et qui ne coûte qu'une session de lecture dans un navigateur, est double : ouvrir directement le
filtre « Anatomie cytologie » du répertoire HDH pour clore la question des 11 bases, et refaire la
recherche « anatomopathologie » sur data.gouv.fr en interface graphique, pour confirmer sans ambiguïté
qu'aucun autre jeu français sur le sein ou le ganglion n'existe à ce jour.
