# Veille : assistants médicaux à base de LLM qui citent leurs sources, France, Europe, États-Unis
## 5 octobre 2026. Requête distincte du cycle concurrentiel (dernière note générale : `veille/2026-08-26.md`)

Question posée : qui propose déjà un assistant LLM qui va chercher la connaissance dans des
référentiels professionnels et cite ses sources, pour que Pathos Pro ajoute cette brique
(PubMed, Europe PMC, INCa, HAS, référentiels de sénologie, citation obligatoire, silence sinon).

Cette note complète, sans les répéter, `experiments/copilote_llm/audits/AUDIT_options_LLM.md`,
`AUDIT_PathChat.md` et `ATLAS_FONCTIONS.md` (4 octobre 2026).

**Légende des sources.**
- **[P]** page primaire ouverte : site de l'éditeur, texte officiel, article scientifique ou préprint.
- **[S]** source secondaire ouverte : presse, blog tiers, Wikipédia, blog d'un concurrent.
- **[M]** résumé de moteur de recherche, page non ouverte ou non lisible. **Non citable.** Ces éléments ne figurent que dans la section 4.

**Limite d'outil à connaître.** Toutes les pages ont été lues par un outil qui résume la page et
renvoie des extraits. Les guillemets ci-dessous sont ceux renvoyés par l'outil, non revérifiés sur la
page brute. Quand l'outil a paraphrasé, c'est écrit. L'outil s'est trompé au moins une fois (il a
renvoyé le contenu d'un site d'animation pour `horizon-care.com`) ; ce qui est dit d'un acteur
non lu est donc « non trouvé », jamais complété de mémoire.

---

## 1. Ce qui a changé

Rien n'a été publié dans `veille/` depuis `2026-09-14-*`. Les changements ci-dessous sont des faits
nouveaux ou des corrections par rapport aux documents du 4 octobre.

1. **OpenEvidence a quitté l'Union européenne et le Royaume-Uni fin avril 2026.** Motif cité par
   deux sources secondaires : « mounting regulatory uncertainty regarding the treatment of AI
   systems in the European Union and the United Kingdom, including, among other rules, the EU
   Artificial Intelligence Act ». Date : 28 avril (Vera Health, concurrent ; CH HealthTech) ou 27 avril (blog
   britannique) ; l'avis d'OpenEvidence lui-même n'a pas été retrouvé. [S]
   https://www.verahealth.ai/blog/openevidence-alternatives-europe-2026 ,
   https://mondayclinicalbrief.co.uk/blog/medical-journal-digest/uk-doctors-lost-ai-tools-2026/ .
   Implication : la référence américaine du genre n'est pas utilisable en France aujourd'hui.
2. **PulseLife publie ses chiffres de refus et de sourçage (5 mai 2026)** : « 100% des réponses
   sont sourcées et argumentées », « 12% des cas : le modèle refuse de répondre ». Aucun
   dénominateur ni définition. [P] https://pulselife.com/fr-fr/blog/post/ia-medicale-entierement-souveraine .
   Autre fait : acquisition d'Invivox annoncée le 29 septembre 2026. [P] https://pulselife.com/fr-fr/presse
3. **MedGPT (Synapse Medicine) est déployé au CHU de Poitiers (annonce du 12 juin 2026)**, d'après
   la presse ; hébergement actuel cité : Microsoft Azure, migration vers un acteur français « dans
   l'année ». Premier déploiement hospitalier français d'un assistant de ce type que j'aie trouvé. [S]
   https://www.caducee.net/actualite-medicale/16924/medgpt-au-chu-de-poitiers-l-ia-medicale-entre-promesse-clinique-et-surveillance.html
4. **Owkin et Gustave Roussy testent K Pro en réunion de concertation de biologie moléculaire
   (21 juillet 2026).** Ce n'est plus K Navigator (outil de recherche) : c'est un agent qui lit la
   littérature et les données patient dans un flux hospitalier réel. Aucun statut réglementaire, aucune
   évaluation chiffrée publiée. [P] https://www.owkin.com/newsfeed/owkin-and-gustave-roussy-partner-to-bring-k-pro-into-real-world-clinical-practice
5. **Vidal ouvre sa base aux agents IA** : serveur MCP annoncé le 15 décembre 2025, première version
   pour les partenaires début 2026 ; Heidi Références s'appuie sur Vidal (annonce du 23 juillet
   2026). [P] https://www.vidalfrance.com/ressources/presse/vidal-lance-un-programme-strategique-pour-un-serveur-d-integration-ia-agentique-connectant-l-intelligence-artificielle-generative-et-sa-base-de-connaissances-medicales ;
   [S] https://dsih.fr/articles/6367/ia-clinique-heidi-adosse-son-assistant-aux-referentiels-vidal
6. **Un audit indépendant de la qualité des références d'OpenEvidence existe** (*npj Health Systems*
   2026) : 150 requêtes, 4 979 références, zéro référence fabriquée. Limite écrite par les auteurs : il
   mesure l'existence des références, pas le fait qu'elles soutiennent la réponse. [P]
   https://research.bidmc.org/radiology-research/publications/reference-quality-openevidence-across-five-medical-specialties
7. **La HAS a publié en octobre 2025 « Premières clefs d'usage de l'IA générative en santé »** (adopté
   le 23 octobre, publié le 30 octobre 2025) : quatre lignes directrices AVEC (Apprendre, Vérifier,
   Estimer, Communiquer). [P] https://www.has-sante.fr/jcms/p_3703115/fr/premieres-clefs-d-usage-de-l-ia-generative-en-sante
8. **Correction à `ATLAS_FONCTIONS.md` §3** : la ligne « copilote LLM sourcé, avec citation ou silence »
   comme fonction qu'aucun acteur ne couvre est vraie **pour la pathologie** seulement. En médecine
   générale, PulseLife, MedGPT et Heidi Références annoncent déjà « sourcé ou refus ». La place vide est
   pathologie et sénologie, pas le principe.
9. **Primaa, point ouvert du 4 octobre** : la page d'archive `https://primaalab.com/news`, relue le
   5 octobre, liste neuf communiqués dont le plus récent date du 12 mars 2026 (Cleo Skin). Le
   communiqué sur les micrométastases (8 ou 10 septembre 2026) n'y figure toujours pas. Il reste non
   vérifié. [P]
10. **Correction à `AUDIT_options_LLM.md` (MedGemma)** : la page `developers.google.com/health-ai-developer-foundations/medgemma`
    affiche « Creative Commons Attribution 4.0 » pour le contenu et « Apache 2.0 » pour le code. D'après leur
    formulation, il s'agit très probablement de la mention habituelle de bas de page des documentations Google
    (texte et exemples de code), pas de la licence des poids : c'est une inférence, la page n'a pas été relue sur ce
    point. La licence des poids n'a pas été relue ici. Ne pas s'appuyer sur cette mention.

---

## 2. Par acteur

Chaque bloc suit les huit points demandés. « Non trouvé » signifie non trouvé dans ce que j'ai pu
ouvrir, pas « n'existe pas ».

### 2.1 France, médecine générale et spécialités

#### PulseLife (société 360 Medical)

1. **Produit, public.** « chatbot IA qui s'appuie exclusivement sur une base de connaissances
   propriétaire de plus de 5 millions de contenus » (25 novembre 2025). Public : « professionnels de
   Santé certifiés » (médecins, infirmiers, pharmaciens) et étudiants. [P]
   https://pulselife.com/fr-fr/blog/post/expert-medical-ia-securise ; https://pulselife.com
2. **Sources.** Page d'accueil : HAS, ANSM, « recommandations officielles des sociétés savantes »,
   « +3K revues scientifiques reconnues », « 1 500 pathologies », « +5M de documents », « 100 sociétés
   savantes ». Blog : base « multi-sources » issue d'« institutions, sociétés savantes, collèges,
   associations ». Fréquence de mise à jour : non trouvée. CGU : « bases de données sélectionnées et
   indexées par Pulselife », et « L'information médicale accessible via les Services n'est pas vérifiée
   par 360 MEDICAL, qui met simplement à disposition et agrège des informations issues de Tiers ». [P]
   https://pulselife.com/fr-fr/legal/conditions-generales-d-utilisation
3. **Modèle, hébergement.** Mistral AI, « modèle français sous contrat Zero Data Retention (ZDR) » ;
   Scaleway, « hébergeur français certifié HDS » ; « Aucune donnée n'est soumise au Cloud Act
   américain » (5 mai 2026). CGU section 13 : PulseLife AI sur Scaleway (France), PulseLife Apps sur AWS EMEA
   SARL (France), PulseLife Search sur Google Cloud France SARL (UE). **Où tourne l'inférence Mistral :
   non précisé** dans ce que j'ai lu. La page de politique de sécurité (Notion) ne s'est pas chargée. [P]
   https://pulselife.com/fr-fr/blog/post/ia-medicale-entierement-souveraine
4. **Citation et vérification.** « Chaque paragraphe de la réponse est argumenté et traçable : les
   références sont citées, datées et cliquables ». Architecture décrite par l'éditeur dans une
   interview : « Le moteur de recherche interne identifie et isole les paragraphes pertinents au sein
   de corpus scientifiques de référence et validés » ; « Le Large Language Model intervient
   exclusivement pour synthétiser ces extraits textuels préalablement vérifiés » ; architecture
   « visant le zéro hallucination ». Refus : 12 % des cas (voir §1, sans définition). Granularité :
   paragraphe, pas phrase. [P] blog ci-dessus ; [S]
   https://oeil-esante.media/linterview-en-marchant/pulselife-associe-a-mistral-ai-et-scaleway-pour-batir-une-chatbot-ia-medical-souverain/
5. **Statut déclaré.** CGU : « Les Services proposés par 360 MEDICAL ne sont pas développés et ni
   commercialisés pour être des dispositifs médicaux » ; « ne sont pas un dispositif médical » ; « Les
   réponses générées ne constituent ainsi en aucun cas un avis médical, un diagnostic, une prescription
   ou une recommandation ayant vocation à se substituer au jugement d'un professionnel » ;
   « L'utilisation du Chatbot IA dans un cadre professionnel requiert une validation systématique et
   documentée par un professionnel compétent » ; le chatbot « peut produire des contenus inexacts,
   incomplets, non actualisés ». Fait à noter, sans le qualifier : la page d'accueil écrit aussi « +200
   applications cliniques d'aide au diagnostic ». [P]
6. **Économie.** « gratuit sur mobile » (accueil). Utilisateurs : « +900 000 professionnels de santé »
   (accueil et page presse : 420 000 médecins, 220 000 infirmiers, 43 000 pharmaciens) ; pour le chatbot,
   « 200 000 utilisateurs mensuels », « 4 prompts par semaine en moyenne » (5 mai 2026) ; en novembre 2025,
   « 450 000 professionnels de santé francophones ». Ce sont trois bases de comptage différentes.
   Levées : seule « 2017 : 1 M€ » figure sur la page presse. [P]
7. **Évaluation.** « classement parmi les 2% aux épreuves EDN » : éditeur, sans protocole (pas de n,
   pas de version d'épreuve, pas de comparateur). « programme de validation clinique en cours avec
   l'AP-HP » : aucun résultat. Test aux urgences des HCL (partenariat PLATINES, 8 décembre 2025) :
   aucun résultat. [P]
8. **Reprenable / non.** Reprenable : récupération d'abord, synthèse ensuite ; référence datée et
   cliquable ; refus mesuré et publié. Non reprenable : la base de 5 M de contenus (agrégée « de Tiers »,
   licences non lues). À améliorer : granularité phrase, définition du « sourcé », dénominateur du refus.

#### Synapse Medicine, MedGPT

1. **Produit, public.** « Assistant d'intelligence artificielle médicale conçu par des médecins et dédié
   aux professionnels de santé » ; « environ 50 % de médecins, avec une part importante de généralistes »,
   infirmiers, étudiants (5 février 2026). [S] https://www.macsf.fr/groupe/toutes-nos-actualites/medgpt-une-ia-conversationnelle-au-service-de-la-decision-medicale
2. **Sources.** Blog Synapse (23 septembre 2025) : « HAS, ANSM, CNOM » ; « Thériaque, BDPM » ; sociétés
   savantes « (ex. SPILF, AFPA) » ; « INCa » ; « plus de 60 sources officielles » ; « Aucune source non
   contrôlée n'est intégrée. » Autres comptages **qui divergent** : « plus de 150 sources » (podcast
   avec le cofondateur, ~15 médecins construisent le corpus) et « corpus de 500 000 textes »
   (presse). Fréquence de mise à jour : non trouvée. [P]
   https://www.synapse-medicine.com/fr/blog/article/medgpt-ia-medicale-francaise-sources-fiables-et-tracables ;
   [S] https://podcast.ausha.co/tech-anatomy/developper-une-ia-medicale-le-cas-medgpt-avec-louis-letinier-synapse-medicine ;
   https://www.presse-citron.net/medgpt-cette-ia-francaise-medicale-gratuite-fait-mieux-que-chatgpt/
3. **Modèle, hébergement.** Mistral pour la brique LLM, hébergement « exclusivement en France » (presse,
   16 septembre 2025) ; podcast : « base de données vectorielle » pondérée par type de question, Mistral,
   serveurs HDS français. **Tension à signaler** : au CHU de Poitiers, l'hébergement actuel serait
   Microsoft Azure avec migration envisagée « dans l'année » (presse, juin 2026). [S]
   https://www.caducee.net/actualite-medicale/16649/synapse-devoile-medgpt-l-assistant-ia-medical-100-francais.html
4. **Citation, anti-hallucination.** « chaque réponse affiche ses sources et leur date » (presse) ;
   « Chaque réponse est documentée et vérifiable » (MACSF) ; « Une IA qui ne cite pas ses sources, c'est
   le risque d'erreurs » (blog). Format du lien et passage cité : non trouvé. Refus : « des fois, il va
   nous dire, je ne sais pas trop » (cofondateur, qualitatif, sans taux). Version bêta : 5 questions par
   jour, consigne de ne pas saisir d'identifiants patients. [P] blog ; [S] presse.
5. **Statut déclaré. Attention à une confusion fréquente.** Le blog Synapse écrit « Dispositifs
   médicaux de Classe IIb selon le règlement (UE) 2017/745 » **à propos des modules d'analyse
   d'ordonnance, pas de MedGPT**. La presse écrit : « Ces repères ne « certifient » pas MedGPT en tant
   que dispositif ». Les mentions d'usage exactes de MedGPT : **non trouvées** (le fichier
   `medgpt.fr/documents/cgu.pdf` s'est révélé être une politique de confidentialité datée du 20 novembre
   2023). Citation de blog : « L'humain reste indispensable ». Description par la presse (non éditeur) :
   « aider à établir un diagnostic, des recommandations thérapeutiques personnalisées ». [P] + [S]
   Produit frère régulé : Copilote Recos (22 mai 2024), LLM Mistral, « Class IIb » 2017/745, base Thériaque. [P]
   https://www.synapse-medicine.com/fr/blog/espace-presse/synapse-medicine-revolutionne-la-prise-en-charge-personnalisee-des-patients-grace-a-lia-generative
6. **Économie.** Bêta gratuite ; « premium à venir » (blog tiers [S]). Utilisateurs : « plus de 65 000
   professionnels de santé » (Quotidien du médecin, date non vue) contre « plusieurs milliers » (MACSF,
   5 février 2026) : incohérent, non tranché. Levée de Synapse : 25 M€ le 1ᵉʳ mars 2022, Korelya en chef de
   file, 35 M€ levés depuis 2017. [S] https://www.lejournaldesentreprises.com/article/le-bordelais-synapse-medicine-boucle-une-troisieme-levee-de-25-millions-deuros-1864505
7. **Évaluation.** ECN 2023, « une série de 210 questions », « 7 points de plus que ChatGPT » : éditeur, sans
   protocole (version de ChatGPT, notation, nombre de passages non donnés). Poitiers : « les données de
   terrain manquent encore » (presse). [S]
8. **Reprenable / non.** Reprenable : hiérarchie par autorité (HAS, ANSM, CNOM, INCa, BDPM, Thériaque,
   sociétés savantes) ; date affichée par source. Non reprenable : corpus validé par l'équipe médicale
   interne ; Thériaque (publiée par Synapse). À éviter : la liste est annoncée avec trois comptages différents.

#### Posos

1. **Produit, public.** « Unique plateforme certifiée conçue pour orchestrer la pratique médicale par l'IA
   à l'échelle globale. Posos permet à vos agents IA de générer des plans de soins personnalisés, fiables
   et auditables. » Public : éditeurs de logiciels, développeurs d'IA, pharmaciens, médecins hospitaliers. [P]
   https://www.posos.co
2. **Sources.** « graphe de connaissances médicales » ; « Base médicamenteuse actualisée quotidiennement,
   normalisée SNOMED-CT ». Nombre et liste des sources : non spécifiés. [P]
   https://www.posos.co/apis-posos-pour-agents-ia
3. **Modèle, hébergement.** Pas de modèle propre : « Claude, GPT, Mistral, Gemini, LLaMA, ou modèle
   propriétaire. Appelez nos APIs via REST, GraphQL ou MCP ». « plateforme ISO 13485, compatible FHIR &
   CDS Hooks ». Hébergement HDS : non trouvé. [P]
4. **Citation, anti-hallucination.** Approche « déterministe : règles explicites, sources et logique
   clinique exposées à chaque étape » ; les API servent de « filet de contrôle » pour les LLM, elles
   « ancrent le raisonnement du LLM et contrôlent ses outputs cliniques » ; « chaque recommandation est
   sourcée et traçable ». [P]
5. **Statut déclaré.** « 2 dispositifs médicaux certifiés CE IIb » ; « APIs d'analyse et de corrections de
   prescription marquées CE IIb » (règlement 2017/745) ; « Certificat ISO 13485:2016 » ; « 130+ critères LAP
   HAS ». Usage prévu : analyse et correction de prescriptions. Formule « aide à la décision » : non trouvée. [P]
   https://www.posos.co/conformite-reglementaire
6. **Économie.** « 300+ établissements de santé déjà équipés », « 15 éditeurs partenaires ». Prix et
   levées : non trouvés. [P]
7. **Évaluation.** Non trouvée.
8. **Reprenable / non.** Reprenable : l'idée d'une couche déterministe qui contrôle le LLM. C'est le motif
   le plus proche du socle de `copilote.py`. Non reprenable : base médicamenteuse, hors domaine.

#### Vidal

1. **Produit, public.** Aucun assistant génératif Vidal commercialisé sous sa marque n'a été trouvé. Trois
   faits : un cas client avec Theodo (assistant RAG sur les monographies, pour des professionnels de santé,
   « V1 en 8 semaines ») ; un serveur MCP pour agents IA (15 décembre 2025) ; Heidi Références alimentée par
   Vidal (juillet 2026). [P] https://www.theodo.com/en-fr/client-stories/vidal-developing-a-generative-ai-medical-assistant-to-deliver-faster-reliable-answers-to-healthcare-professionals
2. **Sources.** « La base de connaissance VIDAL est mise à jour quotidiennement par une équipe de
   professionnels de santé » ; « agréée par la Haute Autorité de Santé » ; contenus issus de HAS, ANSM, Anses,
   PNNS, BEH et des RCP ANSM/EMA ; « +30,000 monographs » ; Heidi : « plus de 200 000 références de produits
   de santé ». [P] https://www.vidal.fr/qui-sommes-nous.html ; https://www.vidal.fr/cgu.html ; [S] dsih (Heidi).
3. **Modèle, hébergement.** Non spécifiés (cas client, article DSIH, annonce MCP). Le MCP est décrit comme
   « standardisée, sécurisée, contrôlée et traçable ». [P]
4. **Citation, anti-hallucination.** RAG avec citations ; le système identifie d'abord la DCI avant de
   choisir les monographies ; « une partie de la monographie VIDAL étant affichée et surlignée en jaune ».
   C'est une citation au niveau du passage, dans le document source. [S]
   https://dsih.fr/articles/5555/comment-la-genai-nous-a-permis-de-developper-un-assistant-medical-precis-et-fiable-qui-securise-la-prescription-a-partir-des-monographies-vidal
5. **Statut déclaré.** CGU : « Les informations fournies sur le site Vidal sont destinées à améliorer et non
   à remplacer, la relation directe avec le professionnel de santé » ; l'utilisateur agit « sous sa seule
   responsabilité ». MCP : déploiement qui « s'alignera sur les exigences françaises et européennes », vers
   les outils de sécurisation thérapeutique « marqués CE ». Pour Heidi x Vidal, DSIH écrit que la question
   du dispositif médical « finira par se poser ». [P] + [S]
6. **Économie.** Prix : non trouvé. Vidal est « une entité du groupe M3 » ; vidal.fr « utilisé par plus de
   cinq millions de personnes tous les mois » ; les données Vidal sont utilisées par « 90 % des
   établissements hospitaliers français » (DSIH). [P] + [S]
7. **Évaluation.** Page Theodo : « a dataset of 100 questions with doctors », « 90% of correct answers and
   0% of wrong answers ». Éditeur, page commerciale : « correct » n'est pas défini, et 90 + 0 laisse 10 %
   non qualifié (refus ?). Aucun chiffre dans l'article DSIH sur le même projet.
8. **Reprenable / non.** Reprenable : routage avant récupération (DCI) ; surlignage du passage source ;
   offre MCP comme modèle d'intégration. Non reprenable : monographies sous licence Vidal.

#### Nabla

1. **Produit, public.** Scribe ambiant : « Captures the patient-clinician conversation and generates accurate,
   structured clinical notes automatically » ; dictée ; suggestions de codage E/M et CIM-10. Cliniciens. Pas
   d'interrogation de référentiels sur les pages lues. [P] https://www.nabla.com
2. **Sources de connaissance.** Non trouvé (hors sujet pour ce produit).
3. **Modèle, hébergement.** Modèle non précisé sur le site ; « LLM propriétaire entraîné sur des données
   cliniques » (presse, juin 2025 [S]). Centre de confiance : « U.S. based clients have data stored in U.S.
   regions within Google (GCP); all other clients are stored in EU Google (GCP) data centers » ; sous-traitants
   Google Cloud, Azure (reconnaissance vocale, régions américaines), Front ; « SOC 2 Type 2 », « ISO 27001
   : September 2025 », HIPAA. **HDS : non trouvé** sur cette page. Rétention : « By default, we don't store
   audio » ; notes cliniques conservées « 14 days », configurable. [P] https://trust.nabla.com/
4. **Citation.** Sans objet.
5. **Statut déclaré.** Dispositif médical, marquage CE : non trouvés sur l'accueil ni le centre de confiance.
6. **Économie.** « 130+ health organizations », « 85,000+ clinicians » (accueil). Série C de 70 M$ le
   17 juin 2025 (HV Capital), 120 M$ au total. Prix : non trouvé. [P] + [S]
   https://www.frenchweb.fr/nabla-leve-65-millions-deuros-pour-transformer-lia-medicale-en-infrastructure-clinique/455513
7. **Évaluation.** Une étude *NEJM* est référencée par un lien non ouvert.
8. **Reprenable.** La rétention configurable et la liste publique des sous-traitants sont un modèle de
   transparence. Rien sur la connaissance.

#### Doctolib

1. **Produit, public.** Deux choses. (a) L'assistant de consultation (octobre 2024) : transcription et
   synthèse structurée pour généralistes et pédiatres. (b) Un laboratoire d'IA clinique (annoncé le 23-24
   février 2026) : « outils d'aide à la décision destinés aux médecins » et « assistant de santé complet »
   pour les patients. Aucun produit d'interrogation de référentiels n'est décrit comme lancé. [S]
   https://www.solutions-numeriques.com/laboratoire-ia-doctolib-investit-20-millions-deuros-pour-batir-son-ia-medicale/
2. **Sources.** Pour le laboratoire : « connaissances validées et locales, pas sur tout le web ». Liste : non
   trouvée.
3. **Modèle, hébergement.** « GPT 4o, servi par Azure en France et en Allemagne » (presse, 13 janvier 2025
   [S] https://next.ink/164485/comment-les-medecins-semparent-de-lia-generative/ ). Un autre article décrit
   plusieurs modèles orchestrés. HDS : non trouvé.
4. **Citation.** Non trouvée.
5. **Statut déclaré.** Dispositif médical : non trouvé pour l'assistant. Pour le laboratoire, la presse
   rapporte que « l'approche consiste à fournir une orientation dans les parcours de soins » sans classification
   dispositif médical ; c'est la paraphrase de l'outil, pas une citation. [S]
   https://www.caducee.net/actualite-medicale/16814/doctolib-accelere-dans-l-ia-clinique-avec-un-laboratoire-dedie.html
6. **Économie.** « 79 euros par mois par praticien », essai d'un mois ; laboratoire : 20 M€ en 2026,
   partenaires Inria, Inserm, CHU de Nantes, DFKI. Test avant lancement : « 350 patients » selon le JDN, 350
   professionnels selon d'autres : incohérent. [S] https://www.journaldunet.com/intelligence-artificielle/1535811-les-dessous-de-l-assistant-ia-de-consultation-de-doctolib/
7. **Évaluation.** Aucune publiée.
8. **Enseignement.** Controverse de juillet 2026 : courrier du 8 juillet aux utilisateurs annonçant
   l'entraînement de modèles sur des données démographiques et de santé pendant trois ans, méthodologie CNIL
   MR-004 (information et droit d'opposition) ; « aucune communication publique » de la CNIL le 13 juillet. [S]
   https://www.dpo-partage.fr/donnees-de-sante-doctolib-et-intelligence-artificielle-ce-que-revele-la-polemique-de-juillet-2026/
   Pour un journal d'audit hospitalier, c'est le risque de réputation à garder en tête : jamais d'entraînement
   sur les données de l'hôpital.

#### Heidi Références (Heidi Health, non listé dans la demande, trouvé en suivant Vidal)

1. **Produit.** « Heidi answers and prepares needed documents » ; recherche médicale en langage naturel avec
   réponses sourcées. [P] https://www.heidihealth.com/fr-fr/references
2. **Sources.** « Vidal Group, BMJ Group, MIMS, EmGuidance, HealthPathways » ; sources personnalisables par
   équipe ; import de « protocoles locaux et référentiels internes » (DSIH).
4. **Citation.** « traceable references accessible with one click ».
5. **Statut déclaré, texte exact.** « Heidi is a documentation and clinical reference tool. It does not diagnose,
   treat, or formulate clinical recommendations. All clinical decisions remain the practitioner's
   responsibility. » Un blog de veille britannique écrit, à propos d'une fonction nommée « Heidi Evidence »
   (équivalence avec Références non vérifiée), qu'au Royaume-Uni « patient-context Evidence would constitute
   clinical decision support requiring medical device classification under UK MDR 2002 » et que l'usage a été
   restreint (mai 2026) ; texte primaire non lu. [P] + [S]
   https://mondayclinicalbrief.co.uk/blog/medical-journal-digest/uk-doctors-lost-ai-tools-2026/
6. **Économie.** Essai gratuit ; prix non trouvé. DSIH : « 17 000 consultations accompagnées chaque semaine
   dans l'Hexagone » (comptage de consultations transcrites, pas de requêtes de référence).
3, 7. Modèle, hébergement, évaluation : non trouvés.
8. **Reprenable.** Sources sélectionnables par l'établissement et import de protocoles locaux : c'est
   exactement le besoin « référentiels régionaux de sénologie ».

#### Thiana, Jimini, OncoLogiK, réseaux régionaux, Horizon Care

- **Thiana** : non lu. Les deux domaines (`thiana-medicine.com`, `thiana.fr`) n'ont pas résolu depuis mon
  outil. Vue seulement dans un article de presse (13 janvier 2025) comme « jeune pousse caennaise » testée
  avec Nabla : un scribe, pas d'indice d'interrogation de référentiels. Les huit points : non trouvés. [S]
- **Jimini** : aucun acteur médical français trouvé. Les résultats de recherche renvoient à Jimini AI
  (juridique) et Jimini Health (santé mentale, États-Unis) : résumés non ouverts, hors sujet (voir §4).
- **OncoLogiK** : non trouvé après trois requêtes. Aucun réseau régional de cancérologie avec assistant IA
  trouvé. Ce qui existe : la page ONCORIF liste des référentiels téléchargeables (dont « Référentiel SENORIF
  2021-2022 » pour le sein), sans mention de licence. [P] https://www.oncorif.fr/professionnels/referentiels-nationaux/
- **Horizon Care** : cité par un blog concurrent comme plateforme française multi-agents ; l'outil a renvoyé
  une page sans rapport, aucune page primaire lue. Non audité.

### 2.2 France, oncologie et pathologie

#### Owkin (K Navigator, K Pro)

1. **Produit, public.** K Navigator : « an AI-powered research co-pilot designed to revolutionize biomedical
   science », « Free for the research community » (6 mai 2025). K Pro : agent qui « lit la littérature
   scientifique » et raisonne sur génomique, pathologie, imagerie et dossiers cliniques ; testé avec Gustave
   Roussy « within the hospital's real-world clinical and research workflows », en réunion de concertation de
   biologie moléculaire : « surfacing evidence, interpreting complex molecular profiles, and helping
   clinicians reach faster, better-informed decisions » (21 juillet 2026). [P]
   https://www.owkin.com/newsfeed/owkin-launches-k-navigator-a-ground-breaking-agentic-co-pilot-to-speed-up-breakthroughs-in-biomedical-research-by-20x ;
   https://www.owkin.com/newsfeed/owkin-and-gustave-roussy-partner-to-bring-k-pro-into-real-world-clinical-practice
2. **Sources.** K Navigator : « 26.5 million scientific articles », « 19 biomedical databases featuring
   thousands of patients », « MOSAIC Window ». K Pro : « littérature scientifique », données de Gustave
   Roussy ; bases non détaillées. Fréquence : non trouvée.
3. **Modèle, hébergement.** Non trouvés dans les deux pages.
4. **Citation.** Non trouvée (K Navigator et K Pro).
5. **Statut déclaré.** Aucun texte de statut dispositif médical ; le seul passage réglementaire de la page K
   Navigator concerne les règles anti-cadeaux. Gustave Roussy : « test en conditions réelles », publication
   des résultats annoncée. Garde-fous : non trouvés.
6. **Économie.** K Navigator gratuit pour la recherche, accès bêta limité à 6 mois. K Pro : pas de prix.
7. **Évaluation.** « 20x » : « generating a spatial transcriptomics plot takes on average 1 minute, compared to
   3 days and drug target characterization (annotation) is on average 75% faster ». Éditeur, sans n. Pas
   d'évaluation de K Pro.
8. **Reprenable.** Rien en code. Intérêt : un hôpital français accepte déjà un agent « littérature + données
   patient » en réunion de concertation, sous évaluation annoncée.

#### Bioptimus

1. Produits lus : H-optimus, M-optimus (modèle fondation multimodal : pathologie, transcriptomique spatiale,
   génomique), STELA. « Trusted by 16 of the top 20 pharma companies », « 1,000+ institutions ». [P]
   https://www.bioptimus.com
2-8. Assistant ou agent LLM avec sources : **non trouvé**. Statut réglementaire : non trouvé. Levées : non
   lues sur la page. Rien à reprendre pour cette brique. (Licences des encodeurs : voir
   `veille/2026-08-31-encodeurs.md`.)

#### Pathologie : thinkfab, ZENIDOC, Tribun Health, Primaa, InnoPath-Fr

- **thinkfab, ZENIDOC** : non trouvés. `thinkfab.fr` a renvoyé une erreur de certificat, les recherches sur
  ZENIDOC n'ont rien donné. Aucune fonction LLM, aucune source.
- **InnoPath-Fr** : aucune page primaire lue, ni aujourd'hui ni le 4 octobre ; l'axe « comptes rendus
  structurés » ne repose que sur la lecture de Hakim sur LinkedIn (mémoire du projet).
- **Tribun Health** : CaloPix Connect est une API pour « easily connect third-party AI solutions to CaloPix® »,
  six fournisseurs cités (Qritive, Aiforia, DeepPath, Primaa, Owkin, Ibex) ; aucun LLM, assistant de compte
  rendu ni recherche de littérature dans l'article (13 avril 2026). [S]
  https://tissuepathology.com/2026/04/13/tribun-health-calopix-connect-an-open-api-to-integrate-ai-into-the-digital-pathology-workflow/
- **Primaa** : neuf communiqués listés, de juin 2023 au 12 mars 2026 ; aucun ne mentionne IA générative, LLM,
  assistant ou compte rendu. [P] https://primaalab.com/news

### 2.3 International

#### OpenEvidence

1. **Produit, public.** « The Services are intended for use by physicians and other healthcare professionals
   acting in their professional capacity ». [P] https://www.openevidence.com/policies/terms
2. **Sources.** Accords de contenu avec AMA, NCCN, *NEJM*, *JAMA* Network d'après Wikipédia (lien primaire
   bloqué, 403). Fréquence : non trouvée. [S] https://en.wikipedia.org/wiki/OpenEvidence
3. **Modèle, hébergement.** Non trouvés. Pas de page de sécurité lue.
4. **Citation et vérification.** Audit indépendant (voir §3) : zéro référence fabriquée sur 4 979. Limite des
   auteurs : « This study assessed reference existence and characteristics, not whether references support
   OE's clinical claims ». Un blog concurrent cite une étude 2026 de 30 questions sur le médicament (cadre
   CLEAR) où « evidence support was the weakest scoring component across the board » ; référence primaire
   non fournie. [P] BIDMC ; [S] https://www.iatrox.com/blog/ai-citation-does-not-make-prescribing-answer-safe
5. **Statut déclaré, texte exact.** « not intended to serve as a diagnostic service or platform, to provide
   certainty with respect to a diagnosis, to recommend a particular product or therapy, or to otherwise
   substitute for the clinical judgment of a qualified healthcare professional » ; clause « AS-IS » excluant
   exactitude et exhaustivité. Retrait UE/Royaume-Uni : voir §1. [P]
6. **Économie.** Publicité (« sponsored programs, advertising » dans les conditions) ; gratuit pour les
   médecins vérifiés. Série D de 250 M$ à 12 Md$ de valorisation (22 janvier 2026) ; « plus de 40% des
   médecins américains ». Décembre 2025 : « 760,000 registered U.S. physicians » et « approximately 18 million
   clinical consultations per month ». [S] https://hlth.com/insights/news/openevidence-doubles-valuation-to-12bn-as-physician-adoption-accelerates-2026-01-22
7. **Évaluation.** USMLE « 100 percent » (Wikipédia, 2025) : un examen à choix multiples, source primaire non
   lue. Aucune étude d'impact sur les décisions cliniques trouvée.
8. **Reprenable / non.** Non reprenable : modèle publicitaire, contrats d'éditeurs. Reprenable : la
   vérification d'existence des références est l'étape minimale ; à dépasser en vérifiant que la référence
   soutient la phrase.

#### Glass Health

1. **Produit.** Tagline « Frontier Clinical Intelligence for Everyone » ; décrit comme « clinician-reviewed
   decision support » ; pour médecins et professionnels de santé. [P] https://glass.health ; https://glass.health/resources/ai-evidence-based-medicine
2. **Sources.** « indexed medical literature and citation records from PubMed », « current guidance from
   organizations such as the USPSTF and NICE », « approved prescribing information from Drugs@FDA ».
4. **Citation.** Les citations doivent être « inline or near-inline », au niveau de l'affirmation, selon la page.
   Dispositif anti-hallucination : non décrit.
3, 5, 6, 7. Modèle, hébergement, statut dispositif médical (page des conditions : 404), prix, évaluation : non
   trouvés. Levée de 5 M$ : résumé non ouvert (voir §4).
8. **Reprenable.** Le trio PubMed + recommandations + notice officielle est le même découpage que celui visé ici.

#### Pathway (Doximity)

1. « instant and evidence-based answers to medical questions » ; sources « nearly every guideline, drug, and
   landmark trial across all major specialties » ; intégré à Doximity, gratuit pour les médecins. [P]
   https://investors.doximity.com/news/news-details/2025/Doximity-Acquires-Pathway-a-Leader-in-AI-Clinical-Reference/default.aspx
6. Acquisition de 26 M$ en numéraire plus jusqu'à 37 M$ en actions, annoncée le 7 août 2025 (clôture le
   29 juillet).
7. « 96% on the U.S. Medical Licensing Examination (USMLE) benchmark » : éditeur, sans protocole.
3, 4, 5. Modèle, citation, statut : non trouvés.

#### UpToDate Expert AI (Wolters Kluwer)

1. **Produit.** Réponses génératives aux questions cliniques « based on UpToDate's rigorously peer-reviewed and
   expert-authored content » (annonce du 24 septembre 2025). [S] (page éditeur bloquée, 403)
   https://hitconsultant.net/2025/09/24/wolters-kluwer-health-launches-uptodate-expert-ai-to-accelerate-clinical-decisions/
2. **Sources.** Corpus fermé : « generative AI is only applied to the knowledge and records in the UpToDate
   database » ; « not randomly gathering information across the internet ». [S]
   https://www.chiefhealthcareexecutive.com/view/bringing-ai-to-uptodate
4. **Citation.** « transparent access to the assumptions and sources behind each recommendation », « step-by-step
   rationale », « direct links back to UpToDate content » ; les hypothèses sont affichées (adulte ou enfant,
   patient hospitalisé ou non).
3, 5, 6, 7. Modèle, hébergement, statut, prix, évaluation : non trouvés.
8. **Reprenable.** Affichage explicite des hypothèses de la question : utile pour l'interface.

#### Consensus et Elicit (littérature, non cliniques)

- **Consensus** [P] https://consensus.app/home/blog/how-consensus-works/ : recherche hybride (sémantique plus BM25),
  réordonnancement des 1 500 premiers articles selon récence, citations et réputation de la revue, affinage des
  20 premiers par un plus gros modèle ; « AI only after retrieving papers » ; modèles OpenAI et modèles ouverts
  affinés ; sources : Semantic Scholar, OpenAlex, collecte propre, partenariats éditeurs, « over 200 million
  academic papers », « the entirety of PubMed » ; « checker models that verify a paper's relevance before
  summarizing it » ; limite écrite : « Sometimes a model can misinterpret a paper and summarize it
  incorrectly. » « $45M in funding » ; « 10+ millions » d'utilisateurs (page à propos). Statut dispositif
  médical : non trouvé.
- **Elicit** [P] https://elicit.com/ : « sentence-level citations from the underlying sources » ; « Over 5 million
  researchers » ; « 99.4% Data extraction accuracy » selon un cas d'usage, protocole non lu (lien « how we
  validated » non ouvert). Public : chercheurs, industrie pharmaceutique. Pas un outil de soin.
- **Pour Pathos Pro** : le pipeline de Consensus est la description publique la plus complète d'une chaîne
  recherche, réordonnancement, vérification de pertinence, synthèse.

#### Modella PathChat, Paige Alba

- **PathChat 2** : « our latest multimodal generative AI model that can reason over both pathology images and
  text as a helpful copilot for research and education use » ; Modella « A Member of the AstraZeneca Group ».
  Pas de statut dispositif médical, pas de CE, pas de citation de sources sur la page. Le reste est dans
  `AUDIT_PathChat.md`. [P] https://www.modella.ai/pathchat
- **Paige Alba** (5 septembre 2024) : agrège dossier patient, système de laboratoire, gestion d'images ;
  génère des comptes rendus par commande vocale ; fondé sur les modèles Virchow ; **RUO** ; sources de
  connaissance, citations, évaluation : non trouvées. [P] https://www.paige.ai/press-releases/paige-unveils-alba

#### Google AMIE, MedGemma

- **AMIE** : « a research AI system based on a LLM and optimized for diagnostic reasoning and conversations » ;
  « It is early experimental-only work, not a product, and has several limitations » (12 janvier 2024). Étude en
  double aveugle croisée : 149 scénarios, 20 médecins généralistes certifiés. [P]
  https://research.google/blog/amie-a-research-ai-system-for-diagnostic-medical-reasoning-and-conversations/
  Étude prospective de faisabilité (préprint soumis le 9 mars 2026) : 100 adultes, un centre, critères d'arrêt
  de sécurité pré-définis, aucun arrêt ; diagnostic final présent dans le différentiel dans 90 % des cas,
  top 3 à 75 % (revue de dossier à 8 semaines) ; médecins supérieurs sur la praticité (p = 0,003) et le
  rapport coût-efficacité (p = 0,004). Sans groupe contrôle. [P] https://arxiv.org/abs/2603.08448
  AMIE ne cite pas de référentiels dans ce que j'ai lu : c'est un agent de conversation, pas un système de
  questions-réponses sourcées.
- **MedGemma** : « open models for medical text and image comprehension, built on Gemma 3 » (versions 1.5 4B
  multimodal, 1 4B et 27B) ; « Developer model that requires validation on the developer's intended use
  case » ; « MedGemma isn't yet clinical-grade and will likely require further fine-tuning ». Licence des poids :
  voir §1, point 10. [P] https://developers.google.com/health-ai-developer-foundations/medgemma

#### Microsoft Dragon Copilot

1. **Produit.** Assistant clinique de documentation : « streamline[s] documentation, surface[s] information, and
   automate[s] tasks » ; médecins, infirmiers, radiologues. Disponible pour les médecins en France, Allemagne,
   Autriche, Belgique, Pays-Bas, Suisse. [P] https://www.microsoft.com/en-us/health-solutions/clinical-workflow/dragon-copilot
2. **Sources.** « trusted third-party medical references with clear citations » : liste non précisée.
3. **Modèle, hébergement.** Non précisés sur la page produit.
5. **Statut déclaré, texte exact (notice d'utilisation électronique britannique, mise à jour mars 2026).**
   « Dragon Copilot is a class I medical device in Great Britain in accordance with UK MDR 2002 » ; « In the UK,
   Dragon Copilot is self-certified as a Class I Device » ; usage prévu : « to assist healthcare professionals by
   providing documentation automation and workflow optimization » ; « is not intended to make decisions or
   recommendations for diagnosis, prognosis, monitoring or treatment of individual patients, and is not to be used
   as a substitute for professional medical advice » ; « Prompts must relate to searching, summarizing, editing
   and/or creating content » ; « Content includes information generated by AI and should not be included into an
   electronic health record without review to ensure accuracy ». Risques connus listés, dont « Introduced errors by
   inferring details not present in the source data ». **Statut dans l'UE : non trouvé** (la notice lue est
   britannique). [P] https://learn.microsoft.com/en-us/industry/healthcare/dragon-copilot/about/eifu
6. **Économie.** Prix non trouvé ; Intermountain Health : « 2,500+ active clinician users », « 27% reduction in
   documentation time » (éditeur, protocole non lu).
8. **Reprenable.** La liste publique des risques connus et la phrase « should not be included ... without review »
   sont des garde-fous d'interface (relecture avant écriture).

#### Autres signaux lus (hors liste)

- **CRISS** (assistant RAG pour registres du cancer, préprint arXiv 2609.29075, d'après la numérotation
  septembre 2026) : base construite à partir des normes nationales du registre, passages indexés avec
  métadonnées, réponses avec citations ; évaluation avec juge LLM, comparée à des modèles ouverts et
  propriétaires avec et sans RAG : scores de « grounding » moyens 0,62 / 0,56 / 0,59 (facile, moyen, difficile)
  avec RAG contre 0,29 / 0,26 / 0,29 sans. Nombre de questions absent de l'abstract. Pas un outil de
  pathologiste. [P] https://arxiv.org/abs/2609.29075v1
- **ChatGPT for Clinicians** (OpenAI, avril 2026) : page éditeur bloquée (403) ; chiffres de validation vus
  seulement dans des résumés (voir §4). Un blog britannique écrit que le Royaume-Uni et l'EEE sont exclus
  (23 avril 2026). [S]

### 2.4 (a) Tableau de synthèse comparatif

Contenu déclaré par l'éditeur sauf mention. « n.t. » = non trouvé. Aucune ligne ne mesure l'efficacité
clinique : aucun acteur n'a publié d'étude d'impact sur les décisions de soin.

| Acteur | Public | Corpus déclaré | Citation | Refus | Modèle / hébergement | Statut déclaré | Évaluation publiée |
|---|---|---|---|---|---|---|---|
| PulseLife | médecins, infirmiers, pharmaciens | base propriétaire 5 M de contenus, agrégée de tiers | paragraphe, datée, cliquable | 12 % (sans définition) | Mistral (ZDR) ; Scaleway HDS ; inférence n.t. | « ne sont pas un dispositif médical » | EDN « 2 % » éditeur ; AP-HP en cours |
| MedGPT (Synapse) | généralistes, spécialistes, infirmiers | 60+ sources officielles (aussi 150+, 500 000 textes) | sources + date | qualitatif | Mistral ; France (Azure à Poitiers) | non DM d'après la presse ; textes n.t. | ECN 2023 +7 pts, sans protocole |
| Posos | éditeurs, pharmaciens, hôpitaux | graphe de connaissances, actualisé chaque jour | « sourcée et traçable » | n.t. | tous LLM ; HDS n.t. | CE IIb (API de prescription) | n.t. |
| Vidal | pro. de santé (cas client) | 30 000+ monographies | passage surligné | n.t. | n.t. | MCP vers outils « marqués CE » | 100 questions, 90 % / 0 % sans définition |
| Heidi Références | médecins | Vidal, BMJ, MIMS, protocoles locaux | un clic | n.t. | n.t. | « does not diagnose, treat... » | n.t. |
| Nabla | cliniciens | sans objet (scribe) | sans objet | sans objet | LLM propriétaire ; GCP UE ; HDS n.t. | n.t. | étude citée non lue |
| Doctolib | généralistes, pédiatres | « connaissances validées et locales » | n.t. | n.t. | GPT-4o sur Azure (presse) | n.t. | aucune |
| Owkin K Pro | oncologues, chercheurs | littérature + données patient | n.t. | n.t. | n.t. | n.t. | aucune chiffrée |
| OpenEvidence | médecins (US) | accords NEJM, JAMA, NCCN (Wikipédia) | références liées | n.t. | n.t. | « not intended to ... substitute for the clinical judgment » | audit tiers : 4 979 références, 0 fabriquée |
| UpToDate Expert AI | cliniciens | corpus UpToDate seul | liens + hypothèses | n.t. | n.t. | n.t. | n.t. |
| Consensus | chercheurs | 200 M d'articles | chaque réponse | vérif. de pertinence | OpenAI + ouverts | n.t. | n.t. |
| Dragon Copilot | médecins, infirmiers | « trusted third-party references » | « clear citations » | n.t. | n.t. | classe I Royaume-Uni, usage « documentation » | n.t. |
| PathChat 2, Alba | pathologistes | n.t. | aucune citée | n.t. | n.t. | RUO | PathQABench (voir audit) |

### 2.5 (b) Ce que personne ne fait, en pathologie, avec un LLM sourcé (dans ce que j'ai lu)

« Non trouvé » ne veut pas dire « n'existe pas ». Neuf lacunes, chacune avec ce qui a été regardé.

1. **Aucun assistant LLM qui cite les référentiels de pathologie français** (RBPACP v2, éléments attendus du
   compte rendu INCa, recommandations de ganglion sentinelle) n'a été trouvé. Tribun et Primaa n'annoncent aucune
   fonction générative ; thinkfab et ZENIDOC n'ont laissé aucune trace.
2. **Aucun assistant pathologie avec citation de sources en production** : PathChat 2 et Alba sont RUO, sans
   citation ni statut ; l'audit du 4 octobre note que PathChat ne cite rien.
3. **Aucun benchmark public « question de pathologie, réponse sourcée, référence vérifiée »** trouvé. Le plus
   proche est CRISS (registres du cancer) ; PathQABench porte sur des images avec choix multiples.
4. **Aucun acteur ne vérifie que la référence soutient la phrase.** L'audit d'OpenEvidence mesure l'existence ;
   Elicit annonce des citations par phrase sans dire comment elles sont contrôlées.
5. **Aucun assistant branché sur le journal d'audit d'un logiciel de pathologie** et citant ses lignes
   (aucun acteur lu ne décrit un tel journal).
6. **Aucun réseau régional de cancérologie** n'a d'assistant LLM trouvé.
7. **Aucun codage ADICAP assisté par LLM** : aucune publication ni produit trouvé (cohérent avec l'atlas du
   4 octobre).
8. **Aucun refus de réponse publié avec sa définition.** PulseLife publie 12 % sans dénominateur ; Synapse
   n'en publie aucun.
9. **Aucun produit lu ne décrit un assistant qui reste silencieux sur un résultat de détection de métastase tant
   que le praticien n'a pas signé.** Alba (RUO) combine, selon son communiqué, analyse d'image et agrégation de
   données patient ; ni règle de silence ni ordre d'affichage n'y sont décrits.

### 2.6 (c) Les cinq choix de conception les plus récurrents chez ceux qui réussissent

**Réserve.** « Réussir » est ici mesuré par le nombre d'utilisateurs que l'éditeur annonce, donc auto-déclaré.
Aucun acteur n'a montré un bénéfice sur les soins.

1. **Corpus fermé, curé, hiérarchisé par autorité.** PulseLife « exclusivement sur une base propriétaire »,
   MedGPT « Aucune source non contrôlée n'est intégrée », UpToDate « just that proprietary database », Vidal
   (monographies), Heidi (sources sélectionnables). Dans le prototype : déjà le cas (journal et référentiels
   sourcés).
2. **Récupération d'abord, génération ensuite.** PulseLife (le modèle « synthétise ces extraits »), Consensus
   (« AI only after retrieving papers »), Vidal (RAG). Dans le prototype : déjà le cas.
3. **Référence datée qui renvoie au passage.** PulseLife « citées, datées et cliquables », MedGPT « sources et leur
   date », Vidal passage surligné, UpToDate « direct links ». À reprendre tel quel : afficher la date de mise à
   jour. **C'est aussi une obligation de licence** : la HAS et la base publique des médicaments exigent la source et
   la date de mise à jour (voir (d)).
4. **Refus explicite quand la source manque.** PulseLife (12 %), MedGPT (« je ne sais pas trop »). Amélioration :
   publier le taux de silence avec sa définition et son dénominateur, ce qu'aucun acteur lu ne fait.
5. **Une couche de contrôle distincte du modèle.** Posos (API déterministes comme « filet de contrôle »), Vidal
   (identification de la DCI avant récupération), Consensus (« checker models »). Dans le prototype : le
   validateur phrase par phrase est plus strict que tout ce que ces acteurs décrivent ; je n'ai lu aucune
   description d'une validation mécanique des chiffres comme dans `DEPLOIEMENT.md`.

**Observation, non retenue comme choix** : tous les acteurs lus affichent en clair que le professionnel reste
responsable (PulseLife, OpenEvidence, Heidi, Vidal, Dragon Copilot). Plusieurs séparent aussi la question de
référence sans donnée patient des modules patient-spécifiques qui portent un marquage CE (Synapse, Posos). Je
décris ces positionnements ; je ne dis pas que Pathos Pro doit les imiter, car aucun des produits lus n'est un
copilote attaché à un logiciel d'aide au diagnostic sur image.

### 2.7 (d) Sources de connaissance françaises réellement réutilisables, licence lue

| Source | Ce que dit le texte lu | Contraintes pour un produit | Réf. |
|---|---|---|---|
| **HAS** (recommandations, avis) | « les contenus présents sur ce site sont des informations publiques librement et gratuitement réutilisables au sens des articles L 321-1 et suivants du code des relations entre le public et l'administration » ; exception : « contenus auxquels sont attachés des droits de propriété intellectuelle de tiers ». | « La réutilisation de ces contenus est soumise à la condition qu'ils ne soient pas altérés, leur sens dénaturé et que leur source et la date de leur dernière mise à jour soient mentionnées. » Reproduction d'un *document* HAS : intégralité, avec sa date, ni modification ni ajout ni publicité, mention « document de la Haute Autorité de santé, disponible sur le site www.has-sante.fr », logo accolé au titre. Le texte ne dit pas si une paraphrase par LLM est une « altération » : question à poser à un juriste. | [P] https://www.has-sante.fr/jcms/c_518191/en/mentions-legales |
| **INCa** (site, guides) | « Tous les contenus diffusés sur le site de l'INCa sont protégés par la législation nationale » ; hors usages de l'article L122-5, demande écrite au service juridique (servicejuridique@institutcancer.fr) avec description, finalité, format, objectifs ; ensuite respect de la « Open License of Institut National du Cancer » (PDF de 63 Ko). | **Le texte de cette licence n'a pas pu être lu** (PDF non décodable par mon outil). Exclusions mentionnées : documents de tiers, logos, images. Ne pas pointer directement vers un PDF. À part : le jeu « Publications de l'INCa » sur data.gouv.fr est en **Licence Ouverte 2.0**, mais c'est un instantané du 4 mai 2022 (425 PDF), « not updated ». Deux régimes différents : ne pas confondre. | [P] https://www.cancer.fr/pages-transverses/reutiliser-nos-contenus ; https://www.cancer.fr/pages-transverses/mentions-legales ; https://www.data.gouv.fr/datasets/publications-de-linca/ |
| **ANSM / base publique des médicaments** | « reproduire, diffuser, redistribuer et exploiter les données » ; ne pas altérer ni dénaturer le sens ; citer « base de données publique des médicaments », l'URL et la date de mise à jour ; mise à jour mensuelle, dernière au 29/09/2026 ; 11 fichiers dont avis SMR/ASMR de la HAS. | Conditions voisines de la HAS. Licence propre de l'ANSM pour ses autres contenus (RCP, informations de sécurité hors base) : non lue. Hors sujet pour la sénologie anatomopathologique. | [P] https://base-donnees-publique.medicaments.gouv.fr/telechargement |
| **Orphanet** (Orphadata) | « CC BY 4.0 » pour les Orphacodes et les données de connaissance scientifique ; usage commercial : « Conditions May Apply » pour certains produits. | Formule de citation exigée : non lue sur la page. | [P] https://www.orphadata.com/ |
| **Thésaurus ADICAP** | Licence ouverte v2 ; version 2024-10 publiée le 02/10/2024 ; 9 511 concepts ; XLSX et OWL ; producteur : ADICAP. | Le téléchargement exige d'accepter la licence et de consentir « to personal data sharing with the production unit and SNOMED International ». Une autre fiche (BioPortal LIRMM) indique « Licence : Other », version 2009 et 9 518 classes : c'est une copie ancienne ; la source officielle est la page du serveur multi-terminologies. | [P] https://smt.esante.gouv.fr/terminologie-adicap/ ; https://bioportal.lirmm.fr/ontologies/ADICAP |
| **Référentiels régionaux** (ONCORIF, SENORIF) | La page liste « Référentiel SENORIF 2021-2022 » et d'autres référentiels (INCa, ESMO, NCCN, sociétés savantes), dernière mise à jour affichée 29 juin 2026. | Aucune licence ni condition de réutilisation sur la page. Licence : **non lue**. Une demande à l'organisme est nécessaire. | [P] https://www.oncorif.fr/professionnels/referentiels-nationaux/ |
| **SFP** (Société française de pathologie) | Non trouvé : site non ouvert, la recherche n'a renvoyé que des recommandations ASCO et européennes. | Licence : non lue. | - |
| **AFAQAP** (RBPACP v2) | Un PDF « RBPACP V2 » est hébergé par un réseau régional (ONCO Normandie) d'après les résultats de recherche ; ni ce PDF ni le site de l'AFAQAP n'ont été ouverts. | Licence, conditions et date du document : **non lues**. | aucune page ouverte |
| **PubMed / NLM** | « NLM does not claim the copyright on the abstracts in PubMed; however, journal publishers or authors may. » E-utilities : « Maximum 3 requests per second without authentication » ; « NCBI's copyright notice must be evident in derivative services » ; reproduction au-delà de l'usage loyal : accord écrit des titulaires. Mention « Courtesy of the U.S. National Library of Medicine ». | Un résumé stocké et réaffiché peut relever d'un éditeur. Interroger en direct et citer (PMID, lien) est plus sûr que copier. Avis juridique à demander avant tout stockage de résumés. | [P] https://www.ncbi.nlm.nih.gov/home/about/policies/ ; https://www.nlm.nih.gov/databases/download/terms_and_conditions.html |
| **Europe PMC** | « Articles in the open access subset are still protected by copyright, but are made available under a Creative Commons license, or similar » ; « license terms are not identical for all articles » ; « Please refer to the license statement in each article ». | Licence par article. Conditions de l'API : page bloquée (403), **non lues**. | [P] https://europepmc.org/downloads/openaccess |

**Conséquence de conception, lue dans les textes (et non une recommandation de produit)** : les trois
régimes publics (HAS, base publique des médicaments, ADICAP) exigent ou impliquent la source et la date.
Le principe « citation datée » est donc aussi une conformité de licence, pas seulement une ergonomie.

---

## 3. Chiffres nouveaux, avec leur méthodologie

Aucun de ces chiffres n'est comparable à un résultat de Pathos Pro. Les protocoles diffèrent
(examens à choix multiples, scénarios joués, audit d'existence de références, jugement par LLM) et
le journal de démonstration du prototype (35 questions écrites par l'équipe, voir
`experiments/copilote_llm/prototype/evaluation_extractif.md`) ne leur ressemble en rien.
Je n'en reprends aucun dans une comparaison.

| Chiffre | Protocole lu | Statut |
|---|---|---|
| 0 référence fabriquée sur 4 979 ; 3 résumés avec erreur d'attribution | *npj Health Systems* 2026 ; 150 requêtes en oncologie, cardiologie, rhumatologie, psychiatrie, infectiologie ; vérification de l'existence des références. Les auteurs écrivent que l'étude ne dit pas si les références soutiennent les réponses. | [P], tiers, article lu via la page de l'institution |
| 90 % de diagnostic final dans le différentiel, 75 % en top 3 | AMIE, 100 adultes, un centre, sans groupe contrôle, revue de dossier à 8 semaines, préprint du 9 mars 2026 | [P], préprint non relu par les pairs |
| 0,62 / 0,56 / 0,59 avec RAG contre 0,29 / 0,26 / 0,29 sans (grounding) | CRISS, juge LLM, trois niveaux de difficulté ; n de questions absent de l'abstract | [P], préprint |
| 12 % de refus, 100 % sourcé, 200 000 utilisateurs mensuels, 4 requêtes par semaine | PulseLife, « six mois d'usage », aucun dénominateur ni définition | éditeur, sans protocole |
| 90 % correct, 0 % faux | Vidal avec Theodo, 100 questions écrites avec des médecins, « correct » non défini | éditeur, sans protocole |
| +7 points sur ChatGPT | MedGPT, ECN 2023, 210 questions, version du comparateur non donnée | éditeur, sans protocole |
| « 2 % » | PulseLife, épreuves EDN, aucun détail | éditeur, sans protocole |
| 96 % | Pathway, USMLE | éditeur, sans protocole |
| 1 minute contre 3 jours ; 75 % plus rapide | Owkin K Navigator, n non donné | éditeur, sans protocole |
| 27 % de temps de documentation en moins | Dragon Copilot, Intermountain Health, protocole non lu | éditeur, sans protocole |
| 99,4 % d'exactitude d'extraction | Elicit, « selon un cas d'usage », protocole non lu | éditeur, sans protocole |
| 760 000 médecins inscrits, environ 18 millions de consultations par mois ; plus de 40 % des médecins américains | OpenEvidence, décembre 2025 et janvier 2026 ; comptage par l'éditeur, relayé par Wikipédia et un média | [S] |
| 65 000 contre « plusieurs milliers » d'utilisateurs de MedGPT | deux articles de presse, dates et définitions différentes | incohérent, ne pas citer |

---

## 4. Ce que je n'ai pas pu vérifier (e)

**Pages primaires inaccessibles ou illisibles**
- `openevidence.com` (accueil et pages produit : 403), `wolterskluwer.com` (403), `openai.com` (403),
  `businesswire.com` (403) : toute affirmation sur ces acteurs vient de relais secondaires.
- `thiana-medicine.com`, `thiana.fr` (résolution DNS impossible), `thinkfab.fr` (erreur de certificat).
- Le PDF de licence INCa (63 Ko) : non décodable ; le texte de la « Open License de l'INCa » est donc
  **non lu**. Le PDF du guide HAS « premières clefs » : non décodable ; je n'ai lu que la page HAS (les quatre
  lignes directrices) sans le détail des recommandations sur la vérification des sources.
- Le communiqué PulseLife du 5 mai 2026 en PDF (binaire) ; remplacé par l'article de blog correspondant.
- La politique de sécurité PulseLife (Notion) : page vide.
- L'avis de retrait d'OpenEvidence : jamais lu ; date 27 ou 28 avril 2026 non tranchée ; motif lu chez un
  concurrent (Vera Health) et un autre média.
- Les conditions d'utilisation de MedGPT : `medgpt.fr/documents/cgu.pdf` renvoie une politique de
  confidentialité de 2023. Le statut exact de MedGPT vis-à-vis du règlement 2017/745 repose sur la presse
  (Caducée). Le texte exact des mentions d'usage de MedGPT, de Doctolib, de Nabla, d'UpToDate et de Posos est
  **non trouvé**.
- ADICAP : la fiche du serveur multi-terminologies a été lue ; la page « actualités » de l'ANS n'a pas pu l'être.

**Chiffres ou affirmations vus seulement dans des résumés de moteur de recherche. Interdit de les citer.**
- Posos : « 150 sources », « 220 sources », « 35 000 médecins utilisateurs ».
- MedGPT : classé « dispositif médical de classe 2B », « 300 hôpitaux et 150 000 médecins » comme chiffres de
  MedGPT, « équivalent au top 5 % », comparaison avec « GPT-5 », « mise à jour en temps réel ». (Le blog
  Synapse et la presse contredisent ou ne confirment pas ces points.)
- Nabla : « hébergé sur des serveurs HDS ». Le centre de confiance lu ne mentionne pas HDS.
- Glass Health : levée de 5 M$ ; description de son RAG sur des « guidelines créées par l'équipe clinique ».
- OpenEvidence : « 94,4 % » (étude de 15 systèmes, 126 questions), « revue de onze études ».
- ChatGPT for Clinicians : « près de 7 000 conversations », « 99,6 % ».
- Consensus : « Medical Mode » et « 220 millions » d'articles (la page primaire dit « over 200 million »).
- Bioptimus : montant de levée de 41 M$.
- Doximity : intégration à « Doximity GPT ».
- Thiana : hébergement HDS « de tous les modèles » ; Jimini (Jimini AI juridique, Jimini Health santé mentale
  américaine) et OncoLogiK : aucune fiche médicale française lue.
- Owkin Pathology Explorer lancé avec Claude : la page BusinessWire n'a pas pu être ouverte.
- Volet « CR-ACP » du cadre d'interopérabilité décrit comme obsolète depuis juillet 2021 (utile pour l'axe
  « comptes rendus structurés » d'InnoPath-Fr) : résumé de recherche, à lire sur la page de l'ANS avant de s'y fier.
- Date et contenu du document RBPACP v2 (2009 d'après un résumé de recherche).

**Contradictions non tranchées**
- MedGPT : « hébergé exclusivement en France » (presse 2025) contre Azure à Poitiers (presse juin 2026).
- MedGPT : 60+, 150+ ou 500 000 « sources/textes » ; 65 000 ou « plusieurs milliers » d'utilisateurs.
- PulseLife : 450 000, 200 000 et 900 000 utilisateurs, trois bases de comptage.
- Doctolib : 350 patients ou 350 professionnels dans le test préalable au lancement.
- Dates du retrait d'OpenEvidence : 27 ou 28 avril 2026.

**Questions de fond que je n'ai pas pu résoudre**
- **Le statut réglementaire du copilote de Pathos Pro.** La phrase de `DEPLOIEMENT.md` (« un copilote qui
  explique le journal du logiciel est de la documentation ; dès qu'il commente une image ou un diagnostic, il
  devient dispositif médical ») ne s'appuie sur aucune source lue ici. Aucun acteur audité n'est un copilote
  attaché à un logiciel d'aide au diagnostic sur image. La question relève d'un conseil réglementaire, et je
  n'ai pas trouvé de texte primaire qui la tranche. Je ne donne pas d'avis.
- **Si une paraphrase par LLM d'un contenu HAS est une « altération du sens ».** Le texte HAS ne le dit pas.
- **La licence de chaque contenu de société savante** repris dans les recommandations HAS ou INCa (droits de
  tiers exclus du régime de réutilisation) : non étudiée.
- **Effet réel sur les soins** de tout assistant cité : aucune étude trouvée.
- **Biais d'automatisation face à un assistant LLM de référence** : non cherché dans cette note (je n'ai pas
  consulté la littérature de facteurs humains) ; aucune affirmation n'est faite à ce sujet.
- **Aucune réimplémentation, aucun test** : cette note ne mesure rien sur Pathos Pro.

---

## 5. Recommandation

Une seule, bornée par ce qui a été lu : **avant d'indexer le moindre contenu INCa, lire à la main le PDF de la
« Open License de l'INCa » (lien sur `https://www.cancer.fr/pages-transverses/reutiliser-nos-contenus`) que mon
outil n'a pas pu décoder, et déposer la demande écrite que la page exige** (service juridique de l'INCa, avec
description, finalité, format, objectifs). Les recommandations INCa sont le cœur du corpus visé, et c'est la
seule source du tableau (d) dont le texte de licence manque et dont la procédure d'accès impose une demande.
