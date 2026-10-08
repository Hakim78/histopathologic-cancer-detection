# Veille stratégique : devenir la référence face à MedGPT en cancérologie
## 7 octobre 2026. Pour Hakim, fondateur de Pathos Pro (SASU en création)

Question de départ : comment devenir le concurrent numéro 1 de MedGPT, spécialisé en
cancérologie, avec un RAG obligatoire ; quel modèle (Mistral, Claude, GPT) ; que permettent le
RGPD et l'HDS si le modèle est américain ; et, en attendant, sur quoi avancer.

Cette note complète, sans les répéter, `veille/2026-10-05-llm-medical-source-france.md`,
`experiments/copilote_llm/COMPARAISON_MEDGPT.md`, `experiments/copilote_llm/audits/AUDIT_options_LLM.md`
et `experiments/copilote_llm/prototype/DEPLOIEMENT.md`. Elle en corrige plusieurs points (section 7).

**Légende.** [P] source primaire (site officiel, texte de loi, page de certification, documentation
d'éditeur). [S] source secondaire (presse, blog tiers, agrégateur). [I] inférence de ma part, à
discuter. Sauf mention contraire, toutes les pages ont été consultées le 7 octobre 2026.
Chaque affirmation retenue ici a été recherchée puis contre-vérifiée par une seconde passe ;
quand la contre-vérification a nuancé, la nuance est écrite. Le budget de recherche web s'est épuisé
pendant les vérifications : les absences (« non trouvé ») ne valent pas preuve d'absence.

---

## 1. En bref

1. **Claude a-t-il un serveur à Paris ?** Pas chez Anthropic : le bureau de Paris est commercial [P], l'API directe ne propose que « us » ou « global » [P]. Via AWS Bedrock appelé depuis Paris, les modèles récents passent par le profil « EU », réparti sur 6 régions de l'EEE (Paris comprise), sans inférence limitée à Paris [P].
2. **Mistral, Claude ou GPT ?** Pour le produit : un modèle Mistral en Apache 2.0 (Ministral 3 8B ou 14B), auto-hébergé ou sur site. Claude ou GPT : comme outils de développement et d'évaluation sur données publiques, et en option seulement si un établissement le demande. « Mistral » ne différencie plus (MedGPT et d'autres l'utiliseraient, selon la presse) ; ce qui différencie, c'est le validateur et la chaîne d'hébergement.
3. **RGPD et HDS.** Sans donnée de patient dans ce qui sort (cas du prototype : seuls des termes d'un lexique fermé partent vers Europe PMC), pas d'HDS ; toute voie est légale, y compris un modèle américain, avec DPA et clauses types. Avec des données de patient, même pseudonymisées, chez un tiers : hébergeur HDS dans l'EEE, contrat article 28, transparence sur le Cloud Act. Bedrock (profil EU) ou Azure (France) sont légaux mais politiquement faibles devant un hôpital public.
4. **Comment battre MedGPT en cancérologie ?** Pas de front : il est gratuit, déployé dans des CHU et revendique 150 000 à 200 000 utilisateurs. Prendre le segment qu'il ne vise pas : le parcours anatomopathologie puis RCP du cancer du sein, avec vérification automatique de chaque phrase, citation littérale des référentiels, hébergement sur site ou HDS français, et une destination réglementaire écrite avant le code.

---

## 2. MedGPT : ce qu'il est vraiment

### 2.1 Faits établis

| Sujet | Constat | Source |
|---|---|---|
| Éditeur | Synapse Medicine SAS, Bordeaux, RCS 827 466 590, Dr Clément Goehrs directeur de la publication ; mentions « Publication : juin 2017 ; Actualisation : 8 septembre 2025 » | [P] https://medgpt.fr/ (mentions légales dans le code de la page) |
| Hébergement | « L'application Synapse et les données utilisateurs Synapse sont hébergées par Microsoft Azure en France » ; CGU : « datacenters certifiés Hébergement de Données de Santé « HDS » », « Microsoft AZURE M365 » (Issy-les-Moulineaux). Le texte des mentions vise « l'application Synapse », pas MedGPT nommément | [P] https://medgpt.fr/ ; [P] https://medgpt.fr/documents/cgu.pdf (Last-Modified HTTP : 13 mars 2026) |
| Migration annoncée | CHU de Poitiers (12 juin 2026) : « encore hébergé chez Microsoft Azure », migration vers un acteur français qui « devait intervenir dans l'année ». DSI : « MedGPT est la solution la plus souveraine à défaut de l'être complètement ». Aucune source primaire du CHU lue ; on ignore si la migration a eu lieu | [S] https://www.caducee.net/actualite-medicale/16924/medgpt-au-chu-de-poitiers-l-ia-medicale-entre-promesse-clinique-et-surveillance.html (17 juin 2026) |
| Destination | « agent conversationnel réservé prioritairement aux Professionnels de Santé » pour des « informations sur les recommandations médicales et le bon usage des produits de santé » ; « n'a pas vocation à les remplacer dans la prescription ou la dispensation » ; interdiction d'inclure des données personnelles, y compris de santé. Les CGU se contredisent : ouvertes aux « Patients » en article 1, « exclusivement réservés aux Professionnels de Santé » plus loin | [P] cgu.pdf |
| Responsabilité | Les « Contenus Tiers » incluent « les LLM tiers » ; Synapse « n'est pas responsable de l'examen ou de l'évaluation du contenu, de l'exactitude, de l'exhaustivité » de ces contenus | [P] cgu.pdf, art. 2.4 |
| Modèle de langage | Aucun nom sur le site ni dans les CGU (« LLM tiers »). La presse de 2025 cite Mistral. Seule source primaire Synapse citant Mistral : Copilote Recos (2024), autre produit | [S] https://www.caducee.net/actualite-medicale/16649/synapse-devoile-medgpt-l-assistant-ia-medical-100-francais.html ; [P] https://www.synapse-medicine.com/fr/blog/espace-presse/synapse-medicine-revolutionne-la-prise-en-charge-personnalisee-des-patients-grace-a-lia-generative (22 mai 2024) |
| Statut réglementaire | Aucune mention de dispositif médical, de marquage CE ni de classe dans le site et les CGU. Le CHU de Bordeaux le présente comme « outil d'aide à la décision médicale, sans vocation décisionnelle directe ni prescriptive » ; medgpt.eu : « compliant with the GDPR and the AI Act ». EUDAMED non consulté : « pas de mention » est établi, « pas de marquage » ne l'est pas | [P] https://www.chu-bordeaux.fr/Espace-m%C3%A9dia/Communiqu%C3%A9-de-presse/20260423-chu-bordeaux-communique-presseok-MedGpt-Synapse-CHUBDX.pdf/ (27 avril 2026) ; [P] https://medgpt.eu/ |
| Tarifs | Gratuit ; 2 questions par jour sans compte, 15 avec compte, illimité pour les établissements partenaires ; abonnements payants possibles « à terme ». FAQ Notion non relue lors de la contre-vérification (page en JavaScript) | [P] FAQ https://www.notion.so/synapse-medicine/FAQ-MedGPT-fr-Utilisateurs-2ef6bc097a95808ab33ccde17926abbc (modifiée le 21 sept. 2026) ; [P] cgu.pdf art. 3 |
| Sources déclarées | HAS, ANSM, Thériaque, sociétés savantes, PubMed ; le blog Synapse cite aussi l'**INCa**. Nombre annoncé variable : plus de 60, plus de 100, plus de 200 | [P] FAQ ; [P] https://www.synapse-medicine.com/fr/blog/article/medgpt-ia-medicale-francaise-sources-fiables-et-tracables (23 sept. 2025) ; [P] communiqué CHU Bordeaux |
| Fonctions | Chaînes d'interface : « Étendre aux publications scientifiques », sélecteur France/Europe, « Cette demande semble sortir du cadre médical », « Je n'ai pas trouvé de sources médicales suffisamment fiables sur ce sujet », **« Vérifier cette source »** (« Validation des références médicales pour l'information sélectionnée », « {{total}} documents analysés »). Ce sont des chaînes du code, pas la preuve que la fonction est active pour tous | [P] code de https://medgpt.fr/ |
| Distribution | Web, iOS, Android, logiciels métier ; intégration HelloDoc (CGM) annoncée le 22 sept. 2026 ; CHU de Bordeaux (27 avril 2026), Poitiers (12 juin 2026), Brest cité | [P] https://www.cgm.com/fra_fr/magazine/articles/communique-de-presse/2026/cgm-et-synapse-medicine-sassocient-pour-integrer-medgpt-dans-hellodoc-et-faciliter-lacces-a-linformation-medicale.html ; [P] communiqué CHU Bordeaux ; [S] caducee 16924 |
| Utilisateurs | Plus de 65 000 (mars 2026) [S] ; 154 000 vérifiés et objectif de 500 000 fin 2026 (SantExpo, de troisième main) [S] ; « plus de 200.000 utilisateurs en France » [P] medgpt.eu. Aucun chiffre audité | [S] https://www.caducee.net/actualite-medicale/16840/medgpt-un-barometre-qui-eclaire-les-tensions-du-premier-recours.html ; [S] caducee 16924 ; [P] https://medgpt.eu/ |
| Europe | Bêta dans 11 pays, « France's No. 1 medical AI », « Data hosted in Europe » | [P] https://medgpt.eu/ |
| Financement | Dernière levée trouvée : 25 M€ le 1er mars 2022 (Korelya Capital en chef de file, XAnge, MACSF, BNP Paribas Développement, Mutuelles Impact), 35 M€ depuis 2017. Levée 2025 ou 2026 : non trouvée (recherche non refaite) | [S] https://www.lejournaldesentreprises.com/article/le-bordelais-synapse-medicine-boucle-une-troisieme-levee-de-25-millions-deuros-1864505 ; [S] https://www.macsf.fr/groupe/toutes-nos-actualites/la-macsf-reinvestit-dans-la-startup-synapse-medicine-pour-accelerer-son-developpement |

### 2.2 Forces

- Distribution déjà acquise : gratuité, CHU, logiciels de ville (HelloDoc), applications mobiles, expansion européenne.
- Garde hors sujet, refus explicite quand les sources manquent, vérification de source à la demande.
- Couverture large des recommandations françaises, INCa compris [P blog Synapse].
- Une position réglementaire cohérente avec ses CGU : information sur les recommandations, sans donnée patient. [I] D'après le guide MDCG 2019-11 rev.1 (étape 4), un logiciel qui fournit des parcours génériques « not directed to individual patients » ou de la littérature n'est pas un dispositif médical [P] https://health.ec.europa.eu/document/download/b45335c5-1679-4c71-a91c-fc7a4d37f12b_en?filename=mdcg_2019_11_en.pdf (p. 12-13). L'écart avec le discours « aide à la décision » du CHU de Bordeaux est **discutable, pas établi**.

### 2.3 Angles morts en cancérologie

- **Aucune mise en avant de la cancérologie.** Le code de medgpt.fr ne contient ni « cancer » ni « oncolog » ; les questions d'exemple portent sur la maladie de Lyme, l'antibiothérapie de l'enfant et l'obésité [P]. 52,6 % des questions viennent de généralistes, 55,4 % portent sur le diagnostic, 47,5 % sur la prescription [S caducee 16840]. Nuance : l'INCa fait partie de ses sources ; ce qui manque, c'est une fonction propre à la RCP.
- **Pas de données patient, par contrat.** Un dossier de RCP est nominatif : MedGPT ne peut pas, selon ses propres CGU, servir sur un cas réel.
- **Vérification à la demande, pas systématique** [P chaînes d'interface]. [I] C'est l'endroit où un validateur phrase par phrase peut faire la différence, s'il fonctionne (voir 6.1).
- **Hébergement Azure**, point relevé par la presse et par un DSI [S caducee 16924]. Attention : la migration annoncée peut faire disparaître cet argument.
- **Exclusion de responsabilité sur l'exactitude** des contenus et des « LLM tiers » [P CGU].

### 2.4 Le reste du terrain en cancérologie

- **OpenEvidence** a quitté l'UE et le Royaume-Uni fin avril 2026 en invoquant une « regulatory uncertainty that includes the EU Artificial Intelligence Act » [S] https://letsdatascience.com/news/openevidence-withdraws-ai-medical-app-from-eu-uk-1447fca2 (28 avril 2026) ; aucune annonce de retour sur https://www.openevidence.com/announcements [P]. Licence NCCN confirmée [S] https://ascopost.com/news/november-2025/nccn-guidelines-to-be-integrated-into-openevidence-medical-ai-platform/ (7 nov. 2025). Intégrations ASCO et algorithmes NCCN d'avril et mai 2026 : invérifiées (pages en 403).
- **ASCO Guidelines Assistant** (Google Cloud, Gemini) : fondé « solely » sur les recommandations ASCO, réservé aux membres [P] https://www.googlecloudpresscorner.com/2025-05-21-ASCO-and-Google-Cloud-to-Deliver-AI-Powered-Tool-that-Provides-Faster,-Interactive-Access-to-ASCOs-Evidence-Based-Clinical-Guidelines.
- **ClinicalKey AI** (Elsevier) intègre le texte intégral des recommandations ESMO [P] https://www.elsevier.com/fr-fr/about/press-releases/elsevier-expands-clinicalkey-ai-with-unrivaled-full-text-knowledge-base-and (18 fév. 2026) ; proposé en France avec essai de 90 jours, « plus de 95 % de réponses jugées correctes » sans protocole publié [P] https://www.elsevier.com/fr-fr/resources/partenariat-think-tank-2026 (9 juin 2026). Modèle, hébergement, statut DM : non trouvés.
- **Prof. Valmed** (Allemagne) : « Germany's first CE Class IIb-certified large language model », plus de 2,5 millions de documents, traitement uniquement en Allemagne [P] https://www.t-systems.com/de/en/insights/newsroom/news/certified-ai-supports-physicians-in-diagnosis-and-treatment-1207574 (31 août 2026). Revendication du partenaire commercial ; organisme notifié non nommé ; oncologie et France non trouvées. Preuve qu'un LLM marqué CE IIb est faisable en Europe.
- **ESMO** : cadre ELCAP (oct. 2025) demandant validation systématique et surveillance continue des outils LLM [S] https://ascopost.com/news/october-2025/esmo-publishes-guidance-on-large-language-model-use-for-oncology-practice/. Assistant ESMO propre : non trouvé.
- **Gustave Roussy** construit en interne : MedGR (« hébergé exclusivement à Gustave Roussy »), OncoNLP pour la fiche RCP, Klineo pour les essais [P] https://www.gustaveroussy.fr/sites/default/files/dp-ia-patients-200126.pdf (20 janv. 2026). Owkin K Pro testé en RCP moléculaire (repris de la veille du 5 oct., non revérifié).
- **Logiciels de RCP** : navify Tumor Board (Roche) ajoute une synthèse par IA générative, 40 à 50 % de temps gagné sur un pilote américain de 100 dossiers, statut CE non trouvé [S] https://intuitionlabs.ai/articles/navify-clinical-hub-roche-digital-trial-platform. Rofim et Posos ont une offre commune pour les CLCC (téléexpertise, RCP, conciliation médicamenteuse) [S] communiqué du 13 mars 2024 ; l'« IA sémantique » de Rofim n'est **pas** soutenue par cette source.
- **Volume RCP** : en Nouvelle-Aquitaine en 2024, 108 526 fiches RCP validées, 6 827 PPS, 237 205 transmissions MSSanté, via K-Process, sans mention d'IA [P] https://www.nouvelle-aquitaine.ars.sante.fr/dossier-communicant-de-cancerologie-dcc (page du 7 mars 2025).
- **Fiche RCP CI-SIS 2025.01** (ANS, 27 août 2025) : champs « Proposition correspondant à la recommandation / au référentiel » (booléen), « Référentiel utilisé », « Version », « Date » (texte libre), « Proposition d'inclusion dans un essai clinique » (booléen) ; reprise « sans modifications » des sections Prélèvement et Conclusion du compte rendu d'anatomopathologie [P] https://prod-convergence.esante.gouv.fr/sites/default/files/media_entity/documents/CI-SIS_VOLET_CONTENUS_CANCER-FRCP_SFD_2025.01_20250827.pdf (§3.2.10, 3.2.16). [I] La valeur ajoutée d'un assistant y est réelle mais modeste : champs simples, écriture réservée à l'éditeur du DCC, compte rendu signé par le pathologiste.
- Concurrents français généralistes (PulseLife, Posos, Vidal, Doctolib, Nabla) : voir la veille du 5 oct., non revérifiés ici.

---

## 3. Choix du modèle de langage

Hypothèse de calcul des coûts [I] : 4 000 jetons en entrée (fiche de faits et extraits) et 500 en
sortie par question, 1 000 questions par jour, soit 30 000 par mois. Le prototype actuel consomme
moins (environ 1 500 en entrée et moins de 150 en sortie selon `DEPLOIEMENT.md`) : les coûts réels
seraient environ trois fois plus bas. Taux de change non appliqué ($ et € laissés tels quels).

| Voie | Lieu de traitement | HDS de la voie | Cloud Act | Licence | Coût indicatif (30 000 q/mois) | Recommandation |
|---|---|---|---|---|---|---|
| **Mistral, API (La Plateforme)** | Stockage UE par défaut ; inférence UE garantie seulement via `api.eu.mistral.ai` (+10 %) ; le point d'accès global « does not commit to a specific inference location » ; transferts possibles vers des sous-traitants (CCT) [P] https://docs.mistral.ai/inference/regional-inference ; [P] https://help.mistral.ai/en/articles/347629 | Aucune certification HDS trouvée ; SOC 2 Type II et ISO 27001/27701 [P] https://help.mistral.ai/en/articles/323772-do-you-have-soc2-or-iso27001-certification | Non (société française) [I] | Poids Apache 2.0 pour Ministral 3, Small 4, Large 3 ; « Modified MIT » pour Medium 3.5 [P] https://docs.mistral.ai/getting-started/models/models_overview/ | Ministral 3 8B à 0,15 $ / 0,15 $ par M jetons : environ 20 $, 22 $ en point UE [P] https://docs.mistral.ai/inference/pricing | **Oui pour données publiques ou anonymes** (requêtes de lexique, référentiels). ZDR sur demande justifiée, accordée « at our discretion » [P] https://help.mistral.ai/en/articles/347612-can-i-activate-zero-data-retention-zdr |
| **Mistral Apache 2.0 auto-hébergé chez un hébergeur HDS** (instance GPU Scaleway L4 + vLLM) | Paris (PAR-1) | Instances GPU dans le périmètre HDS de Scaleway ; **Generative APIs et Managed Inference absents de la liste** [P] https://www.scaleway.com/en/security-and-compliance/hds/ ; contrat HDS et support Business requis | Non [I] | Apache 2.0 (Ministral 3 8B : moins de 12 Go en FP8 [P] https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) | L4 : 0,79 €/h, environ 575 €/mois [P] https://www.scaleway.com/fr/tarifs/gpu/ + support Business 250 €/mois minimum [P] https://www.scaleway.com/en/docs/account/reference-content/understanding-support-plans/ = **au moins 825 €/mois** ; contrat HDS non chiffré | **Voie de production hébergée par défaut.** Attention : si Pathos administre l'instance, il peut relever lui-même de l'activité HDS 5 [I] |
| Variante : Mistral managé SecNumCloud et HDS (Cloud Temple) | France | Infrastructure qualifiée SecNumCloud 3.2 et certifiée HDS ; le service LLMaaS **n'est pas listé** dans le périmètre affiché [P] https://www.cloud-temple.com/en/compliance-procedures/ | Non [I] | Selon modèle (Small 4 Apache 2.0) | 1,80 € / 8,00 € par M jetons : environ 336 €/mois [P] https://www.cloud-temple.com/en/products/large-language-model-as-a-service-llmaas/ | Option si un client exige SecNumCloud ; demander l'attestation de périmètre. Moins chère que l'auto-hébergement sous environ 73 700 questions par mois [I] |
| **Mode A du dépôt : sur site à l'hôpital** | Serveur de l'établissement | Sans objet si l'hôpital héberge lui-même ; question de l'activité 5 si Pathos administre à distance [I] | Non | Apache 2.0 | GPU de l'hôpital | **Mode par défaut**, recommandé par la CNIL pour les données sensibles (voir 4.2) |
| **Claude via Bedrock (profil EU) ou Google Cloud (multirégion « eu »)** | Bedrock appelé depuis Paris : Francfort, Stockholm, Milan, Espagne, Irlande, Paris ; pas d'inférence Paris seule pour Opus 4.8, 5.5, Sonnet 5, 5.5 [P] https://platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock ; [P] https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-4-8.html. Google : points régionaux seulement jusqu'à Sonnet 4.6, multirégion « eu » pour les récents, composition non vérifiée [P] https://platform.claude.com/docs/en/build-with-claude/claude-on-vertex-ai | AWS HDS v2 depuis le 21 avril 2026, 6 régions EEE pour les activités 1 à 6, périmètre = services ISO 27001 [P] https://aws.amazon.com/fr/compliance/hds/ ; Bedrock coché ISO 27001 [P] https://aws.amazon.com/compliance/services-in-scope/SNI27001/. Google : certificat HDS v2 annoncé, Vertex non vérifié | **Oui** (fournisseur américain) | Propriétaire | Sonnet 5.5 à 2 $ / 10 $ par M jetons : environ 390 $, **+10 %** en point régional ou multirégion, soit environ 430 $ [P] https://platform.claude.com/docs/en/about-claude/pricing. Les modèles 4.7 et suivants produisent environ 30 % de jetons en plus pour le même texte [P] même page | Légal avec données de santé si contrat HDS et profil « global » interdit par SCP [P] https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html. Exclure Fable 5 et 5.1 (rétention 30 jours) [P] https://docs.aws.amazon.com/bedrock/latest/userguide/abuse-detection.html. **Option sur demande d'un établissement, pas en premier** |
| **Claude, API Anthropic directe** | « Only "us" and "global" are available » ; stockage « us » seulement [P] https://platform.claude.com/docs/en/manage-claude/data-residency | Non (ISO 27001, ISO 42001, SOC 2, configuration HIPAA) [P] https://privacy.claude.com/fr/articles/10015870-quelles-certifications-anthropic-a-t-elle-obtenues | **Oui** | Propriétaire | Sonnet 5.5 : environ 390 $ ; Haiku 4.5 (1 $ / 5 $) : environ 195 $ [P] page tarifs | **Exclu pour toute donnée de santé.** Utile pour développer, générer le banc d'essai et juger les réponses, sur données publiques. DPA : CCT modules 2 et 3, droit irlandais [P] https://www.anthropic.com/legal/data-processing-addendum |
| Claude dans Microsoft Foundry | « Global Standard and US Data Zone Standard » seulement [P] https://platform.claude.com/docs/en/build-with-claude/claude-in-microsoft-foundry | Non pertinent | Oui | Propriétaire | idem API | **À exclure** |
| **GPT via Azure OpenAI, déploiement « Standard » France Centre** | Traitement dans la géographie choisie ; « Data Zone EU » peut inclure la Suisse ; les types géographiques reçoivent les nouveaux modèles en dernier, sans date garantie [P] https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/deployment-types | Microsoft HDS v2 (oct. 2025), 14 régions EEE dont France Centre et Sud, hors préversions [P] https://learn.microsoft.com/fr-fr/compliance/regulatory/offering-hds-france ; inclusion d'Azure OpenAI dans la liste ISO 27001 non vérifiée | **Oui** ; Microsoft France sous serment au Sénat : « Non, je ne peux pas le garantir, mais, encore une fois, cela ne s'est encore jamais produit » [P] https://www.senat.fr/compte-rendu-commissions/20250609/ce_commande_publique.html | Propriétaire | Prix Azure France : non trouvé | Même statut que Bedrock : légal avec contrat HDS, politiquement faible. C'est la voie de MedGPT (Azure) |
| GPT, API OpenAI avec résidence Europe | `eu.api.openai.com`, « Europe (EEA + Switzerland) », ZDR ou Modified Abuse Monitoring exigés ; assistants, vector stores et fichiers traités hors région [P] https://developers.openai.com/api/docs/guides/your-data | Aucune certification HDS trouvée ; ISO 27001, 27701, SOC 2 (extrait de recherche) | **Oui** | Propriétaire | +10 % pour les modèles sortis depuis le 5 mars 2026 [P] même page. Tarifs relevés par un outil de résumé, à revérifier : modèle phare 10 $ / 50 $ (environ 1 950 $), petit modèle 0,15 $ / 0,60 $ (environ 27 $) [P] https://developers.openai.com/api/docs/pricing | **Exclu pour des données de santé** (pas d'HDS, Suisse incluse). Possible pour données publiques |

**Lecture [I].**
- Aucune voie qualifiée SecNumCloud vers Claude ou GPT n'a été trouvée. S3NS annonce Mistral et Gemma, Gemini « prochainement », pas Claude [S] https://www.lemondeinformatique.fr/actualites/lire-apres-le-label-secnumcloud-s3ns-met-le-cap-sur-l-ia-et-l-europe-99384.html (17 fév. 2026). C'est une absence de preuve : la liste ANSSI n'a pas été consultée.
- Performances médicales : Mistral ne publie aucun benchmark médical pour ses modèles récents. Sur MedQA (examen américain, en anglais, benchmark saturé et archivé), Mistral Large 3 obtient 82,23 % et Magistral Medium 1.2 89,47 %, contre environ 96 % pour les meilleurs [P] https://www.vals.ai/benchmarks/medqa (16 avril 2026). Sur l'examen français MediQAl, seul BioMistral-7B a été évalué (12,20 % en version de base, 27,84 % en version affinée, contre 60,95 % pour GPT-4o) [P] https://arxiv.org/html/2507.20917. **Conséquence : le choix entre Ministral et Qwen doit se faire sur notre propre banc**, pas sur la réputation.
- Mistral Small 4 (119 milliards de paramètres, « 4× NVIDIA HGX H100 » au minimum) est hors de portée d'un auto-hébergement à petit budget [P] https://mistral.ai/fr/news/mistral-small-4 (16 mars 2026). Mistral Large 4 sort ses poids fin octobre, licence non trouvée [P] https://mistral.ai/news/mistral-large-4 (6 oct. 2026).

---

## 4. Ce que le droit impose concrètement au produit

### 4.1 Rappel : ce que fait le prototype aujourd'hui

D'après `experiments/copilote_llm/prototype/savoir.py` et `copilote.py` : le modèle tourne en
local par défaut (mode A) ; la seule chose qui sort de l'établissement, c'est une requête vers
Europe PMC construite à partir d'un **lexique fermé** de termes médicaux reconnus dans la question
(« Un nom, un identifiant de lame ou une date ne peuvent pas partir, puisqu'ils ne sont pas dans le
lexique »). Le journal d'audit et la question elle-même ne sortent pas.

### 4.2 Tableau des obligations

| Texte | Cas 1 : aucune donnée de patient ne sort (questions générales, ou prototype actuel) | Cas 2 : des données de patient sont traitées chez un tiers (journal pseudonymisé envoyé à un modèle hébergé, cas RCP) |
|---|---|---|
| **HDS** (art. L.1111-8 CSP [P] https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000006685779) | Pas d'HDS : les deux critères (données recueillies lors de soins, hébergement pour le compte du soignant ou du patient) sont **cumulatifs** [P] note DSSIS du 16 mai 2019, https://affairesjuridiques.aphp.fr/textes/note-explicitation-du-champ-dapplication-du-cadre-juridique-de-lhebergement-de-donnees-de-sante-ministere-de-la-sante-represente-par-la-delegation-la-strategie-des-s/telecharger/629195. Condition [I] : le filtre doit être technique (lexique fermé, purge), pas seulement contractuel comme chez MedGPT | Hébergeur certifié HDS (guide HAS-CNIL, p. 17 [P] https://www.cnil.fr/sites/default/files/2026-03/guide_has_cnil_recommandations_ia.pdf, document de travail du 16 fév. 2026). Stockage « exclusivement » dans l'UE ou l'EEE, et contrat décrivant les mesures face aux réglementations extra-européennes [P] décret n° 2026-209 du 24 mars 2026, https://www.legifrance.gouv.fr/jorf/id/JORFTEXT000053717250 (2° et 3° de l'art. 1er en vigueur vers le 26 sept. 2026 [I, calcul]). Sur site : l'hôpital héberge lui-même ; si Pathos administre à distance, question de l'activité 5 ouverte [I]. Une inférence transitoire en ZDR est-elle du « stockage » ? Non tranché |
| **RGPD** | Comptes et journaux des utilisateurs (médecins) : traitement ordinaire, registre, information, DPA avec chaque sous-traitant. Transferts hors UE : CCT (le DPA d'Anthropic repose sur les CCT [P]) ; DPF valide mais pourvoi C-703/25 P pendant [S] https://digitalpolicyalert.org/event/35459 | Art. 9 : données de santé interdites sauf exceptions, dont 9.2.h (prise en charge sanitaire, sous la responsabilité d'un professionnel soumis au secret) [P] https://www.cnil.fr/fr/reglement-europeen-protection-donnees/chapitre2. Pseudonymisé reste personnel. CNIL : pour des données sensibles, « privilégier le déploiement de solutions « sur site » », désactiver la réutilisation par le fournisseur, qualifier les rôles [P] https://www.cnil.fr/fr/les-questions-reponses-de-la-cnil-sur-lutilisation-dun-systeme-dia-generative (18 juil. 2024). Doctrine CNIL sur la Plateforme des données de santé : réserver l'hébergement aux entités « relevant exclusivement des juridictions de l'Union européenne ou bénéficiant de certifications de type SecNumCloud » [P] https://www.cnil.fr/fr/les-principaux-avis-et-recommandations-de-la-cnil-sur-la-plateforme-des-donnees-de-sante (doctrine propre à la PDS, pas une règle générale) |
| **SecNumCloud** | Non applicable | Obligatoire pour l'État, ses opérateurs et six GIP (dont l'ANS) selon le décret n° 2026-272 ; hôpitaux et éditeurs non cités dans les sources lues [S] https://www.banquedesterritoires.fr/secnumcloud-6-gip-assujettis-les-donnees-sensibles-enfin-definies. [I] Un acheteur public peut l'exiger dans un marché |
| **AI Act** (règlement 2024/1689 modifié par le règlement (UE) 2026/1744, en vigueur le 27 juillet 2026 [P] copie https://www.ibf-solutions.com/fileadmin/dateidownloads/reglement-2026-1744.pdf, EUR-Lex non lisible par l'outil) | Pas de haut risque si le logiciel n'est pas un DM (annexe III santé : prestations publiques, assurance, triage d'urgence [P] https://artificialintelligenceact.eu/annex/3/). **Dès maintenant** : art. 50 (informer l'utilisateur qu'il échange avec une IA ; date générale d'application 2 août 2026, considérant 40) [P] et art. 4 (mesures pour favoriser la maîtrise de l'IA) [P] | Si le copilote est un DM de classe IIa ou plus : haut risque [P] MDCG 2025-6, https://health.ec.europa.eu/document/download/b78a17d7-e3cd-4943-851d-e02a2f22bbb4_en?filename=mdcg_2025-6_en.pdf, obligations applicables le **2 août 2028** [P] règlement 2026/1744, art. 1er point 40 |
| **MDR** (règlement 2017/745) | Hors DM si la destination est l'information générale : « Simple search » n'est pas un DM, mais une recherche par NLP qui « contribute[s] to achieving a medical purpose » n'est plus de la simple recherche [P] MDCG 2019-11 rev.1, p. 8. La destination écrite (notice, CGU, marketing) et l'usage encouragé par l'interface décident | Probablement DM, règle 11 : IIa par défaut, IIb ou III si une erreur peut causer une détérioration grave ou irréversible ; l'exemple « cancer diagnosis » y est classé III [P] MDCG 2019-11 rev.1, p. 16-17. **Le MDR s'applique déjà : le report de l'AI Act ne retarde ni l'organisme notifié ni l'ISO 13485.** Un copilote qui commente Pathos Pro peut en devenir l'accessoire ou être absorbé par son DM (étape 2) [P] |
| **HAS** | Principes A.V.E.C. (Apprendre, Vérifier, Estimer, Communiquer) [P] https://has-sante.fr/jcms/p_3703115/fr/premieres-clefs-d-usage-de-l-ia-generative-en-sante (30 oct. 2025). Le guide HAS-CNIL cite « l'interrogation de référentiels, de recommandations sourcées » et dit que « la plupart de ces SIA ne relèvent pas à l'heure actuelle de la définition d'un dispositif médical », en ajoutant que le cadre peut évoluer [P] p. 53-55 | Idem, plus charte d'usage et SIA « validés et mis à disposition par la structure » [P] |

**Rappel du dépôt.** `DEPLOIEMENT.md` le dit déjà : « un copilote qui explique le journal du logiciel est de la
documentation ; dès qu'il commente une image ou un diagnostic, il devient dispositif médical ». La
contre-vérification ajoute une nuance [I] : la frontière se joue aussi dans la **réponse produite**.
Une synthèse ciblée sur un cas précis, même anonyme, peut être lue comme « directed to individual patients ».

---

## 5. Sources de cancérologie pour le RAG

| Source | Réutilisable dans un produit commercial ? | Conditions | Démarche | Source |
|---|---|---|---|---|
| **INCa** (recommandations, guides) | Oui, gratuitement, y compris commercial | Citer la source et la date de mise à jour ; ne pas « altérer les données et ne pas dénaturer leur sens » ; pas de caution suggérée ; pour les guides, réutilisation qui « ne permette aucune modification » ; « ne pas instrumentaliser les documents ou données réutilisées pour promouvoir sa politique industrielle et commerciale » | **Demande écrite à servicejuridique@institutcancer.fr** (contenu, réutilisation, format, objectif). Poser deux questions : une reformulation par LLM est-elle une modification ? La mention « référentiels INCa » est-elle admise dans la communication ? | [P] https://www.cancer.fr/content/download/5036/file/Licence%20libre%20r%C3%A9utilisation-11-07-2023.pdf?version=3 (11 juil. 2023) ; [P] https://www.cancer.fr/pages-transverses/reutiliser-nos-contenus (11 déc. 2024) |
| INCa et SFSPM (sein, 2012) | Oui sous conditions | Droits codétenus ; sans altération ni dénaturation ; source et date | Écrire aussi à la SFSPM (site injoignable) | [P] https://cancer.fr/content/download/7321/file/RECOSEININFILTSYN12.PDF?version=8 |
| **HAS** | Oui | Informations : sans altération, source et date. Reproduction d'un document : « en intégralité », datée, sans modification, mention et logo, aucun ajout à côté. Contenus de tiers exclus | Pour des extraits reformulés, demander à contact.web@has-sante.fr [I] | [P] https://www.has-sante.fr/jcms/c_518191/fr/mentions-legales |
| Registre des essais INCa | Inconnu | Ni API ni conditions trouvées | Demander | [P] https://www.cancer.fr/professionnels-de-la-recherche/nos-actions-de-recherche/recherche-clinique/le-registre-des-essais-cliniques |
| EMA | Oui | Reproduction « totally or in part », commerciale ou non, EMA citée ; contenus de tiers exclus | Aucune | [P] https://www.ema.europa.eu/en/about-us/legal-notice. CTIS : non lu |
| BDPM | Oui | Sans altération, avec mention de la base, de l'URL et de la date | Aucune | [P] https://base-donnees-publique.medicaments.gouv.fr/telechargement (veille du 5 oct., non relu) |
| PubMed, ClinicalTrials.gov (NLM) | Oui pour les données NLM ; résumés possiblement protégés par les éditeurs | Citer NLM « in a clear and conspicuous manner », pas d'endossement ; 3 requêtes par seconde sans clé | Aucune | [P] https://www.nlm.nih.gov/databases/download.html |
| **Europe PMC** (utilisé par le prototype) | Oui pour l'accès ouvert, licence article par article | Téléchargement massif interdit sur le site, même pour l'accès ouvert : passer par les API et les jeux de téléchargement | Vérifier la licence de chaque article cité | [P] https://europepmc.org/Copyright ; [P] https://www.ebi.ac.uk/about/terms-of-use |
| TNCD (SNFGE, digestif) | Non sans accord | Aucune licence affichée : droit d'auteur par défaut | Demande écrite à la SNFGE | [P] https://www.snfge.org/tncd ; [P] https://www.snfge.org/mentions-legales |
| OncoPaca-Corse | Non sans accord | « formellement interdite sauf accord préalable écrit du Président » ; même avec accord, reproduction papier seulement | Courrier au Président | [P] https://www.oncopacacorse.org/fr/mentions-legales |
| ONCO AURA, SENORIF, autres DSRC | Non trouvé : prudence | Pas de licence trouvée ; plateforme de formation AURA : reproduction interdite sans autorisation | Demande à chaque réseau | [P] https://onco-aura.fr/mentions-legales-et-cgu/ ; [P] https://www.aphp.fr/sites/default/files/2026-07/SENORIF_2025-2026_1911%20%281%29.pdf |
| ESMO | Lien et citation seulement | « All rights reserved worldwide » ; recommandation Early breast cancer 2024 pas en accès ouvert ; texte intégral déjà licencié à Elsevier | Licence à négocier (conditions IA non trouvées) | [P] https://www.esmo.org/terms-of-use ; [P] API Europe PMC (DOI 10.1016/j.annonc.2023.11.016) |
| ASCO | Lien et citation seulement | JCO non ouvert (ex. PMID 40209128) ; licences commerciales accordées (ConcertAI) | Licence à négocier | [P] Europe PMC ; [S] https://www.silicon.co.uk/press-release/concertai-provides-intelligent-automation-of-asco-guidelines-into-its-generative-and-agentic-ai-precision-suite-and-cancerlinq-smartlinq-solutions |
| **NCCN** | **Non** | Licence « personal », « non-commercial » ; interdit de « scrape, digest, process, modify » et tout usage en IA ; même un lien vers une page autre que l'accueil exige une autorisation, et le lien vers l'accueil n'est libre qu'en usage non commercial | Exclu sans contrat | [P] https://www.nccn.org/store/EULA/Default.aspx ; [P] https://www.nccn.org/about/permissions |
| Repère de prix (cardiologie, ESC) | Licence obligatoire pour l'IA | « €30,000 per guideline/document » par an, gratuit sous conditions pour la recherche | Ordre de grandeur pour budgéter ESMO ou ASCO [I] | [P] https://www.escardio.org/Guidelines/esc-guidelines-licensing-for-ai-llms-and-cds-tools |

**Motif technique recommandé [I]** : pour les référentiels sous licence restrictive ou incertaine,
**citer littéralement l'extrait avec lien, version et date**, sans reformulation par le modèle. Le
validateur actuel (chaque phrase cite un fait, chaque nombre figure tel quel dans le fait cité) va
déjà dans ce sens ; il suffit d'afficher le fait source mot pour mot à côté de la phrase.

**Corpus d'évaluation** : le projet PARTAGES (France 2030, Health Data Hub, AP-HP, Mistral AI,
Centre Léon Bérard, Institut Curie) a publié en open data plus de 6 000 comptes rendus de patients
fictifs et prévoit sept modèles d'ici 2027, dont « analyse de la réponse aux traitements en
oncologie » [P] https://www.health-data-hub.fr/sites/default/files/2026-03/25032026%20Publication%20de%206000%20comptes-rendus%20fictifs%20PARTAGES_0.pdf (25 mars 2026).

---

## 6. Recommandation d'architecture et feuille de route

### 6.1 Diagnostic honnête de départ

- `COMPARAISON_MEDGPT.md` concluait le 5 octobre : « on ne construit pas un concurrent de MedGPT, on
  construit la couche pathologie qu'il n'a pas ». Les recherches d'aujourd'hui **confirment cette
  conclusion** et la précisent : le « numéro 1 en cancérologie » se gagne sur un segment (le
  parcours anatomopathologie puis RCP), pas en face-à-face sur un assistant généraliste. MedGPT a la
  distribution, la gratuité et 35 M€ levés ; une SASU d'une personne ne gagne pas sur ce terrain [I].
- **L'avantage du validateur n'est pas encore démontré.** Le banc de référence de `MLFLOW.md`
  bloquait 3 phrases fautives sur 15 ; le dernier commit (175aa4f) le porte à 5 sur 15. Dix phrases
  fautives sur quinze passent encore. Tant que ce chiffre ne monte pas sans faire baisser les
  légitimes acceptées (11/11), « nous vérifions chaque phrase, eux à la demande » n'est pas un argument
  défendable devant un acheteur [I].

### 6.2 Architecture cible, cohérente avec « voir, comprendre, prouver »

| Brique | Rôle | État dans le dépôt | Décision [I] |
|---|---|---|---|
| **Voir** : Pathos Pro | Détection des métastases ganglionnaires, carte de chaleur | Existant | Reste le cœur et l'ancrage : c'est ce que MedGPT n'a pas |
| **Comprendre** : copilote sourcé | Fiche de faits numérotés (journal + référentiels), modèle de langage, réponse citée | Prototype (`copilote.py`, `savoir.py`) | Modèle : Ministral 3 8B ou 14B Instruct (Apache 2.0) contre Qwen sur le banc ; serveur OpenAI-compatible (vLLM) déjà prévu |
| **Prouver** : validateur + journal + banc + MLflow | Effacer toute phrase non sourcée, journaliser, mesurer | Validateur v1, banc 5/15, MLflow configuré | Priorité numéro 1 : c'est l'argument commercial |
| Sortie vers l'extérieur | Requêtes de littérature | Lexique fermé vers Europe PMC | À garder comme garantie ; la réécriture de requête façon MedGPT doit rester bornée par ce lexique |
| Hébergement | A : sur site (défaut) ; B : instance GPU HDS Scaleway + vLLM opéré par Pathos ; C : extractif sans modèle | Mode B décrit comme « Managed Inference » | **Corriger le mode B** (voir section 7) |
| Modèles américains | Génération et relecture du banc, juge d'évaluation, sur données publiques | Prévu dans `AUDIT_options_LLM.md` (phase 1 bis) | Inchangé ; jamais sur le journal d'un hôpital sauf demande écrite de l'établissement |

### 6.3 Feuille de route en étapes

**Étape 0, cette semaine, sans GPU ni réponse extérieure (réponse à « je peux avancer sur quoi ? »).**
1. Corriger les documents faux du dépôt (liste en section 7.1). Une heure.
2. Écrire la **destination déclarée** du copilote en deux versions : « information sur les référentiels, hors patient » et « aide sur un cas ». Choisir la première pour le lancement. C'est le texte qui décide du statut DM.
3. Ajouter l'**affichage art. 50** (« Vous échangez avec un système d'IA ») dans l'interface du copilote.
4. Envoyer la **demande écrite à l'INCa** (servicejuridique@institutcancer.fr) avec les deux questions de la section 5.
5. Envoyer trois courriels de qualification : Scaleway (Managed Inference ou Generative APIs dans un contrat HDS, quand ? coût du contrat HDS ?), Mistral (attestation HDS, conditions ZDR, lieu d'inférence), Cloud Temple (attestation de périmètre SecNumCloud et HDS du LLMaaS).
6. **Geler la publication de `COMPARAISON_MEDGPT.md`** : les CGU de MedGPT (art. 2.3) interdisent l'ingénierie inversée et l'accès « à des fins [...] d'évaluation comparative ou concurrentielles » [P] cgu.pdf. L'art. L.122-6-1 III du CPI autorise à « observer, étudier ou tester le fonctionnement » d'un logiciel et annule les clauses contraires [P] https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000006278920, mais son application à un service en ligne est discutable [I]. Garder le document en interne et le faire relire par un avocat avant toute diffusion. Ne lancer aucun banc automatisé contre MedGPT.

**Étape 1, octobre et novembre : prouver.**
- Faire monter `banc/phrases_fautives_bloquees` de 5/15 vers 15/15 sans perdre les 11/11 légitimes, chaque version tracée dans MLflow.
- Comparer Ministral 3 8B et 14B à Qwen sur le banc de 35 questions (Kaggle, T4), en FP8 ou 4 bits.
- Étendre le banc à 100 questions de cancérologie du sein et du ganglion sentinelle, générées sur données publiques puis relues par un pathologiste.
- Utiliser les comptes rendus fictifs PARTAGES comme cas de test.

**Étape 2, fin 2026 : comprendre, sur un périmètre étroit.**
- Corpus : HAS et INCa en citation littérale (après réponse de l'INCa), Europe PMC en accès ouvert, EMA, BDPM. Pas d'ESMO, ASCO ni NCCN.
- Fonction distinctive : à partir du compte rendu d'anatomopathologie du ganglion sentinelle, retrouver le référentiel applicable et afficher **référentiel, version, date** : les trois champs de la fiche RCP CI-SIS. Sans écriture dans le DCC à ce stade.
- Rester dans la destination « information hors patient » tant qu'il n'y a ni organisme notifié ni ISO 13485.

**Étape 3, 2027 : un pilote hospitalier.**
- Mode A (sur site) dans un service d'anatomopathologie, avec le journal réel, aucune API externe.
- Mesures publiées : taux de phrases bloquées, temps gagné, erreurs relevées. C'est précisément ce que la presse reproche à MedGPT de ne pas fournir [S caducee 16924].
- Chercher un adossement : consortium (PARTAGES ou un projet France 2030), un éditeur de DCC, ou un CLCC.

**Étape 4, 2027 et 2028 : décider du marquage CE.**
- Le passage à l'aide sur un cas réel fait probablement du copilote un DM de classe IIa à III (règle 11), avec organisme notifié et ISO 13485 dès la mise sur le marché, puis les obligations haut risque de l'AI Act au 2 août 2028. Coût et délai à chiffrer avant de s'engager.
- Prof. Valmed montre que c'est faisable [P T-Systems] ; aucun acheteur ne l'exige encore [I].

**Ce que je ne recommande pas [I].**
- Lancer un assistant généraliste gratuit concurrent de MedGPT.
- Faire de « recommandations INCa intégrées » un argument marketing : la licence interdit d'« instrumentaliser » les documents.
- Construire l'argumentaire sur « MedGPT est sur Azure » : l'argument peut disparaître avec la migration annoncée.

---

## 7. Points réfutés, invérifiables, questions à trancher

### 7.1 Erreurs à corriger dans le dépôt

| Fichier | Erreur | Correction | Preuve |
|---|---|---|---|
| `experiments/copilote_llm/audits/AUDIT_options_LLM.md`, ligne 62 | « Claude via AWS Bedrock, région Paris (eu-west-3) : Paris » | Pas d'inférence limitée à Paris pour les modèles récents ; le profil EU route vers 6 régions de l'EEE | [P] https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-4-8.html |
| `AUDIT_options_LLM.md`, lignes 64 et 97 ; `prototype/DEPLOIEMENT.md`, ligne 24 (mode B) | Scaleway Generative APIs ou Managed Inference « HDS » | Seules les instances CPU et GPU, le stockage, Kapsule, le VPC, etc. sont listés ; mode B = instance GPU HDS + vLLM opéré par Pathos, contrat HDS et support Business. À confirmer par écrit avec Scaleway | [P] https://www.scaleway.com/en/security-and-compliance/hds/ |
| `veille/2026-10-05-llm-medical-source-france.md`, point 5 MedGPT | cgu.pdf = politique de confidentialité de 2023 | Le fichier contient des CGU (Last-Modified 13 mars 2026) | [P] https://medgpt.fr/documents/cgu.pdf |
| même veille, ligne 161 | Classe IIb attribuée à Copilote Recos | La classe IIb vise les « modules d'analyse d'ordonnance » | [P] communiqué Synapse du 22 mai 2024 |
| `COMPARAISON_MEDGPT.md`, ligne 90 et tableau | « hébergé Azure (presse) » ; aucune vérification chez MedGPT | Azure désormais de source primaire ; MedGPT a une vérification de source à la demande | [P] medgpt.fr et cgu.pdf |
| Sources tierces citées dans le dépôt | Mistral SOC 2 et ISO 27001 « en cours » | Mistral déclare SOC 2 Type II et ISO 27001/27701 (rapports sur trust.mistral.ai, non lus) | [P] https://help.mistral.ai/en/articles/323772-do-you-have-soc2-or-iso27001-certification (12 août 2026) |

### 7.2 Affirmations réfutées ou corrigées pendant la contre-vérification

- **« Le sursis AI Act jusqu'en 2028 laisse le temps de viser le marquage CE »** : erreur de raisonnement. Le report ne concerne que l'AI Act ; le MDR s'applique déjà pleinement.
- **« Claude via Bedrock EU est la seule voie Claude conforme »** : non démontré, Google propose une multirégion « eu » (composition et périmètre HDS non vérifiés).
- **« Claude et GPT ne passent pas pour des données de santé, quelle que soit la région »** : trop large. Le droit HDS admet un hébergeur américain dans l'EEE avec transparence ; c'est fragile commercialement, pas interdit.
- **« Un hébergeur américain doit seulement déclarer le risque »** : minimise. Il faut documenter des mesures supplémentaires et, depuis le décret 2026-209, informer sur les mesures d'atténuation.
- **« BioMistral-7B : 27,84 % sur MediQAl »** : c'est la version affinée ; la version de base fait 12,20 %.
- **« Rofim développe une IA sémantique de synthèse de dossier »** : non soutenu par la source citée.
- **« MedGPT ne couvre pas la cancérologie »** : nuancé, l'INCa figure parmi ses sources ; c'est la fonction RCP qui manque.
- **« Préremplir la fiche RCP est l'emplacement idéal »** : nuancé, champs booléens et texte libre, reprise du CR-ACP sans modification, écriture via l'éditeur du DCC.
- **« La loi SREN a imposé le départ du Health Data Hub chez Scaleway »** : les faits (Scaleway, plus de 350 exigences, mise en service fin 2026 ou début 2027) sont confirmés [S] https://www.banquedesterritoires.fr/la-plateforme-des-donnees-de-sante-choisi-son-hebergement-souverain ; le mécanisme juridique n'est pas établi (la PDS ne figure pas parmi les six GIP du décret).
- **Cloud Temple « seule offre Mistral managée SecNumCloud et HDS »** : nuancé, c'est l'infrastructure qui est qualifiée, le LLMaaS n'est pas listé ; Outscale propose aussi Mistral sur SecNumCloud, facturé par instance.

### 7.3 Invérifiables ou non trouvés

- Modèle de langage actuel de MedGPT ; statut CE réel (EUDAMED non consulté) ; part de la cancérologie dans ses questions ; migration hors d'Azure effective ou non.
- Tempus One et Color Health (pages en 429 et 403).
- Intégrations ASCO et algorithmes NCCN d'OpenEvidence en 2026 ; date exacte de son retrait.
- Lettre du 8 juillet 2026 de Doctolib, Alan et d'autres contre un SecNumCloud obligatoire de fait : une seule source, non recoupée.
- Rétention de 30 jours par défaut chez Mistral (sources secondaires seulement).
- Inclusion de Bedrock, d'Azure OpenAI et de Vertex dans les périmètres HDS respectifs, par écrit.
- Statut de FISA 702 après le 17 septembre 2026 [S] https://www.brennancenter.org/our-work/research-reports/section-702-foreign-intelligence-surveillance-act-fisa-2026-resource-page.
- Version finale du guide HAS-CNIL ; doctrine ANS sur l'activité HDS 5 pour un éditeur qui administre un serveur ; inférence transitoire = stockage ou non.
- Licences ESMO, ASCO, SFSPM, réseaux régionaux pour un usage en IA ; API et conditions du registre des essais INCa.
- Prix de GPT sur Azure France ; tarifs OpenAI relevés par un outil de résumé, à revérifier.

### 7.4 Questions à trancher par Hakim

1. **Segment** : assumes-tu de viser « le parcours ganglion sentinelle puis RCP du sein » plutôt qu'un assistant de cancérologie générale ?
2. **Destination** : lancement en « information sur les référentiels, hors patient » (pas de DM, pas d'HDS) ; à quelle date et avec quel financement envisager la version « cas patient » (DM, organisme notifié, ISO 13485) ?
3. **Modèles américains** : les limites-tu au développement et à l'évaluation sur données publiques, ou acceptes-tu de les proposer en option à un établissement qui le demande par écrit ?
4. **Hébergement B** : auto-hébergement Scaleway (au moins 825 €/mois, Pathos opérateur) ou service managé (Cloud Temple, environ 336 €/mois au volume pris en hypothèse) ? Dépend des réponses écrites des hébergeurs.
5. **COMPARAISON_MEDGPT.md** : le garder interne et le faire relire par un avocat avant tout usage public ?
6. **Récit commercial** : renoncer à « concurrent de MedGPT » dans la communication publique au profit de « la couche pathologie et RCP, vérifiée phrase par phrase » ?
7. **Adossement** : quel premier interlocuteur (PARTAGES, un CLCC, un éditeur de DCC comme K-Process) pour le pilote de 2027 ?

## Note du 8 octobre 2026 : Mistral Large 4

Sorti en aperçu le 6 octobre 2026 : 1 050 milliards de paramètres (mélange d'experts, environ 50 milliards
actifs), texte et image, poids annoncés pour fin octobre sous une « licence Mistral personnalisée » non publiée.
Hors cible pour Pathos Pro : plusieurs H100 nécessaires, licence inconnue, accès API seulement. Le modèle du
produit reste choisi parmi Ministral 3 8B, 14B et Mistral Small 3.2 24B (Apache 2.0), sur le banc des 35 questions.
À revoir si Mistral publie un modèle de 8 à 24 milliards sous Apache 2.0 dans cette génération.
