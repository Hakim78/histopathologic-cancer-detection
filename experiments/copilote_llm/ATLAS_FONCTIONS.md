# Atlas des fonctions de la pathologie computationnelle

**Daté du 4 octobre 2026. Pour la réimplémentation en salle blanche dans Pathos Pro.**
Rédigé par l'agent de veille concurrentielle, relu et déposé ici par la session principale.

Trois conventions valent pour tout le document :

- Les efforts de reconstruction en jours-personne sont des **estimations, non sourcées**. Les conditions matérielles supposées sont celles du projet : poste CPU, GPU loué ou Kaggle ponctuel.
- « Gain » signifie gain annoncé par l'éditeur. Il est marqué (éditeur) quand aucun protocole n'a été lu.
- La licence indiquée est celle lue sur la fiche du dépôt ou du modèle. Le fichier LICENSE brut n'a pas été lu, sauf mention contraire.

Chaque ligne porte une URL réellement ouverte, ou signale « résumé de moteur de recherche, non ouvert ». Aucun chiffre n'est repris sans protocole. Aucune comparaison avec les performances de Pathos Pro n'est faite, car aucun protocole publié n'est comparable au nôtre (CAMELYON16, 5 plis ABMIL+UNI).

## 0. À lire avant le tableau

**0.1 Fait nouveau, à surveiller en priorité : Primaa et les micrométastases.**

- La page d'accueil de Primaa (https://primaalab.com/, lue le 4 octobre 2026) affiche un communiqué daté du **10 septembre 2026** : Cleo Breast « obtient le marquage CE-IVDR pour la détection des micrométastases ».
- Une recherche web donne le **8 septembre 2026** pour le même communiqué.
- La page d'archive des communiqués (https://primaalab.com/news) ne le liste pas. L'URL de l'article n'a pas été trouvée. L'annonce n'est donc pas vérifiée au niveau de l'article.
- Elle contredit la page produit (https://primaalab.com/solution/cleo-breast-ai-solution-to-detect-breast-cancer/), qui affirme « Macrometastasis detection (CE marked) ». Une recherche web ajoute que la micrométastase y était « not CE marked ».
- Si l'annonce se confirme, le concurrent direct couvre le ganglion sentinelle mammaire jusqu'aux micrométastases sous CE-IVDR. La catégorie CTI (≤ 0,2 mm, aucune conséquence thérapeutique) reste non documentée.

**0.2 Correction de licence pour la mémoire du projet.**

- La fiche Hugging Face de **UNI** indique **CC-BY-NC-ND 4.0**, avec la mention « commercial use... of the UNI model and its derivatives ... prohibited » (https://huggingface.co/MahmoodLab/UNI). Le ND interdit aussi les dérivés.

**0.3 Brevets (Paige et Ibex).**

- **Paige, US11776681B2** : « Systems and methods for processing electronic images », statut Active, déposé le 28 juin 2022, publié le 3 octobre 2023. Revendication 1, en substance : un modèle d'apprentissage calcule une valeur de priorité par lame ; les lames sont ordonnées par cette valeur. **La priorisation de lames par ML est donc brevetée chez Paige.** https://patents.google.com/patent/US11776681
- **Paige, US11386989B2** : traitement d'images entières dans le cloud « across regions », données patient gardées dans la région d'origine. Active, expiration anticipée le 12 mars 2041. https://patents.google.com/patent/US11386989B2/en
- **Ibex, US20220005582A1** : personnalisation de l'analyse (affectation des cas, priorisation, personnalisation des comptes rendus, signalement qualité). Statut **Abandoned**. https://patents.google.com/patent/US20220005582A1/en
- **Non trouvé** : les brevets d'Ibex sur la détection elle-même.
- **Aucune analyse de liberté d'exploitation (FTO) n'a été faite.** La priorisation et la gestion de file (F10, F18, T1) demandent un avis de conseil en propriété industrielle avant tout développement.

**0.4 Licence affichée contre usage autorisé.** Une étiquette Apache-2.0 sur une fiche ne suffit pas.

- **Prov-GigaPath** : étiquette « Apache-2.0 », mais la fiche écrit « Any deployed use case of the model - commercial or otherwise - is out of scope ». **Classé non utilisable en produit.** https://huggingface.co/prov-gigapath/prov-gigapath
- **Virchow v1, H-optimus-0 et Hibou-L** : Apache-2.0, avec une mention « non destiné au diagnostic » ou « non approuvé par un régulateur ». L'usage commercial est permis par la licence, la validation et le marquage CE restent à la charge de l'éditeur du produit.

## 1. Tableau des fonctions

Colonnes : **N° | Fonction | Apport au pathologiste | Technique d'après les publications | Briques ouvertes permissives | Licence originale | Effort (j, estimé) | Statut réglementaire | URL**

### 1.1 Paige (désormais Tempus)

Le rachat de Paige par Tempus (août 2025, 81,25 M$ en actions) ne figure que dans des résumés de recherche, par exemple https://www.captodayonline.com/tempus-ai-acquires-paige/ (non ouvert).

| N° | Fonction | Apport | Technique publiée | Briques ouvertes | Licence originale | Effort | Statut réglementaire | URL |
|---|---|---|---|---|---|---|---|---|
| F01 | **Paige Prostate Detect** : signale les foyers suspects de cancer sur biopsies prostatiques | (éditeur) -21,9 % de temps d'évaluation, -70 % d'erreurs. Sans n ni protocole | Non trouvé (page NCBI Bookshelf bloquée). Classifieur propriétaire | Encodeur gelé (H-optimus-0, Virchow v1, Hibou-L) + MIL | Propriétaire | Hors périmètre ganglion. 20 j GPU, sans corpus prostate | FDA De Novo 2021 | https://www.paige.ai/diagnostic-ai |
| F02 | **Prostate Grade & Quantify**, **Prostate PNI** | Non trouvé | Non trouvé | Idem F01 | Propriétaire | Hors périmètre | CE-IVDD/UKCA (annoncé) | https://www.paige.ai/diagnostic-ai |
| F03 | **Paige Breast Lymph Node** : détection de foyers suspects de métastase mammaire dans le ganglion | (éditeur) « plus de 98 % de sensibilité au niveau lame, métastases de toute taille », sans n ni protocole (2022). Page 2026 : « 98 % sensibilité, 55 % de réduction du temps de lecture » | Plus de 32 000 lames H&E de ganglions. Carte « TissueMap » propriétaire | Encodeur gelé permissif + ABMIL : exactement le pipeline Pathos actuel | Propriétaire | 0 pour le prototype (existe). 15 j GPU pour changer d'encodeur | **RUO** aux États-Unis en mars 2022. **Breakthrough Device Designation** le 27 octobre 2023. Aucune autorisation FDA trouvée. CE-IVD/UKCA **non confirmé** | https://www.nsmedicaldevices.com/company-news/paiges-paige-lymph-node-gets-fda-breakthrough-device-status-for-cancer-detection/ ; https://tissuepathology.com/2022/03/24/paige-launches-ai-software-to-enable-accurate-and-efficient-detection-of-breast-cancer-metastases-in-lymph-nodes/ |
| F04 | **Breast Detect & Neoplasm**, **Breast Mitosis**, **HER2Complete** | Non trouvé | Non trouvé | Mitoses : détecteur de cellules (StarDist BSD-3 non vérifié) + comptage | Propriétaire | Mitoses 10 j GPU | CE-IVDD/UKCA (annoncé) | https://www.paige.ai/diagnostic-ai |
| F05 | **PanCancer Detect** : 21 types de biopsies, 25 de résections | « AUC 0,95 au niveau spécimen » (éditeur), sans n ni IC | Non trouvé | Encodeur permissif + MIL multi-organes | Propriétaire | 30 j GPU, données absentes | Breakthrough Designation | https://www.paige.ai/diagnostic-ai |
| F06 | **GI Detect & Subtype, Colon Detect, Colon MSI** | Non trouvé | Non trouvé | Voir F33 | Propriétaire | Hors périmètre | Colon Detect CE-IVDD | https://www.paige.ai/diagnostic-ai |
| F07 | **PRISM** : embeddings de lame, génération de rapport, classification zéro-coup | Zéro-coup « approchant et dépassant » un agrégateur supervisé (résumé) | Perceiver sur embeddings de tuiles **Virchow** + décodeur **BioGPT** ; préentraînement avec le texte des comptes rendus | Perceiver + embeddings permissifs + LLM permissif. Les comptes rendus appariés manquent | **CC-BY-NC-ND 4.0** (poids). Clinique exclu | 40 j GPU pour une version réduite, si paires lame-compte rendu | RUO | https://arxiv.org/abs/2405.10254 ; https://huggingface.co/paige-ai/PRISM |
| F08 | **Virchow** (fondation de tuiles) | AUC 0,949 sur 17 cancers, 0,937 sur 7 cancers rares (résumé d'article) | ViT, DINOv2, 632 M, 1,5 M de lames. **Virchow2** : 3,1 M de lames, 2560-d | **Virchow v1 : fiche HF « Apache 2.0 »**, gated. **Fichier brut non lu : à confirmer** | Virchow v1 Apache-2.0 (fiche). **Virchow2 CC-BY-NC-ND** | 0 (tel quel). 3 j d'extraction CAMELYON16 | « Not intended for diagnosis » | https://arxiv.org/abs/2309.07778 ; https://huggingface.co/paige-ai/Virchow ; https://huggingface.co/paige-ai/Virchow2 |
| F09 | **FullFocus** (visionneuse) | Non trouvé | Non trouvé | Visionneuse DICOM maison déjà en place | Propriétaire | Déjà couvert | FDA : diagnostic primaire (NS Medical Devices) | voir F03 |
| F10 | **Priorisation de lames par ML** (brevet US11776681B2) | Brevet, pas de produit identifié | Valeur de priorité calculée par un modèle ; ordonne les lames | Possible techniquement | **Recette brevetée. Voir 0.3** | À ne pas démarrer sans avis juridique | - | https://patents.google.com/patent/US11776681 |

### 1.2 Ibex Medical Analytics

| N° | Fonction | Apport | Technique publiée | Briques ouvertes | Licence originale | Effort | Statut réglementaire | URL |
|---|---|---|---|---|---|---|---|---|
| F12 | **Ibex Prostate Detect** : alerte sur cancers possiblement manqués, carte de chaleur | (éditeur) VPP de la carte 99,6 % ; 13 % de cancers manqués détectés (n et protocole non lus) | Non trouvé | Voir F01 | Propriétaire | Voir F01 | **FDA 510(k), 10 février 2025.** PDF K241232 illisible | https://ibex-ai.com/fda-510k-clearance/ ; https://www.accessdata.fda.gov/cdrh_docs/reviews/K241232.pdf |
| F13 | **Seconde lecture** : tourne en parallèle et alerte si l'IA diffère du diagnostic signé | Résumés non ouverts : alertes sur 583 lames (10,1 %) de 232 cas bénins, **non vérifié** | Moteur de concordance diagnostic signé / sortie IA | Moteur de règles + n'importe quel détecteur | Propriétaire | 8-12 j, pas de GPU | CE-IVD ; FDA pour la prostate | https://ibex-ai.com/fda-510k-clearance/ |
| F14 | **Ibex Breast H&E** : plus de 50 morphologies | *Clinical Breast Cancer* 2025, Ohio State : **104 biopsies, 3 pathologistes**, exactitude 97,1 % → 100 %, IHC -33 %. **Gain de temps incohérent selon les sources** : 23 %, 16,5 %, « jusqu'à 43 % » | Non trouvé | Voir F03, F04 | Propriétaire | Hors périmètre | CE-IVD ; FDA : prostate seulement | https://ibex-ai.com/breast/ ; https://clpmag.com/disease-states/cancer/breast/ibex-breast-demonstrates-high-accuracy-efficiency-in-study/ |
| F15 | **Ibex Breast IHC** : HER2 « zero-click », ER/PR, Ki67 | Non trouvé | Non trouvé | StarDist + règles de score | Propriétaire | 15 j GPU | CE-IVD (annoncé) | https://ibex-ai.com/breast/ |
| F16 | **Ibex Lymph Node** | **« currently under development »** : Ibex n'a pas de module ganglion commercialisé | - | - | - | - | Aucun | https://ibex-ai.com/breast/ |
| F17 | **Ibex Gastric** | Étude à l'aveugle Medipath et Maccabi, chiffres non lus | Plus d'un million d'images (résumé) | - | Propriétaire | Hors périmètre | CE juin 2022 (presse) | https://ibex-ai.com/galen-gastric-ce/ (non ouvert) |
| F18 | **Personnalisation/priorisation/affectation des cas** | Demande abandonnée | Six types de suggestions | - | Demande **abandonnée** | Voir F10 | - | https://patents.google.com/patent/US20220005582A1/en |

### 1.3 PathAI

| N° | Fonction | Apport | Technique | Briques ouvertes | Licence | Effort | Statut | URL |
|---|---|---|---|---|---|---|---|---|
| F19 | **AISight Dx** : visionneuse/IMS web hébergeant les IA | Non trouvé | Visionneuse web, intégration LIS | Déjà en place | Propriétaire | Déjà couvert | FDA 510(k) + CE, 12 août 2022 ; K243391, 26 juin 2025 (résumé) | https://www.pathai.com/resources/pathai-receives-both-fda-510k-clearance-and-ce-mark-for-aisight-dx-platform |
| F20 | **AIM-MASH** : notation de biopsies hépatiques pour essais | Plus de 1 400 biopsies ; non-infériorité fibrose/stéatose, supériorité ballonnisation/inflammation (éditeur) | Non trouvé | Hors périmètre | Propriétaire | Hors périmètre | **Qualification FDA (DDT), 9 décembre 2025** ; EMA antérieure. **Pas pour le diagnostic** | https://www.pathai.com/news/pathais-aim-mash-ai-assist-becomes-first-ai-powered-pathology-tool-to-receive-fda-qualification-for-mash-clinical-trials |
| F21 | **PathExplore** : caractéristiques du microenvironnement tumoral | Non trouvé | Non trouvé | Cellules (StarDist non vérifié) + tissus | Propriétaire | 20 j GPU | Non trouvé | https://www.pathai.com/news/author/pathai (non ouvert) |

### 1.4 Proscia

| N° | Fonction | Apport | Technique | Briques ouvertes | Licence | Effort | Statut | URL |
|---|---|---|---|---|---|---|---|---|
| F23 | **Concentriq AP-Dx** : plateforme de diagnostic (45 scanners, DICOM/SVS/NDPI/iSyntax, API ouverte) | Non trouvé | - | Déjà couvert (formats) | Propriétaire | Déjà couvert | **FDA 510(k) et CE-IVDR** (éditeur) | https://proscia.com/concentriq-digital-pathology-platform |
| F24 | **Concentriq Embeddings** : modèles de fondation à la demande | (éditeur) modèles construits 13 fois plus vite ; 80 modèles en moins de 24 h | DINOv2, PLIP, ConvNeXt, CTransPath (résumé) | H-optimus-0, Virchow v1 + store Zarr déjà en place | Propriétaire | 5 j (déjà l'architecture de `src/pathos`) | RUO (à vérifier) | idem |
| F25 | **Routage multi-sites, cas similaires, QC** | Non trouvé | Listés sans détail | Voir T4, T7, T10 | Propriétaire | Voir T4, T7, T10 | CE-IVDR plateforme | idem |

### 1.5 Modella AI / Mahmood Lab

Modella AI a été rachetée par AstraZeneca en janvier 2026 (https://modella.ai, lu). Voir `audits/AUDIT_PathChat.md` pour la recette détaillée.

| N° | Fonction | Apport | Technique | Briques ouvertes | Licence | Effort | Statut | URL |
|---|---|---|---|---|---|---|---|---|
| F26 | **PathChat / PathChat 2** : assistant conversationnel sur images, comptes rendus | QCM 87 % sur 23 cas publics TCGA (préprint). ROI choisie par l'humain | UNI + préentraînement vision-langage type CONCH (1,18 M de paires), MLP LLaVA 1.5, Llama 2 13B, 448 px, 8 A100 | H-optimus-0 + MLP + Qwen2.5-7B-Instruct (**Apache-2.0**). Instruction-data à produire | Aucun poids ni code publié | 25-40 j GPU loué. La donnée d'instruction est le goulot | RUO | https://modella.ai ; audit local |
| F27 | **PathChat DX** | Non trouvé | Non trouvé | Voir F26 | Propriétaire | - | **FDA Breakthrough, 28 janvier 2025**. Non commercialisé | https://modella.ai |
| F28 | **Judith** : agent d'analyse d'images biomédicales | Non trouvé | Agent génératif | Hors périmètre produit | Propriétaire | Hors périmètre | RUO présumé | https://www.modella.ai/judith (non ouvert) |
| F29 | **TITAN** : embeddings de lame, zéro-coup, recherche, rapports | 0,704 de précision équilibrée sur TCGA-OT (46 classes), recherche 0,880 au rang 3 | CONCHv1.5 ; 335 645 lames MGB ; 182 000 comptes rendus ; 423 000 légendes synthétiques. Décodeur retiré des poids publics | Voir F07 | **CC-BY-NC-ND 4.0** | Fidèle impossible. Réduite : 40 j GPU | RUO | https://github.com/mahmoodlab/TITAN |
| F30 | **CONCH** : vision-langage de tuiles | - | ViT-B/16 + texte, 1,17 M de paires PubMed Central OA + internes | Aucune brique | **CC-BY-NC-ND 4.0** | - | RUO | https://huggingface.co/MahmoodLab/CONCH |
| F31 | **UNI** : encodeur de tuiles | Notre ABMIL+UNI : 0,9954 ± 0,0039 sur CAMELYON16 (interne) | ViT-L/16, 0,3 B, DINOv2, 100 402 lames | H-optimus-0, Virchow v1, Hibou-L, Midnight-12k | **CC-BY-NC-ND 4.0** | Remplacement : 3 j GPU | RUO | https://huggingface.co/MahmoodLab/UNI |
| F32 | **TriPath (3D)** : pronostic sur volumes 3D | Supérieur au 2D et à six pathologistes (résumé *Cell* 2024) | MIL sur patchs 3D ; prostate, OTLS et micro-CT | **Pas de donnée 3D de ganglion** | **CC-BY-NC-ND 4.0** | Hors périmètre (pas d'imagerie 3D en routine) | RUO | https://github.com/mahmoodlab/TriPath |

### 1.6 Owkin / Waiv / Bioptimus

| N° | Fonction | Apport | Technique | Briques ouvertes | Licence | Effort | Statut | URL |
|---|---|---|---|---|---|---|---|---|
| F33 | **MSIntuit CRC** : pré-dépistage MSI colorectal | « Validation à l'aveugle sur des centaines d'échantillons » (sans chiffre) | Non mentionnée | Voir F37, ABMIL | Propriétaire | 10 j GPU, données absentes | **CE-IVD le 1er septembre 2022** ; IVDR annoncé | https://www.owkin.com/newsfeed/two-first-in-class-ai-diagnostic-solutions-for-breast-cancer-and-colorectal-cancer-developed-by-owkin-are-approved-for-use-in-europe |
| F34 | **RlapsRisk BC** : risque de récidive, sein ER+/HER2- | *Nature Communications* 2025 : indice C 0,81 contre 0,76 ; 594 patientes en validation, 6 039 en développement (medRxiv) | Non trouvé | Voir F37 | Propriétaire | Pronostic hors périmètre | CE-IVD 2022 ; IVDR annoncé | Europe PMC, requête « RlapsRisk » |
| F35 | **Waiv** (ex Owkin Dx) : MSIntuit Suite, RlapsRisk BC, **BRCAura** | Non trouvé | Plateforme Destra. Consortium PortrAIt | - | Propriétaire | - | **Non lu** | https://techfundingnews.com/waiv-33m-ai-oncology-spinout/ |
| F36 | **K Navigator** : copilote agentique pour la recherche | « 20 fois » (éditeur, aucun protocole) | Accès « MOSAIC Window » : 60 patients | LLM local + RAG : l'esprit du copilote sourcé | Propriétaire | 7-10 j | Recherche, bêta. Pas un DM | https://www.owkin.com/newsfeed/owkin-launches-k-navigator-a-ground-breaking-agentic-co-pilot-to-speed-up-breakthroughs-in-biomedical-research-by-20x |
| F37 | **H-optimus-0** : encodeur 1,1 Md | Aucun chiffre indépendant sur le ganglion | ViT, 1 536-d, 224 px à 0,5 µm/px, plus de 500 000 lames | **Lui-même, Apache-2.0** | Apache-2.0, gated | 3 j d'extraction. **En cours (expérience B)** | Aucun | https://huggingface.co/bioptimus/H-optimus-0 |
| F38 | **H-optimus-1** | Voir note du 31 août | Plus d'un million de lames | - | **CC-BY-NC-ND 4.0, dérivés interdits** | - | - | `veille/2026-08-31-encodeurs.md` |
| F39 | **H0-mini** | Non vérifié | ViT-B/14, 85,7 M, distillé | - | **CC-BY-NC-ND 4.0** | - | - | https://huggingface.co/bioptimus/H0-mini |
| F40 | **Phikon-v2** (Owkin) | Non trouvé | ViT-L/16, 456 M d'images de 60 000 lames | - | **Licence non commerciale Owkin** | - | RUO | https://huggingface.co/owkin/phikon-v2 |

### 1.7 Primaa (concurrent direct, France)

| N° | Fonction | Apport | Technique | Briques ouvertes | Licence | Effort | Statut | URL |
|---|---|---|---|---|---|---|---|---|
| F41 | **Cleo Breast : carcinome invasif et in situ**, carte de chaleur | -14 % de temps (éditeur). 14 pathologistes dans la validation | Non trouvé (réseau convolutif d'après Sectra) | Voir F03 | Propriétaire | - | CE-IVDR (9 septembre 2025) | https://primaalab.com/solution/cleo-breast-ai-solution-to-detect-breast-cancer/ |
| F42 | **Mitoses** | -50 % de temps (éditeur) | Non trouvé | Détecteur + comptage | Propriétaire | 10 j GPU | CE-IVDR | idem |
| F43 | **Calcifications** | Non trouvé | Non trouvé | Segmentation légère | Propriétaire | 4 j | CE-IVDR | idem |
| F44 | **Métastases ganglionnaires, macrométastases** | -32 % de temps (éditeur) | Non trouvé | Voir F03 | Propriétaire | 0 (existe) | **CE (page produit)** | idem ; https://primaalab.com/news/cleo-breast-has-received-ce-marking-under-the-new-ivdr-regulation/ |
| F45 | **Micrométastases** | Non trouvé | Non trouvé | Voir F03 | Propriétaire | 0 | **Contradictoire. Voir 0.1.** CE-IVDR annoncé septembre 2026, non vérifié | https://primaalab.com/ |
| F46 | **Priorisation « first read » et mesure des dimensions tumorales** | Non trouvé | Non trouvé | Voir T1. Mesure en mm déjà dans le plan Pathos | Propriétaire | 5-10 j | CE | idem |
| F47 | Annoncé : TILs, atypie nucléaire, IHC. Cleo Skin CE-IVDR le 12 mars 2026 | Non trouvé | - | - | - | - | Skin : CE-IVDR | https://primaalab.com/news |

Intégrations de Primaa : PathAI AISight Dx (4 septembre 2025), PathPresenter (6 novembre 2025), Proscia (15 octobre 2025), d'après https://primaalab.com/news. Déploiements cités (Curie, AP-HP, Saint-Joseph) : https://anapath-mag.fr/primaa-marquage-ce/. Levée de 7 M€ le 29 octobre 2025 : résumé, non ouvert.

### 1.8 Tribun Health

| N° | Fonction | Apport | Technique | Briques | Licence | Effort | Statut | URL |
|---|---|---|---|---|---|---|---|---|
| F48 | **CaloPix** : IMS web | « Best in KLAS » 2022-2024 (éditeur). Plus de 30 hôpitaux | Navigateur, intégration LIS/scanner | Déjà couvert | Propriétaire | - | **CaloPix 6 : première version IVDR** (1er juillet 2026). FDA 510(k) 2025 | https://www.laboratorynetwork.com/doc/tribun-health-announces-calopix-its-first-ivdr-certified-version-for-routine-diagnostic-use-0001 ; https://www.tribun.health/calopix |
| F49 | **CaloPix Connect** : IA tierces sous gouvernance centralisée | Non trouvé | Architecture ouverte | Plan d'intégration | Propriétaire | - | Idem | idem |
| F50 | **EyeDo** | Résumé seulement (héritier de Keen Eye, usage pharma). **Non lu** | - | - | - | - | Non trouvé | https://www.newswire.com/news/owkin-and-tribun-health-launch-strategic-partnership-to-accelerate-22119830 (non ouvert) |

### 1.9 Aiforia, Techcyte

| N° | Fonction | Apport | Technique | Briques | Licence | Effort | Statut | URL |
|---|---|---|---|---|---|---|---|---|
| F51 | **Aiforia Lymph Node Metastasis** : H&E, sein, côlon, mélanome | « Environ 40 % de temps gagné » (éditeur, sans protocole) | Entraîné avec l'Université de Berne ; « milliers d'images annotées » | Voir F03 | Propriétaire | 0 | **CE-IVD IVDR, 5 septembre 2025** | https://www.aiforia.com/press-releases/aiforia-releases-a-new-ce-ivd-marked-clinical-ai-solution-for-lymph-node-metastasis-detection |
| F52 | **Techcyte Fusion AP** : plateforme SaaS | Non trouvé | - | - | Propriétaire | - | CE-IVDR (résumé) ; **RUO aux États-Unis** pour les algorithmes | https://natlawreview.com/press-releases/techcyte-integrates-aira-matrix-ai-fusion-ap-digital-pathology-platform |
| F53 | **AIRAQc** : flou, plis, tissu manquant, code-barres, audit CLIA | Non trouvé | Non trouvé | Voir T4 | Propriétaire | 3-5 j | RUO, 19 mai 2026 | idem |
| F54 | **AIRAProstate** | Non trouvé | - | - | Propriétaire | Hors périmètre | RUO | idem |
| F55 | Comptes rendus IA : dictée (Conflux), synoptique (elea) | Non trouvé | - | LLM local + gabarit synoptique | Propriétaire | Voir T5 | Résumé, non ouvert | https://www.captodayonline.com/techcyte-unveils-fusion-digital-pathology-platform/ (non ouvert) |

### 1.10 nuclei.io, SlideChat, InnoPath-Fr

| N° | Fonction | Apport | Technique | Briques ouvertes | Licence | Effort | Statut | URL |
|---|---|---|---|---|---|---|---|---|
| F56 | **nuclei.io** : apprentissage actif avec l'humain dans la boucle, annotation cellule par cellule | Deux études croisées (*Nature Biomedical Engineering*, avril 2025) : « amélioration considérable ». **Chiffres circulant (209 s → 79 s) lus sur un site tiers : non citables** | Python, OpenSlide, Qt, StarDist ; précalcul GPU | **Le dépôt, MIT.** StarDist non vérifié | **MIT** | 10-15 j | Recherche | https://github.com/huangzhii/nuclei.io |
| F57 | **SlideChat** : assistant sur lame entière | VQA 74,12 % ; METEOR 0,106 à 0,214 ; **protocole non lu**. *Nature Cancer* 2026 | CONCH + encodeur de lame + projecteur + LLM (InternLM2-7B ou Qwen2.5-7B). 8 A100 ; inférence RTX 4090 sous 20 480 patchs | Le code : **Apache-2.0** (LICENSE lu). Remplacer CONCH par H-optimus-0 | Code Apache-2.0. **CONCH CC-BY-NC-ND ; licence de SlideInstruction non lue** | 30-45 j GPU | RUO | https://github.com/uni-medical/SlideChat |
| F58a | **InnoPath-Fr, axe 1 : IA souveraine** de détection | Aucun résultat publié | Non trouvé | - | - | - | Aucun | Résumés seulement : 17 M€ France 2030, Enovacom, IIAS, AFAQAP, thinkfab, ZENIDOC. **Aucune page primaire lue** |
| F58b | **Axe 2 : comptes rendus structurés** | Aucun | - | Voir T5 | - | - | - | idem |
| F58c | **Axe 3 : cloud de stockage** | Aucun | - | - | - | - | - | idem |
| F58d | **Axe 4 : portail et formation** | Aucun | - | - | - | - | - | idem. Présentation le 19 juin 2026 à VivaTech par la ministre de la Santé (résumé) |

### 1.11 Publications et fonctions transversales, 2025-2026

| N° | Thème / fonction | Apport mesuré | Technique publiée | Briques ouvertes | Licence | Effort | Statut | URL |
|---|---|---|---|---|---|---|---|---|
| T1 | **Triage / priorisation** | *Applied Ergonomics*, février 2026 : trois moments d'exposition à l'IA ; le mode « triage » donne moins de charge et plus de performance, mais des inquiétudes de confiance. **n non indiqué** | Non détaillée | Classifieur + file triée | Voir F10 : brevet Paige | 5-8 j, **après avis juridique** | - | Europe PMC EXT_ID:41138508 |
| T2 | **Cellules tumorales isolées** | *Modern Pathology* 2025 : Visiopharm contre DeepPath LYDIA, **455 patients, 1 012 lames négatives**, six cancers ; LYDIA légèrement supérieur sur micro et CTI. Valeurs absentes de l'abstract | Non lue | Même pipeline MIL. Pas de vérité terrain reproductible sous 0,2 mm | Propriétaires | Possible, sans conséquence thérapeutique | - | Europe PMC EXT_ID:41072884 |
| T3 | **Cartes de chaleur et explicabilité** | PLOS Digital Health, avril 2025 : CAMELYON16, ViT AUROC 96,3 ± 0,1 ; ViT-Shapley le plus concis, ~1,5 s par patch | Insertion/suppression + lecture par pathologistes | Perturbation d'entrée sur l'ABMIL | Non vérifié | 5-8 j CPU | - | https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000792 |
| T4 | **Contrôle qualité** (flou, plis, bulles, tissu manquant) | **GrandQC** (*Nat Commun* 2024) : Dice 0,957 tissu ; 19 services. **HistoQC** : plus de 95 % des 450 lames TCGA exploitables | GrandQC : UNet++ EfficientNet-B0 | **HistoQC : BSD-3-Clause-Clear** (résumé). Segmentation maison à entraîner | **GrandQC : CC BY-NC-SA 4.0** | 4-6 j CPU ; segmentation 10 j GPU | - | https://www.nature.com/articles/s41467-024-54769-y ; https://github.com/choosehappy/HistoQC |
| T5 | **Comptes rendus structurés et codage** | *J Pathol Inform* 2025 : **111 comptes rendus de sein, 51 variables**. GPT-4o 96,1 %, Llama 3.1 405B 94,7 %, humain 95,4 %, Llama 3.1 70B 91,6 % | Extraction par LLM ; JSON puis SNOMED CT | **Qwen2.5-7B-Instruct (Apache-2.0).** **Aucune publication ADICAP + LLM trouvée** | Non trouvé | 6-10 j. ADICAP demande le thésaurus | - | Europe PMC EXT_ID:41340635 |
| T6 | **Génération de compte rendu depuis la lame** | **HistoGPT** (*Nat Commun* 2025) : dermatopathologie, 6 000 paires, 12 000 lames. **ANTONI-α / HISTAI-Instruct** (arXiv 2512.17326) : 24 259 lames, 1,1 M de paires | Attention croisée vision-LLM | Code HistoGPT Apache-2.0. **Poids : licence non précisée** | Voir F07, F29 | 30-40 j GPU | RUO | https://github.com/marrlab/HistoGPT ; https://arxiv.org/abs/2512.17326 |
| T7 | **Recherche de cas similaires** | TCGA, 23 organes, F1 au rang 5 : Yottixel-UNI 42 % ± 14 (arXiv 2409.04631). **Notre FAISS patch : 97,9 %, protocoles non comparables** | Indexation de mosaïque + embeddings | FAISS (existant), SISH | Papier CC BY 4.0 | 3-5 j (patch → lame) | - | https://arxiv.org/abs/2409.04631 |
| T8 | **Pré-remplissage de la RCP** | **Aucun produit trouvé.** Littérature : 31 études, 3 845 cas, concordance 70-90 % (résumé, non lu) | Extraction depuis comptes rendus | LLM local + gabarit RCP | - | 4-6 j (après T5) | - | https://pmc.ncbi.nlm.nih.gov/articles/PMC12719209/ (non ouvert) |
| T9 | **Extemporané / coupes congelées** | **CRISP** (arXiv 2510.04861) : plus de 100 000 coupes congelées, 8 centres ; validation prospective 2 000 patients ; micrométastases 87,5 %. **Protocole et licence non lus** | Modèle de fondation peropératoire | Voir F37 | Non précisée | 40+ j GPU | RUO | https://arxiv.org/abs/2510.04861 |
| T10 | **Suivi des délais** | **Aucun produit dédié.** Étude espagnole : 10,58 j contre 6,86 j (résumé, non ouvert) | Horodatage + tableau de bord | Journal d'audit existant | - | 3-5 j | - | https://proscia.com/concentriq-digital-pathology-platform |
| T11 | **Télé-expertise** | CaloPix, AISight Dx. Pas de chiffre | IMS web | Visionneuse + format PATH-SEIN | - | 8-12 j | Voir F19, F48 | https://www.tribun.health/calopix |

**Aucune brique ouverte** pour : l'étape vision-langage de CONCH (1,17 M de paires non redistribuables), le décodeur de TITAN (retiré), PathChat (aucun poids), la donnée d'instruction de PathChat, AIM-MASH, MSIntuit/RlapsRisk (propriétaires).

## 2. Les 10 fonctions classées par valeur / effort

Classement de jugement, non mesuré, appuyé sur la hiérarchie clinique du projet (taille > score, second regard, pas de pN) et sur des estimations d'effort.

1. **T4, contrôle qualité avant ouverture** (4-6 j, CPU). « Image inexploitable, rescan » est une fonction, pas un échec. HistoQC (BSD, à confirmer) + mesures maison.
2. **F46, tri des régions par taille et catégorie en mm** (5-10 j). Résout la hiérarchie macro/micro/CTI.
3. **T5, pré-remplissage du compte rendu structuré** (6-10 j). Qwen2.5-7B Apache-2.0 local. Jamais de pN.
4. **T10, suivi des délais par lame** (3-5 j). Aucun brevet connu.
5. **T7, recherche de cas similaires au niveau lame** (3-5 j). FAISS existe au niveau patch.
6. **F13, seconde lecture après signature** (8-12 j). Hors du chemin critique.
7. **T3, cartes de chaleur plus fiables** (5-8 j).
8. **T8, pré-remplissage RCP** (4-6 j, après T5). Aucun acteur trouvé.
9. **T11, télé-expertise au format PATH-SEIN** (8-12 j).
10. **F56, apprentissage actif de type nuclei.io** (10-15 j). Dépôt MIT.

Hors classement, volontairement : priorisation de file (F10, T1 : brevet Paige) ; génération de rapport depuis la lame (T6 : GPU, données, dispositif médical) ; extemporané (T9 : pas d'indication de principe en France pour le ganglion sentinelle).

## 3. Fonctions qu'aucun acteur ne couvre dans les sources lues

« Non trouvé » ne veut pas dire « n'existe pas ».

- Copilote LLM **sourcé, avec citation ou silence**, sur le journal local et les référentiels. PathChat ne cite rien. K Navigator est un outil de recherche.
- **Pré-remplissage de la RCP** à partir de la lame et du compte rendu (T8).
- **Codage ADICAP assisté** : aucune publication ni produit (T5).
- **Suivi des délais** de bout en bout lié à l'IA (T10).
- Affichage de l'IA **conditionné à la signature du premier diagnostic, journalisé**.
- Mesure continue du **désapprentissage et du biais d'automatisation**.
- Benchmark de détection du ganglion **sur lames HES françaises** à protocole publié.
- Catégorisation explicite **CTI / micro / macro avec refus de proposer un pN**.

## 4. Où une licence non commerciale bloque la reconstruction fidèle

| Ce qui bloque | Licence lue | Ce qu'on peut faire à la place |
|---|---|---|
| **UNI, CONCH, TITAN, TriPath, TRIDENT** | CC-BY-NC-ND 4.0 | H-optimus-0 (Apache-2.0), Virchow v1 (Apache-2.0, à confirmer), Hibou-L (Apache-2.0, gated), Midnight-12k (MIT). Recette DINOv2 publique, store Zarr existant |
| **Virchow2, PRISM, H-optimus-1, H0-mini, Phikon-v2** | NC-ND ou licence Owkin | Même substitution. PRISM : Perceiver + Virchow v1 + LLM Apache, paires lame-compte rendu à constituer |
| **Prov-GigaPath** | Apache-2.0 mais usage déployé « out of scope » | Ne pas utiliser en produit |
| **CLAM, TransMIL** | GPLv3, « non-commercial academic » | ABMIL de 361 346 paramètres déjà écrit. Réimplémentation depuis les papiers |
| **GrandQC** | CC BY-NC-SA 4.0 ; masques non commerciaux | Mêmes architectures entraînées sur nos lames. HistoQC pour le classique |
| **PathChat, SlideChat (CONCH dedans)** | Aucun poids ; CONCH NC-ND | Recette LLaVA 1.5 avec encodeur permissif et Qwen2.5-7B. Données : HISTAI-Instruct (licence à lire) ou PubMed Central OA filtré. Évaluation type PathQABench |
| **Quilt-1M** | CC-BY-NC + DUA, clinique interdit | Évaluation seulement |
| **Priorisation de lames, brevet Paige** | Brevet actif | Avis juridique. Une file triée par catégorie de taille mesurée et non par score est une piste, à faire valider |

## 5. Ce qui n'a pas pu être vérifié

- **Annonce Primaa micrométastases** : date (8 ou 10 septembre 2026), absente de l'archive, article introuvable.
- **PDF K241232 FDA** (Ibex Prostate Detect) : illisible.
- **NCBI Bookshelf Paige Prostate** : captcha. **PubMed** : page de cookies, contourné via Europe PMC (abstracts seulement). **PMC12820412** : captcha.
- **Nature Biomedical Engineering (nuclei.io), Nature Cancer (SlideChat)** : authentification. Chiffres nuclei.io **non citables**.
- **Chiffres Paige De Novo** (7,3 %, -70 %, -24 %, 16 pathologistes) : résumé seulement.
- **Tempus/Paige** : page bloquée (429). **Waiv** : CE/FDA non lus. **EyeDo** : résumé seulement.
- **InnoPath-Fr** : aucune source primaire.
- **Licences non lues sur fichier brut** : Virchow v1, Hibou-L, Midnight-12k, HistoQC, GrandQC, torchmil, StarDist, CTransPath, BioGPT, SISH, ANTONI-α.
- **Gains de temps d'éditeurs** sans protocole : Paige, Primaa, Aiforia, Ibex.
- **Brevets** en vigueur de Paige ou d'Ibex : nombre non trouvé. Aucune FTO.
- **Aucune réimplémentation testée** : les efforts sont des jugements. H-optimus-0 : extraction en cours (expérience B).
- Claims « ITC détectés à moins de 40 % » et « Pathology Explorer 23,7 % de mieux » : **non vérifiés, à ne pas citer**.

## 6. Recommandation

Une seule, bornée par ce qui a été lu : **vérifier la date et le contenu de l'annonce Primaa sur les micrométastases (section 0.1)** avant de la citer publiquement. Une mauvaise date ou une confusion macro/micro serait la quatrième affirmation fabriquée du projet.
