# Veille technique — Intégration Pathos Pro aux écosystèmes Hamamatsu, Roche Ventana, Philips
## 14 septembre 2026 — Requête distincte, hors cycle de veille concurrentielle habituel

Cette note répond à une question technique posée par Hakim Djaalal, distincte du suivi concurrentiel
périodique (dernière note générale : `veille/2026-08-26.md`, qui traite d'un sujet différent —
faisabilité d'évaluation CTI sur CAMELYON17). Aucune note antérieure dans `veille/` ne traite
l'intégration aux scanners de laboratoire ; c'est un premier état des lieux, pas un suivi.

Sources primaires uniquement : sites officiels des fabricants, documentation OpenSlide, dépôts
GitHub/GitLab officiels des bibliothèques citées. Chaque affirmation porte sa source.

---

## Conclusion en trois lignes

**Hamamatsu** : la voie la plus simple et gratuite existe déjà dans Pathos Pro — OpenSlide lit le
NDPI nativement (bibliothèque libre, `pip install openslide-bin openslide-python`, déjà en place
dans `pathos/lame.py`). Ce qui exige un accord commercial : NDP.serve3 (serveur web propriétaire,
vendu par niveaux) et NDP.toolkit (accès développeur non documenté publiquement, sur contact
commercial).

**Roche Ventana** : voie la plus simple — OpenSlide lit BIF/TIF nativement (backend `ventana`), et
les scanners DP 200 / DP 600 exportent aussi en DICOM en sortie standard, lisible par `wsidicom`
sans dépendre d'OpenSlide. Ce qui exige un accord commercial : toute intégration algorithmique
*dans* navify Digital Pathology / uPath passe par le programme de partenariat « Open Environment »
(formulaire de candidature, conditions commerciales non publiées).

**Philips** : voie la plus simple — demander au laboratoire l'export DICOM depuis IntelliSite
(IMS), qui convertit l'iSyntax natif en DICOM JPEG2000 sans perte ; lecture ensuite via `wsidicom`.
Le format Philips TIFF est lu nativement par OpenSlide mais n'est probablement pas le format de
sortie clinique par défaut du scanner Ultra Fast Scanner. Ce qui exige un accord commercial ou au
minimum une inscription : le SDK propriétaire iSyntax (Open Pathology Portal), fermé, dont les
conditions précises de licence n'ont pas pu être vérifiées aujourd'hui (portail inaccessible, cf.
section « non vérifié »).

---

## 1. Hamamatsu NanoZoomer

**Format natif : NDPI.** OpenSlide le lit nativement — backend `hamamatsu`, décrit comme
« Multi-file JPEG/NGR with proprietary metadata and index file formats », confirmé sur
[openslide.org/formats/](https://openslide.org/formats/) (consulté le 14/09/2026). La page précise
explicitement que ce support « is not endorsed by their respective vendors and may be incomplete » —
Hamamatsu ne garantit pas la lecture par OpenSlide.

**API/SDK officiel.** Pas de « NDP.serve API » gratuite trouvée. Ce qui existe, confirmé sur la page
officielle [nanozoomer.hamamatsu.com/eu/en/why-nanozoomer/connect.html](https://nanozoomer.hamamatsu.com/eu/en/why-nanozoomer/connect.html)
(consultée le 14/09/2026) : « NZConnect Serve Basic Web slide server software » pour lier le LIS à
la distribution des lames, et « NDP.toolkit », décrit comme « image processing software that can
split an image file with a lot of information into general format images ». Le PDF officiel
[SBIS0109E_NDPserve3.pdf](https://www.hamamatsu.com/content/dam/hamamatsu-photonics/sites/documents/99_SALES_LIBRARY/sys/SBIS0109E_NDPserve3.pdf)
existe et est public, mais son contenu n'a pas pu être extrait aujourd'hui (PDF rendu comme flux
d'objets non décodable par l'outil disponible) — sa page produit confirme cependant que
« NDP.serve3 » se choisit « from 3 levels to fit your application and budget », ce qui indique un
produit **payant et à plusieurs niveaux**, pas une API ouverte gratuite. Aucune documentation
publique de licence ou de tarif pour NDP.toolkit n'a été trouvée : **non documenté publiquement**,
contact commercial requis d'après le texte de la page.

**Export DICOM.** La même page officielle indique : « Image file output from NanoZoomer is
transformed to DICOM format dcm and stored in picture archiving and communication system (PACS) ».
Confirmé comme capacité, mais les modalités exactes (conversion native embarquée ou logiciel tiers)
n'ont pas été détaillées dans ce que j'ai pu lire — **à vérifier**.

**Implication pour Pathos Pro** : rien à construire. Le NDPI est déjà couvert par
`EXTENSIONS_LAME` dans `pathos/lame.py` et lu via `openslide.OpenSlide`.

---

## 2. Roche Ventana (DP 200 / DP 600, uPath, navify)

**Format natif : BIF (BioImagene Image File), un dialecte BigTIFF.** Confirmé public : Roche publie
sa spécification, [Roche-Digital-Pathology-BIF-Whitepaper.pdf](https://diagnostics.roche.com/content/dam/diagnostics/Blueprint/en/pdf/rmd/Roche-Digital-Pathology-BIF-Whitepaper.pdf)
(v1.0, 2020, référencé depuis la page produit). OpenSlide lit BIF/TIF nativement — backend
`ventana`, « Single-file pyramidal tiled BigTIFF, with non-standard metadata and overlaps »
([openslide.org/formats/](https://openslide.org/formats/)), avec la même réserve : support non
garanti par le fabricant.

**Sortie native des scanners, confirmée sur la page produit officielle**
[diagnostics.roche.com/.../ventana-dp-200-ins-6320.html](https://diagnostics.roche.com/us/en/products/instruments/ventana-dp-200-ins-6320.html)
(consultée le 14/09/2026) : « Output file formats include BIF, TIF, and DICOM » — « The VENTANA
DP 200 slide scanner is DICOM (Digital Imaging and Communications in Medicine) compatible. The
scanner provides a standardized output file format for interoperability with PACS servers. » Rien
n'indique qu'un module supplémentaire soit requis pour cette sortie DICOM ; elle apparaît comme
une capacité native du scanner.

**API/SDK pour recevoir les lames dans le système tiers, via navify/uPath.** Page officielle
[Roche Digital Pathology Open Environment](https://diagnostics.roche.com/us/en/products/product-category/lab-type/pathology-lab/digital-pathology/open-environment.html)
(consultée le 14/09/2026) : « The Open Environment allows for the secure exchange and flow of data
so that pathologists can access advanced algorithms from third parties » et « Submit the form to
learn more about becoming a Roche Open Environment algorithm partner. » C'est donc un
**programme de partenariat sur candidature**, pas une API ouverte en libre accès. Les conditions
commerciales (gratuit ou payant) ne sont **pas publiées** sur cette page.

**Implication pour Pathos Pro** : lire un export BIF/TIF ou DICOM posé sur un partage réseau est
réaliste et sans accord commercial. S'intégrer *dans* l'écran de navify/uPath pour y apparaître
comme un algorithme tiers activable par le pathologiste, en revanche, suppose de devenir partenaire
« Open Environment » — accord commercial nécessaire.

---

## 3. Philips (IntelliSite, iSyntax, IMS)

**Formats natifs : iSyntax (format principal du Philips Ultra Fast Scanner / IntelliSite) et un
TIFF Philips distinct.** OpenSlide lit le TIFF Philips nativement — backend `philips`, « Single-file
pyramidal tiled TIFF or BigTIFF with non-standard metadata »
([openslide.org/formats/](https://openslide.org/formats/)). **iSyntax n'apparaît pas dans la liste
des formats OpenSlide** — confirmé par l'absence de mention sur cette même page, et confirmé
indépendamment par l'article évalué par les pairs sur OpenPhi (voir plus bas) : « since iSyntax and
the SDK are proprietary and closed source, they have thus far not been incorporated into libraries
such as OpenSlide » ([Bueno & Deniz, *Bioinformatics*, DOI 10.1093/bioinformatics/btab578](https://academic.oup.com/bioinformatics/advance-article/doi/10.1093/bioinformatics/btab578/6343446),
consulté le 14/09/2026). **À vérifier** : je n'ai pas confirmé si le TIFF Philips lu par OpenSlide
correspond à une sortie clinique réelle des scanners IntelliSite en usage en France, ou à un format
secondaire/historique.

**Voies d'accès à iSyntax :**
- **SDK propriétaire Philips.** Page officielle [philips.co.uk/healthcare/technology/open-platform](https://www.philips.co.uk/healthcare/technology/open-platform)
  (consultée le 14/09/2026) : « PIPS enables iSyntax files and with the Software Development Kit
  (SDK) third-party companies can use this for AI capabilities. » Le SDK est distribué via
  **openpathology.philips.com** — **portail inaccessible aujourd'hui** (erreur serveur HTTP 522 au
  moment de la consultation), donc je n'ai pas pu vérifier directement les conditions d'inscription
  ni de tarif. Selon un article de presse spécialisée non primaire ([tissuepathology.com, août 2019](https://tissuepathology.com/2019/08/14/philips-pathology-sdk-now-available-to-software-developers/)),
  le SDK aurait été rendu disponible aux développeurs tiers dès 2019 — **à confirmer sur la source
  primaire**, non revérifiable aujourd'hui.
- **OpenPhi**, bibliothèque Python indépendante, **licence MIT confirmée** sur le dépôt officiel
  [gitlab.com/BioimageInformaticsGroup/openphi](https://gitlab.com/BioimageInformaticsGroup/openphi).
  Mais elle **n'est pas une alternative libre autosuffisante** : l'article qui la décrit précise
  qu'elle s'appuie sur le SDK Philips propriétaire installé séparément (« The Philips Software
  Development Kit is required and available at: https://www.openpathology.philips.com »). Donc
  OpenPhi ne contourne pas la dépendance au SDK fermé, elle en simplifie l'usage en Python.
  Activité récente du dépôt non confirmée aujourd'hui (dernier commit non trouvé dans ce qui a été
  récupéré).
- **Conversion en DICOM**, voie retenue en conclusion : confirmée sur
  [usa.philips.com/healthcare/article/dicom-in-digital-pathology](https://www.usa.philips.com/healthcare/article/dicom-in-digital-pathology)
  (consultée le 14/09/2026) : « Philips enables a DICOM export that converts its iSyntax format to
  a lossless, DICOM-compliant JPEG2000 file » et « Philips contributed to Supplements 145 and 122
  for WSI. » Une restriction est mentionnée ailleurs sur le site : « Only with Pathology Scanner SGi
  series. For Research Use Only in the United States and some other countries » — **à vérifier**
  lequel des modèles de scanner Philips présents dans les laboratoires français est concerné, la
  restriction ne semble pas s'appliquer sans distinction à toute la gamme IntelliSite.

**API pour intégration d'algorithmes tiers.** Confirmé, source officielle (communiqué de presse
Philips, partenariat avec Ibex Medical Analytics) : « Philips IntelliSite Pathology Solution
provides an end-to-end digital solution capable of securely leveraging cloud-based services to
allow integration of advanced third-party AI-driven diagnostic applications »
([usa.philips.com, communiqué du 8 avril 2021](https://www.usa.philips.com/a-w/about/news/archive/standard/news/press/2021/20210408-philips-and-ibex-medical-analytics-team-to-accelerate-adoption-of-ai-powered-digital-pathology.html)).
Mais ceci décrit un **partenariat négocié** (Ibex), pas un programme d'inscription ouvert et gratuit
documenté publiquement pour n'importe quel tiers. **Non documenté publiquement** au-delà de cette
annonce de partenariat.

**Implication pour Pathos Pro** : demander au laboratoire un export DICOM depuis l'IMS est la voie
la plus réaliste sans négociation commerciale — à condition que le modèle de scanner installé
supporte cet export (à vérifier au cas par cas). Lire l'iSyntax directement exigerait le SDK
propriétaire, dont l'accès n'a pas pu être vérifié aujourd'hui.

---

## 4. Le standard neutre — DICOM WSI (Supplement 145)

**Supplement 145**, « Whole Slide Microscopic Image IOD and SOP Classes », référencé sur la page
officielle NEMA [dicom.nema.org/dicom/dicomwsi/](https://dicom.nema.org/dicom/dicomwsi/).

**Qui exporte en DICOM WSI parmi les trois**, d'après les sources consultées aujourd'hui :
- **Roche Ventana DP 200 / DP 600** : DICOM listé comme format de sortie natif, confirmé sur la
  page produit officielle (section 2 ci-dessus).
- **Philips** : export DICOM disponible via conversion depuis iSyntax, confirmé sur la page
  officielle « DICOM in digital pathology » (section 3), avec la restriction de modèle de scanner
  non éclaircie.
- **Hamamatsu** : conversion vers DICOM mentionnée sur la page officielle NanoZoomer (section 1),
  modalités précises non détaillées dans ce qui a pu être lu aujourd'hui.

**Bibliothèques Python libres pour lire le DICOM WSI :**
- **wsidicom** — « Python package for reading DICOM WSI file sets », licence **Apache-2.0**,
  dépôt officiel [github.com/imi-bigpicture/wsidicom](https://github.com/imi-bigpicture/wsidicom),
  disponible sur PyPI (`pip install wsidicom`).
- **highdicom** — bibliothèque de plus haut niveau pour DICOM en général (pas WSI-only), licence
  **MIT**, dépôt officiel [github.com/ImagingDataCommons/highdicom](https://github.com/ImagingDataCommons/highdicom),
  disponible sur PyPI (`pip install highdicom`).
- **wsidicomizer**, du même auteur que wsidicom, convertit les formats OpenSlide *vers* DICOM WSI —
  pertinent si Pathos Pro voulait un jour produire du DICOM plutôt que le lire ; licence à
  reconfirmer avant usage (non revérifiée en primaire aujourd'hui, cf. section suivante).

**Implication pour Pathos Pro** : si un laboratoire fournit un export DICOM WSI (Ventana confirmé,
Philips et Hamamatsu probables sous conditions à vérifier), `wsidicom` (Apache-2.0, dépendance
légère : pydicom, numpy, Pillow) est la bibliothèque la plus directement adaptée à ajouter comme
une troisième source à côté de `LameNative` (OpenSlide) et `DossierTuiles` dans `pathos/lame.py` —
mais ceci est une observation technique, pas une recommandation de développement immédiat.

---

## 5. Protocoles d'échange avec un SGL/LIS

Confirmé par la documentation IHE (profil **Digital Pathology Image Acquisition — DPIA**), citée sur
[wiki.ihe.net/index.php?title=Digital_Pathology_Workflow_-_Image_Acquisition](https://wiki.ihe.net/index.php?title=Digital_Pathology_Workflow_-_Image_Acquisition) :
le flux normalisé combine des messages **HL7 V2** (ordre du LIS vers le scanner, métadonnées
patient/spécimen/lame) et des transactions **DICOM DIMSE C-STORE** pour l'envoi des images vers
l'archive. C'est l'architecture cible d'un écosystème intégré (LIS ↔ scanner ↔ PACS ↔ visionneuse).

**Ce qui est réaliste pour Pathos Pro, logiciel local, sans accord commercial avec aucun des trois
fabricants** : ni l'intégration HL7 (nécessite un moteur d'interface et un accord avec l'éditeur du
LIS), ni l'intégration DICOM DIMSE en tant que nœud PACS actif (nécessite d'être déclaré comme
destinataire C-STORE dans la configuration du scanner/PACS, généralement sous accord). La voie
réaliste, déjà celle implémentée dans `pathos/lame.py` pour les dossiers de tuiles, est la
**lecture de fichiers déjà exportés sur un partage réseau surveillé** (« watch folder ») — lames
natives (NDPI, BIF/TIF, TIFF Philips) ou export DICOM WSI déposés par le laboratoire lui-même, sans
que Pathos Pro n'ait besoin d'un rôle actif dans le flux HL7/DICOM. C'est une déduction
architecturale à partir des standards cités, pas une pratique documentée spécifiquement pour Pathos
Pro par l'un des trois fabricants.

---

## Tableau récapitulatif

| Fabricant | Format natif | OpenSlide | SDK/API officiel | Gratuit ? | DICOM WSI |
|---|---|---|---|---|---|
| Hamamatsu | NDPI | **Oui**, backend `hamamatsu` (non garanti par le fabricant) | NDP.toolkit (dev), NDP.serve3 (serveur web) | NDP.serve3 confirmé **payant, par niveaux** ; NDP.toolkit non documenté publiquement | Conversion mentionnée, modalités non détaillées — à vérifier |
| Roche Ventana | BIF (BigTIFF), TIF | **Oui**, backend `ventana` (non garanti par le fabricant) | Roche Digital Pathology Open Environment (intégration dans navify/uPath) | Partenariat sur candidature, conditions commerciales **non publiées** | **Oui**, natif au DP 200/DP 600, confirmé sur page produit |
| Philips | iSyntax (principal), TIFF Philips (secondaire) | TIFF Philips **oui** (backend `philips`, non garanti) ; **iSyntax non** | Pathology SDK via Open Pathology Portal (propriétaire, fermé) ; OpenPhi (MIT) mais dépend du SDK fermé | Portail inaccessible aujourd'hui, conditions **non vérifiées** ; article secondaire de 2019 évoque une ouverture aux développeurs, non confirmé en primaire | **Oui**, export iSyntax→DICOM JPEG2000 sans perte confirmé, restriction de modèle de scanner à clarifier |

---

## Chiffres nouveaux

Aucun chiffre de performance, d'effectif ou de protocole clinique n'entre dans le périmètre de
cette note technique — elle porte sur des formats de fichiers et des conditions d'accès, pas sur
des résultats mesurés. Rien à consigner dans cette section aujourd'hui.

---

## Ce que je n'ai pas pu vérifier

- Le contenu exact et le prix des trois niveaux de NDP.serve3 (le PDF officiel `SBIS0109E_NDPserve3.pdf`
  n'a pas pu être décodé par l'outil disponible aujourd'hui).
- Les conditions précises de licence, d'inscription et de tarif du SDK Philips iSyntax : le portail
  **openpathology.philips.com a renvoyé une erreur serveur (HTTP 522)** au moment de la consultation.
  Tout ce qui est rapporté ici sur ce SDK provient de pages Philips tierces (open-platform,
  DICOM-in-digital-pathology) ou d'un article de presse spécialisée de 2019, pas du portail
  lui-même.
- Si le TIFF lu nativement par OpenSlide pour Hamamatsu et Philips correspond à une sortie clinique
  réellement produite par les modèles de scanner en service dans les laboratoires français
  aujourd'hui, ou à un format historique/secondaire.
- Les modalités exactes (conversion embarquée au scanner ou logiciel tiers séparé) de l'export
  DICOM chez Hamamatsu.
- Le périmètre exact de la restriction « Only with Pathology Scanner SGi series. For Research Use
  Only in the United States and some other countries » lue sur une page Philips, et si elle
  s'applique à l'export DICOM en général ou à une fonctionnalité plus étroite.
- L'état d'activité du dépôt OpenPhi (dernier commit non retrouvé) et donc sa fiabilité comme
  dépendance à long terme.
- Si Roche facture l'accès au programme « Open Environment » ou si le partenariat est gratuit une
  fois accepté — la page officielle ne le précise pas.
- La licence exacte de `wsidicomizer` (non revérifiée en primaire aujourd'hui, seulement mentionnée
  par association avec `wsidicom`).

---

## Recommandation

**Une seule, et elle ne porte pas sur une décision produit** : avant toute évaluation plus poussée
de la voie DICOM, retenter l'accès à `openpathology.philips.com` (l'erreur 522 rencontrée aujourd'hui
est probablement transitoire) pour lire directement les conditions de licence du SDK iSyntax et la
restriction « SGi series / Research Use Only », plutôt que de s'appuyer sur les pages tierces citées
ici. C'est le point le plus incertain de cette note et celui qui conditionne le plus la faisabilité
réelle d'une lecture Philips sans accord commercial.

---

## 15 septembre 2026 — Suite donnée : les cinq points corrigés dans le logiciel

Audit technologique complémentaire dans `veille/2026-09-14-lecture-lames-technos.md`
(OpenSlide 4.0.1 du 8 juin 2026, pyisyntax 0.1.7 du 13 septembre 2026, wsidicom 0.35.0,
watchdog, tailles réelles des lames de test). Ce qui a été fait, vérifié sur le serveur réel
(16 constats Playwright, 5 tests unitaires de lecture) :

1. **Lecteur DICOM WSI.** Une série DICOM (un dossier de fichiers `.dcm`, un par niveau de
   pyramide) est reconnue comme UNE lame, nommée par son dossier, ouverte par OpenSlide sur
   son premier fichier (`pathos/lame.py`, `fichiers_dicom`, `est_lame`). La découverte des cas
   (`pathos/cas.py`) ne la confond plus avec un dossier de tuiles ni avec un cas à plusieurs
   prélèvements. Vérifié sur la conversion wsidicomizer de `lame_native.tif` : format
   `dicom`, 4 096 × 3 072 px, 4 niveaux, 0,243 µm/px, facteur de lecture 4. Les champs
   d'identité DICOM (PatientName, PatientID, AccessionNumber, StudyDate, ContainerIdentifier,
   SpecimenIdentifier...) sont ajoutés aux métadonnées sensibles signalées, en ignorant les
   valeurs vides ou « Unknown » d'un export anonymisé.

2. **Philips iSyntax.** `pyisyntax` 0.1.7 (MIT, roue `win_amd64`, sans SDK Philips) enveloppe
   `libisyntax` (BSD, rétro-ingénierie). Classe `LameISyntax` : dimensions, niveaux, échelle
   depuis `mpp_x`, lecture de région dans la convention du niveau 0, vignette, étiquette et
   macro, code-barres comme métadonnée sensible. **Non validé sur une vraie lame iSyntax** :
   aucune lame publique de ce format n'est connue ; le code est écrit contre l'API du paquet
   et l'import est vérifié, rien de plus. Sans le paquet, le message d'erreur renvoie à la
   conversion DICOM par le logiciel du fabricant.

3. **Lames publiques par fabricant.** Téléchargées dans `lames_fabricants/` (hors dépôt,
   README avec tailles HTTP et licences des `index.yaml`) : Aperio CMU-1-Small-Region.svs
   (1,9 Mo, CC0), Hamamatsu CMU-1.ndpi (198 Mo, CC0), Ventana-1.bif (227 Mo, CC0, DP 200,
   trichrome hépatique), Philips-4.tiff (291 Mo, CC0, ganglion CAMELYON17), MIRAX
   CMU-1-Saved-1_16.zip (3,8 Mo, CC0), DICOM JP2K-33003-1.zip (65 Mo, distributable).
   Test `tests/test_lecture_formats.py` : ouverture, format détecté, échelle plausible,
   facteur de lecture, lecture d'une tuile au grossissement d'entraînement, vignette. Un
   fichier de taille différente de celle publiée est sauté, jamais ouvert.

4. **Dossier surveillé.** `pathos/surveillance.py` : watchdog (événements Windows natifs),
   repli par balayage. Une lame est déclarée prête après 30 s sans changement de taille ;
   une série DICOM est suivie par son dossier. Champ « Dossier surveillé » du profil
   (refusé s'il n'existe pas), remplace le dossier de lancement sans relancer le serveur.
   Endpoint `/api/surveillance`, carte « Arrivée des lames » dans Réglages, sondage client
   toutes les 30 s, note verte au-dessus de la liste de travail. Vérifié : deux lames
   déposées pendant la session (un .svs, une série DICOM) apparaissent dans la liste sans
   rechargement, après le délai. Rien n'est analysé automatiquement.

5. **Limite déclarée.** Cinquième entrée de `/api/limites`, portée « lecture » : lecteurs
   issus de rétro-ingénierie, non garantis par les fabricants ; iSyntax hors OpenSlide ;
   écart colorimétrique non détecté ; aucun lecteur validé sur les lames d'un laboratoire
   partenaire. Affichée dans le panneau « Limites déclarées » de chaque lame.

Toujours non couvert : API de scanner (aucune gratuite chez Hamamatsu, Roche, Philips),
Olympus VSI (lu par `slideio` seulement), portail `openpathology.philips.com` injoignable
deux jours de suite, validation sur des lames réelles françaises. CVE-2026-48977 (lecture
Ventana BIF) corrigée avant la version installée (openslide-bin 4.0.1.2, libopenslide 4.0.1).

### Constats du test de lecture sur les lames publiques (15 septembre 2026, nuit)

- **Roche Ventana : lecture partielle.** `Ventana-1.bif` (DP 200, jonction LEFT, CC0, sha256
  vérifié) est refusée par OpenSlide 4.0.1 : « Bad direction attribute "LEFT" ». Le lecteur
  ne gère que les jonctions RIGHT et UP (`openslide-vendor-ventana.c`, dépôt principal) ;
  issues openslide/openslide 234 (mars 2018, ouverte), 759 et PR 760 (juin 2026, ouvertes).
  Quelle direction produisent les DP 200 et DP 600 en service dans les laboratoires
  français : non documenté publiquement. `OS-2.bif` (jonction RIGHT, 2,7 Go) téléchargée
  pour vérifier que le lecteur fonctionne dans l'autre cas. La limite « lecture » de
  `/api/limites` le dit désormais.
- **3DHISTECH MIRAX : lue, échelle refusée sur la sauvegarde au 1/16.** `CMU-1-Saved-1_16.mrxs`
  déclare 3,717 µm/px, au-dessus de la borne de plausibilité de 2 µm/px : le logiciel refuse
  l'échelle et lit au niveau 0 en le disant. C'est le comportement voulu sur un fichier
  sous-échantillonné. `CMU-1.zip` (pleine résolution, 565 Mo) téléchargée pour le cas normal.
  Le dossier compagnon (`Slidedat.ini`, `Data*.dat`) est exclu de la découverte des cas.
- **Lues sans réserve** : Aperio SVS (0,499 µm/px, facteur 2), Hamamatsu NDPI (0,456, facteur
  2, image macro), Philips export TIFF (0,250, facteur 4, ganglion CAMELYON17, 91 136 ×
  68 096 px), DICOM JPEG 2000 (0,250, facteur 4, série de 3 niveaux), DICOM converti par
  wsidicomizer (0,243, facteur 4).
- **3DHISTECH MIRAX pleine résolution : lue.** `CMU-1.mrxs` (565 Mo décompressés en index +
  dossier compagnon de 26 fichiers) : 109 240 × 220 696 px, 10 niveaux, 0,233 µm/px, facteur
  de lecture 4, ouverture 42 ms, image macro présente.
- **Roche Ventana, jonction RIGHT : lue.** `OS-2.bif` (2,7 Go, Ki-67, sha256 vérifié) :
  114 943 × 76 349 px, 10 niveaux, 0,233 µm/px, facteur de lecture 4, ouverture 123 ms,
  image macro présente. Le lecteur Ventana fonctionne donc ; seule la direction de jonction
  LEFT (et DOWN, selon l'issue 759) le fait échouer. Bilan final du test de lecture :
  8 lames lues sur 9, 1 refus documenté, 5 tests sur 5.

### Ouverture et fermeture des lames (15 septembre 2026, suite à la remarque « énormément de bugs »)

Reproduction par Playwright (`tests/test_ouverture_lames.py`, 27 constats) puis correction :

- **Bug majeur, invisible sur les lames de démo** : `/api/region` lisait toujours au
  niveau 0 de la pyramide. Afficher en entier une lame de scanner réelle (Hamamatsu CMU-1,
  51 200 × 38 144 px) demandait 5,8 Go en RGB : `MemoryError` côté serveur, voile de
  chargement figé côté client. Corrigé par `region_reduite` (choix du niveau de pyramide
  adapté à la sortie, OpenSlide `get_best_level_for_downsample`). Mesuré après correction :
  lame entière en 2 048 px, 1,39 s pour le NDPI de 198 Mo et 2,27 s pour le BIF de 2,7 Go ;
  vue au 1:1 de 1 600 × 1 000 px, 0,30 s et 0,66 s ; vignette 400 px, 0,02 s et 0,13 s.
- **Lame illisible** : le clic laissait le voile de chargement affiché sans message. Désormais
  fil d'ariane « illisible », motif du lecteur dans le bandeau, ligne marquée « ! » dès que
  la vignette est refusée, vue d'ensemble masquée, redimensionnement sans erreur.
- **Liste reconstruite pendant qu'une lame est ouverte** (arrivée du scanner, ouverture à la
  main) : l'index et la ligne active sont retrouvés par le nom de la lame, plus par position.
- **Bascules rapides** : un jeton par ouverture ; une réponse arrivée après une autre demande
  n'écrit plus rien à l'écran.

**Comment une lame entre, comme chez les pros.** Dans un service équipé (Sectra, Philips IMS,
Roche uPath, Aperio eSlide Manager), le praticien n'ouvre jamais un fichier : le scanner
dépose, le système de gestion d'images range dans le cas, la liste de travail se remplit.
C'est le « dossier surveillé ». Une visionneuse autonome (QuPath, ASAP, ImageScope) offre en
plus Fichier > Ouvrir. C'est le nouveau bouton « Ouvrir… » de la liste de travail (Ctrl+O) :
un explorateur côté serveur (disques, raccourcis, dossiers, lames, séries DICOM, ouvertes
récemment), un champ de chemin, aucune copie, refus immédiat avec le motif du lecteur,
groupe « Ouvertes à la main » dans la liste avec retrait d'un geste, registre
`journal/lames_ouvertes.json` conservé entre deux lancements. Le navigateur ne pouvant pas
lire un chemin local, il n'y a pas de glisser-déposer : une lame de plusieurs gigaoctets ne
se téléverse pas, elle se désigne.

### Robustesse du cycle de vie d'une lame (15 septembre 2026, suite)

Garde-fous ajoutés, chacun couvert par `tests/test_robustesse.py` (7 tests) :

- **Mémoire bornée quelle que soit la lame.** Toute lecture réduite passe par un budget de
  48 Mpx (144 Mo RGB) : au-delà, la région est lue par bandes horizontales réduites à la
  volée, y compris sur une source sans pyramide (TIFF plat, dossier de tuiles) ou sur un
  niveau de pyramide encore trop grand. Vérifié sur le NDPI de 51 200 × 38 144 px : lecture
  par bandes et lecture directe donnent la même image (écart moyen < 3 niveaux). Une région
  au 1:1 au-delà du budget est refusée (400), la sortie est plafonnée à 4 096 px, l'origine
  est bornée aux dimensions de la lame.
- **Sources ouvertes plafonnées à 16**, éviction des moins récemment utilisées, jamais la
  lame en cours d'analyse ni une source touchée depuis moins de 5 s ; ouverture concurrente
  de la même lame par deux requêtes résolue sous verrou. Une liste de cent lames ne tient plus
  cent fichiers et cent caches OpenSlide ouverts.
- **Cache disque des vignettes** (`journal/cache_vignettes`, clé chemin + date + taille +
  côté, tissu seulement, jamais l'étiquette) : 6 vignettes de la liste de travail en 1 845 ms
  au premier passage, 61 ms puis 37 ms ensuite. Élagage automatique au-delà de 2 000 fichiers.
- **Registres écrits en entier ou pas du tout** (profil du laboratoire, lames ouvertes) :
  fichier temporaire, fsync, remplacement atomique.
- **Lame ouverte à la main dont le fichier manque** (clé débranchée) : listée « absente »
  en retrait, jamais supprimée du registre ; l'ouverture dit « le disque est-il branché ? ».
  Une entrée corrompue du registre est ignorée sans faire tomber le démarrage.
- **Refus pendant une analyse** (409) : retirer la lame analysée, changer le dossier de
  travail.
- **Parcours des disques réservé au poste** (403 si le serveur écoute ailleurs que sur
  127.0.0.1).

Processus : une seule commande, `py -3.12 tests/lancer_tous.py`, enchaîne les quatre suites
unitaires puis les deux suites d'écran si le serveur tourne, et affiche un tableau avec les
suites sautées nommées comme telles. Un « ECHEC CONNU » documenté n'est pas compté comme
un échec ; une trace Python l'est toujours.
