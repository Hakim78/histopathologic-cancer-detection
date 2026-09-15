# Audit technologique : lecture de lames et réception de fichiers pour Pathos Pro
## 14-15 septembre 2026 : requête distincte, hors cycle de veille concurrentielle habituel

Cette note répond à une question technique posée par Hakim Djaalal, distincte du suivi
concurrentiel périodique (dernière note générale : `veille/2026-08-26.md`). Une note technique
voisine existe déjà, datée du même jour : `veille/2026-09-14-scanners-integration.md`, qui
traite de l'intégration aux écosystèmes Hamamatsu, Roche Ventana et Philips (SDK, API,
partenariats commerciaux). Elle n'est pas répétée ici. La présente note se concentre sur les
briques logicielles elles-mêmes (bibliothèques, versions, licences, roues Windows) et sur la
réception de fichiers, un périmètre différent bien que recoupant partiellement la section 4 de
la note précédente sur wsidicom et wsidicomizer, pour laquelle des informations plus précises
(versions, dates exactes) ont été retrouvées aujourd'hui et sont donc redonnées ici avec leurs
sources.

Sources primaires uniquement : openslide.org, dépôts GitHub/GitLab officiels, PyPI, avis de
sécurité CISA/Ubuntu/GitHub. La recherche a commencé le 14 septembre 2026 et s'est prolongée
après minuit (changement de date détecté en cours de session vers le 15 septembre) ; cela
explique pourquoi certaines sources consultées portent une date de publication du 13 ou du
15 septembre 2026, plus récentes que la date du dossier.

**Avertissement méthodologique.** Deux dates de version se sont révélées contradictoires selon
l'outil de récupération utilisé (voir section 1) : une lecture automatisée de la page GitHub
Releases d'OpenSlide a d'abord indiqué juin 2024 pour la version 4.0.1, alors que la page
officielle openslide.org/news/, l'annonce sur le forum Image.sc, l'avis de sécurité GitHub et la
fiche Ubuntu pour la CVE associée indiquent tous juin 2026. J'ai retenu juin 2026, recoupé sur
quatre sources indépendantes, et je signale l'erreur de l'outil plutôt que de la corriger
silencieusement.

---

## Conclusion en cinq lignes, une par point du plan de Hakim

**(1) Lecteur DICOM.** OpenSlide 4.0.1 (8 juin 2026) suffit pour ouvrir un DICOM WSI déjà exporté
sur disque : le support DICOM est intégré nativement depuis la version 4.0.0 (octobre 2023, via
libdicom), et `openslide_open()` prend le chemin d'un seul fichier `.dcm`, OpenSlide scannant
ensuite le dossier contenant pour trouver les autres fichiers de la même série. `wsidicom`
(Apache-2.0, 0.35.0, 15 août 2026) reste utile en complément, pas en remplacement : accès
DICOMWeb/S3, écriture/export DICOM, et gestion plus fine des images associées.

**(2) iSyntax.** `pyisyntax` (MIT, 0.1.7, publié le 13 septembre 2026, roue `win_amd64`
précompilée) enveloppe `libisyntax` (BSD-2-Clause, dépôt `amspath/libisyntax`) et lit l'iSyntax
sous Windows en Python sans SDK Philips propriétaire. C'est la voie la plus directe identifiée
aujourd'hui. Sinon, la conversion iSyntax vers DICOM côté laboratoire, déjà documentée dans la
note de la veille, reste l'alternative.

**(3) Lames de test.** Les cinq fichiers les plus petits par marque, tous sur
`openslide.cs.cmu.edu/download/openslide-testdata/`, totalisent environ 0,73 Gio : Aperio
1,85 Mio, DICOM environ 62,4 Mio, Hamamatsu environ 188,9 Mio, Ventana environ 216,8 Mio, Philips
environ 277,5 Mio. Largement sous les 16 Go disponibles, même en ajoutant une marge confortable
pour des fichiers un peu plus représentatifs si le fichier le plus petit s'avère trop dégénéré
pour un test réaliste (le fichier Aperio le plus petit est explicitement décrit comme
« assez petit pour n'avoir qu'un seul niveau de pyramide », donc pas représentatif d'une vraie
lame entière).

**(4) Dossier surveillé.** `watchdog` (Apache-2.0, 6.0.0, 1er novembre 2024) détecte les
événements du système de fichiers via `ReadDirectoryChangesW` sous Windows, mais ne dit jamais
« l'export est terminé » : c'est un signal d'événement, pas un signal de complétude. Pour MIRAX
(`.mrxs`), la complétude exige la présence du fichier `.mrxs` ET du dossier compagnon de même nom
contenant `Slidedat.ini` et les fichiers `Data*.dat` indexés par `Index.dat` (openslide.org/formats/mirax/).
`pynetdicom` (MIT, 3.0.4) peut faire office de SCP C-STORE pour une réception DICOM active, mais
porte une CVE critique récente (traversée de chemin, CVSS 9.1, corrigée en 3.0.4, éditeur non
réactif selon la CISA) à traiter avec prudence si un serveur C-STORE personnalisé est un jour
construit dessus.

**(5) Rien à vérifier pour la note de limites.** Cet audit technique ne touche à aucune des
limites déjà documentées sur le volet Camelyon16/MIL du mémoire (run unique, lame `test_049`
absente, pas un record SOTA) : les deux sujets sont indépendants, rien à ajouter ni à retirer de
ce côté aujourd'hui.

---

## 1. OpenSlide

**libopenslide (bibliothèque C).** Version courante **4.0.1**, publiée le **8 juin 2026**.
Confirmé par recoupement de quatre sources indépendantes datées de manière cohérente : la page
officielle [openslide.org/news/](https://openslide.org/news/) (« OpenSlide version 4.0.1 »,
7 juin 2026), l'annonce sur le forum Image.sc
([forum.image.sc/t/openslide-4-0-1-released/121349](https://forum.image.sc/t/openslide-4-0-1-released/121349),
8 juin 2026 d'après le résultat de recherche), l'avis de sécurité GitHub pour la faille corrigée
([GHSA-mxg2-48g7-fmwc](https://github.com/openslide/openslide/security/advisories/GHSA-mxg2-48g7-fmwc),
CVE-2026-48977, un identifiant qui ne peut techniquement pas exister avant 2026), et la fiche
Ubuntu pour cette même CVE
([ubuntu.com/security/CVE-2026-48977](https://ubuntu.com/security/CVE-2026-48977), publication
« 8 juin 2026 »). Une lecture automatisée de
[github.com/openslide/openslide/releases](https://github.com/openslide/openslide/releases) avait
initialement annoncé « 8 juin 2024 » pour cette même version 4.0.1, ce qui est incompatible avec
un identifiant CVE-2026. Je signale cette divergence comme une erreur de l'outil de récupération
automatisée, pas comme une incertitude réelle sur la date.

Deux failles de sécurité corrigées dans cette version : **CVE-2026-48977**, écriture mémoire
arbitraire via un fichier Ventana BIF forgé (CVSS v4.0 7.7, affecte 3.4.1 et 4.0.0, rapportée par
Erik Lening), directement pertinente pour Pathos Pro qui manipule des BIF Ventana ; et
**CVE-2026-54604**, retour de pixels non initialisés avec libtiff 4.7.1 sur certaines
configurations TIFF, pouvant divulguer de la mémoire tas lors du rendu d'un fichier fourni par un
tiers. Source : [openslide.org/news/](https://openslide.org/news/).

**openslide-python.** Version courante **1.4.6**, publiée le **8 juin 2026** (ajoute une constante
pour la propriété `openslide.barcode`). Licence, confirmée sur la fiche PyPI :
**LGPL-2.1-only AND BSD-3-Clause AND MIT AND LicenseRef-Public-Domain** (licence composite,
plusieurs composants embarqués). Exige Python ≥ 3.10, donc compatible avec Python 3.12. Historique
récent, confirmé sur [github.com/openslide/openslide-python/releases](https://github.com/openslide/openslide-python/releases)
et [pypi.org/project/openslide-python/](https://pypi.org/project/openslide-python/) : 1.4.3
(3 décembre 2025, ajoute le support du Python free-threaded, abandonne Python 3.9) ; 1.4.2
(29 avril 2025) ; 1.4.0/1.4.1 (29-30 octobre 2024, ajoute la détection automatique
d'openslide-bin installé depuis PyPI, ajoute des annotations de type, publie des roues
spécifiques par plateforme).

**openslide-bin.** Version courante **4.0.1.2**, publiée le **20 juin 2026**, embarque
OpenSlide C **4.0.1**. Confirmé sur [pypi.org/project/openslide-bin/](https://pypi.org/project/openslide-bin/)
et [github.com/openslide/openslide-bin/releases](https://github.com/openslide/openslide-bin/releases).
Licence : GNU LGPL v2.1, plus les licences compatibles des composants embarqués. Plateformes :
Linux aarch64/x86_64 (glibc 2.28+), macOS 11+ (arm64/x86_64), **Windows 10+ et Windows Server
2016+ (x64)**. Roue Windows fournie, environ 3,9 Mo, **aucune compilation nécessaire** :
`pip install openslide-bin openslide-python` suffit sous Windows, openslide-python ≥ 1.4.0
détecte automatiquement openslide-bin. Exige Python 3.9+ (pip antérieur à 20.3 ne sait pas
l'installer, non pertinent pour un environnement à jour).

**DICOM WSI.** Lu nativement **depuis la version 4.0.0** (11 octobre 2023, premier retour
d'OpenSlide après 8 ans sans nouvelle version majeure, via la bibliothèque `libdicom`), et la
version 4.0.1 « améliore le support DICOM » selon les notes de version, sans que le détail précis
de cette amélioration ait pu être lu aujourd'hui : **à vérifier**.

Comment s'ouvre une lame DICOM, confirmé par lecture directe de
[openslide.org/formats/dicom/](https://openslide.org/formats/dicom/) : `openslide_open()` prend
le chemin d'**un seul fichier `.dcm`**. Citation exacte : « OpenSlide non-recursively scans the
containing directory for other DICOM files with the same Series Instance UID attribute value as
the specified file. » Ce n'est donc ni « un fichier .dcm isolé et autosuffisant » ni « un chemin
de dossier à passer directement » : c'est un fichier pointeur dans un dossier qui doit contenir
l'ensemble de la série (les autres niveaux de pyramide et images associées comme instances DICOM
séparées de la même série). Limites documentées sur la même page : transfer syntaxes supportées
limitées à l'imagerie non compressée little-endian, JPEG baseline et JPEG 2000 ; interprétations
photométriques limitées à RGB et certains espaces YBR ; types d'organisation de dimension limités
à `TILED_FULL`, `TILED_SPARSE` ou `3D`.

**Formats toujours listés**, confirmé sur [openslide.org/formats/](https://openslide.org/formats/) :
Aperio, ARGOS, DICOM, Hamamatsu (NDPI), Huron, Leica, MIRAX, Philips (TIFF), Sakura, Trestle,
**Ventana (BIF)**, Zeiss, generic-tiff. Ventana BIF, Hamamatsu NDPI et Philips TIFF sont donc bien
toujours pris en charge.

**Nouveautés dans la version 4.0.1** : formats **ARGOS AVS** et **Huron TIFF** (nouveaux), et
**Zeiss CZI** (nouveau, mais limité aux fichiers CZI « non compressés ou compressés en
Zstandard » d'après le descriptif du format ; la compression JPEG XR, très répandue sur les
scanners Zeiss, n'est pas confirmée comme supportée aujourd'hui : **à vérifier** avant de compter
sur ce backend pour un fichier CZI réel d'un laboratoire).

**Olympus VSI** : absent de la liste officielle des formats OpenSlide, confirmé par l'absence de
toute mention sur `openslide.org/formats/`. Point notable : le dépôt de données de test
`openslide-testdata` contient pourtant un dossier nommé « Olympus » avec des fichiers `.vsi`
(voir section 6) ; cette présence sans support de lecture correspondant dans OpenSlide n'est pas
expliquée dans ce qui a été lu aujourd'hui, **à vérifier** (possible préparation d'un support
futur, ou fichiers utilisés par un autre projet du même dépôt).

**iSyntax** : absent de la liste des formats OpenSlide. Confirmé également par une discussion
ouverte et non résolue : [github.com/openslide/openslide/issues/433](https://github.com/openslide/openslide/issues/433),
ouverte le 28 mars 2023 par Alex Virodov, proposant d'intégrer le code iSyntax du projet
Slidescape de Pieter Valkema (voir section 2) dans OpenSlide. Au moment de la lecture, l'auteur
pose des questions préliminaires (faut-il une bibliothèque externe ou un module interne à
OpenSlide, comme pour libtiff) sans avoir proposé de code de fusion, aucun engagement de fusion
officielle n'est visible, aucune réponse de mainteneur n'apparaît dans ce qui a été récupéré.
**Non intégré à OpenSlide aujourd'hui.**

---

## 2. Philips iSyntax en libre

**libisyntax.** Dépôt actuel : [github.com/amspath/libisyntax](https://github.com/amspath/libisyntax).
Description : « A library for decoding whole-slide images in Philips iSyntax format. » Licence
confirmée par lecture du fichier `LICENSE.txt` du dépôt : **BSD-2-Clause**. Le code provient à
l'origine du projet Slidescape de Pieter Valkema (compte GitHub Falcury), extrait en bibliothèque
séparée. Un second dépôt, [github.com/LUMCPathAI/libisyntax](https://github.com/LUMCPathAI/libisyntax),
semble être une organisation antérieure ou parallèle : sa page de releases affiche explicitement
« There aren't any releases here », donc **aucune version taguée formellement** dans ce dépôt.
Le dépôt `amspath/libisyntax` que j'ai consulté ne montre pas non plus de page de releases avec
des numéros de version au moment de la lecture ; le projet se construit via CMake ou Meson à
partir du code source, sans version SemVer publiée que j'aie pu confirmer. C'est une bibliothèque
jeune et de petite taille (30 étoiles, 15 forks, 7 issues ouvertes au moment de la lecture), pas
un projet officiellement soutenu par Philips.

**pyisyntax**, liaison Python. Dépôt : [github.com/anibali/pyisyntax](https://github.com/anibali/pyisyntax),
auteur Aiden Nibali, « powered by libisyntax ». Licence **MIT**, confirmée sur
[pypi.org/project/pyisyntax/](https://pypi.org/project/pyisyntax/). **Dernière version : 0.1.7,
publiée le 13 septembre 2026** (soit la veille de la date de ce dossier). Exige Python ≥ 3.10.
Roues disponibles pour cette version : `win_amd64` (cp310-abi3, donc compatible Python 3.10 à
3.12 et au-delà via l'ABI stable), manylinux x86_64 et aarch64, macOS arm64 et x86_64, plus une
archive source. **La roue Windows ne nécessite aucune compilation.** Fonctionnalités confirmées
dans la documentation lue : lecture de régions pixel à un niveau de zoom donné vers un tableau
NumPy, conversion en image PIL, extraction de l'image macro associée en JPEG. Aucune section
« limitations connues » n'a été trouvée dans le README consulté aujourd'hui : **à vérifier**, en
particulier la prise en charge des images étiquette (label) en plus de l'image macro, et la
compatibilité avec toutes les versions de logiciel de scanner Philips en usage.

**Conclusion nette demandée par Hakim : oui**, un fichier iSyntax peut être lu sous Windows, en
Python, **sans SDK Philips**, avec la bibliothèque `pyisyntax` (`pip install pyisyntax`), qui
embarque `libisyntax` compilée dans la roue fournie.

**Distinction importante avec une autre voie qui, elle, exige le SDK Philips.** Le paquet
`wsidicomizer` propose un extra optionnel `isyntax` qui dépend de `pyisyntax>=0.1.2,<0.2.0`
(confirmé sur son fichier `pyproject.toml` sur GitHub), donc la même voie libre, sans SDK. À
l'inverse, un projet différent, [github.com/DigitalSlideArchive/large_image_source_isyntax](https://github.com/DigitalSlideArchive/large_image_source_isyntax),
lit l'iSyntax via le véritable SDK propriétaire Philips (modules `pixelengine`,
`softwarerenderbackend`, `softwarerendercontext` à obtenir séparément) : ce n'est **pas** une
alternative libre, à ne pas confondre avec la voie `pyisyntax`.

**OpenPhi.** Non revérifié aujourd'hui en détail : la note de la veille
(`veille/2026-09-14-scanners-integration.md`) avait déjà établi qu'OpenPhi, bien que sous licence
MIT, dépend du SDK Philips fermé installé séparément, donc ne contourne pas cette dépendance.

**Portail Philips Open Pathology (openpathology.philips.com).** Testé aujourd'hui par récupération
directe : échec de connexion, erreur `ECONNREFUSED` (connexion activement refusée). La veille, le
même portail avait renvoyé une erreur serveur HTTP 522 (gateway timeout Cloudflare). Deux journées
consécutives, deux modes d'échec différents, avec les mêmes outils automatisés : **le portail n'a
pas pu être vérifié directement ni le 14 ni le 15 septembre 2026**. Ceci peut refléter une réelle
indisponibilité, un blocage anti-robot, ou une limite de l'outil de récupération utilisé : je ne
tranche pas, et je recommande une vérification manuelle au navigateur avant toute conclusion
définitive sur l'état du portail.

---

## 3. DICOM WSI en Python

**wsidicom.** Dépôt : [github.com/imi-bigpicture/wsidicom](https://github.com/imi-bigpicture/wsidicom).
Licence **Apache-2.0**. Dernière version PyPI : **0.35.0, publiée le 15 août 2026**. Exige
Python ≥ 3.10. Capacités confirmées : lecture de régions à un niveau de pyramide et des coordonnées
pixel données, avec option multi-thread ; accès aux images associées **label** et
**overview/macro** ; ouverture depuis un fichier local, un DICOMDIR, un bucket S3, ou un endpoint
DICOMWeb ; chargement paresseux (ne lit que les octets nécessaires, utile sur un accès réseau) ;
peut aussi réécrire/exporter un jeu de données WSI reconstruit avec transcodage optionnel.
Dépendances : pydicom, numpy, Pillow, marshmallow, fsspec, universal-pathlib, dicomweb-client ;
optionnellement imagecodecs, pylibjpeg-rle, pyjpegls, pylibjpeg-openjpeg pour des transfer syntaxes
supplémentaires.

**wsidicomizer.** Dépôt : [github.com/imi-bigpicture/wsidicomizer](https://github.com/imi-bigpicture/wsidicomizer).
Licence **Apache-2.0**. Dernière version PyPI : **0.30.0, publiée le 17 août 2026**. Exige
Python ≥ 3.12, donc exactement la version utilisée par Pathos Pro. **Capacité confirmée de
conversion d'une lame lisible par OpenSlide vers DICOM WSI**, ce qui répond directement au besoin
de « fabriquer des lames de test » : conversion sans perte pour Aperio SVS, Hamamatsu NDPI et
Philips TIFF (via `opentile`) ; conversion avec perte pour Zeiss CZI, pour les formats gérés par
Bioformats en option, et, via l'extra OpenSlide, pour MIRAX, Leica SCN, Sakura SVSlide, Trestle
TIF, Ventana BIF/TIF et Hamamatsu VMS/VMU ; via l'extra `isyntax` (dépendance `pyisyntax`, voir
section 2), conversion iSyntax avec perte, en un seul thread.

**highdicom.** Dépôt : [github.com/ImagingDataCommons/highdicom](https://github.com/ImagingDataCommons/highdicom).
Licence **MIT**. Dernière version PyPI : **0.28.1, publiée le 28 juillet 2026**. Bibliothèque
DICOM généraliste de plus haut niveau construite sur pydicom, utilisée en dépendance interne par
wsidicomizer pour construire les instances SOP DICOM WSI ; pas une bibliothèque WSI en soi.

---

## 4. Alternatives et compléments

**tiffslide.** Dépôt : [github.com/Bayer-Group/tiffslide](https://github.com/Bayer-Group/tiffslide),
maintenu par le groupe de recherche en apprentissage automatique de Bayer (auteurs Andreas
Poehlmann et Santi Villalba). Licence **BSD** (« New BSD License »). Dernière version PyPI :
**4.0.0, publiée le 3 juillet 2026**. Se décrit comme un remplacement direct d'openslide-python
basé sur `tifffile`, pensé pour un usage « cloud native ». Roue pure Python (`py3-none-any`),
**aucune compilation nécessaire**. Ne couvre pas, d'après sa propre documentation, le DICOM, le
MIRAX, le Zeiss ZVI ni le Hamamatsu VMS : **n'apporte pas de format que OpenSlide n'a pas** pour
Pathos Pro ; son intérêt serait un accès objet/cloud plus direct via tifffile, pas une couverture
de format supplémentaire.

**cuCIM.** Licence Apache-2.0. Dernière version listée sur PyPI : **23.10.0, du 17 octobre 2023**
(possiblement obsolète si RAPIDS publie ailleurs que PyPI, non vérifié). Classificateur PyPI :
**Linux uniquement**, exige un GPU NVIDIA avec CUDA ≥ 11.0. **Hors sujet confirmé** pour Pathos
Pro (CPU, Windows).

**bfio.** Licence **MIT**. Dernière version PyPI : **2.5.0, publiée le 17 février 2026**. Le
paquet lui-même s'installe sans compilation sous Windows (roue pure Python). Peut fonctionner
sans Java pour les backends python/zarr/zarr3/tensorstore, mais **le backend Bio-Formats, celui
qui donne accès aux formats propriétaires exotiques, nécessite un JDK et Maven installés
séparément** : donc pas de compilation du paquet Python, mais une dépendance Java réelle pour la
fonctionnalité qui intéresse ici (lire un format que OpenSlide ne lit pas).

**python-bioformats.** Dépôt : [github.com/CellProfiler/python-bioformats](https://github.com/CellProfiler/python-bioformats).
Statut de maintenance évalué comme **inactif** par des outils tiers (Libraries.io, Snyk), sans
archivage formel sur PyPI. S'appuie sur `python-javabridge` pour démarrer une JVM, une dépendance
plus lourde que bfio. Route à écarter en premier choix.

**slideio.** Dépôt à l'origine du paquet PyPI, site officiel [slideio.com](https://www.slideio.com/).
Licence **BSD-3-Clause**. Dernière version : **2.8.1, publiée le 5 juin 2026** (« Structured
Metadata API »), après la 2.8.0 du 22 février 2026 qui avait ajouté le support OME-TIFF. Roues
Windows confirmées disponibles (`win_amd64`, de cp39 à cp314). Pilotes listés sur
[slideio.com/category/ImageDriver.html](https://www.slideio.com/category/ImageDriver.html) :
SVS (Aperio), AFI (Aperio fluorescence), SCN (Leica), **CZI (Zeiss)**, ZVI (Zeiss), DCM (DICOM),
NDPI (Hamamatsu), GDAL (TIFF/JPEG/PNG génériques), **VSI (Olympus)**, QPTIFF (PerkinElmer
Vectra). **C'est la seule bibliothèque vérifiée aujourd'hui qui lit nativement l'Olympus VSI**,
un format absent à la fois d'OpenSlide et de tiffslide.

---

## 5. Réception des fichiers depuis un laboratoire

**watchdog.** Licence **Apache-2.0**. Dernière version PyPI : **6.0.0, publiée le 1er novembre
2024**. Sous Windows, le mécanisme de surveillance utilise `ReadDirectoryChangesW` (avec ports
d'achèvement d'E/S ou threads dédiés), une API Win32 native, confirmée sur la fiche PyPI.
**watchdog signale des événements du système de fichiers (création, modification, déplacement),
pas la complétude d'un transfert.** Aucune pratique recommandée officielle pour détecter la fin
d'un export n'a été trouvée dans la documentation du paquet lui-même aujourd'hui : ce qui suit
est une inférence d'ingénierie générale, pas une pratique documentée par un éditeur, et je le
signale comme tel plutôt que de l'attribuer à une source qui ne le dit pas.

Le point sourcé et concret concerne la structure MIRAX : confirmé sur
[openslide.org/formats/mirax/](https://openslide.org/formats/mirax/), un fichier `.mrxs` valide
s'accompagne obligatoirement d'un **dossier compagnon de même nom** (le nom du fichier sans son
extension) contenant un fichier `Slidedat.ini`, des fichiers de données `Data*.dat` (contenu image
empaqueté), et un fichier `Index.dat` (offsets vers les données). Une vérification de complétude
sur le seul fichier `.mrxs` est donc insuffisante : il faut aussi attendre que ce dossier compagnon
cesse de grossir. La documentation consultée ne détaille pas de mécanisme de signal de fin
d'export propre au format (pas de manifeste ou de somme de contrôle mentionné) : **à vérifier**
au cas par cas selon le logiciel d'export du laboratoire.

**pynetdicom, standard de réception DICOM libre en Python.** Dépôt :
[github.com/pydicom/pynetdicom](https://github.com/pydicom/pynetdicom). Licence **MIT**. Dernière
version PyPI : **3.0.4, publiée le 2 août 2025**, donc plus d'un an sans nouvelle version stable
à la date de ce dossier. Implémente le protocole réseau DICOM en Python pur, et peut agir comme
**SCP pour le service C-STORE** (via un serveur d'association et un gestionnaire lié à
l'événement `evt.EVT_C_STORE`), ce qui permettrait de recevoir des lames poussées en DICOM par un
scanner compatible, par exemple un Roche Ventana DP 200/DP 600 (confirmé en sortie DICOM native
dans la note de la veille).

**Point de sécurité découvert aujourd'hui, à traiter comme faisant partie de cet audit.** Avis de
la CISA [ICSMA-26-176-01](https://www.cisa.gov/news-events/ics-medical-advisories/icsma-26-176-01),
publié le **25 juin 2026**, sévérité **critique, CVSS v3.1 9.1** : une faille de traversée de
chemin dans l'application de référence `qrscp` livrée avec pynetdicom, dont le gestionnaire
C-STORE utilise directement un champ d'un jeu de données DICOM fourni par l'expéditeur dans
`os.path.join()` sans le neutraliser, permettant à un expéditeur DICOM malveillant d'écrire des
fichiers à un emplacement arbitraire du système de fichiers. Versions affectées : 1.0.0 à 3.0.3.
Corrigé en **3.0.4**, qui est la version actuelle. L'avis note explicitement que **le mainteneur
n'a pas répondu aux sollicitations de la CISA** pour la remédiation. Pour Pathos Pro, ceci signifie
concrètement : si un serveur C-STORE est un jour construit sur pynetdicom, ne jamais reproduire le
schéma de `qrscp` consistant à assembler un chemin de fichier à partir d'un champ du jeu de
données DICOM entrant sans validation stricte, épingler explicitement `pynetdicom>=3.0.4`, et
surveiller l'absence de réactivité du projet en amont de tout usage en production.

---

## 6. Lames de test publiques par marque (openslide-testdata)

Base : [openslide.cs.cmu.edu/download/openslide-testdata/](https://openslide.cs.cmu.edu/download/openslide-testdata/),
metadonnées consolidées dans `index.json` à la racine et dans un `index.yaml` par dossier.
Tailles converties en mébioctets (Mio, base 1024) telles qu'affichées par le serveur ; les
fichiers `index.yaml`/`index.json` eux-mêmes (quelques ko, pure métadonnée) sont exclus du
classement « plus petit fichier » car ce ne sont pas des lames.

| Marque | Fichier le plus petit | Taille exacte | URL directe |
|---|---|---|---|
| Aperio | `CMU-1-Small-Region.svs` | **1 938 955 octets, soit environ 1,85 Mio** | [Aperio/CMU-1-Small-Region.svs](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1-Small-Region.svs) |
| DICOM | `JP2K-33003-1.zip` | environ **62,42 Mio** (taille exacte en octets non confirmée : seule la valeur arrondie affichée par la page d'index HTTP a pu être lue aujourd'hui) | [DICOM/JP2K-33003-1.zip](https://openslide.cs.cmu.edu/download/openslide-testdata/DICOM/JP2K-33003-1.zip) |
| Hamamatsu | `CMU-1.ndpi` | **198 030 965 octets, soit environ 188,86 Mio** | [Hamamatsu/CMU-1.ndpi](https://openslide.cs.cmu.edu/download/openslide-testdata/Hamamatsu/CMU-1.ndpi) |
| Ventana | `Ventana-1.bif` | **227 377 284 octets, soit environ 216,84 Mio** | [Ventana/Ventana-1.bif](https://openslide.cs.cmu.edu/download/openslide-testdata/Ventana/Ventana-1.bif) |
| Philips (TIFF) | `Philips-4.tiff` | **290 991 342 octets, soit environ 277,51 Mio** | [Philips-TIFF/Philips-4.tiff](https://openslide.cs.cmu.edu/download/openslide-testdata/Philips-TIFF/Philips-4.tiff) |

**Correction méthodologique à signaler explicitement.** Une première lecture automatisée du
fichier `index.json` avait identifié à tort `Philips-1.tiff` (326 607 275 octets) comme le plus
petit fichier Philips, alors que `Philips-4.tiff` (290 991 342 octets) est plus petit ; et avait
identifié à tort `Leica-4.zip` (85 348 848 octets) comme le plus petit fichier DICOM, alors que
`JP2K-33003-1.zip` (65 454 010 octets selon la même source, environ 62,42 Mio selon la page
d'index HTTP directement consultée ensuite) est plus petit. Les deux erreurs venaient d'un tri
mal appliqué par l'outil de résumé automatique sur la liste brute, pas d'une erreur dans les
données elles-mêmes. Corrigé par une seconde lecture directe des pages d'index HTTP de chaque
dossier. Je signale cette correction parce que le projet a déjà publié des chiffres fabriqués et
que je veux que la trace de vérification soit visible, pas seulement le résultat final.

**Note de représentativité, à vérifier avant usage réel.** Le fichier Aperio le plus petit est
explicitement décrit dans son `index.yaml` comme une « région exportée de CMU-1.svs, fond clair,
JPEG, assez petite pour n'avoir qu'un seul niveau de pyramide » sous licence CC0 : il ne teste
donc pas la lecture multi-niveaux, contrairement aux quatre autres fichiers retenus. Si le test
porte sur la pyramide complète, il faut soit accepter ce fichier Aperio comme cas dégénéré
volontaire, soit choisir un fichier Aperio plus gros (le suivant, `CMU-1-JP2K-33005.svs`, pèse
environ 126 Mio).

**Total pour les cinq fichiers les plus petits** : environ 1,85 + 62,42 + 188,86 + 216,84 +
277,51 = **747,48 Mio, soit environ 0,73 Gio**. Sur 16 Go de disque libre, la marge restante après
ce téléchargement est très large.

**Point non résolu.** Le dossier `openslide-testdata` contient aussi un dossier `Olympus` avec des
fichiers `.vsi`, un dossier `Leica` (SCN), un dossier `Huron`, un dossier `Argos` (AVS) et un
dossier `Zeiss` (CZI et ZVI), non détaillés dans le plan de Hakim mais visibles dans le listing
racine : leur taille exacte n'a pas été relevée aujourd'hui car hors périmètre de la question
posée, **à vérifier si un besoin apparaît sur ces marques**.

---

## Ce que je n'ai pas pu vérifier

- Le détail exact de « l'amélioration du support DICOM » dans OpenSlide 4.0.1 par rapport à 4.0.0
  (la note de version le mentionne sans le détailler dans ce que j'ai pu lire).
- Si la prise en charge Zeiss CZI d'OpenSlide 4.0.1 (limitée à « non compressé ou compressé
  Zstandard ») couvre les fichiers CZI compressés en JPEG XR, la compression la plus répandue sur
  les scanners Zeiss réels.
- Pourquoi un dossier de test « Olympus » (.vsi) existe dans openslide-testdata alors que le
  format VSI n'apparaît pas dans la liste officielle des formats supportés par OpenSlide.
- L'état exact de version/release de `libisyntax` (aucun tag de version formel trouvé dans les
  deux dépôts consultés, `amspath/libisyntax` et `LUMCPathAI/libisyntax`), et donc l'absence de
  garantie de compatibilité ascendante entre deux installations de `pyisyntax` à des dates
  différentes.
- Les limitations précises de `pyisyntax`/`libisyntax` par rapport au SDK Philips officiel :
  versions de logiciel de scanner supportées, prise en charge de l'image étiquette (label) en
  plus de l'image macro, comportement sur des iSyntax multi-focaux ou avec compression
  particulière.
- L'état réel d'accessibilité du portail openpathology.philips.com pour un utilisateur humain avec
  un navigateur standard : les deux échecs constatés (HTTP 522 la veille, connexion refusée
  aujourd'hui) proviennent d'outils de récupération automatisée, pas d'une vérification manuelle.
- La taille exacte en octets (non arrondie) de `DICOM/JP2K-33003-1.zip` : seule la valeur arrondie
  affichée par la page d'index HTTP du serveur (« 62.42 MB ») a pu être confirmée aujourd'hui, la
  valeur en octets lue dans un premier passage sur `index.json` (65 454 010) n'a pas été
  revérifiée de façon croisée avec une troisième source.
- Si une version plus récente de cuCIM existe en dehors de PyPI (canal conda ou dépôt RAPIDS
  dédié), la version PyPI consultée datant d'octobre 2023 ; sans conséquence pour Pathos Pro
  puisque la bibliothèque exige de toute façon Linux et un GPU CUDA, mais l'information sur sa
  date réelle la plus récente reste incomplète.
- L'exhaustivité de la liste de drivers SlideIO au-delà de ce qui apparaît sur la page publique
  des drivers (pas de vérification qu'elle soit à jour avec la version 2.8.1).

---

## Recommandation

Une seule, et elle ne porte pas sur une décision produit : si Pathos Pro venait à intégrer
`openslide-bin`, s'assurer qu'il s'agit bien de la version **4.0.0.14 ou supérieure** (idéalement
la dernière, 4.0.1.2), pas d'une version antérieure figée dans un environnement existant, à cause
de la faille CVE-2026-48977 sur les fichiers Ventana BIF corrigée dans cette plage de versions.
C'est un point de sécurité concret et daté d'aujourd'hui, pas une préférence technique.
