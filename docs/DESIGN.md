# Pathos Pro, pipeline v2 : conception

Document de conception rédigé avant toute ligne de code, à l'issue de la lecture des dépôts
CORAL et TRIDENT du Mahmood Lab (tous deux sous licence CC BY-NC-ND 4.0, lecture seule).
Il ne contient aucun extrait de code. Il décrit les concepts que Pathos Pro reproduit à sa
manière, ceux qu'il change, et pourquoi. La section 7 cite, pour chaque concept, le fichier
lu, l'URL et le hachage du commit. Après ce document, les dépôts sont déplacés hors de
l'arbre de travail et ne sont plus rouverts pendant l'implémentation.

Contexte du produit : lames à fond clair, coloration HES ou H&E, ganglion sentinelle du
sein, détection de métastases. Pipeline verrouillé : normalisation de Macenko, features
d'encodeur, agrégateur ABMIL de 361 346 paramètres (AUC 0,9954 sur 129 lames Camelyon16),
MC Dropout, index FAISS. Encodeur cible du produit : H-optimus-0 (Apache 2.0). Le pipeline
verrouillé n'est ni modifié ni réentraîné ; la v2 l'enveloppe.

## 1. Un store par lame

### Ce qu'on retient de leur logique

CORAL range tout ce qui concerne une lame dans un seul répertoire au format OME-Zarr :
pixels, vignettes, masque tissulaire, coordonnées de patches, features, métadonnées et
état d'avancement. Trois idées sont à garder :

- **Un répertoire, une lame, tout dedans.** Un laboratoire ou un auditeur ouvre un seul
  dossier et y trouve chaque produit intermédiaire, lisible sans le logiciel.
- **Des métadonnées lisibles à côté des tableaux.** Le format Zarr écrit des fichiers
  texte de métadonnées à chaque niveau ; on peut les lire avec un éditeur.
- **Un fichier d'arborescence humain** régénéré après chaque étape, pour voir d'un coup
  d'œil ce que contient le store.
- **Des sous-dossiers nommés par la configuration qui les a produits** : un jeu de patches
  est identifié par sa résolution cible et sa taille (par exemple « 0,5 µm par pixel,
  224 pixels ») et un jeu de features par le jeu de patches et le nom de l'encodeur. Deux
  configurations différentes cohabitent sans s'écraser.

TRIDENT range au contraire les produits par type dans un dossier de travail commun
(contours, coordonnées, features), avec un fichier par lame dans chaque dossier, des
journaux par étape et un fichier de configuration par étape. C'est plus simple pour un
lot, moins lisible par lame. On retient de TRIDENT le journal par étape et la
configuration figée par étape.

### Ce qu'on change pour le champ clair HES

- **Les pixels ne sont pas copiés dans le store.** CORAL réécrit l'image en Zarr parce que
  ses images multiplexées viennent de formats hétérogènes. Une lame de scanner à fond
  clair pèse de 0,2 à 3 Go, est déjà pyramidale et se lit par OpenSlide ; la copier
  doublerait le disque d'un laboratoire pour rien. Le store référence donc le fichier
  d'origine par son chemin absolu, sa taille, sa date de modification et une empreinte
  courte (tête et queue du fichier), et refuse de continuer si le fichier a changé.
- **La vignette est stockée** (PNG et tableau), ainsi que le mpp lu dans le fichier et sa
  plausibilité (bornes déjà définies dans Pathos Pro : entre 0,05 et 2 µm par pixel).
- **Le masque tissulaire** est calculé sur la vignette par seuil d'Otsu sur la luminance
  (fond clair : le fond est blanc, le tissu est sombre), suivi d'une ouverture puis d'une
  fermeture morphologiques et d'un remplissage des petits trous, avec une taille minimale
  de composante. Il est exporté en PNG binaire, en GeoJSON de polygones (coordonnées au
  niveau 0, en pixels) et en image de contrôle superposée à la vignette.
- **Le repère est le niveau 0 de la lame**, en pixels, comme chez les deux dépôts ; les
  tailles physiques se calculent avec le mpp.

### Arborescence cible

Un store `<nom_de_lame>.zarr` par lame, dans le dossier de travail (`--job-dir`). Format
Zarr version 2 (métadonnées `.zattrs` et `.zgroup`, lisibles par tout outil OME-NGFF).

- Racine : métadonnées `.zattrs` (nom, chemin source, empreinte source, mpp lu, mpp
  retenu, largeur, hauteur, niveaux, format détecté, version du schéma du store, version
  de Pathos Pro) ; `state.json` (machine d'états, section 2) ; `structure.txt`
  (arborescence humaine) ; `config/` (une copie de la configuration résolue par étape).
- `thumbnails/` : `slide.png` (vignette RGB), tableau `slide` (hauteur, largeur, 3),
  facteur d'échelle par rapport au niveau 0.
- `tissue/` : tableau `mask` (booléen, à l'échelle de la vignette), `mask.png`,
  `tissue.geojson`, `overlay.png`, `config.json` (méthode, seuil trouvé, morphologie,
  couverture tissulaire, empreinte de la géométrie).
- `patches/<slug>/` avec `slug` = mpp cible et taille (exemple `0.5mpp_224px`) :
  tableau `coords` (N, 2) entiers, coins supérieurs gauches au niveau 0 ; tableau
  `tissue_prop` (N,) fraction de tissu ; `config.json` (mpp cible, taille, pas, seuil de
  tissu, facteur de lecture, nombre de patches) ; `overlay.png`.
- `features/<slug>/<encodeur>/` : tableau `features` (N, D) en demi-précision ;
  `.zattrs` (nom et version de l'encodeur, dimension, normalisation d'entrée, précision,
  device, date, durée, empreinte des poids).
- `predict/<slug>/<encodeur>/<modele>/` : `report.json` (score de lame, décision au seuil
  verrouillé, incertitude MC Dropout, foyer principal en millimètres, temps), tableau
  `attention` (N,), tableau `mc_scores` (passes), `summary.png`.

## 2. Machine d'états

### Ce qu'on retient

CORAL tient dans chaque store un fichier d'état par étape avec un statut, des
horodatages et les chemins des sorties ; la commande de statut le lit sans jamais planter
sur un fichier corrompu. TRIDENT protège chaque étape en cours par un fichier de verrou
contenant l'identifiant de processus, le nom d'hôte et l'heure de création, et nettoie au
démarrage les verrous morts (processus disparu) ou trop vieux. CORAL fait de même en
réclamant les verrous périmés d'une exécution plantée. Les deux dépôts écrivent les
fichiers JSON de façon atomique (fichier temporaire puis remplacement).

### Ce que Pathos Pro fait

- **Étapes**, dans l'ordre : `ingest`, `tissue`, `patch`, `extract`, `predict`,
  `report`. Chacune dépend de la précédente ; `benchmark` et `status` ne sont pas des
  étapes de store mais des commandes de lot.
- **Statuts** : `pending` (jamais lancée), `running` (verrou posé), `completed`,
  `failed`, `stale` (terminée avec une configuration différente de celle demandée ou dont
  une entrée amont a changé). Chaque entrée porte : `started_at`, `finished_at`, durée en
  secondes, `config_hash`, liste des sorties (chemins relatifs au store), version de
  Pathos Pro, message d'erreur éventuel, device utilisé.
- **Hachage de configuration** : les paramètres qui influencent le résultat de l'étape
  (par exemple, pour `patch` : mpp cible, taille, pas, seuil de tissu, empreinte du masque
  tissulaire amont) sont sérialisés de façon canonique puis hachés. Le hachage entre dans
  le nom des sous-dossiers quand il y a un slug, et dans l'état dans tous les cas.
- **Règle de reprise idempotente** : relancer une commande sur un store ne refait rien si
  l'étape est `completed`, si son `config_hash` est identique à celui demandé, et si
  toutes ses sorties existent. Si l'une de ces conditions manque, l'étape est refaite et
  écrase ses sorties. Une option `--force` refait l'étape quoi qu'il arrive. Une étape
  amont refaite marque les étapes aval `stale`.
- **Verrous** : un fichier `<etape>.lock` à la racine du store, contenant l'identifiant
  de processus, l'hôte, l'heure et la commande. Un verrou dont le processus n'existe plus
  sur cet hôte, ou plus vieux qu'un délai, est considéré mort et retiré au démarrage de
  toute commande, en le journalisant. Un verrou vivant fait sauter la lame avec le statut
  « en cours ailleurs ».
- **Écritures atomiques** pour `state.json`, les fichiers de configuration et les
  rapports : fichier temporaire, synchronisation, remplacement.
- **Journal par étape** au niveau du dossier de travail : une ligne par lame et par
  étape (horodatage, statut, durée, message), en plus de l'état par store.

## 3. Interface en ligne de commande

Une commande `pathos` avec une sous-commande par étape, construite avec Typer et rendue
avec Rich. Toutes acceptent `--job-dir`, `--force`, `--device`, un filtre `--slide` (nom
ou motif) et `--workers`. Chaque sous-commande a sa propre aide.

- `pathos ingest --wsi-dir D --job-dir J [--mpp X]` : recense les lames (extensions de
  scanner déjà connues de Pathos Pro et séries DICOM), crée un store par lame, lit le mpp,
  écrit la vignette. `--mpp` impose une échelle aux fichiers qui n'en portent pas ; sans
  lui, une lame sans échelle est ingérée mais marquée « échelle inconnue » et les étapes
  suivantes refusent de calculer des millimètres.
- `pathos tissue --job-dir J [--min-area-um2 A] [--closing-um C]` : masque tissulaire,
  GeoJSON, PNG, superposition.
- `pathos patch --job-dir J --mpp 0.5 --size 224 [--stride S] [--min-tissue 0.5]` :
  grille de patches à la résolution cible.
- `pathos extract --job-dir J --encoder hoptimus0 [--batch-size B] [--precision fp16]` :
  features une fois pour toutes, réutilisées ensuite.
- `pathos predict --job-dir J --encoder E --model M [--mc-passes 20]` : score de lame,
  attention, incertitude, foyer en millimètres. Refuse un modèle dont la dimension
  d'entrée ne correspond pas à l'encodeur.
- `pathos report --job-dir J` : `report.json` et `summary.png` par lame, et un
  `cohort.csv` au niveau du dossier.
- `pathos benchmark --job-dir J --labels L.csv --out R.csv` : section 6.
- `pathos status --job-dir J` : tableau lames x étapes, avec un glyphe par statut, la
  durée, et un résumé (lames complètes, en échec, en cours, verrous morts nettoyés). Ne
  plante jamais sur un `state.json` illisible : la lame apparaît avec un avertissement.

Sortie de chaque commande : un tableau final (lames traitées, sautées, échouées, durée),
et un code de retour non nul si une lame a échoué.

## 4. Sélection de device

Ce qu'on retient de CORAL : `--device auto` choisit CUDA si disponible, sinon MPS, sinon
CPU ; `--device cuda:N` fixe un GPU ; `--gpu N` est un raccourci ; ce qui n'est pas
possible sur le device choisi retombe sur le CPU sans planter.

Pathos Pro : même contrat, plus une **règle de repli explicite et journalisée** : en cas
de mémoire insuffisante sur le GPU, la taille de lot est divisée par deux jusqu'à un,
puis l'étape passe sur le CPU pour la lame en cours ; le device réellement utilisé et
les replis sont écrits dans l'état. La précision `fp16` n'est appliquée que sur CUDA ;
sur CPU et MPS, l'extraction se fait en `fp32` et l'état le dit. Un mode sans GPU
complet doit tourner sur la lame synthétique des tests sans aucune erreur.

## 5. Sorties orientées laboratoire

- **Score de lame** : probabilité de l'ABMIL, décision au seuil verrouillé (0,50, celui
  des performances publiées), jamais réglable par l'utilisateur.
- **Carte d'attention** : poids d'attention par patch, exportés en tableau et en image
  superposée à la vignette (échelle de couleurs à une seule teinte, légende sur l'image).
- **Incertitude par MC Dropout** : plusieurs passes avec les couches de dropout actives
  (20 passes, valeur du brief), écart-type du score de lame ; une lame est « routée en
  incertain » quand son score varie de part et d'autre du seuil entre les passes ou que
  l'écart-type dépasse un seuil déclaré dans la configuration. Le rapport donne la
  proportion de lames routées en incertain sur le lot.
- **Taille du plus grand foyer en millimètres** : les patches dont le score d'instance ou
  l'attention normalisée dépasse un seuil déclaré sont réunis en composantes connexes sur
  la grille (adjacence à 8 voisins) ; le plus grand diamètre de la plus grande composante,
  en pixels de niveau 0, est converti en millimètres avec le mpp. Aucune catégorie pN
  n'est produite : le rapport donne une longueur et rappelle que la classification pN
  appartient au pathologiste. Sans mpp fiable, la taille est « non calculable ».
- **Rapport par lame** : `report.json` (tout ce qui précède, plus la configuration et
  les versions) et `summary.png` (vignette, masque, attention, texte des résultats).
- **Rapport de lot** : `cohort.csv`, une ligne par lame.

## 6. Mode benchmark sur site

Entrée : le dossier de travail déjà traité jusqu'à `predict` (ou un dossier de WSI, auquel
cas le pipeline complet est enchaîné) et un CSV de labels à deux colonnes (nom de lame,
label 0 ou 1). Sortie, dans un fichier CSV et un JSON à côté :

- une ligne par lame : nom, label, score, décision au seuil verrouillé, incertitude,
  routée en incertain ou non, temps par étape ;
- AUC avec intervalle de confiance à 95 % par bootstrap sur les lames, 1 000 tirages,
  graine fixée ;
- sensibilité et spécificité au seuil verrouillé, avec les effectifs ;
- temps médian et total par étape et par lame ;
- versions, device, empreintes des poids.

Rien d'autre ne sort du conteneur : ni pixels, ni patches, ni features, ni vignette. Le
dossier de travail reste chez le laboratoire.

## 7. Sources d'inspiration

Concepts lus, jamais copiés. Chaque ligne donne le concept, le dépôt, le fichier, l'URL et
le hachage du commit lu.

CORAL, https://github.com/mahmoodlab/CORAL, commit
`a73af75ce3adcbbfe6601ae1399ce4cd958a0cb3` (2026-08-27), licence CC BY-NC-ND 4.0 :

- Un store OME-Zarr par lame avec métadonnées lisibles, `state.json`, `structure.txt`,
  sous-dossiers `tissue`, `patches/<slug>`, `features/<slug>/<encodeur>` :
  `README.md`, section « Under the hood » et arborescence « CORAL file structure ».
- Sélection de device auto, `cuda:N`, `mps`, raccourci `--gpu`, repli CPU :
  `README.md`, section « Choosing a device » ; `src/coral/cli/extract.py` et
  `src/coral/cli/cell.py` (options de ligne de commande).
- Reprise par lame, verrous `.lock` d'exécution, réclamation des verrous périmés au
  démarrage : `README.md`, « Smart resume » ; `src/coral/cli/_cohort.py`.
- Commande de statut tolérante à un `state.json` corrompu, tableau lame x étape :
  `src/coral/cli/status.py`.
- Écriture atomique des fichiers JSON et texte : `src/coral/io/atomic.py`.
- Masque tissulaire exporté en GeoJSON éditable, PNG et superposition de contrôle,
  configuration résolue avec empreinte de géométrie : `README.md`, arborescence
  `tissue_carta/`.
- Empreinte stable d'une lame à partir de son chemin : `src/coral/cli/_cohort.py`.

TRIDENT, https://github.com/mahmoodlab/TRIDENT, commit
`e4c98b2280d5b905fe83b00f01afac0f76755880` (2026-09-15), licence CC BY-NC-ND 4.0 :

- Dossier de travail avec contours GeoJSON et image de contrôle par lame, configuration
  figée et journal par étape : `trident/Processor.py`, `trident/wsi_objects/WSI.py`.
- Verrous sous forme de fichiers JSON portant identifiant de processus, hôte et heure de
  création ; nettoyage des verrous morts par processus disparu ou par âge :
  `trident/IO.py`.
- Coordonnées de patches au niveau 0 avec attributs (taille, magnification), fraction de
  tissu minimale par patch, résolution cible en mpp ou magnification :
  `trident/wsi_objects/WSI.py`, `trident/IO.py`.
- Registre d'encodeurs avec constantes de normalisation propres à chacun, dont
  H-optimus-0 : `trident/patch_encoder_models/load.py`.
- Segmentation tissulaire à résolution réduite puis vectorisation en polygones :
  `trident/segmentation_models/load.py`, `trident/wsi_objects/WSI.py`.

Pathos Pro (nos propres modules, réutilisés ou réécrits) : normalisation de Macenko
(`pathos/coloration.py`), facteur de lecture dérivé du mpp (`pathos/tuilage.py`), ABMIL
(`pathos/lame_entiere.py`), lecture des lames (`pathos/lame.py`).

## 8. Décisions prudentes prises pendant la conception

- Aucun jeton Hugging Face sur ce poste : l'extracteur H-optimus-0 est implémenté d'après
  la fiche publique (normalisation, 224 px, 1536 dimensions) et validé avec un encodeur
  factice de même dimension ; le rapport le dit.
- Les poids ABMIL verrouillés attendent 1 024 dimensions (UNI) ; aucune projection n'est
  bricolée vers 1 536. `predict` charge le modèle selon l'encodeur des features et refuse
  toute dimension incompatible.
- Disque libre de 6 Go : aucune copie de pixels, lame synthétique de test de 2 000 pixels
  de côté.
- Le dossier `third_party/AI-FFPE` (licence BSD, importé légitimement par la branche
  extemporané) reste en place ; seuls les dépôts non permissifs sont déplacés hors de
  l'arbre de travail.
