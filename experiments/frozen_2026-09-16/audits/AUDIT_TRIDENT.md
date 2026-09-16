# Audit TRIDENT

Dépôt : mahmoodlab/TRIDENT, https://github.com/mahmoodlab/TRIDENT, commit
`e4c98b2280d5b905fe83b00f01afac0f76755880` (2026-09-15), cloné le 2026-09-16
(`git clone --depth 1`), dans `third_party/TRIDENT/`. Le dépôt existe et est actif (dernier
commit la veille du clonage).

## Licence

Fichier `LICENSE`, première ligne : « # Attribution-NonCommercial-NoDerivatives 4.0
International ». **CC BY-NC-ND 4.0** : usage commercial interdit, œuvres dérivées interdites.
Conséquence pour Pathos Pro : **interdit**. Aucun fichier importé, aucune adaptation du code ;
relecture pour documenter seulement. Le brief supposait une licence permissive : ce n'est pas
le cas à cette date.

## Arborescence utile

- `run_single_slide.py`, `run_batch_of_slides.py` : points d'entrée.
- `trident/Processor.py` : enchaînement segmentation (ligne 256), découpe (ligne 462),
  extraction de features de patchs (ligne 718) et de lame (ligne 884).
- `trident/wsi_objects/WSI.py` : objet lame, `segment_tissue` (ligne 439),
  `extract_tissue_coords` (ligne 698), lecture de l'échelle (`mpp`, `mag`, `custom_mpp_keys`,
  lignes 89 à 161).
- `trident/wsi_objects/OpenSlideWSI.py` (OpenSlide, ligne 3) et `CuCIMWSI.py` (cuCIM, ligne 63)
  : lecteurs.
- `trident/segmentation_models/load.py` : `HESTSegmenter` (ligne 65, poids Hugging Face
  `MahmoodLab/hest-tissue-seg`, lignes 99 à 106), `GrandQCArtifactSegmenter` (ligne 167,
  `GrandQC_MPP1_state_dict.pth`, ligne 194), `model_zoo/otsu.py`.
- `trident/patch_encoder_models/load.py` : fabrique d'encodeurs de patchs.
- `trident/slide_encoder_models/` : encodeurs de lame (TITAN, PRISM, GigaPath, etc.).
- `pyproject.toml` : dépendances (torch et torchvision non figés, lignes 16 et 17 ; timm
  `>=0.9.16,<2`, ligne 39 ; segmentation-models-pytorch, ligne 44).

## Points d'entrée et formats

- Segmentation : par modèle appris, `HESTSegmenter` par défaut (`run_single_slide.py:42-43`,
  choix `hest`, `grandqc`, `otsu`), exécuté à `target_mag` 10 (`WSI.py:439-445`), trous
  comptés comme tissu par défaut. `GrandQCArtifactSegmenter` (`load.py:167`) segmente les
  artefacts (poids GrandQC à 1 µm/px, `load.py:194`) : c'est la seule brique de rejet
  d'artefacts rencontrée dans les dépôts audités.
- Découpe : `extract_tissue_coords(target_mag, patch_size, overlap, min_tissue_proportion)`
  (`WSI.py:698-712`) ; défauts `--mag` 20 parmi {5, 10, 20, 40} et `--patch_size` 256
  (`run_single_slide.py:39-41`). L'échelle vient du fichier (`mpp`, clés personnalisables
  `custom_mpp_keys`, `WSI.py:126-157`) ou d'une valeur fournie (`mpp`, `WSI.py:145-146`) ;
  la magnification est dérivée du mpp. Une lame sans mpp exige une valeur manuelle.
- Extraction de features : liste des encodeurs (`patch_encoder_models/load.py:24` et
  suivantes) : conch_v1, conch_v15, uni_v1 (ligne 788), uni_v2 (ligne 844), virchow,
  virchow2, phikon (ligne 456), phikon_v2, gigapath (ligne 905), gigapath-flash (ligne 977),
  **hoptimus0 (ligne 1233)**, hoptimus1 (ligne 1291), h0-mini, gpfm, lunit-vits8 (ligne 743),
  musk (ligne 294), hibou_l (ligne 504), kaiko (lignes 545 à 660), ctranspath (ligne 397),
  resnet50 (ligne 673), plus des encodeurs personnalisés (ligne 209). H-optimus-0 : normalisation
  `mean (0.707223, 0.578729, 0.703617)`, `std (0.211883, 0.230117, 0.177517)`
  (`load.py:1282-1283`), téléchargement Hugging Face gated avec message d'erreur explicite
  (`load.py:1276`). Défaut du script : `conch_v15` (`run_single_slide.py:27`).
- Formats de sortie : h5 par lame (coordonnées et features ; clés à lire dans
  `Processor.py`, non détaillées ici).
- Encodeurs de lame : présents (`slide_encoder_models/`), non audités.

## Poids pré-entraînés

Téléchargés automatiquement depuis Hugging Face : segmentation `MahmoodLab/hest-tissue-seg`
(`load.py:106`), GrandQC (`load.py:194-196`, via `get_weights_path`), encodeurs selon leur
dépôt (la plupart gated, licences propres à chacun). Aucun poids dans le dépôt lui-même.

## Ce qu'on reprend tel quel

Rien (CC BY-NC-ND).

## Ce qu'on réécrit

- Rejet d'artefacts : l'idée d'un segmenteur d'artefacts avant extraction (GrandQC) est
  reprise comme principe, réimplémentée avec le modèle GrandQC d'origine si sa licence le
  permet (à vérifier sur le dépôt GrandQC, hors de cet audit), sinon avec un filtre maison
  (glace, replis, épaisseur) entraîné sur nos tuiles congelées.
- Lecture de l'échelle avec clés personnalisables : Pathos Pro lit `openslide.mpp-x`
  (`pathos/lame.py`) et refuse les échelles implausibles ; l'ajout d'une valeur manuelle par
  lame existe déjà via le profil (`microns_par_pixel_defaut`).

## Ce qu'on améliore

- Constat : aucune normalisation de couleur (grep « macenko », « reinhard » : 0 fichier ;
  « stain » : 2 fichiers, hors normalisation). Amélioration : notre Macenko par lame, avec
  vecteurs de référence HES. Effort 2 jours avec lames HES.
- Constat `WSI.py:439` : segmentation apprise à 10x ; sur une coupe congelée pâle, un modèle
  entraîné sur FFPE peut manquer du tissu. Amélioration : mesurer la couverture tissulaire
  congelé vs FFPE (fait dans l'expérience A, `couverture_tissulaire`) et prévoir un repli
  Otsu. Effort 0,5 jour.
- Constat `run_single_slide.py:39` : magnification discrète {5, 10, 20, 40} ; une lame à
  0,46 µm/px est traitée comme « 20x ». Amélioration : facteur de lecture continu dérivé des
  µm/px avec tolérance déclarée (notre `facteur_lecture`, `tuilage.py:54-78`). Déjà fait.
- Constat : lecteurs OpenSlide et cuCIM seulement (`OpenSlideWSI.py:3`, `CuCIMWSI.py:63`) ;
  aucun lecteur iSyntax ; DICOM par OpenSlide 4 uniquement. Pathos Pro lit iSyntax par
  pyisyntax et DICOM par OpenSlide. Rien à reprendre.

## Risques

- Licence CC BY-NC-ND : toute reprise de code, même partielle, est interdite dans un produit.
- Dépendances non figées (`pyproject.toml:16-17`) ; timm borné (`<2`).
- Poids gated multiples : une chaîne TRIDENT complète dépend de plusieurs acceptations de
  conditions et jetons.
