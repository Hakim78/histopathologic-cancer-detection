# Audit AI-FFPE

Dépôt : DeepMIALab/AI-FFPE, https://github.com/DeepMIALab/AI-FFPE, commit
`6aca67a39283948b107b9bd00158baf6356d4df6` (dernier commit du 2024-10-06), cloné le
2026-09-16 (`git clone --depth 1`), dans `third_party/AI-FFPE/`. Article : Ozyoruk, Can,
Darbaz, ..., Mahmood, Turan, Nature Biomedical Engineering 2022, doi 10.1038/s41551-022-00952-9.

## Licence

Fichier `LICENSE` (racine). Extrait exact des premières lignes : « Copyright (c) 2020,
Taesung Park and Jun-Yan Zhu. All rights reserved. Redistribution and use in source and
binary forms, with or without modification, are permitted provided that the following
conditions are met: * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer. ». Le fichier enchaîne sur
« LICENSE FOR CycleGAN » (Jun-Yan Zhu et Taesung Park, 2017), même forme. C'est une licence
de type BSD (clauses de mention et de non-responsabilité, aucune clause commerciale, aucun
copyleft). Aucune licence propre à DeepMIALab n'est ajoutée : le dépôt réutilise celle de CUT.

Conséquence pour Pathos Pro : **importable**, avec conservation de la mention de copyright.
Les poids pré-entraînés ne sont couverts par aucun texte de licence dans l'archive ni dans
le README (vérifié : le README ne dit rien de leur licence) : à traiter comme « usage de
recherche » tant que les auteurs n'ont pas précisé.

## Arborescence utile

- `models/networks.py` : générateurs et discriminateurs de CUT, avec le bloc d'attention
  spatiale d'AI-FFPE (`SpatialAttention`, lignes 912 à 940 ; inséré dans `ResnetGenerator`
  lignes 974 et 975).
- `models/cut_model.py` : modèle CUT (lignes 9 et suivantes) avec la perte
  d'auto-régularisation d'AI-FFPE (`--self_regularization`, ligne 35, défaut 0,03 ;
  `calculate_SR_loss`, ligne 222 ; appliquée ligne 190 et 191).
- `models/patchnce.py` : perte contrastive PatchNCE de CUT.
- `models/cbam.py` : bloc CBAM, importé (`networks.py:9`) mais désactivé dans le générateur
  (commentaire `networks.py:776`).
- `options/base_options.py` : `--netG` défaut `resnet_9blocks` (ligne 38), `--ngf` 64
  (ligne 35), `--load_size` et `--crop_size` 512 (lignes 54 et 55), `--preprocess` défaut
  `none` (ligne 57).
- `options/test_options.py` : `--num_test` 50 (ligne 16), `load_size` aligné sur
  `crop_size` (ligne 19).
- `data/base_dataset.py` : transformation d'entrée (`get_transform`, ligne 82) : côté ramené
  au multiple de 4 (`__make_power_2`, base 4, ligne 117), `ToTensor` (ligne 126), `Normalize
  ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` (ligne 130).
- `util/util.py` : `tensor2im` (ligne 44) : `clamp(-1, 1)` puis passage en uint8.
- `test.py` : point d'entrée d'inférence (batch 1, ligne 42 ; `model.test()` ligne 64 ;
  écriture d'images HTML, ligne 69).
- `Data_preprocess/create_patches.py` : découpe de lames (copie de CLAM), `patch_size` 256 et
  `step_size` 256 (lignes 15 à 18), `patch_level` 0 (ligne 27), segmentation `sthresh` 8,
  `mthresh` 7, `close` 4, `use_otsu` False (ligne 64).
- `Data_preprocess/stitching.py` : recomposition d'une lame entière à partir des patchs
  convertis.
- `docs/*_slide_nos.txt` : identifiants TCGA des lames d'entraînement, validation et test
  (cerveau GBM et LGG, poumon LUAD et LUSC).

## Points d'entrée et formats

- Entrée : images RGB de côté multiple de 4, valeurs ramenées dans [-1, 1]. Les auteurs
  travaillent sur des patchs PNG de 256 px extraits au niveau 0 des lames TCGA
  (`Data_preprocess/create_patches.py:17` et `:27`) ; la magnification n'est pas fixée en
  µm/px, elle est celle du niveau 0 de chaque lame (TCGA mélange 20x et 40x). Le générateur
  est entièrement convolutif : toute taille multiple de 4 passe.
- Sortie : image de même taille, Tanh (`networks.py:1014`), en uint8 par `(x + 1) / 2 * 255`
  (`util/util.py:56` et suivantes).
- Architecture : CUT (générateur ResNet à 9 blocs, `networks.py:249-250`, normalisation
  d'instance, `train_opt.txt` des poids), plus un bloc d'attention spatiale après la première
  convolution 7x7 (`networks.py:974-975` ; le bloc travaille sur 64 canaux, `networks.py:918`),
  plus la perte d'auto-régularisation entre entrée et sortie (`cut_model.py:190-191`).
- Direction : congelé (domaine A) vers FFPE (domaine B), non apparié.

## Poids pré-entraînés

Disponibles. Lien du README (lignes 7 et 93) :
https://www.dropbox.com/sh/x7fvxx1fiohxwb4/AAAObJJTJpIHHi-s2UafrKeea?dl=0. Téléchargé le
2026-09-16 avec `?dl=1` : « Pretrained Models.zip », 1 208 928 470 octets (en-tête
Content-Length), 78 entrées. Organes : **cerveau** (`Brain/`) et **poumon** (`Lung/`)
seulement. Aucun modèle sein, ganglion ou autre organe.

Modèles complets (attention et perte d'auto-régularisation, « wAtt_wLoss ») :
`Lung/FrozGAN/wAtt_wLoss/5_net_G.pth` (45 576 414 octets),
`Brain/FrozGanModels/wAtt_wLoss/Case-I/5_net_G.pth` (et Case-II, Case-III). Variantes
d'ablation présentes (wAtt_woLoss, woAtt_wLoss, CUT, FastCUT). Le fichier
`Lung/FrozGAN/wAtt_wLoss/train_opt.txt` confirme : netG resnet_9blocks, ngf 64, normG
instance, no_antialias False, self_regularization 0,05, nce_layers 0,4,8,12,16, load_size
et crop_size 512, preprocess none, 200 époques plus 200 de décroissance. Le nom « 5_net_G »
désigne le checkpoint sauvegardé à l'époque 5 : le README ne dit pas pourquoi cette époque
est celle distribuée.

Chargement vérifié sur ce poste : `load_state_dict(strict=True)` réussit sur le générateur
construit avec `define_G(3, 3, 64, 'resnet_9blocks', norm='instance')` du dépôt
(`src/pathos/extempo/conversion.py`). Coût mesuré : **1 045 ms par tuile de 192 px sur CPU,
4 fils** (commande `py -3.12 src/pathos/extempo/conversion.py`).

## Ce qu'on reprend tel quel

- `models/networks.py` : `define_G` (ligne 218), `ResnetGenerator` (ligne 943),
  `SpatialAttention` (ligne 912), importés par chemin depuis `third_party/AI-FFPE`, sans
  copie ni modification (`src/pathos/extempo/conversion.py`).
- Les conventions d'entrée et de sortie (`data/base_dataset.py:117-130`, `util/util.py:56`),
  réécrites en quelques lignes numpy dans `conversion.py` pour ne pas dépendre de leur
  pipeline de dataset (dossiers A et B, fichiers HTML).

## Ce qu'on réécrit

- Le point d'entrée `test.py` : conçu pour des dossiers d'images et une page HTML, batch 1
  forcé (`test.py:42`), pas pour des tuiles en mémoire venant d'une lame. Réécrit
  (`conversion.py`, méthode `convertir`, lots de 8).
- La découpe `Data_preprocess/create_patches.py` : copie de CLAM (GPLv3 à l'origine) et sans
  échelle physique ; on garde notre tuilage (`pathos/tuilage.py`) qui dérive le facteur de
  lecture des µm/px.

## Ce qu'on améliore

- Constat `cut_model.py:222` (`calculate_SR_loss`) : l'auto-régularisation compare entrée et
  sortie dans l'espace des pixels (ou d'un réseau perceptuel générique). Amélioration : perte
  perceptuelle dans l'espace d'un encodeur histologique (H-optimus-0, Apache 2.0) pour
  préserver la morphologie nucléaire plutôt que la texture. Effort : 2 jours, un GPU,
  réentraînement non apparié sur nos tuiles.
- Constat : aucun contrôle qualité de l'image générée (le dépôt ne contient ni score ni
  seuil ; `test.py` écrit toutes les sorties). Amélioration : module d'évaluation façon
  « Assessment » de GAS : distance de features entre tuile convertie et distribution FFPE,
  rejet ou marquage des conversions aberrantes avant inférence. Effort : 3 jours.
- Constat : conversion déterministe, sans incertitude. Amélioration : propager le MC Dropout
  de Pathos Pro après conversion et comparer la dispersion avant et après (mesuré dans
  l'expérience A de ce rapport). Effort : inclus dans l'expérience.
- Constat `Data_preprocess/create_patches.py:64` : segmentation par seuil de saturation sans
  rejet des artefacts de congélation (glace, replis, épaisseur). Amélioration : filtre
  d'artefacts avant conversion (voir audit TRIDENT, GrandQC). Effort : 1 jour.
- Constat : coût CPU de 1 s par tuile. Amélioration : export ONNX ou TorchScript en fp16 sur
  GPU, tuiles de 512 px (ce que les poids ont vu), traitement par lots. Effort : 1 jour.

## Risques

- `environment.yml` du dépôt vise des versions anciennes (torch 1.x) ; le générateur charge
  et tourne sous torch 2.13 (vérifié), mais l'entraînement (`train.py`, visdom, dominate)
  n'a pas été testé ici.
- Les poids « 5_net_G » sont un checkpoint précoce ; rien dans le dépôt ne dit s'il
  correspond aux résultats de l'article.
- Domaine : aucun modèle sein ni ganglion ; le poumon est un proxy. La magnification des
  patchs d'entraînement n'est pas normalisée en µm/px (niveau 0 de lames TCGA hétérogènes).
- Les licences des poids ne sont pas écrites.
