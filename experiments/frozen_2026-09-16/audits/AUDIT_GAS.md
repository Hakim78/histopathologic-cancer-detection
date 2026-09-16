# Audit GAS (code de l'article npj Digital Medicine 2025, audit court)

Article : « An end-to-end multifunctional AI platform for intraoperative diagnosis », npj
Digital Medicine 8, 460 (2025), doi 10.1038/s41746-025-01808-7, essai prospectif
ChiCTR2300076555. Section « Code availability » (texte intégral Europe PMC, PMC12277390) :
« The source code for model training is publicly available on GitHub
(https://github.com/LexieK7/GAS). The GAS platform is also accessible as an open-source
software tool at the same link ». Données : lames TCGA publiques, autres cohortes non
accessibles. Plus de 6 700 lames, huit cohortes : sein, thorax, tube digestif, tête et cou,
gynécologie, ganglion, thyroïde.

Dépôt : LexieK7/GAS, https://github.com/LexieK7/GAS, commit
`0b3bce84c15988131b3e2663ab7ce86da181c100` (2025-07-21), cloné le 2026-09-16
(`git clone --depth 1`, 119 Mo), dans `third_party/GAS/`.

## Licence

**Aucun fichier LICENSE à la racine.** Le module `1.FS2FFPE/LICENSE` reprend la licence BSD
de CUT (« Copyright (c) 2020, Taesung Park and Jun-Yan Zhu, All rights reserved.
Redistribution and use in source and binary forms, with or without modification, are
permitted... »), qui couvre le code hérité de CUT, pas les ajouts des auteurs. Le module
`2.Quality` charge les poids UNI (`train_adapter.py:143-144`, `vit_large_patch16_224`,
`pytorch_model.bin` d'UNI), donc CC BY-NC-ND en pratique. Conséquence pour Pathos Pro :
**à traiter comme non importable** tant que les auteurs n'ont pas posé de licence ; le
principe (module d'évaluation de la qualité de l'image générée) est repris, pas le code.

## Arborescence utile

- `1.FS2FFPE/` : CUT modifié ; `models/networks.py:1214-1220` crée un modèle CLIP ViT-B-32
  (QuiltNet, poids Hugging Face `wisdomik/QuiltNet-B-32`, README ligne 58) pour un vecteur de
  texte qui guide le style ; `.cuda()` codé en dur (ligne 1219) ; `options/base_options.py`
  : `load_size` 542, `crop_size` 512 (lignes 54 et 55), netG `resnet_9blocks` (ligne 38).
- `2.Quality/` : `train.py`, `train_adapter.py` (adaptateur sur UNI), `test.py` (AUC et
  exactitude, ligne 17), `visual.py`.
- `3.GAS platform/` : serveur Flask (`flask_imageHD.py`, `flask_region.py`), visionneuse
  Java (`sliceViewGadget.jar`), `checkpoints/F2HE_512_fast/` qui ne contient que
  `test_opt.txt` (4 ko) : **les poids du générateur ne sont pas dans le dépôt**, le README
  (ligne 60) dit qu'ils sont « placés » là sans lien de téléchargement.
- `4.Video/`, `Overview.tif`.

## Points d'entrée et formats

Génération : CUT ResNet-9 guidé par un embedding de texte CLIP, patchs 512 px (crop 512).
Qualité : classifieur binaire sur UNI (adaptateur), seuil décidé sur une courbe ROC
(`2.Quality/test.py:17`). Plateforme : Flask et visionneuse Java.

## Poids pré-entraînés

Générateur : non fournis dans le dépôt (dossier `checkpoints/F2HE_512_fast` sans `.pth`).
QuiltNet : Hugging Face `wisdomik/QuiltNet-B-32`. UNI : gated, non commercial. Aucun poids
de qualité fourni.

## Ce qu'on reprend, réécrit, améliore

Rien à importer. Principes retenus pour Pathos Pro : (1) un module d'évaluation de la qualité
de l'image convertie, avant inférence, avec un encodeur permissif (H-optimus-0) à la place
d'UNI ; (2) un guidage de style explicite (texte ou vecteur de référence HES) plutôt qu'un
style implicite. Effort : 3 à 5 jours avec GPU pour reproduire le module qualité sur nos
tuiles converties.

## Risques

Absence de licence à la racine ; dépendance à UNI (non commerciale) et à un CLIP tiers ;
`.cuda()` codé en dur ; poids du générateur absents.
