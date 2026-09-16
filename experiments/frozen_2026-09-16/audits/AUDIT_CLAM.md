# Audit CLAM

Dépôt : mahmoodlab/CLAM, https://github.com/mahmoodlab/CLAM, commit
`53e2409d4a8189c682c173382964a85f114f923c` (2025-04-14), cloné le 2026-09-16
(`git clone --depth 1`), dans `third_party/CLAM/`.

## Licence

Fichier `LICENSE.md`, première ligne : « ### GNU GENERAL PUBLIC LICENSE, Version 3,
29 June 2007 ». **GPLv3** : tout logiciel qui incorpore ce code doit être distribué sous
GPLv3. Conséquence pour Pathos Pro : **aucun fichier importé dans `src/pathos/`**, relecture
pour documenter ce qui diffère de notre pipeline et réécriture indépendante de ce qu'on
voudrait reprendre.

## Arborescence utile

- `create_patches_fp.py` : segmentation tissulaire et découpe, écrit des coordonnées en h5.
- `wsi_core/WholeSlideImage.py` : lecture OpenSlide, `segmentTissue` (ligne 91), contours.
- `extract_features_fp.py` : extraction de features par lots depuis les coordonnées.
- `models/builder.py` : fabrique d'encodeurs (`get_encoder`, ligne 39).
- `models/model_clam.py` : réseaux d'attention (`Attn_Net` ligne 15, `Attn_Net_Gated`
  ligne 41) et modèles CLAM (`CLAM_SB` ligne 77).
- `models/model_mil.py` : baselines MIL.
- `main.py`, `eval.py`, `create_splits_seq.py` : entraînement, évaluation, découpages.
- `create_heatmaps.py` : cartes d'attention.

## Points d'entrée et formats

- Segmentation (`wsi_core/WholeSlideImage.py:91-154`) : conversion HSV (ligne 146), flou
  médian sur la saturation (ligne 147, `mthresh`), seuil binaire fixe (ligne 154, `sthresh`)
  ou Otsu si `use_otsu` (ligne 152). Défauts du script : `sthresh` 8, `mthresh` 7, `close` 4,
  `use_otsu` False (`create_patches_fp.py:50` et `:279`) ; filtres de contours `a_t` 100,
  `a_h` 16, `max_n_holes` 8 (`create_patches_fp.py:52`). Note : le défaut interne de la
  méthode est `sthresh` 20 (`WholeSlideImage.py:91`), le script le remplace par 8.
- Découpe : `patch_size` 256, `step_size` 256, `patch_level` 0 (`create_patches_fp.py:49`,
  `:55`, `:233-245`). Aucune échelle physique : le niveau 0 est pris tel quel, quel que soit
  le scanner ; la magnification n'est pas lue.
- Features (`extract_features_fp.py`) : encodeurs `resnet50_trunc`, `uni_v1`, `conch_v1`
  (ligne 57 ; `conch_v1_5` en plus dans `models/builder.py:57`, TITAN exige 448 px, ligne 64),
  `target_patch_size` 224 (ligne 60), lots de 256 (ligne 58), sortie h5 (ligne 110) et
  `.pt` par lame (ligne 117). Normalisation d'entrée par constantes mean et std propres à
  l'encodeur (`builder.py:70-72`).
- Modèle (`models/model_clam.py`) : attention non gated (`Attn_Net`, L 1024, D 256,
  lignes 15-17) ou gated (`Attn_Net_Gated`, lignes 41-43), dropout 0,25 (lignes 12 et 38) ;
  `CLAM_SB` (ligne 77) : couche 1024 vers 512 (ligne 83, `size_dict` ligne 81), attention
  gated par défaut (ligne 84-85), `k_sample` 8 patchs positifs et négatifs pour la perte
  d'instance (lignes 71 et 78), `instance_loss_fn` CrossEntropy (ligne 79). Différences avec
  l'ABMIL d'Ilse 2018 et le nôtre (`pathos/lame_entiere.py:60-108`, 361 346 paramètres) :
  CLAM ajoute une perte de clustering d'instances supervisée par les k patchs les plus et
  les moins attendus ; notre ABMIL n'a que la perte de lame.

## Poids pré-entraînés

Aucun poids CLAM dans le dépôt (vérifié : aucun `.pt`, `.pth` ni lien de téléchargement de
modèle CLAM dans `README.md` hors encodeurs tiers). Les encodeurs sont téléchargés depuis
Hugging Face (UNI, CONCH : gated, non commerciaux) ou torchvision (ResNet50 ImageNet).

## Ce qu'on reprend tel quel

Rien (GPLv3).

## Ce qu'on réécrit

- Rien n'est nécessaire au pipeline actuel : Pathos Pro a déjà sa segmentation
  (`pathos/tuilage.py:210`, `masque_tissu`, seuil d'Otsu global sur la saturation, calculé une
  fois sur la vignette), sa découpe avec facteur de lecture en µm/px
  (`pathos/tuilage.py:54`, `facteur_lecture`) et son ABMIL.
- Si la perte d'instance de CLAM se révélait utile, elle serait réécrite à partir de
  l'article (Lu et al., Nature Biomedical Engineering 2021), pas du code.

## Ce qu'on améliore

- Constat `create_patches_fp.py:55` et `WholeSlideImage.py` : découpe au niveau 0 sans
  échelle physique ; deux scanners à 20x et 40x donnent des patchs de champs différents.
  Notre pipeline dérive le facteur de l'échelle (`tuilage.py:54-78`). Rien à reprendre, à
  garder.
- Constat `WholeSlideImage.py:154` : seuil de saturation fixe (8 sur 255) choisi à la main ;
  Otsu optionnel. Notre `masque_tissu` utilise Otsu par défaut, ce qui suit la pâleur d'une
  coupe congelée. À vérifier sur les lames congelées TCGA de cette nuit (couverture
  tissulaire dans `resumes.jsonl`).
- Constat : aucune normalisation de couleur dans tout le dépôt (grep « macenko »,
  « reinhard », « stain » : 0 fichier). Notre Macenko par lame existe ; amélioration
  proposée : vecteurs de référence HES en plus de H&E (safran), effort 2 jours avec des
  lames HES.
- Constat : aucun rejet d'artefacts (replis, glace, flou) ; seuls les trous et l'aire des
  contours sont filtrés (`create_patches_fp.py:52`). Notre pipeline contrôle le flou par
  variance du laplacien (`tuilage.py:201`) ; amélioration : rejet des artefacts de
  congélation avant extraction (voir GrandQC dans l'audit TRIDENT), effort 1 à 2 jours.
- Constat `model_clam.py` : pas de sortie de taille de lésion ; l'attention n'est pas reliée
  à une échelle physique. Amélioration pour notre ABMIL : taille en mm du plus grand foyer
  d'attention, sans catégorie pN. Effort 2 jours.

## Risques

- GPLv3 : tout emprunt de code contamine le produit.
- Lecture par OpenSlide uniquement, magnification non lue : hypothèse implicite « niveau 0 =
  20x » fausse sur beaucoup de scanners.
- Dépendances non figées dans le dépôt (pas de `requirements.txt` à la racine vérifié :
  fichiers `env.yml` ou docs à consulter avant toute exécution).
