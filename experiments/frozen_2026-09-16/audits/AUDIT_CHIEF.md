# Audit CHIEF (audit court)

Dépôt : hms-dbmi/CHIEF, https://github.com/hms-dbmi/CHIEF, commit
`1abed334e674ad2b6ee0430d1ce7d0b566420bb4` (2026-01-07), cloné le 2026-09-16
(`git clone --depth 1`), dans `third_party/CHIEF/`.

## Licence

Fichier `LICENSE`, premières lignes : « GNU AFFERO GENERAL PUBLIC LICENSE, Version 3,
19 November 2007 ». **AGPLv3** : copyleft étendu à l'usage en réseau. Conséquence pour Pathos
Pro : **interdit** d'importer dans un produit fermé ; relecture seulement.

## Arborescence utile

- `models/CHIEF.py` : modèle d'agrégation de lame ; `models/ctran.py` : encodeur CTransPath
  (timm modifié).
- `Get_CHIEF_patch_feature.py`, `Get_CHIEF_WSI_level_feature.py`,
  `Get_CHIEF_WSI_level_feature_batch.py` : extraction de features de patch et de lame.
- `Downstream/` : tâches aval (origine tumorale, etc.), `example/`, `example_csv/`, `configs/`.
- `README.md` : installation d'un `timm` modifié depuis Google Drive (ligne 57), poids sur
  demande d'accès Google Drive (ligne 78) ou images Docker (ligne 22,
  hub.docker.com/r/chiefcontainer/chief/), fichiers `CHIEF_CTransPath.pth` (ligne 102) et
  `CHIEF_pretraining.pth` (ligne 134).

## Points d'entrée et formats

Encodeur de patch CTransPath (Swin modifié, 768-d) puis agrégateur CHIEF pré-entraîné au
niveau lame (texte et attention). Entrée des scripts : dossiers de patchs ; sortie : features
de patch puis de lame.

## Poids pré-entraînés

Disponibles **sur demande** (formulaire Google Drive, README ligne 78) ou dans des images
Docker (README ligne 22). Non téléchargés cette nuit (accès conditionné, licence AGPL).
Organes : pan-cancer d'après l'article (Wang et al., Nature 2024), non vérifié dans le code.

## Ce qu'on reprend, réécrit, améliore

Rien (AGPLv3, `timm` modifié non standard). Idée à retenir seulement : un encodeur de lame
pré-entraîné donne un vecteur par lame sans réentraîner l'agrégateur ; pour Pathos Pro,
l'équivalent ouvert serait un encodeur de lame sous licence permissive, à instruire.

## Risques

AGPLv3 ; dépendance à un `timm` patché distribué hors PyPI (README ligne 57) ; poids sous
contrôle d'accès.
