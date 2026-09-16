# Audit H-optimus-0

Dépôt de code : bioptimus/releases, https://github.com/bioptimus/releases, commit
`218eb7e2754123a7cf47d3a4e3222fad20a7c611` (2024-08-08), cloné le 2026-09-16, dossier
`models/h-optimus/v0/`. Poids : https://huggingface.co/bioptimus/H-optimus-0.

## Licence

Fichier `models/h-optimus/v0/LICENSE.md`, extrait exact : « Apache License, Version 2.0,
January 2004, http://www.apache.org/licenses/ ». La fiche Hugging Face porte l'étiquette
`license:apache-2.0` (API `api/models/bioptimus/H-optimus-0`, vérifiée le 2026-09-16).
Conséquence pour Pathos Pro : **importable et utilisable commercialement**, avec mention et
copie de la licence. C'est la seule voie de remplacement d'UNI (CC BY-NC-ND) déjà retenue
dans le projet.

## Arborescence utile

- `models/h-optimus/v0/README.md` : fiche du modèle, jeu d'entraînement, résultats.
- `models/h-optimus/v0/LICENSE.md` : Apache 2.0.
- `README.md` (racine) et `logo.png`.
- Le dépôt ne contient **aucun code Python** : ni script d'extraction, ni transformation,
  ni exemple. Tout passe par `timm` et Hugging Face.

## Points d'entrée et formats

D'après la fiche Hugging Face (lue le 2026-09-16 par requête web, le dépôt étant « gated ») :
chargement `timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True,
init_values=1e-5, dynamic_img_size=False)` ; entrée 224 x 224 px ; normalisation
`mean = (0.707223, 0.578729, 0.703617)`, `std = (0.211883, 0.230117, 0.177517)` ; sortie de
dimension **1536** ; inférence recommandée en précision mixte
(`torch.autocast(device_type="cuda", dtype=torch.float16)`). Ces mêmes constantes figurent
dans TRIDENT, `trident/patch_encoder_models/load.py:1282-1283` (classe
`HOptimus0InferenceEncoder`, ligne 1233), ce qui les recoupe.

Architecture d'après `README.md` du dépôt de code : ViT-g/14 avec 4 registres, 40 blocs,
24 têtes, embedding 1536, entraîné sur plus de 500 000 lames H&E propriétaires (section
« Dataset and model training »). Le README ne donne pas le nombre de paramètres ; l'ordre de
grandeur d'un ViT-g/14 est de 1,1 milliard (chiffre de la littérature, non vérifié ici).

Résultats publiés dans le README pour notre tâche : détection de métastases mammaires en
ganglion, ABMIL, AUC 0,989 (0,003) sur Camelyon16 et 0,934 (0,006) sur SLN-Breast, contre
UNI 0,968 (0,008) et 0,965 (0,008) (tableau « Slide-level evaluations »). À rapporter tel
quel, jamais comme une mesure de Pathos Pro.

## Poids pré-entraînés

Disponibles sur Hugging Face, **accès « gated »** (acceptation des conditions et jeton
requis) : `pytorch_model.bin` et `config.json` listés par l'API ; taille non lisible sans
jeton (`resolve/main/model.safetensors` renvoie HTTP 401 sans jeton). Aucun jeton n'est
présent sur ce poste : **poids non téléchargés cette nuit**.

VRAM en fp16 : non documentée dans le dépôt ; ordre de grandeur d'un ViT-g de 1,1 milliard de
paramètres, environ 2,2 Go de poids en fp16 plus les activations, à mesurer sur la station
prévue. Non mesuré ici (aucun GPU).

## Ce qu'on reprend tel quel

Rien à importer : il n'y a pas de code. On reprend les constantes de normalisation et
l'appel `timm` de la fiche, à écrire dans `src/pathos/encodeurs/hoptimus0.py` le jour où le
jeton est posé.

## Ce qu'on réécrit

L'extracteur de features de Pathos Pro (`pathos/lame_entiere.py`, `ExtracteurUNI`,
ligne 234) pour accepter un second encodeur, dimension 1536 au lieu de 1024, et un ABMIL
neuf entraîné sur ces features (le pipeline verrouillé reste intact).

## Ce qu'on améliore

- Constat : aucun exemple de calcul par lots ni de gestion mémoire dans le dépôt.
  Amélioration : extracteur par lots avec autocast fp16 et repli CPU fp32 sur
  sous-échantillon, journalisé. Effort : 1 jour.
- Constat : la fiche recommande `dynamic_img_size=False`, donc entrée fixe 224 px.
  Amélioration : lier explicitement la tuile de 224 px à une échelle physique (notre facteur
  de lecture en µm/px) plutôt qu'à un « 20x » nominal. Effort : inclus dans l'extracteur.

## Risques

- Accès conditionné à une inscription Hugging Face : à faire par le porteur du projet.
- Modèle de 1,1 milliard de paramètres : impraticable sur CPU en routine (extemporané).
- Le dépôt de code n'a pas bougé depuis 2024-08-08 ; H-optimus-1, plus récent, est sous une
  autre licence (non commerciale) et n'est pas une option.
