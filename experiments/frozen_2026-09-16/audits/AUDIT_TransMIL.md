# Audit TransMIL (audit court)

Dépôt : szc19990412/TransMIL, https://github.com/szc19990412/TransMIL, commit
`9d6aee57c7c72375fb9132dc58cd8c9b0f0a949c` (2023-06-14), cloné le 2026-09-16
(`git clone --depth 1`), dans `third_party/TransMIL/`.

## Licence

**Aucun fichier LICENSE dans le dépôt** (vérifié : `ls` de la racine donne Camelyon,
dataset_csv, datasets, docs, models, MyLoss, MyOptimizer, README.md, requirements.txt,
train.py, utils). Sans licence, le code est « tous droits réservés » par défaut.
Conséquence pour Pathos Pro : **interdit** d'importer ; l'architecture peut être réécrite
d'après l'article (Shao et al., NeurIPS 2021).

## Arborescence utile

- `models/TransMIL.py` : `TransLayer` avec `NystromAttention` (import ligne 5, instance
  ligne 13), `PPEG` (ligne 29, dim 512), `TransMIL` (ligne 46, `_fc1` 1024 vers 512 ligne 50).
- `train.py`, `MyLoss/`, `MyOptimizer/`, `datasets/` : boucle d'entraînement PyTorch Lightning.
- `Camelyon/` et `dataset_csv/` : découpages Camelyon16.

## Points d'entrée et formats

Entrée : sac de features 1024-d par lame (ResNet50 ImageNet dans l'article, compatibles UNI
par la dimension), projection 512, attention de Nyström, encodage de position pyramidal
(PPEG). Dépendance externe `nystrom_attention` (pip).

## Poids pré-entraînés

Aucun dans le dépôt ; aucun lien de poids dans le README (vérifié par grep « weight »,
« download » : rien d'exploitable).

## Ce qu'on reprend, réécrit, améliore

Rien (pas de licence). Si une baseline transformer était voulue, réécriture d'après
l'article avec `nystrom-attention` (licence MIT à vérifier sur PyPI). Amélioration
proposée par rapport à l'ABMIL : aucune a priori ; sur Camelyon16 l'ABMIL verrouillé donne
0,9954 ± 0,0039, un transformer n'est justifié que si la corrélation spatiale entre tuiles
apporte quelque chose sur les micrométastases, à tester.

## Risques

Absence de licence ; dépôt inactif depuis 2023 ; PyTorch Lightning ancien dans
`requirements.txt`.
