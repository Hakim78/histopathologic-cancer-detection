# Audit UNI (pour mémoire et comparaison uniquement)

Dépôt : mahmoodlab/UNI, https://github.com/mahmoodlab/UNI, commit
`42715efc11722a496e0a67f3369505a8f277206c` (2025-03-25), cloné le 2026-09-16
(`git clone --depth 1`), dans `third_party/UNI/`. Poids : https://huggingface.co/MahmoodLab/UNI
(étiquette `license:cc-by-nc-nd-4.0`, accès gated, vérifié par l'API le 2026-09-16).

## Licence

Fichier `LICENSE`, première ligne : « # Attribution-NonCommercial-NoDerivatives 4.0
International ». **CC BY-NC-ND 4.0** pour le code et les poids. Conséquence pour Pathos Pro :
**interdit** dans `src/pathos/` ; rien n'en est réutilisé. C'est la raison pour laquelle le
projet a déjà retenu H-optimus-0 (Apache 2.0) comme voie de migration. Le pipeline verrouillé
(UNI gelé + ABMIL) reste un résultat de recherche, non un composant du produit.

## Arborescence utile

- `uni/get_encoder/get_encoder.py` : `get_encoder` (ligne 56), constantes de normalisation
  (`imagenet` mean (0.485, 0.456, 0.406) std (0.229, 0.224, 0.225), ligne 13 ; `uniform`
  0,5, ligne 16), presets par nom d'encodeur (ligne 32).
- `README.md`, `README_old.md`, `notebooks/`, `assets/`, `setup.py`.

## Points d'entrée et formats

Entrée 224 px, normalisation ImageNet, sortie 1024-d (ViT-L/16). Chargement par `timm`
depuis Hugging Face (gated). Sans jeton sur ce poste : aucune extraction possible cette nuit.

## Poids pré-entraînés

Hugging Face MahmoodLab/UNI : `pytorch_model.bin`, gated, non commercial. Non téléchargés.

## Ce qu'on reprend, réécrit, améliore

Rien à reprendre (licence). Comparaison à documenter seulement : dans le README de
H-optimus-0, UNI donne 0,968 (0,008) sur Camelyon16 et 0,965 (0,008) sur SLN-Breast en
ABMIL, contre 0,989 et 0,934 pour H-optimus-0.

## Risques

Toute présence de code ou de poids UNI dans un produit commercial est une violation de
licence. Les features UNI déposées à côté des lames (`_uni.npy`) sont des dérivés du modèle :
même régime.
