# Schémas 3D pédagogiques — présentation mémoire

Style : schéma technique « sous le capot » (référence NN-SVG / PlotNeuralNet) —
fond blanc, dalles empilées, contours Freestyle, caméra orthographique de niveau,
vraies tuiles H&E en texture, valeurs d'architecture exactes.

## À VÉRIFIER : `images/`

| Fichier | Scène | Section mémoire | État |
|---|---|---|---|
| `edu_01.png` | Pipeline global : patch → backbone → GAP → 768 → tête MLP → P(cancer) | 2.2 | à vérifier |
| `edu_02.png` | Backbone ConvNeXt-Tiny : stem, 4 stages, downsampling, depthwise | 2.2.2 | **validé** (4 corrections appliquées) |
| `edu_03.png` | Tête MLP résiduelle : 768→256→256→1, shortcut en arc | 2.2.3 | à vérifier |
| `edu_04.png` | TTA ×5 : 5 vues, moyenne, AUC 0.9974 → 0.9979 | 2.4.2 | à vérifier |
| `edu_05.png` | MC Dropout : 30 passes, σ confiant/incertain, 10 % → 47 % | 2.4.3 | à vérifier |
| `edu_06.png` | FAISS + t-SNE : espace 768D, requête + 5 voisins, precision@5 = 0.979 | 2.4 | à vérifier |
| `edu_07.png` | MIL / ABMIL : sac de tuiles, attention, AUC 0.9954 | 2.5 | à vérifier |

> `edu_07.png` utilise les **vraies données** du modèle :
> `evaluation_pro/wsi_step2_cv/heatmap_input_test_064.npz` (1808 tuiles, coordonnées et
> poids d'attention réels). L'empreinte tissulaire affichée est la vraie forme de la lame test_064.

## Contenu

- `images/` — les 7 rendus 1920×1080 (ce qu'il faut regarder)
- `scripts/` — code reproductible : `edu_common.py` (module commun) + `e01…e07`
- `tex/` — tuiles H&E réelles extraites de `figures/eda/02_sample_images.png`
- `blend/` — projets Blender de chaque scène (ouvrables pour retouche manuelle)

## Régénérer une image

```
blender --background --factory-startup --python scripts/e02_backbone.py
```

Variables d'environnement : `ENGINE=CYCLES|EEVEE`, `SAMPLES=48`, `DO_MP4=1` (animation orbite 300 frames).

## Valeurs d'architecture (exactes, tirées du code du dépôt)

ConvNeXt-Tiny : stem conv 4×4 s4 ; stages 24→12→6→3, canaux 96→192→384→768 ;
blocs 3/3/9/3 ; downsampling conv 2×2 s2 à l'entrée des stages 2, 3 et 4 ;
noyau depthwise 7×7 padding 3 dans chaque stage.
Tête : Linear 768→256 · BN · GELU · Dropout 0.3 · Linear 256→256 · BN, shortcut Linear 768→256,
addition, GELU · Dropout · Linear 256→1 → sigmoïde.
TTA ×5 : AUC 0.9974 → 0.9979 (test verrouillé). MC Dropout : 30 passes, σ 0.0086 (corrects)
vs 0.0160 (erreurs), ×1.86, 10 % → 47 %. FAISS : precision@5 = 0.979.
MIL ABMIL + UNI : AUC 0.9954 ± 0.0039 (5 plis, 129/130 lames).

## Slider avant/après (`slider/`)

Inspiré du slider HistoPLUS d'Owkin : même champ de vision, curseur qui balaie entre
le **tissu H&E brut** et la **carte d'attention du modèle**, sur la lame réelle `test_064`.

- `slider_test_064.gif` — animation (curseur qui balaie)
- `slider_test_064.html` — version interactive (glisser à la souris ou au doigt)
- `make_slider.py` — script de génération

**Limite constatée, à connaître avant de l'utiliser en soutenance :** l'effet visuel est
faible, et c'est *scientifiquement* normal. Le slider d'Owkin impressionne parce qu'il classe
**chaque cellule** (sortie dense, des milliers de points colorés). Ici l'attention ABMIL est
**hyper-focale** : le top 1 % des tuiles porte 99,9 % de l'attention, donc seules ~19 tuiles
sur 1808 s'allument. Les deux côtés du curseur se ressemblent donc beaucoup.

Une piste plus convaincante avec les mêmes données : appliquer le même slider aux cartes
**Grad-CAM** sur un patch PCam (`figures/gradcam/`), qui produisent une carte de chaleur
**dense** sur toute la surface du patch, plus proche du rendu Owkin.

## Animations

Chaque scène s'anime (orbite amortie, 300 frames) avec `DO_MP4=1`. Les MP4 sont produits
dans `blender_scenes/` puis recopiés ici.

## Historique

L'ancien jeu de scènes (style sombre émissif, rejeté) a été **supprimé** du dépôt :
il ne correspondait pas au registre pédagogique attendu.
