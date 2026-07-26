# Scènes 3D d'architecture — Détection de cancer en histopathologie

7 scènes 3D animées (Blender 4.5.1 LTS, EEVEE Next), charte medtech sobre :
fond `#0a0e17`, backbone bleu nuit `#1F3864` à arêtes émissives cyan, tête MLP ocre `#b07c2e`,
flux blanc-cyan, deux area lights rasantes, léger bloom, caméra en orbite lente amortie
(300 frames), rendu 1920×1080 à 30 fps, MP4 par scène. Géométrie = primitives uniquement.

## Correspondance scènes ↔ sections du mémoire

| # | Scène | Contenu | Fichiers | Section mémoire |
|---|-------|---------|----------|-----------------|
| 1 | Pipeline global | patch 96×96×3 → backbone → GAP → vecteur 768 → tête MLP → sigmoïde P(cancer) ; pulse lumineux en boucle | `scene_01.blend` / `.mp4` / `.png` | **2.2** (architecture, vue d'ensemble) |
| 2 | Backbone ConvNeXt-Tiny | stem conv 4×4 s4 ; 4 stages (spatial 24→12→6→3, canaux 96→192→384→768) ; downsampling 2×2 s2 ; noyaux depthwise 7×7 pad 3 ; section↓ / épaisseur (canaux)↑ | `scene_02.*` | **2.2.2** (backbone) |
| 3 | Tête MLP résiduelle | Linear 768→256 · BN · GELU · Dropout 0.3 · Linear 256→256 · BN ; shortcut Linear 768→256 en arc ; addition ; GELU · Dropout · Linear 256→1 → sigmoïde ; colonnes de ~16 neurones | `scene_03.*` | **2.2.3** (tête de classification résiduelle) |
| 4 | Test Time Augmentation | 5 vues (original, flip H, flip V, rotation 90°, transposée) agrégées en moyenne ; AUC 0.9974 → 0.9979 | `scene_04.*` | **2.4.2** (TTA) |
| 5 | Monte Carlo Dropout | 30 passes, nuage de probabilités, écart-type = incertitude ; 10 % plus incertains → 47 % des erreurs | `scene_05.*` | **2.4.3** (quantification d'incertitude) |
| 6 | FAISS + t-SNE | espace 768D projeté en 3D, séparation cancer/sain, 5 plus proches voisins d'une requête ; precision@5 = 0.979 | `scene_06.*` | **2.4.x** (explicabilité par similarité — FAISS/t-SNE) |
| 7 | MIL / lame entière | sac de tuiles (Camelyon16), attention gated ABMIL, foyer tumoral, attention extrêmement concentrée ; AUC 0.9954 | `scene_07.*` | **2.5** (extension aux lames entières / MIL) |

> La scène 6 (FAISS/t-SNE) n'avait pas de numéro de sous-section fourni ; à rattacher à la sous-section explicabilité/similarité de la partie 2.4 (numéro à confirmer dans le plan).

## Fichiers

- `mcv_common.py` — module commun (charte, matériaux, lumières, caméra orbite, bloom, rendu).
- `s01_pipeline.py` … `s07_mil.py` — un script par scène (géométrie → matériaux → lumières → caméra → animation → rendu).
- `scene_0X.blend` — projet Blender de chaque scène.
- `scene_0X.png` — image de contrôle (frame 1, 1920×1080).
- `scene_0X.mp4` — animation orbite (300 frames, 30 fps, 1920×1080, H264).
- `annexes_log.md` — journal de production (réussites, échecs, raisons).

## Reproduire un rendu

```
blender --background --factory-startup --python s01_pipeline.py            # PNG de contrôle + .blend
set DO_MP4=1 && blender --background --factory-startup --python s01_pipeline.py   # + MP4 (300 frames)
```

## Valeurs d'architecture (exactes, non inventées)

ConvNeXt-Tiny : stem conv 4×4 stride 4 ; stages spatial 24→12→6→3, canaux 96→192→384→768 ;
downsampling conv 2×2 stride 2 ; noyaux depthwise 7×7 padding 3. Tête : 768→256→256→1, dropout 0.3,
shortcut Linear 768→256, GELU, BatchNorm. TTA ×5 : AUC 0.9974 → 0.9979. MC Dropout : 30 passes,
10 % plus incertains → 47 % des erreurs. FAISS : precision@5 = 0.979 sur embeddings 768D. MIL ABMIL+UNI
sur Camelyon16 : AUC 0.9954.
