> **Étude archivée.** Cette page est l'ancien README : l'étude détaillée du CNN à l'échelle du patch (ConvNeXt-Tiny sur PatchCamelyon). Le produit complet est décrit dans le [README principal](../../README_FR.md).

<div align="center">

# 🔬 Détection de Cancer Histopathologique avec ConvNeXt

### AUC de 0,9979 sur test verrouillé, validée par validation croisée à 5 plis

<img src="../../figures_v2/gradcam/01_gradcam_comparison.png" alt="Visualisation Grad-CAM : Interprétabilité du modèle sur tissu histopathologique" width="100%"/>

<br/>

[![AUC-ROC](https://img.shields.io/badge/AUC--ROC-0.9979-brightgreen?style=for-the-badge&logo=target)](#-ré-évaluation-rigoureuse-v2-test-verrouillé--validation-croisée-5-plis)
[![Accuracy](https://img.shields.io/badge/Précision-98.47%25-blue?style=for-the-badge&logo=checkmarx)](#-ré-évaluation-rigoureuse-v2-test-verrouillé--validation-croisée-5-plis)
[![F1-Score](https://img.shields.io/badge/F1--Score-0.9810-orange?style=for-the-badge)](#-ré-évaluation-rigoureuse-v2-test-verrouillé--validation-croisée-5-plis)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/Licence-MIT-yellow?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](../../LICENSE)
[![HuggingFace](https://img.shields.io/badge/🤗_Modèle-HuggingFace-FFD21E?style=for-the-badge)](https://huggingface.co/hakim78/Cancer_pathos)

<br/>

**Un pipeline de deep learning pour la classification binaire de métastases cancéreuses dans des patches de tissu histopathologique, construit avec ConvNeXt-Tiny et une tête de classification résiduelle personnalisée. Inclut une interprétabilité complète via l'analyse Grad-CAM et la validation de l'attention centrale PCam.**

[🇬🇧 English Version](cnn-patch.md)

</div>

---

## 📑 Table des matières

- [Points forts](#-points-forts)
- [Architecture](#-architecture)
- [Jeu de données](#-jeu-de-données)
- [Analyse exploratoire des données](#-analyse-exploratoire-des-données)
- [Augmentation des données](#-augmentation-des-données)
- [Entraînement](#-entraînement)
- [Résultats](#-résultats)
- [Interprétabilité et explicabilité](#-interprétabilité-et-explicabilité)
- [Lames entières (MIL Camelyon16)](#-extension-aux-lames-entières-mil-camelyon16)
- [Comparaison avec l'état de l'art](#-comparaison-avec-létat-de-lart)
- [Installation et utilisation](#-installation-et-utilisation)
- [Structure du projet](#-structure-du-projet)
- [Leçons apprises](#-leçons-apprises)
- [Travaux futurs](#-travaux-futurs)
- [Citation](#-citation)
- [Remerciements](#-remerciements)
- [Auteur](#-auteur)

---

## 🌟 Points forts

| Caractéristique | Détails |
|:----------------|:--------|
| 🏆 **Résultat sur test verrouillé** | AUC-ROC de 0,9979 sur un test strictement tenu à l'écart (33 004 patches), IC 95 % [0,9975 ; 0,9982] |
| 🧠 **Architecture moderne** | Backbone ConvNeXt-Tiny avec tête résiduelle personnalisée |
| 🔍 **Explicabilité complète** | Grad-CAM, analyse contrefactuelle, validation de l'attention centrale |
| ⚡ **Entraînement efficace** | Précision mixte (AMP), cosine annealing, focal loss |
| 📊 **Évaluation rigoureuse** | Test verrouillé, validation croisée 5 plis (0,9975 ± 0,0001), IC bootstrap, calibration |
| 🔬 **Extension lame entière** | ABMIL + UNI sur Camelyon16 : AUC test 0,9954 ± 0,0039 sur 5 plis (129 lames) |
| 🔄 **Test Time Augmentation** | TTA à 5 augmentations, +4,5 points de base, gain significatif (DeLong z = 6,62, p = 3,5e-11) |
| 📦 **Model Hub** | Poids disponibles sur [HuggingFace](https://huggingface.co/hakim78/Cancer_pathos) |

---

## 🏗 Architecture

### Vue d'ensemble du modèle

Le modèle combine un backbone **ConvNeXt-Tiny** pré-entraîné sur ImageNet avec une **tête de classification résiduelle personnalisée** conçue pour la détection binaire de cancer.

```
Image d'entrée [B, 3, 96, 96]
         │
         ▼
┌─────────────────────────────┐
│   Backbone ConvNeXt-Tiny    │
│  (Pré-entraîné ImageNet)    │
│                             │
│  Stage 1:  96 ch,  3 blocs  │
│  Stage 2: 192 ch,  3 blocs  │
│  Stage 3: 384 ch,  9 blocs  │
│  Stage 4: 768 ch,  3 blocs  │
└──────────┬──────────────────┘
           │
           ▼
   Global Average Pooling
        [B, 768]
           │
           ▼
┌─────────────────────────────┐
│  Tête de Classification     │
│       Résiduelle            │
│                             │
│  Linear(768 → 256)          │
│  BatchNorm → GELU           │
│  Dropout(0.3)               │
│         │                   │
│         ├──── Résiduel ───┐ │
│         ▼                 │ │
│  Linear(256 → 256)        │ │
│  BatchNorm → GELU         │ │
│         ▼                 │ │
│       (+) ◄───────────────┘ │
│         │                   │
│  Linear(256 → 1)            │
└──────────┬──────────────────┘
           │
           ▼
     Sortie : Logits [B, 1]
```

### Choix de conception

| Composant | Choix | Justification |
|:----------|:------|:--------------|
| **Backbone** | ConvNeXt-Tiny | Biais inductifs forts pour les motifs spatiaux, robuste au bruit histopathologique |
| **Tête** | FC résiduel | Meilleur flux de gradient, moins de surapprentissage qu'une tête linéaire simple |
| **Loss** | Focal Loss (α=0.25, γ=2.0) | Gère le déséquilibre de classes, se concentre sur les exemples difficiles |
| **Optimiseur** | AdamW (lr=1e-4, wd=1e-5) | Décroissance du poids découplée pour une meilleure généralisation |
| **Scheduler** | CosineAnnealingLR | Décroissance douce de 1e-4 à 1e-7 sur tout l'entraînement |
| **Paramètres** | 28.3M (tous entraînables) | Le fine-tuning complet surpasse le backbone gelé |

---

## 📊 Jeu de données

Ce projet utilise le jeu de données **PatchCamelyon (PCam)** de la compétition Kaggle [Histopathologic Cancer Detection](https://www.kaggle.com/c/histopathologic-cancer-detection).

| Propriété | Valeur |
|:----------|:-------|
| **Images totales** | 220 025 |
| **Taille d'image** | 96 × 96 × 3 (RGB) |
| **Tâche** | Classification binaire (cancer vs. non-cancer) |
| **Région diagnostique** | Centre 32 × 32 pixels |
| **Non-Cancer (classe 0)** | 130 908 (59.5%) |
| **Cancer (classe 1)** | 89 117 (40.5%) |
| **Ratio de déséquilibre** | 1.47:1 |
| **Split entraînement** | 154 017 (70%), stratifié |
| **Split validation** | 33 004 (15%), stratifié |
| **Split test verrouillé** | 33 004 (15%), stratifié, utilisé une seule fois |

> **Note :** Dans PatchCamelyon, un label positif indique que la **région centrale de 32×32 pixels** contient au moins un pixel de tissu tumoral. C'est une contrainte de domaine essentielle qui a influencé ma stratégie d'augmentation et la validation Grad-CAM.

---

## 🔎 Analyse exploratoire des données

### Distribution des classes

<div align="center">
<img src="../../figures/eda/01_class_distribution.png" alt="Distribution des classes" width="70%"/>
<p><em>Figure 1 : Distribution des classes montrant un déséquilibre modéré (59.5% vs 40.5%), traité avec la Focal Loss.</em></p>
</div>

### Échantillons d'images

<div align="center">
<img src="../../figures/eda/02_sample_images.png" alt="Échantillons d'images" width="90%"/>
<p><em>Figure 2 : Échantillons représentatifs des deux classes. Les patches cancéreux montrent une morphologie cellulaire irrégulière et des amas de noyaux denses.</em></p>
</div>

### Analyse des canaux RGB

<div align="center">
<img src="../../figures/eda/03_rgb_analysis.png" alt="Analyse RGB" width="85%"/>
<p><em>Figure 3 : Analyse de la distribution des canaux RGB révélant des différences de couleur entre tissu cancéreux et non-cancéreux.</em></p>
</div>

### Distribution de l'intensité des pixels

<div align="center">
<img src="../../figures/eda/04_pixel_intensity.png" alt="Intensité des pixels" width="75%"/>
<p><em>Figure 4 : Histogrammes d'intensité des pixels montrant des motifs de distribution distincts entre les classes.</em></p>
</div>

### Statistiques des images

<div align="center">
<img src="../../figures/eda/05_image_statistics.png" alt="Statistiques des images" width="85%"/>
<p><em>Figure 5 : Statistiques résumées (moyenne, écart-type, asymétrie) sur l'ensemble du jeu de données.</em></p>
</div>

### Analyse du recadrage central

<div align="center">
<img src="../../figures/eda/06_center_crop_analysis.png" alt="Analyse du recadrage central" width="80%"/>
<p><em>Figure 6 : Analyse de la région diagnostique centrale 32×32 vs. le patch complet 96×96, validant le protocole d'étiquetage PCam.</em></p>
</div>

---

## 🔄 Augmentation des données

J'utilise un **pipeline d'augmentation intensif** construit avec [Albumentations](https://albumentations.ai/) pour améliorer la généralisation et prévenir le surapprentissage sur les patches de 96×96 pixels.

### Pipeline d'augmentation

| Catégorie | Transformations | Objectif |
|:----------|:----------------|:---------|
| **Géométrique** | RandomRotate90, HorizontalFlip, VerticalFlip, Transpose, ShiftScaleRotate | Invariance aux rotations/réflexions |
| **Morphologique** | ElasticTransform, GridDistortion, OpticalDistortion | Robustesse aux déformations tissulaires |
| **Couleur** | ColorJitter, HueSaturationValue, CLAHE, RandomBrightnessContrast | Invariance aux variations de coloration |
| **Bruit** | GaussNoise, GaussianBlur | Robustesse au bruit du scanner |
| **Régularisation** | CoarseDropout | Robustesse à l'occlusion |
| **Normalisation** | ImageNet (μ=[0.485, 0.456, 0.406], σ=[0.229, 0.224, 0.225]) | Compatibilité avec le transfer learning |

### Exemples d'augmentation

<div align="center">
<img src="../../figures/augmentation/01_augmentation_examples.png" alt="Exemples d'augmentation" width="90%"/>
<p><em>Figure 7 : Exemples d'échantillons d'entraînement augmentés montrant la diversité des transformations appliquées.</em></p>
</div>

### Transformations individuelles

<div align="center">
<img src="../../figures/augmentation/02_individual_transforms.png" alt="Transformations individuelles" width="90%"/>
<p><em>Figure 8 : Effet de chaque transformation individuelle sur une image exemple.</em></p>
</div>

### Split entraînement/validation

<div align="center">
<img src="../../figures_v2/11_data_split_70_15_15.png" alt="Split Train Val" width="70%"/>
<p><em>Figure 9 : Split stratifié entraînement/validation préservant la distribution des classes.</em></p>
</div>

### Batch d'exemple

<div align="center">
<img src="../../figures/augmentation/04_sample_batch.png" alt="Batch d'exemple" width="90%"/>
<p><em>Figure 10 : Un batch d'entraînement après augmentation et normalisation.</em></p>
</div>

---

## 🏋️ Entraînement

### Configuration d'entraînement

| Paramètre | Valeur |
|:----------|:-------|
| **Époques** | 20 au maximum (modèle final) · 15 au maximum par pli de validation croisée |
| **Taille de batch** | 64 |
| **Optimiseur** | AdamW (lr=1e-4, weight_decay=1e-5) |
| **Scheduler** | CosineAnnealingLR (T_max = époques × étapes par époque, η_min=1e-7) |
| **Fonction de perte** | Focal Loss (α=0.25, γ=2.0) |
| **Précision mixte** | Activée (torch.cuda.amp) |
| **Early Stopping** | Patience = 4 époques, sur l'AUC de validation |
| **GPU** | NVIDIA Tesla T4 |
| **Reproductibilité** | Toutes les seeds fixées à 42 |

### Courbes d'entraînement

<div align="center">
<img src="../../figures_v2/09_learning_curves_final.png" alt="Courbes d'entraînement" width="85%"/>
<p><em>Figure 11 : Perte et précision d'entraînement et de validation sur 50 époques. Convergence régulière avec un surapprentissage minimal.</em></p>
</div>

### Écart de généralisation

<div align="center">
<img src="../../figures_v2/10_generalization_gap_final.png" alt="Écart de généralisation" width="80%"/>
<p><em>Figure 12 : Analyse de l'écart de généralisation montrant que la différence des métriques train-validation reste faible tout au long de l'entraînement.</em></p>
</div>

---

## 📈 Résultats

### Métriques résumées : run v1 (jeu de validation)

> Ce sont les métriques de **validation** du premier run. Elles ont aussi servi à l'arrêt précoce, ce qui les rend légèrement optimistes. Les chiffres défendables sont ceux du test verrouillé, présentés dans la [Ré-évaluation rigoureuse](#-ré-évaluation-rigoureuse-v2-test-verrouillé--validation-croisée-5-plis).

| Métrique | Sans TTA | Avec TTA (×5) | Δ |
|:---------|:--------:|:-------------:|:-:|
| **AUC-ROC** | 0.9980 | **0.9983** | +0.03% |
| **Exactitude** | 98.57% | **98.67%** | +0.10% |
| **F1-Score** | - | **0.9835** | - |
| **Score de Brier** | - | **0.0110** | - |

### Résumé des métriques

<div align="center">
<img src="../../figures/evaluation/08_metrics_summary.png" alt="Résumé des métriques" width="85%"/>
<p><em>Figure 13 : Tableau de bord récapitulatif des métriques.</em></p>
</div>

### Matrice de confusion

<div align="center">
<img src="../../figures/evaluation/01_confusion_matrix.png" alt="Matrice de confusion" width="60%"/>
<p><em>Figure 14 : Matrice de confusion sur le jeu de validation (44 005 échantillons). VN=25 936 | FP=246 | FN=339 | VP=17 484.</em></p>
</div>

### Courbe ROC

<div align="center">
<img src="../../figures/evaluation/02_roc_curve.png" alt="Courbe ROC" width="65%"/>
<p><em>Figure 15 : Courbe ROC sur le jeu de validation du run v1. AUC = 0,9983. La valeur sur test verrouillé est 0,9979.</em></p>
</div>

### Courbe Précision-Rappel

<div align="center">
<img src="../../figures/evaluation/03_precision_recall_curve.png" alt="Courbe Précision-Rappel" width="65%"/>
<p><em>Figure 16 : Courbe Précision-Rappel démontrant des performances solides même avec un déséquilibre de classes.</em></p>
</div>

### Courbe de calibration

<div align="center">
<img src="../../figures/evaluation/04_calibration_curve.png" alt="Courbe de calibration" width="65%"/>
<p><em>Figure 17 : Courbe de calibration (diagramme de fiabilité), run v1 sur le split de validation (score de Brier = 0,0110). Sur le test verrouillé, le score de Brier est de 0,0172.</em></p>
</div>

### Embeddings de caractéristiques (t-SNE)

<div align="center">
<img src="../../figures_v2/embeddings/01_tsne_2d.png" alt="t-SNE 2D" width="70%"/>
<p><em>Figure 18 : Visualisation t-SNE 2D des caractéristiques ConvNeXt à 768 dimensions. La séparation nette des classes confirme des représentations apprises de qualité.</em></p>
</div>

> 💡 **t-SNE 3D interactif :** Une visualisation 3D interactive est disponible dans [`figures/evaluation/06_tsne_3d.html`](../../figures/evaluation/06_tsne_3d.html), ouvrez-la dans votre navigateur.

### Analyse des erreurs

<div align="center">
<img src="../../figures_v2/14_error_analysis.png" alt="Analyse des erreurs" width="85%"/>
<p><em>Figure 19 : Analyse des échantillons mal classifiés. La plupart des erreurs surviennent sur des cas ambigus aux frontières de classes.</em></p>
</div>

---

## 🧪 Ré-évaluation rigoureuse (v2, test verrouillé + validation croisée 5 plis)

> **Pourquoi une v2 ?** Les métriques ci-dessus (AUC 0,9983) ont été mesurées sur le **jeu de validation**, qui servait aussi à l'arrêt précoce, ce qui les rend légèrement optimistes. Pour rapporter un chiffre défendable et de niveau publication, le modèle a été ré-évalué avec un **jeu de test strictement verrouillé** et une **validation croisée stratifiée à 5 plis**.

**Protocole.** Découpage 70 % / 15 % / 15 % (stratifié, seed 42). Le **jeu de test (15 %, 33 004 patchs) est verrouillé** : jamais utilisé pour l'entraînement, la sélection d'epoch ou le choix des hyperparamètres, et ouvert une seule fois pour les métriques finales. La robustesse a d'abord été estimée par validation croisée 5 plis sur la portion entraînement+validation (hyperparamètres identiques, arrêt précoce sur la validation de chaque pli).

| Métrique | CV 5 plis (moy. ± σ) | Test verrouillé, TTA ×5 | Test, sans TTA |
|:---------|:--------------------:|:------------------------:|:---------------:|
| **AUC-ROC** | 0,9975 ± 0,0001 | **0,9979** | 0,9974 |
| **Précision (Accuracy)** | 0,9821 ± 0,0008 | **0,9847** | 0,9827 |
| **F1-Score** | 0,9778 ± 0,0010 | **0,9810** | 0,9787 |
| **Score de Brier** | 0,0212 ± 0,0005 | **0,0172** | 0,0183 |
| **Sensibilité** | 0,9753 ± 0,0015 | **0,9794** | 0,9779 |
| **Spécificité** | 0,9867 ± 0,0006 | **0,9882** | 0,9860 |

<div align="center">
<img src="../../figures_v2/02_roc_cv_confidence.png" alt="ROC sur les 5 plis de validation croisée" width="90%"/>
<p><em>Courbes ROC sur les 5 plis (AUC moyenne 0,9975 ± 0,0001). Le panneau de droite agrandit le coin supérieur gauche, où la bande de confiance ±1σ devient visible.</em></p>
</div>

<div align="center">
<img src="../../figures_v2/04_confusion_matrix_test.png" alt="Matrice de confusion sur le test verrouillé" width="90%"/>
<p><em>Matrice de confusion sur le test verrouillé (33 004 patchs) : VN=19 405 | FP=231 | FN=275 | VP=13 093, soit une sensibilité de 97,94 % et une spécificité de 98,82 %.</em></p>
</div>

<div align="center">
<img src="../../figures_v2/03_calibration_reliability.png" alt="Calibration sur le test verrouillé" width="65%"/>
<p><em>Diagramme de fiabilité sur le test verrouillé : Brier = 0,0172, ECE = 0,0449, probabilités bien calibrées.</em></p>
</div>

**Significativité du TTA.** Sur le test verrouillé, le TTA ×5 améliore toutes les métriques ; le gain est **statistiquement significatif** (test de DeLong sur l'AUC : z = 6,62, p < 10⁻⁴ ; bootstrap apparié p < 0,05 pour les six métriques) mais **d'amplitude négligeable** (+0,0005 d'AUC). Le TTA est donc retenu comme mesure de robustesse/calibration plutôt que comme levier de performance.

> Pipeline reproductible complet dans [`evaluation_pro/`](../../evaluation_pro/) : `cancer-eval-pro.ipynb` (découpage 3 voies, CV 5 plis, test verrouillé), `make_figures_pro.py` (figures publication), `significance_test.py` (DeLong + bootstrap apparié).

---

## 🎲 Quantification de l'incertitude (MC Dropout)

Pour estimer l'incertitude épistémique, j'applique le Monte Carlo Dropout sur le modèle v2 (test verrouillé) : à l'inférence, les couches de dropout restent actives (les BatchNorm et LayerNorm restent figées en mode eval) et le modèle est exécuté 30 fois par patch. La moyenne des 30 sorties sigmoïde donne la prédiction, et leur écart-type donne l'incertitude.

Sur 20 000 patches du test verrouillé (346 erreurs), 30 passes stochastiques chacun :

- **L'incertitude est plus élevée sur les erreurs.** Les patches mal classés ont un écart-type prédictif moyen de 0,0142 contre 0,0085 pour les patches corrects (1,68 fois plus, Mann-Whitney unilatéral p = 5,6e-70).
- **Les erreurs se concentrent près du seuil de décision.** L'écart-type prédictif est minimal aux extrêmes confiants et maximal vers 0,2 et 0,85, mais les 346 erreurs se regroupent dans la bande centrale où le modèle hésite.
- **Un tri simple fonctionne.** En classant les patches par incertitude décroissante et en relisant les 10 % de tête, on capte 20,2 % des erreurs du modèle ; cet ensemble signalé contient 3,50 % d'erreurs contre 1,73 % globalement, soit un enrichissement d'un facteur 2,0. Cela fonde un routage des cas incertains vers le pathologiste.

<div align="center">
<img src="../../figures_v2/uncertainty/02_uncertainty_vs_confidence.png" alt="Incertitude vs probabilité moyenne" width="70%"/>
<p><em>Écart-type prédictif en fonction de la probabilité moyenne. L'incertitude est la plus faible aux extrêmes et culmine vers 0,2 et 0,85, avec un creux à 0,5 ; ce sont les erreurs (en rouge) qui se concentrent près du seuil de décision.</em></p>
</div>

**Limite.** L'incertitude est estimée à partir du dropout de la tête de classification. Le backbone ConvNeXt ayant été entraîné sans stochastic depth (`drop_path_rate = 0`), il reste déterministe et les écarts-types absolus sont faibles. La séparation corrects contre erreurs reste néanmoins hautement significative. Un entraînement futur intégrant un `drop_path_rate` non nul permettrait une quantification d'incertitude sur l'ensemble du réseau.

Code : [`evaluation_pro/regen_v2_kaggle.py`](../../evaluation_pro/regen_v2_kaggle.py) (run de 20 000 patches). Figures : [`figures_v2/uncertainty/`](../../figures_v2/uncertainty). Métriques : [`evaluation_pro/results/explainability_v2.json`](../../evaluation_pro/results/explainability_v2.json). L'ancien `mc_dropout.json` contient un run de 2 000 patches, périmé.

---

## 🔎 Recherche par similarité (FAISS)

Comme outil d'explicabilité par analogie, j'indexe les embeddings 768-d du backbone (les mêmes features que le t-SNE) avec FAISS et je récupère, pour un patch requête, ses cas les plus proches dans une base de référence. Les embeddings sont normalisés en L2 et indexés avec un `IndexFlatIP` exact (le produit interne sur des vecteurs normalisés équivaut à la similarité cosinus), instantané à cette échelle et sans l'approximation d'un index IVF ou PQ.

Dispositif : une base de référence équilibrée de 20 000 patchs d'entraînement, interrogée par 1 000 patchs du test verrouillé (les deux ensembles sont disjoints).

- **Precision@1 = 0,977**, **precision@5 = 0,979** (cancer 0,976, non-cancer 0,982). Environ 98 % des plus proches voisins partagent la vraie classe de la requête.

Cela quantifie ce que le t-SNE montrait seulement visuellement : l'espace d'embedding est structuré sémantiquement, la proximité géométrique correspondant à la classe biologique. Cela fonde une explicabilité par analogie ("voici les cas les plus similaires dans la base").

<div align="center">
<img src="../../figures_v2/similarity/01_similarity_retrieval.png" alt="Recherche par similarité : requêtes et plus proches voisins" width="90%"/>
<p><em>Trois patchs requêtes (gauche) et leurs 5 plus proches voisins. Les requêtes confiantes (cancer, non-cancer) récupèrent des voisins parfaitement homogènes, alors que la requête ambiguë récupère un ensemble mixte.</em></p>
</div>

**Limite.** Le split est au niveau patch et non au niveau lame (WSI), donc des patchs voisins d'une même lame peuvent figurer à la fois dans la base et dans les requêtes, ce qui fait de cette précision une borne supérieure. La base de référence est limitée à PatchCamelyon avec des étiquettes binaires : c'est une preuve de concept et non un outil de recherche de cas clinique. Une version à l'échelle production reposerait sur une base de données vectorielle dédiée de type Qdrant, conteneurisée et déployable dans un environnement d'hébergement de données de santé certifié (HDS).

Code : [`evaluation_pro/faiss_similarity.py`](../../evaluation_pro/faiss_similarity.py). Figures : [`figures_v2/similarity/`](../../figures_v2/similarity). Métriques : [`evaluation_pro/results/faiss_similarity.json`](../../evaluation_pro/results/faiss_similarity.json).

---

## 🔍 Interprétabilité et explicabilité

L'interprétabilité est une pierre angulaire de ce projet. En imagerie médicale, comprendre **pourquoi** un modèle fait une prédiction est aussi important que la prédiction elle-même. J'emploie trois méthodes d'explicabilité complémentaires.

### Visualisation Grad-CAM

Le Gradient-weighted Class Activation Mapping (Grad-CAM) met en évidence les régions les plus influentes pour la décision du modèle.

<div align="center">
<img src="../../figures_v2/gradcam/01_gradcam_comparison.png" alt="Comparaison Grad-CAM" width="100%"/>
<p><em>Figure 20 : Cartes de chaleur Grad-CAM comparant les prédictions de cancer et non-cancer. Le modèle se concentre sur des caractéristiques morphologiques cohérentes avec les critères diagnostiques des pathologistes.</em></p>
</div>

<div align="center">
<img src="../../figures_v2/gradcam/02_gradcam_with_center.png" alt="Grad-CAM avec centre" width="90%"/>
<p><em>Figure 21 : Grad-CAM superposé avec la région diagnostique centrale 32×32 (boîte blanche). L'attention du modèle s'aligne avec le protocole d'étiquetage PCam.</em></p>
</div>

### Validation de l'attention centrale PCam

Les labels du jeu de données PCam sont déterminés par les **32×32 pixels centraux** de chaque patch 96×96. Je valide que le modèle a appris cette contrainte de domaine.

<div align="center">
<img src="../../figures_v2/gradcam/03_center_attention_analysis.png" alt="Analyse de l'attention centrale" width="85%"/>
<p><em>Figure 22 : Analyse du ratio d'attention centre vs. périphérie.</em></p>
</div>

| Classe | Ratio attention centre/périphérie | Interprétation |
|:-------|:---------------------------------:|:---------------|
| **Cancer** | **1,96** | Le modèle se concentre fortement sur la région diagnostique centrale |
| **Non-Cancer** | 0,60 | L'attention ne se concentre pas sur le centre |

Ratios mesurés sur 300 patches.

> Cela valide que le modèle a implicitement appris le protocole d'étiquetage PCam : il concentre son attention sur la région centrale pour les prédictions de cancer, en cohérence avec le schéma d'annotation du ground truth.

### Analyse contrefactuelle

Je masque les régions à forte attention et mesure la chute de confiance de prédiction pour vérifier que le modèle s'appuie véritablement sur les zones mises en évidence.

<div align="center">
<img src="../../figures_v2/gradcam/04_counterfactual_large.png" alt="Analyse contrefactuelle" width="85%"/>
<p><em>Figure 23 : Analyse contrefactuelle sur 250 patches : masquer les 20 % de pixels de plus forte attention fait baisser la probabilité prédite de 0,085 en médiane (moyenne 0,167 ; la distribution est très asymétrique).</em></p>
</div>

**Chute de probabilité en masquant les 20 % de pixels de plus forte attention : médiane 0,085, moyenne 0,167 ; 44 % des patches baissent de plus de 0,1, 9,6 % de plus de 0,5.**

Cela confirme que les visualisations Grad-CAM ne sont pas des artefacts : le modèle utilise véritablement ces régions pour ses prédictions.

### Explicabilité des erreurs

<div align="center">
<img src="../../figures_v2/gradcam/05_gradcam_errors.png" alt="Grad-CAM erreurs" width="90%"/>
<p><em>Figure 24 : Analyse Grad-CAM des échantillons mal classifiés. Les motifs d'erreur révèlent une morphologie tissulaire ambiguë aux frontières de classes.</em></p>
</div>

---

## 🧬 Extension aux lames entières (MIL Camelyon16)

PatchCamelyon est une tâche au niveau patch. Le diagnostic réel se fait au niveau de la **lame entière** : une image gigapixel (une WSI) ne porte qu'un seul label, et une métastase peut n'occuper qu'une infime partie du tissu. J'étends le projet à ce cadre par **apprentissage à instances multiples faiblement supervisé (MIL)** sur **Camelyon16** (lames de ganglions lymphatiques mammaires), avec un seul label par lame.

### Approche

<div align="center">
<img src="../../figures_v2/wsi/schema_pipeline.png" alt="Pipeline ABMIL + UNI" width="100%"/>
<p><em>Chaque tuile de tissu est encodée par un modèle de fondation UNI gelé (ViT-L, 1024-d). Une tête d'attention gated (ABMIL) pondère les tuiles et les agrège en une représentation de lame, qu'un petit classifieur transforme en P(tumeur).</em></p>
</div>

Une lame est traitée comme un **sac de tuiles**. J'utilise des **features UNI pré-extraites** (un modèle de fondation en pathologie, ViT-L/16, gelé) plutôt que les pixels bruts : les lames Camelyon16 brutes totalisent environ 700 Go (impossible à stocker et re-tuiler raisonnablement), et des features partagées rendent la comparaison avec les résultats publiés équitable et reproductible. Une tête d'**attention gated ABMIL** (Ilse et al., 2018) apprend un poids par tuile et les agrège en une prédiction de lame. Seule la tête d'attention, légère, est entraînée ; l'encodeur reste gelé.

### Données et protocole

Camelyon16 compte 270 lames d'entraînement (111 tumeur, 159 normal) et 130 lames de test officielles. Le release de features UNI utilisé ici (`kaczmarj/camelyon16-uni`, CC-BY-NC-SA 4.0, usage académique) fournit les features de **129 des 130 lames de test** (test_049 est absent de ce release), donc les métriques de test sont rapportées sur 129 lames. Pour donner un chiffre défendable plutôt qu'un tirage unique chanceux, j'utilise une **validation croisée stratifiée à 5 plis** sur les lames d'entraînement, et j'évalue **le modèle de chaque pli sur le même jeu de test officiel**.

### Résultat

<div align="center">
<img src="../../figures_v2/wsi/cv_roc.png" alt="ROC 5 plis sur le test Camelyon16" width="70%"/>
<p><em>ROC des cinq plis entraînés indépendamment sur le test officiel Camelyon16 (129 lames). AUC test moyenne 0,9954 ± 0,0039.</em></p>
</div>

| Métrique (test officiel, 5 plis) | Valeur |
|:---------------------------------|:------:|
| **AUC-ROC** | **0,9954 ± 0,0039** (min 0,9890, max 0,9995) |
| Précision (seuil 0,5) | 0,9876 ± 0,0069 |
| Sensibilité (seuil 0,5) | 0,9755 ± 0,0091 |
| Spécificité (seuil 0,5) | 0,9950 ± 0,0068 |

L'écart-type très faible entre les plis montre que le résultat est **stable, pas un coup de chance isolé**. Il est **cohérent avec, et en haut de fourchette de, l'ABMIL + UNI publié sur Camelyon16 (environ 0,97 à 0,977)**. Je ne le présente pas comme battant l'état de l'art : il s'agit d'une AUC binaire au niveau lame (la métrique la plus favorable, pas la tâche FROC au niveau lésion), l'évaluation porte sur 129 des 130 lames, et la performance reflète surtout la qualité des features UNI plutôt qu'une nouvelle méthode.

### Localisation par attention

<div align="center">
<img src="../../figures_v2/wsi/heatmap_test_064.png" alt="Carte d'attention spatiale" width="100%"/>
<p><em>Poids d'attention reprojetés sur les coordonnées des tuiles pour une lame tumeur de test (test_064) : le modèle se concentre sur un foyer restreint (gauche), avec les 1% de tuiles les plus fortes surlignées (droite).</em></p>
</div>

<div align="center">
<img src="../../figures_v2/wsi/overlay_test_064.png" alt="Attention superposée au tissu H&E" width="100%"/>
<p><em>La même attention superposée au vrai tissu H&E (WSI brute depuis le miroir public AWS Open Data). Le foyer chaud tombe sur une zone de tissu dense.</em></p>
</div>

L'attention est **très concentrée** : sur test_064, les **1% de tuiles les plus fortes portent environ 99,9% de la masse d'attention**. Cela joue dans les deux sens. Comme **force**, cela donne une localisation précise et focale : le modèle désigne une petite région au lieu de disperser son attention sur toute la lame. Comme **réserve de robustesse**, la décision au niveau lame repose alors sur très peu de tuiles, donc elle est plus sensible à ces tuiles (du bruit, un artefact ou une erreur d'extraction y pèse lourd). Ces cartes sont **illustratives de la pondération interne du modèle ; elles ne sont pas validées contre les annotations lésionnelles de Camelyon16** (pas de recouvrement FROC ou IoU), donc elles ne doivent pas être lues comme une carte de localisation tumorale certifiée.

### Limites

Il s'agit d'un seul jeu de validation croisée sur un seul dataset : la dispersion entre plis capture la variance d'entraînement, pas le changement de distribution. Les features sont tierces, pré-extraites et non commerciales (CC-BY-NC-SA), donc le résultat reflète la qualité de la représentation plutôt qu'un système entraîné de bout en bout depuis les pixels. L'AUC au niveau lame n'est pas la métrique FROC au niveau lésion. L'AUC de validation sature en quelques epochs (UNI rend le découpage train/val interne trivialement séparable), donc la sélection de modèle apporte peu de signal et l'AUC de test est le chiffre rapporté.

> Pipeline reproductible dans [`evaluation_pro/`](../../evaluation_pro/) : `wsi_step1_data.py` (features et vérification d'alignement), `wsi_step2_train.py` (run unique), `wsi_step2_cv.py` (validation croisée 5 plis), `wsi_step3_overlay.py` (overlay tissu), plus `make_wsi_schema.py` et `make_wsi_heatmap.py` pour les figures.

---

## 🏅 Comparaison avec l'état de l'art

### Contexte PCam / Histopathologic Cancer Detection

| Méthode | AUC-ROC | Exactitude | Année | Notes |
|:--------|:-------:|:----------:|:-----:|:------|
| B. S. Veeling et al. (baseline PCam) | 0.963 | - | 2018 | DenseNet, article original PCam |
| **Le mien (ConvNeXt-Tiny + TTA)** | **0.9979** | **98.47%** | **2026** | **Test verrouillé, modèle unique, sans ensembling** |

> **Prudence.** Les résultats communautaires sur la version Kaggle de PatchCamelyon ne sont publiés nulle part de façon centralisée : il n'existe donc pas de distribution fiable à laquelle se comparer. La seule référence sourcée ici est l'article original PCam. Mon chiffre est une AUC sur test verrouillé, d'un modèle unique sans ensembling, et je le présente comme tel, pas comme un classement.

---

## 🚀 Installation et utilisation

### Prérequis

- Python 3.10+
- GPU compatible CUDA (recommandé : 8 Go+ de VRAM)

### Installation

```bash
# Cloner le dépôt
git clone https://github.com/Hakim78/histopathologic-cancer-detection.git
cd CNN_Cancer_classification

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Installer les dépendances
pip install -r requirements.txt
```

### Télécharger le jeu de données

Téléchargez le jeu de données depuis [Kaggle](https://www.kaggle.com/c/histopathologic-cancer-detection/data) :

```bash
kaggle competitions download -c histopathologic-cancer-detection
```

### Charger le modèle pré-entraîné

```python
from model import build_model

# Télécharge automatiquement les poids depuis HuggingFace
model = build_model(pretrained_weights=True)
```

### Entraînement

```bash
# Démarrage rapide
python main.py --data-path /chemin/vers/histopathologic-cancer-detection

# Configuration complète
python main.py \
    --data-path /chemin/vers/data \
    --batch-size 64 \
    --epochs 50 \
    --lr 1e-4 \
    --output-dir ./outputs

# Ou utiliser le lanceur shell
bash train.sh
```

### Évaluation

```bash
python evaluate.py \
    --model-path outputs/models/best_model.pth \
    --data-path /chemin/vers/data \
    --output-dir outputs \
    --tta
```

### Explicabilité Grad-CAM

```bash
python gradcam.py \
    --model-path outputs/models/best_model.pth \
    --data-path /chemin/vers/data \
    --output-dir outputs
```

### Exécuter le pipeline complet (Notebook)

Ouvrez et exécutez le notebook :

```bash
jupyter notebook notebooks/notebook_complet_8step.ipynb
```

Le notebook contient les 8 étapes :
1. **Setup & Imports** : Configuration de l'environnement
2. **EDA** : Analyse exploratoire des données
3. **Augmentation des données** : Pipeline Albumentations
4. **Dataset & DataLoader** : Pipeline de données PyTorch
5. **Modèle & Loss** : ConvNeXt + Tête résiduelle + Focal Loss
6. **Entraînement** : 50 époques en précision mixte
7. **Évaluation** : Métriques, ROC, PR, t-SNE, calibration
8. **Grad-CAM** : Explicabilité et validation de l'attention centrale

---

## 📁 Structure du projet

```
CNN_Cancer_classification/
│
├── README.md                           # Documentation (anglais)
├── README_FR.md                        # Ce fichier (français)
├── LICENSE                             # Licence MIT
├── requirements.txt                    # Dépendances Python
├── .env                                # Token API HuggingFace
├── .gitignore                          # Règles Git ignore
│
├── config.py                           # Configuration et hyperparamètres
├── model.py                            # CancerClassifier, ResidualHead, FocalLoss
├── datasets.py                         # PCamDataset, TTADataset, transforms
├── engine.py                           # train_one_epoch, validate
├── utils.py                            # Helpers de visualisation, denormalize
├── main.py                             # Point d'entrée entraînement (CLI argparse)
├── evaluate.py                         # Pipeline d'évaluation (métriques, graphiques)
├── gradcam.py                          # Analyse d'explicabilité Grad-CAM
├── train.sh                            # Lanceur shell pour l'entraînement
│
├── Instructions.ipynb                  # Notebook quickstart Colab
├── CustomDataset.md                    # Guide d'utilisation datasets personnalisés
│
├── notebooks/
│   └── notebook_complet_8step.ipynb    # Pipeline complète en 8 étapes
│
├── models/
│   └── .gitkeep                        # Poids hébergés sur HuggingFace
│
├── evaluation_pro/                     # Ré-évaluation rigoureuse (v2) et extension WSI/MIL
│   ├── cancer-eval-pro.ipynb           # Découpage 3 voies, CV 5 plis, test verrouillé
│   ├── mc_dropout_analysis.py          # Incertitude MC Dropout
│   ├── faiss_similarity.py             # Recherche par similarité FAISS
│   ├── wsi_step1_data.py               # Camelyon16 : features UNI + coords
│   ├── wsi_step2_train.py              # ABMIL + UNI, run unique
│   ├── wsi_step2_cv.py                 # ABMIL + UNI, validation croisée 5 plis
│   ├── wsi_step3_overlay.py            # Overlay d'attention sur le tissu WSI brut
│   ├── make_wsi_schema.py              # Schéma du pipeline MIL
│   └── make_wsi_heatmap.py             # Figure d'attention spatiale
│
├── figures_v2/                         # Figures v2 + extension WSI
│   └── wsi/                            # Camelyon16 MIL : schéma, ROC, heatmap, overlay
│
└── figures/
    ├── eda/                            # Analyse exploratoire (6 figures)
    │   ├── 01_class_distribution.png
    │   ├── 02_sample_images.png
    │   ├── 03_rgb_analysis.png
    │   ├── 04_pixel_intensity.png
    │   ├── 05_image_statistics.png
    │   └── 06_center_crop_analysis.png
    │
    ├── augmentation/                   # Analyse d'augmentation (4 figures)
    │   ├── 01_augmentation_examples.png
    │   ├── 02_individual_transforms.png
    │   ├── 03_train_val_split.png
    │   └── 04_sample_batch.png
    │
    ├── training/                       # Progression d'entraînement (2 figures)
    │   ├── 01_training_curves.png
    │   └── 02_generalization_gap.png
    │
    ├── evaluation/                     # Métriques d'évaluation (8 fichiers)
    │   ├── 01_confusion_matrix.png
    │   ├── 02_roc_curve.png
    │   ├── 03_precision_recall_curve.png
    │   ├── 04_calibration_curve.png
    │   ├── 05_tsne_2d.png
    │   ├── 06_tsne_3d.html
    │   ├── 07_error_analysis.png
    │   └── 08_metrics_summary.png
    │
    └── gradcam/                        # Explicabilité (5 figures)
        ├── 01_center_attention_analysis.png
        ├── 02_counterfactual_analysis.png
        ├── 03_gradcam_with_center.png
        ├── 04_gradcam_comparison.png
        └── 05_gradcam_errors.png
```

---

## 💡 Leçons apprises

1. **Focal Loss > BCE pour les données médicales déséquilibrées.** Même avec un déséquilibre modéré (1.47:1), la Focal Loss surpasse systématiquement la Binary Cross-Entropy standard en concentrant le modèle sur les cas difficiles aux frontières de classes.

2. **L'attention centrale est essentielle pour PCam.** Valider que le modèle se concentre sur la région diagnostique centrale 32×32 était crucial. Les premières expériences sans validation d'attention centrée montraient des métriques élevées mais un mauvais alignement Grad-CAM : le modèle exploitait des artefacts périphériques.

3. **L'augmentation intensive prévient le surapprentissage sur les petits patches.** Avec seulement 96×96 pixels de contexte, le modèle mémorise rapidement les données d'entraînement. Une augmentation géométrique + couleur agressive était essentielle pour réduire l'écart de généralisation.

4. **Tête résiduelle > Tête linéaire.** L'ajout d'une connexion résiduelle dans la tête de classification a amélioré l'AUC de validation d'environ 0.2% par rapport à une couche linéaire simple, probablement grâce à un meilleur flux de gradient pendant le fine-tuning.

5. **Le Test Time Augmentation coûte peu, mais ne change pas la donne.** Le TTA à 5 vues a ajouté +4,5 points de base à l'AUC sur le test verrouillé (DeLong apparié z = 6,62, p = 3,5 × 10⁻¹¹) : significatif statistiquement, négligeable en ampleur.

6. **La calibration se mesure, elle ne se suppose pas.** Un modèle qui dit « 90 % de cancer » devrait avoir raison 90 % du temps. Le score de Brier sur le test verrouillé est de 0,0172. Un bon score sur des patches publics ne dit encore rien de la calibration sur des lames d'hôpital : il faut pour cela une validation prospective.

---

## 🔮 Travaux futurs

- [ ] **Analyse multi-échelle** : Intégrer des patches à différents niveaux de grossissement pour un contexte plus riche
- [ ] **Comparaison Vision Transformer** : Benchmarker contre ViT, Swin Transformer et MedViT
- [ ] **Validation externe** : Tester sur les images de lames entières Camelyon16/17 pour la généralisabilité clinique
- [ ] **Quantification d'incertitude** : Ajouter le Monte Carlo Dropout ou des intervalles de confiance par ensemble
- [ ] **Démo Streamlit/Gradio** : Construire une application web interactive pour l'inférence en temps réel
- [ ] **Export ONNX/TensorRT** : Optimiser pour le déploiement en production
- [ ] **Attention rollout** : Comparer Grad-CAM avec les méthodes d'explicabilité basées sur l'attention

---

## 📝 Citation

Si vous trouvez ce travail utile, merci de citer :

```bibtex
@misc{djaalal2026histocancer,
  title     = {Histopathologic Cancer Detection with ConvNeXt:
               Locked-Test AUC 0.9979 with Full Interpretability},
  author    = {Djaalal, Hakim},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/Hakim78/histopathologic-cancer-detection}
}
```

### Références

```
[1] B. S. Veeling, J. Linmans, J. Winkens, T. Cohen, M. Welling.
    "Rotation Equivariant CNNs for Digital Pathology."
    arXiv:1806.03962, 2018.

[2] Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, S. Xie.
    "A ConvNet for the 2020s." CVPR 2022.

[3] T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár.
    "Focal Loss for Dense Object Detection." ICCV 2017.

[4] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra.
    "Grad-CAM: Visual Explanations from Deep Networks via
     Gradient-based Localization." ICCV 2017.
```

---

## 🙏 Remerciements

- [PatchCamelyon (PCam)](https://github.com/basveeling/pcam) pour le jeu de données
- [Kaggle](https://www.kaggle.com/c/histopathologic-cancer-detection) pour l'hébergement de la compétition
- [timm](https://github.com/huggingface/pytorch-image-models) pour l'implémentation de ConvNeXt
- [Albumentations](https://albumentations.ai/) pour le pipeline d'augmentation
- [HuggingFace Hub](https://huggingface.co/) pour l'hébergement du modèle

---

## 👤 Auteur

<div align="center">

**Hakim Djaalal**

*Mastère Dev Big Data & IA : IPSSI*

[![GitHub](https://img.shields.io/badge/GitHub-Hakim78-181717?style=for-the-badge&logo=github)](https://github.com/Hakim78)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-hakim78-FFD21E?style=for-the-badge)](https://huggingface.co/hakim78)

</div>

---

<div align="center">

**Si ce projet vous a été utile, pensez à lui donner une ⭐**

<a href="https://github.com/Hakim78/histopathologic-cancer-detection/stargazers">
<img src="https://img.shields.io/github/stars/Hakim78/CNN_Cancer_classification?style=social" alt="GitHub Stars"/>
</a>

</div>
