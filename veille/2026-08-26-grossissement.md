# Grossissement d'entraînement de PatchCamelyon et pipeline lame entière

**26 août 2026.** Vérification déclenchée par une question de méthode : le tuilage de
Pathos Pro lit toujours au niveau 0 de la pyramide, sans ajuster le grossissement. Est-ce
que le modèle voit, sur une lame entière, le même champ de vision qu'à l'entraînement ?

Sept agents, trois angles indépendants, chaque conclusion soumise à une tentative de
réfutation.

---

## 1. Ce qui est établi, par citation

**PatchCamelyon est extrait à 10×.** Veeling, Linmans, Winkens, Cohen, Welling,
*Rotation Equivariant CNNs for Digital Pathology*, MICCAI 2018, arXiv:1806.03962, §3.1,
mot pour mot :

> « The PCam dataset contains 327,680 patches extracted from Camelyon16 at a size of
> 96×96 pixels @ 10× magnification »

et, dans le même paragraphe :

> « We focus on the WSI data at 10× magnification (4 times smaller than the original
> dataset, at 0.972 microns per pixel) »

Le README officiel (github.com/basveeling/pcam) confirme : « We undersample this at 10x
to increase the field of view ». Les fichiers de données s'appellent
`camelyonpatch_level_2_split_*.h5` : niveau 2 de la pyramide, soit un facteur 4 en
linéaire et 16 en surface.

## 2. Une contradiction entre sources primaires

PCam pose comme prémisse que les lames CAMELYON16 viennent d'« un objectif 40×
(résolution de pixel résultante de 0,243 micron) ».

**Le papier CAMELYON16 dit autre chose.** Ehteshami Bejnordi et al., *JAMA*
2017;318(22):2199-2210 : Radboud UMC a numérisé à l'objectif **20×** pour 0,243 µm/px,
UMC Utrecht à l'objectif 40× pour **0,226** µm/px.

CAMELYON16 est bi-centrique, et PCam a appliqué un chiffre unique aux deux. La branche
Utrecht, 150 lames sur 399 d'après *GigaScience* 2018, donne au niveau 2 une résolution
de 0,904 µm/px.

**Formulation sûre : un patch PCam couvre 87 à 93 µm de côté.** La valeur 93,3 µm est
une multiplication (96 × 0,972) ; aucune source ne l'écrit.

## 3. L'écart avec le pipeline lame entière

`SourceLame.region()` lit toujours au niveau 0 ([lame.py:92](../pathos/lame.py#L92),
[:173](../pathos/lame.py#L173), [:252](../pathos/lame.py#L252)) et aucun appelant ne
passe l'argument `niveau`. Rien ne rééchelonne avant l'entrée du modèle
([inference.py:108-112](../pathos/inference.py#L108-L112)).

| Contexte | Résolution | Champ d'une tuile 96 px |
|---|---|---|
| Entraînement PCam | 0,904 à 0,972 µm/px | **87 à 93 µm** |
| CAMELYON17 niveau 0 | 0,25 µm/px | **24,0 µm** |
| Aperio CMU-1 niveau 0 | 0,499 µm/px | 47,9 µm |
| Hamamatsu CMU-1 niveau 0 | 0,456 µm/px | 43,8 µm |

Écart linéaire de **3,6 à 3,9** sur CAMELYON17, soit treize à quinze fois moins de
surface. Sur les lames CMU-1, qui sont à l'objectif ×20, l'écart n'est que de 1,8 à 2,1.

## 4. Ce que ça implique

**Pour l'évaluation sur cellules tumorales isolées.** Facteur = 0,972 ÷ 0,25 = 3,888,
donc **4**. Lire 384 px au niveau 0 et réduire à 96 px par moyenne de blocs donne
1,00 µm/px et un champ de 96,0 µm, à 2,9 % de la cible. C'est ce qu'implémente
`extraire_tuiles_itc.py` avec `--facteur 4`.

**Une tension à énoncer, et non à cacher.** À 1,00 µm/px, la zone centrale de 32×32 px
qui porte l'étiquette PCam couvre 32 µm, et un noyau de lymphocyte d'environ 7 µm tient
sur 7 pixels. Or les cellules tumorales isolées sont par définition sous 0,2 mm. **Le
grossissement correct pour le modèle est aussi celui où une cellule isolée ne fait que
quelques pixels.** Il faut donc rapporter les deux facteurs, 4 et 1, en étiquetant
explicitement le facteur 1 comme hors domaine d'entraînement.

**Deux précautions.** Ne jamais appeler `read_region(level=2)` sans lire
`level_downsamples` : le ÷4 par niveau est une convention OpenSlide, pas une
spécification du jeu de données. Et lire le MPP du fichier plutôt que de faire confiance
au 0,25 annoncé : *GigaScience* 2018 donne 0,23 à 0,25 µm/px selon le centre pour les
cinq sites de CAMELYON17, soit jusqu'à 8 % d'erreur sur une taille de lésion, au
voisinage immédiat du seuil de 0,2 mm qui définit la classe. Corrigé dans
`extraire_tuiles_itc.py` : l'échelle du fichier prime.

## 5. Ce qui reste incertain

- **Le champ de vision d'un patch PCam en microns n'existe dans aucune source primaire.**
  Le 93,3 est une dérivation.
- 0,972 µm/px comme propriété de PCam est dérivé du même statut : la phrase citée décrit
  le pipeline d'évaluation WSI, pas la construction du jeu de patches.
- **Le code de génération de PCam n'a jamais été publié** (issue #5 du dépôt, ouverte).
  La seule tentative publique de ré-extraction au niveau 2 rapporte des patches
  différents du HDF5 distribué (issue #6, ouverte depuis le 26 février 2019, sans
  réponse).
- La proportion de patches Radboud contre Utrecht dans PCam n'est documentée nulle part.
- L'ampleur réelle de la dégradation due au décalage de grossissement n'est mesurée nulle
  part dans la littérature.
- La tolérance éventuelle acquise par augmentation d'échelle à l'entraînement n'a pas été
  vérifiée.

## 6. Départage expérimental : l'hypothèse du grossissement est réfutée

Mesuré le 26 août 2026 avec `departager_grossissement.py`, 500 tuiles échantillonnées
régulièrement par grossissement, tissu constant, seul le facteur varie.

**Aperio CMU-1** (0,499 µm/px)

| facteur | µm/px effectif | champ | médiane | ≥ 0,50 |
|---|---|---|---|---|
| ×1 | 0,499 | 47,9 µm | 0,643 | 60,4 % |
| **×2** | **0,998** | **95,8 µm** | **0,765** | **64,0 %** |
| ×4 | 1,996 | 191,6 µm | 0,271 | 17,4 % |

**Hamamatsu CMU-1** (0,456 µm/px)

| facteur | µm/px effectif | champ | médiane | ≥ 0,50 |
|---|---|---|---|---|
| ×1 | 0,456 | 43,8 µm | 0,815 | 72,4 % |
| **×2** | **0,913** | **87,6 µm** | **0,894** | **74,4 %** |
| ×4 | 1,826 | 175,3 µm | 0,320 | 26,4 % |

**Le facteur ×2 est celui de l'entraînement. Sur les deux lames, c'est là que le modèle
signale le PLUS.** Corriger le grossissement n'atténue pas le sur-signalement, il
l'aggrave légèrement.

**Conclusion : l'écart de grossissement n'explique pas le comportement observé sur ces
lames. C'est le tissu qui domine.** PatchCamelyon ne contient que du ganglion sentinelle
(README : « 400 H&E stained WSIs of sentinel lymph node sections ») et CMU-1 n'en est pas
un. Le modèle, mis devant un tissu qu'il n'a jamais vu, le classe majoritairement en
tumeur.

**Ce que ce résultat ne dit pas.** Il n'existe aucune vérité terrain sur CMU-1 : ce sont
des distributions de sortie, pas des taux d'erreur. Et la chute observée à ×4 n'est pas
une amélioration, seulement un autre régime hors domaine.

**Ce qu'il implique pour l'évaluation CTI.** Le facteur 4 reste le bon choix
méthodologique, parce qu'il est celui de l'entraînement. Mais il ne faut pas en attendre
qu'il règle le sur-signalement : ce départage montre qu'il ne le règle pas.

Cette expérience est une démonstration directe du glissement de domaine que Jarkman et
al. 2022 documentent sur matériel réel, où le FROC passe de 0,838 sur CAMELYON16 à 0,503
sur curages axillaires.

## 7. Conséquence pour le mémoire

L'écart de grossissement entre l'entraînement sur patches et l'analyse de lame entière
n'est traité nulle part dans le projet. Ce n'est pas une erreur de code : c'est une
hypothèse implicite qui n'avait jamais été énoncée. Elle doit l'être, avec le chiffre.

Le script `departager_grossissement.py` fait varier le seul grossissement à tissu
constant, pour mesurer la part respective des deux causes.
