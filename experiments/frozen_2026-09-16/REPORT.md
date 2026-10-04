# Rapport de la session « télé-extemporané », 16 septembre 2026

Question de la nuit : le pipeline FFPE de Pathos Pro tient-il sur des lames congelées une
fois converties en style FFPE par AI-FFPE, et que faut-il reprendre ou améliorer dans les
dépôts de référence pour construire cette brique ?

Rappel avant toute lecture des chiffres : les lames utilisées sont des tumeurs mammaires
primitives TCGA-BRCA (congelées et FFPE) et des tissus normaux congelés, **pas des ganglions
sentinelles**. Elles servent de proxy de domaine congelé. Aucun chiffre ci-dessous n'est une
performance de détection de métastase ganglionnaire.

## 1. Résumé en dix lignes

1. Le pipeline verrouillé UNI + ABMIL n'a pas pu être testé : UNI et H-optimus-0 sont
   « gated » sur Hugging Face, aucun jeton n'est posé sur ce poste, et il n'y a pas de GPU.
2. La tenue sur congelé a donc été mesurée avec l'autre pipeline FFPE verrouillé de Pathos
   Pro, la branche fragment (ConvNeXt-Tiny PCam, TTA x5, MC Dropout 30 passes, Macenko).
3. Sur 18 tumeurs et 18 normaux congelés, la tâche proxy tumeur contre normal est déjà bien
   séparée sur congelé brut : AUC 0,938 [0,825 ; 1,000] ; la conversion AI-FFPE (poumon) ne
   la change pas : 0,935 [0,806 ; 1,000].
4. La conversion rapproche nettement les représentations du domaine FFPE : MMD² aux tuiles
   FFPE divisé par 3,5 sur les tumeurs (0,090 vers 0,026 ; référence FFPE contre FFPE 0,000),
   et le pic de tuiles tumorales à probabilité 1,0 double.
5. Elle ne ramène pas l'incertitude au niveau FFPE : tuiles « à relire » 76 % sur congelé
   brut, 71 % après conversion, 52 % sur FFPE ; toutes les lames dépassent 10 % de tuiles
   signalées dans les trois conditions.
6. Coût sur ce poste (CPU, 4 fils, 100 tuiles) : 97 s brut, 173 s converti dont 80 s de
   conversion, 75 s FFPE. Le générateur AI-FFPE coûte 1 045 ms par tuile de 192 px sur CPU :
   un extemporané exige un GPU ou un modèle allégé.
7. AI-FFPE est importable (BSD) ; ses poids n'existent que pour le cerveau et le poumon,
   aucun modèle sein ni ganglion ; les deux jeux donnent le même résultat sur nos lames
   (MMD² 0,026 et 0,028, AUC 0,935 et 0,944), l'organe des poids n'est pas le facteur limitant.
8. Aucun des dépôts du Mahmood Lab n'est importable : CLAM GPLv3, TRIDENT et UNI
   CC BY-NC-ND ; CHIEF est AGPLv3 ; TransMIL n'a pas de licence ; GAS (code public confirmé)
   n'a pas de licence à la racine et repose sur UNI.
9. Réponse à la question : le pipeline FFPE « tient » sur le congelé converti au sens du
   domaine des features et des scores de tuiles, mais l'incertitude reste deux fois plus
   élevée qu'en FFPE ; la brique extemporané ne peut pas se contenter d'AI-FFPE tel quel.
10. Priorités : poser le jeton Hugging Face et un GPU pour refaire l'expérience avec UNI puis
    H-optimus-0 + ABMIL ; réentraîner AI-FFPE sur des coupes congelées de ganglion ; ajouter
    un contrôle qualité des conversions et un filtre d'artefacts de congélation.

## 2. Résultats

### Expérience A, branche fragment verrouillée (100 tuiles par lame à 0,5 µm/px, CPU 4 fils)

Lames : 18 cas TCGA-BRCA avec lame congelée tumorale (code 01, TS ou BS) et lame FFPE
diagnostique (01Z DX), 18 lames congelées de tissu normal (code 11). Aucune lame FFPE de
tissu normal n'existe dans TCGA-BRCA : la condition FFPE ne sert que de référence de domaine.
Score de lame = moyenne des 10 tuiles les plus positives (fixé avant les résultats). IC 95 %
par bootstrap sur les lames, 1 000 tirages, graine 0. Commandes :
`py -3.12 src/pathos/extempo/experience_a.py --organes poumon` puis
`py -3.12 src/pathos/extempo/analyse_a.py`. Tableaux copiés de `resultats/analyse_a.md`.

| Condition | Lames tumeur / normal | AUC top 10 [IC 95 %] | AUC moyenne [IC 95 %] |
|---|---|---|---|
| Congelé brut | 18 / 18 | 0,938 [0,825 ; 1,000] | 0,920 [0,796 ; 1,000] |
| Congelé converti, AI-FFPE poumon | 18 / 18 | 0,935 [0,806 ; 1,000] | 0,929 [0,800 ; 1,000] |
| Congelé converti, AI-FFPE cerveau | 18 / 18 | 0,944 [0,824 ; 1,000] | 0,948 [0,826 ; 1,000] |
| FFPE DX | 19 / 0 | sans objet | sans objet |

Décalage de domaine dans l'espace des représentations du backbone (768-d, normalisées) et
passage d'incertitude (MC Dropout 30 passes, seuil verrouillé 0,017 dans la bande [0,05 ; 0,95]) :

| Condition | Distance moyenne au centroïde FFPE | MMD² vs FFPE, toutes lames | MMD² vs FFPE, tumeurs | Tuiles à relire, moyenne | Lames avec au moins 10 % de tuiles signalées |
|---|---|---|---|---|---|
| Congelé brut | 0,810 | 0,215 | 0,090 | 0,76 | 100 % |
| Congelé converti, poumon | 0,778 | 0,122 | 0,026 | 0,71 | 100 % |
| Congelé converti, cerveau | 0,783 | 0,140 | 0,028 | 0,70 | 100 % |
| FFPE DX | 0,675 | 0,000 | 0,000 | 0,52 | 100 % |

Référence : MMD² entre deux moitiés aléatoires des tuiles FFPE = -0,0004 (bruit d'estimation).
La comparaison au 20,2 % verrouillé n'est pas faite : tâche et tissu différents.

Temps médians par lame de 100 tuiles :

| Condition | Tuilage | Lecture | Conversion | Normalisation | Inférence TTA + MC | Représentations | Total |
|---|---|---|---|---|---|---|---|
| Congelé brut | 0,6 s | 0,6 s | 0 s | 1,0 s | 93,0 s | 2,6 s | 97,8 s |
| Congelé converti, poumon | 0,6 s | 0,6 s | 80,5 s | 0,8 s | 88,1 s | 2,6 s | 173,3 s |
| Congelé converti, cerveau | 0,6 s | 0,6 s | 79,7 s | 0,8 s | 89,3 s | 2,7 s | 173,7 s |
| FFPE DX | 1,4 s | 1,7 s | 0 s | 0,9 s | 68,1 s | 2,7 s | 74,9 s |

L'ABMIL n'apparaît pas dans ces temps (non exécutable, voir plus haut). Extrapolation : une
lame de ganglion entière compte plusieurs milliers de tuiles à 0,5 µm/px ; à 0,8 s par tuile
convertie sur CPU, la conversion seule dépasserait l'heure. Sur GPU, l'ordre de grandeur
attendu est de 10 à 50 ms par tuile (non mesuré ici, aucun GPU).

Histogrammes des probabilités par tuile : `resultats/histogrammes_scores.png`. Lecture : sur
congelé brut, les tuiles tumorales se concentrent vers 0,2 avec un petit pic à 1,0 ; après
conversion, le pic à 1,0 double et les tuiles normales glissent vers 0,3 à 0,4 ; en FFPE, un
pic dominant à 1,0.

Observation annexe : sur plusieurs lames congelées brutes, le filtre de qualité de Macenko
(ratio H:E) n'a accepté qu'une minorité de tuiles (exemple 18 sur 100) : la normalisation de
couleur du pipeline est elle-même fragilisée par le domaine congelé.

Comparaison poumon contre cerveau (`--organes cerveau`, 36 lames congelées, 103 min de
CPU, 0 échec) : les deux jeux de poids donnent le même effet. MMD² aux tuiles FFPE sur les
tumeurs 0,026 (poumon) et 0,028 (cerveau) contre 0,090 brut ; tuiles à relire 0,71 et 0,70
contre 0,76 ; AUC 0,935 et 0,944 contre 0,938, toutes dans le même intervalle de confiance.
Le choix de l'organe des poids n'est donc pas ce qui limite : c'est l'absence de poids
entraînés sur du ganglion, et le coût de la conversion.

Budget de calcul consommé : 179 min (lot poumon) + 103 min (cerveau) + environ 15 min
(essais, analyse), soit 5 h sur les 8 autorisées.

### Expérience A', branche lame verrouillée (UNI + ABMIL, patches de 128 µm, plafond 400 par lame, CPU 8 fils)

Ajoutée le 17 septembre après l'obtention de l'accès à UNI. C'est la vraie réponse à la question de la session : l'ABMIL verrouillé (`abmil_uni_fold0.pt`, AUC CAMELYON16 0,9954 ± 0,0039) appliqué tel quel aux lames congelées. Script `src/pathos/extempo/experience_a_abmil.py`, analyse `analyse_a_abmil.py`, résultats dans `resultats_abmil/`.

Protocole. Le jeu d'entraînement de cet ABMIL (kaczmarj/camelyon16-uni) a été extrait sur des patches de 128 µm × 128 µm (fiche du dépôt) : grille de 128 µm au niveau 0, patch retenu si au moins 50 % de sa surface dépasse le seuil d'Otsu sur la saturation, lecture au niveau 0, redimensionnement bilinéaire à 224 px, normalisation ImageNet, UNI (ViT-L, 1 024-d), puis l'ABMIL sans aucune modification, seuil 0,50. UNI coûte 1,45 s par patch sur ce CPU : les 54 963 patches de tissu des 55 lames auraient pris 22 h, les sacs ont été plafonnés à 400 patches tirés au hasard (graine 20260917 ; 38 lames plafonnées, 17 lames en dessous du plafond). Lot : 55 lames, 0 échec, 713,7 min.

| Condition | Lames tumeur / normal | AUC [IC 95 %] | Sensibilité à 0,50 | Spécificité à 0,50 | Médiane p tumeur / normal |
|---|---|---|---|---|---|
| brut (congelé) | 18 / 18 | 0,935 [0,838 ; 1,000] | 1,000 | 0,167 | 0,993 / 0,745 |
| dx (FFPE) | 19 / 0 | sans objet | 0,947 | sans objet | 1,000 / sans objet |

Lecture.

- **Le classement tient, le seuil ne tient pas.** L'AUC congelée (0,935) est du même ordre que celle de la branche fragment (0,938 en brut, expérience A), mais au seuil verrouillé 15 lames normales sur 18 sont déclarées positives (probabilité médiane 0,745). Ce n'est pas une surprise de domaine congelé : le modèle a appris « ganglion normal contre ganglion métastatique » et n'a jamais vu de sein normal (épithélium, stroma, graisse) comme négatif. Sur ce proxy, la spécificité n'est pas interprétable ; la sensibilité (18/18 tumeurs congelées, dont 16 au-dessus de 0,94) l'est davantage.
- **FFPE : 18 lames sur 19 positives.** La seule négative, TCGA-A7-A6VX DX2 (p = 0,013), n'a que 40 patches de tissu retenus sur toute la lame : c'est d'abord un cas de segmentation du tissu à vérifier à l'œil, pas une conclusion sur le modèle.
- **Attention plus concentrée sur le congelé.** Les 10 patches les plus lourds portent 44 % de l'attention sur le congelé contre 19 % sur le FFPE (médianes, sacs de 400) : le modèle s'appuie sur moins de patches quand le domaine s'éloigne.
- **Limites.** Sacs plafonnés à 400 au lieu du sac entier (estimateur sans biais mais plus variable, même argument que TUILES_MAX_SAC dans `lame_entiere.py`) ; mode de redimensionnement et seuil de tissu de kaczmarj non documentés publiquement ; 18 contre 18 lames, intervalle de confiance large ; tumeurs mammaires primitives, pas des ganglions. La condition « converti » (AI-FFPE) n'a pas été rejouée avec l'ABMIL : à 1,45 s + 1,4 s par patch, elle n'entrait pas dans le budget.
- **Ce que ça change pour le produit.** Un verdict de lame sur du congelé exigerait au minimum un recalibrage du seuil sur des ganglions congelés annotés, que nous n'avons pas ; en l'état, seule la sensibilité peut être annoncée, et uniquement comme observation sur proxy.

### Expérience B, H-optimus-0

Non faisable cette nuit : poids « gated » sans jeton (HTTP 401), aucun GPU, lames Camelyon16
absentes du poste (seule `donnees/camelyon16/lames/test_064.tif`). Rien d'autre que les faits
d'audit n'est rapporté : normalisation `(0.707223, 0.578729, 0.703617)` /
`(0.211883, 0.230117, 0.177517)`, entrée 224 px, sortie 1536-d, Apache 2.0, résultats
publiés par Bioptimus sur Camelyon16 (0,989) et SLN-Breast (0,934) en ABMIL.

## 3. Matrice de licences

| Dépôt | Licence (fichier) | Importable | Effectivement repris |
|---|---|---|---|
| AI-FFPE | BSD, licence de CUT (`LICENSE`) | oui, avec mention | `models/networks.py` importé par chemin ; conventions d'entrée et sortie réécrites ; poids poumon et cerveau |
| bioptimus/releases (H-optimus-0) | Apache 2.0 (`models/h-optimus/v0/LICENSE.md`) | oui | constantes de normalisation et appel timm ; aucun code dans le dépôt |
| CLAM | GPLv3 (`LICENSE.md`) | non | rien |
| TRIDENT | CC BY-NC-ND 4.0 (`LICENSE`) | non | rien |
| UNI | CC BY-NC-ND 4.0 (`LICENSE`) | non | rien |
| TransMIL | aucune licence | non | rien |
| CHIEF | AGPLv3 (`LICENSE`) | non | rien |
| GAS | aucune licence à la racine ; `1.FS2FFPE/LICENSE` BSD de CUT ; module qualité sur UNI | non | rien, principe du module qualité retenu |

## 4. Ce qu'on a repris de chaque dépôt

- AI-FFPE, https://github.com/DeepMIALab/AI-FFPE, `6aca67a39283948b107b9bd00158baf6356d4df6`,
  cloné le 2026-09-16 : `models/networks.py` (`define_G` ligne 218, `ResnetGenerator`
  ligne 943, `SpatialAttention` ligne 912) importé sans copie dans
  `src/pathos/extempo/conversion.py` ; conventions de `data/base_dataset.py:117-130` et
  `util/util.py:56` réécrites ; poids `Lung/FrozGAN/wAtt_wLoss/5_net_G.pth` et
  `Brain/FrozGanModels/wAtt_wLoss/Case-I/5_net_G.pth` de l'archive Dropbox du README
  (1 208 928 470 octets).
- bioptimus/releases, https://github.com/bioptimus/releases,
  `218eb7e2754123a7cf47d3a4e3222fad20a7c611` : rien à importer (aucun code).
- CLAM `53e2409d4a8189c682c173382964a85f114f923c`, TRIDENT
  `e4c98b2280d5b905fe83b00f01afac0f76755880`, UNI `42715efc11722a496e0a67f3369505a8f277206c`,
  TransMIL `9d6aee57c7c72375fb9132dc58cd8c9b0f0a949c`, CHIEF
  `1abed334e674ad2b6ee0430d1ce7d0b566420bb4`, GAS `0b3bce84c15988131b3e2663ab7ce86da181c100` :
  rien de repris ; audits dans `audits/`.

Articles : GAS, code public https://github.com/LexieK7/GAS (section « Code availability »,
Europe PMC) ; CONFIDENT-B : « No specific code was designed for this trial », algorithme
Visiopharm CE-IVD, sensibilité algorithme seul 17/17 macro, 23/24 micro, 8/18 CTI ;
challenge coréen HeLP 2018 (CRT 2020, 297 lames congelées) : aucun code public ; CNN sur
954 coupes congelées (Pathology Research and Practice 2025, Chang et al.) : plateforme
interne EasyPath, aucun code public trouvé.

## 5. Améliorations proposées

Une par ligne, avec le constat qui la justifie (détails dans `audits/AUDIT_*.md`).

- AI-FFPE, perte perceptuelle : `cut_model.py:222` (`calculate_SR_loss`) compare entrée et
  sortie hors de tout espace histologique. Remplacer par une distance de features H-optimus-0
  (Apache 2.0) pour préserver la morphologie nucléaire. Effort 2 jours, GPU, réentraînement
  non apparié.
- AI-FFPE, contrôle qualité : le dépôt n'a aucun score de qualité (`test.py:54-69` écrit
  toutes les sorties). Ajouter un module d'évaluation façon « Assessment » de GAS
  (`third_party/GAS/2.Quality/`, bâti sur UNI, donc à refaire avec H-optimus-0) : distance à la
  distribution FFPE, rejet ou marquage avant inférence. Effort 3 jours.
- AI-FFPE, incertitude : conversion déterministe. Propager le MC Dropout de Pathos Pro après
  conversion (fait dans l'expérience A : 71 % de tuiles à relire après conversion contre 52 %
  en FFPE).
- AI-FFPE, artefacts de congélation : `Data_preprocess/create_patches.py:64` ne filtre que la
  saturation. Rejeter glace, replis et zones épaisses avant conversion. Effort 1 jour.
- AI-FFPE, coût : 1 045 ms par tuile de 192 px sur CPU. Export TorchScript ou ONNX, fp16 sur
  GPU, tuiles de 512 px (celles de l'entraînement), lots. Effort 1 jour.
- AI-FFPE, domaine : poids cerveau et poumon seulement ; réentraînement non apparié sur
  coupes congelées et FFPE de ganglion (données à obtenir). Effort 1 semaine avec données.
- TRIDENT et CLAM, normalisation de couleur : aucune occurrence de « macenko » ni « reinhard »
  dans les deux dépôts. Notre Macenko par lame existe mais son filtre de qualité rejette la
  majorité des tuiles congelées sur certaines lames : ajouter des vecteurs de référence pour le
  congelé et pour l'HES (safran). Effort 2 jours avec lames HES.
- TRIDENT et CLAM, artefacts : CLAM ne filtre que trous et aire des contours
  (`create_patches_fp.py:52`) ; TRIDENT a un segmenteur d'artefacts
  (`segmentation_models/load.py:167`, GrandQC) mais sous licence CC BY-NC-ND. Réimplémenter un
  rejet des artefacts de congélation avant extraction. Effort 1 à 2 jours.
- TRIDENT, magnification discrète : `run_single_slide.py:39` impose {5, 10, 20, 40}. Notre
  facteur de lecture continu en µm/px (`pathos/tuilage.py:54-78`) est à conserver.
- CLAM, segmentation : seuil de saturation fixe 8 (`create_patches_fp.py:279`) ; sur coupe
  congelée pâle, Otsu global (le nôtre) est préférable.
- ABMIL de Pathos Pro (`pathos/lame_entiere.py:60-108`) : sortie de la taille en mm du plus
  grand foyer d'attention à partir de la carte d'attention et des µm/px, sans catégorie pN.
  Effort 2 jours. CLAM (`model_clam.py`) ne le fait pas non plus.
- ABMIL, perte d'instance : CLAM ajoute un clustering d'instances supervisé
  (`model_clam.py:71-79`, `k_sample` 8). À tester sur nos features, réécrit d'après l'article
  (GPLv3). Effort 1 jour.
- Encodeur : remplacer UNI (CC BY-NC-ND) par H-optimus-0 (Apache 2.0, 1536-d), ABMIL neuf,
  pipeline verrouillé intact. Bloqué cette nuit par l'absence de jeton et de GPU.

## 6. Ce qui n'a pas marché

- Agents d'audit délégués (CLAM, TRIDENT) : interrompus à 00:45 par une limite de session de
  l'API (HTTP 429, « resets 4:30am ») ; la session entière est restée bloquée jusqu'à 15:20.
  Audits refaits en direct.
- `curl https://huggingface.co/bioptimus/H-optimus-0/resolve/main/model.safetensors` :
  HTTP 401 (gated, sans jeton). Même situation pour MahmoodLab/UNI.
- Téléchargement GDC : 5 fichiers sur 60 renvoient 0 octet à chaque tentative
  (`api.gdc.cancer.gov/data/<file_id>` : TCGA-A7-A13G-01B-03-BS3, TCGA-A7-A3IZ-01A-01-TSA,
  TCGA-E2-A1IF-11A-01-TSA, TCGA-A8-A0AB-01Z-00-DX1, TCGA-E9-A1N4-11A-04-TSD) ; 55 lames sur 60
  obtenues. Le journal de la première boucle marquait « INCOMPLET » à tort (retour chariot
  Windows dans la liste).
- Une lame (TCGA-AC-A3OD TS1) a été traitée sur un fichier tronqué pendant que le rattrapage
  la complétait : fichiers supprimés et lame rejouée.
- Pages nature.com (GAS, CONFIDENT-B) : redirection vers une page de cookies ; PMC :
  reCAPTCHA ; ScienceDirect et PubMed : refus. Contournements : PMC pour CONFIDENT-B, Europe
  PMC (texte intégral XML) pour GAS.
- Classificateur de sécurité des outils : expirations transitoires (16 h 30, 16 h 45),
  commandes rejouées. `git push` refusé par les permissions de la session (commit `bf7792d`
  posé sur `feat/frozen-extempo`, push à faire par l'utilisateur).
- Un premier moniteur de fin de lot s'est déclenché sur le « terminé » de l'essai ; réarmé sur
  la dernière ligne du journal.

## 7. Trois prochaines actions

1. Poser sur le poste un jeton Hugging Face avec accès accepté à MahmoodLab/UNI et
   bioptimus/H-optimus-0, puis relancer l'expérience A avec l'ABMIL verrouillé et
   l'expérience B (features H-optimus-0, ABMIL neuf, 5 runs) sur une machine à GPU.
2. Réentraîner AI-FFPE en non apparié sur des coupes congelées et FFPE de ganglion (TCGA n'en
   a pas ; SLN-Breast et Camelyon sont FFPE ; il faut des coupes congelées cliniques), avec
   une perte perceptuelle H-optimus-0 et un module de contrôle qualité des conversions.
3. Écrire le filtre d'artefacts de congélation et les vecteurs de référence de coloration
   pour le congelé, puis mesurer l'incertitude MC Dropout lame par lame comme critère de
   routage de l'extemporané vers une relecture différée.
