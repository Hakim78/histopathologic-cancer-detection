---
name: pathos-chiffres
description: Chiffres vérifiés du projet Pathos Pro (détection de métastases sur lames H&E) et affirmations interdites. À charger AVANT d'écrire toute valeur numérique dans du code, une interface, une documentation, un README, un site web ou une communication. Utiliser dès qu'une performance, une métrique, un effectif ou une statistique doit être citée.
---

# Chiffres vérifiés : Pathos Pro

**Règle unique : aucune valeur numérique publiée ne doit sortir d'ailleurs que de ce
fichier.** Si un chiffre manque, le signaler et laisser l'existant en place. Ne jamais
déduire, estimer, arrondir vers le haut, ni reprendre une valeur trouvée dans un ancien
document du dépôt sans l'avoir confrontée à cette liste.

Ce projet a déjà publié trois affirmations fabriquées (« Top 1 % Kaggle », « 87 % de
feature importance », « 27 % de micrométastases manquées »). Cette skill existe pour que
cela ne se reproduise pas.

## Sources de vérité

`evaluation_pro/results/` : `test_results.json`, `test_metrics_v2.json`, `cv_results.json`,
`tta_significance.json`, `explainability_v2.json`, `wsi_step2_cv/metrics_cv.json`.

En cas de doute, lire le fichier plutôt que de faire confiance à cette page.

## Modèle patch : test verrouillé, 33 004 patches, TTA ×5

| Grandeur | Valeur |
|---|---|
| AUC-ROC | **0,9979** (0,99787) |
| IC 95 % bootstrap | **[0,9975 ; 0,9982]** |
| Exactitude | **98,47 %** |
| F1 | **0,9810** |
| Brier | **0,0172** |
| Sensibilité | **97,94 %** |
| Spécificité | **98,82 %** |
| AUC sans TTA | **0,9974** |
| Erreurs au seuil 0,5 | **231 faux positifs, 275 faux négatifs** |

**0,9983 est l'AUC de validation du run v1.** Elle a piloté l'arrêt précoce, donc elle est
optimiste. Ne jamais la présenter comme le résultat final.

## Découpage des données

Jeu complet PatchCamelyon **220 025** patches · train 70 % = **154 017** ·
validation 15 % = **33 004** · **test verrouillé 15 % = 33 004** ·
proportion de cancer **40,50 %** dans les trois.

« 44 005 » ne correspond à aucun découpage du protocole v2.

## Validation croisée, échelle patch

AUC **0,9975 ± 0,0001** · exactitude **98,21 % ± 0,08** · sensibilité **97,53 %** ·
spécificité **98,67 %**. Cinq plis.

## Significativité du gain TTA

Test de DeLong apparié : **z = 6,62**, **p = 3,5 × 10⁻¹¹**. Gain d'AUC **+0,00045**,
soit 4,5 points de base.

## Monte Carlo Dropout : 20 000 patches, 30 passes

Exactitude 98,27 % · **346 erreurs** · écart-type 0,0085 (correct) contre 0,0142 (erroné) ·
**rapport 1,68** · Mann-Whitney unilatéral p = 5,6 × 10⁻⁷⁰ ·
**20,2 % des erreurs captées en relisant les 10 % les plus incertains** ·
taux d'erreur 3,50 % dans l'ensemble signalé contre 1,73 % globalement ·
**enrichissement × 2,02**.

Les anciennes valeurs 1,86 et 47 % venaient d'un run sur 2 000 patches avec 36 erreurs.
Elles sont périmées.

**L'incertitude ne culmine pas au seuil de décision.** La courbe montre un double pic vers
0,2 et 0,85 avec un creux à 0,5. Ce sont les *erreurs* qui se concentrent au centre.

## Grad-CAM

Ratio d'attention centre/périphérie sur 300 patches : **1,96** cancer, **0,60** sain.
Contrefactuel sur **250** patches, masquage des 20 % de pixels de plus forte attention :
**médiane 0,085**, moyenne 0,167, **44 %** au-delà de 0,1, 9,6 % au-delà de 0,5.

Afficher la médiane, pas la moyenne : la distribution est fortement asymétrique.

## FAISS

Base 20 000 patches du train, 1 000 requêtes du test verrouillé, k = 5, index plat exact.
Précision au rang 5 : **97,9 %** global, **98,2 %** sain, **97,6 %** cancer.

## Extension lame entière : MIL, Camelyon16

ABMIL + UNI gelé. AUC test **0,9954 ± 0,0039** sur **5 plis**, **129 lames sur 130**
(la lame `test_049` est absente du jeu de représentations UNI). 270 lames d'entraînement.
Réseau ABMIL : **361 346 paramètres**.

## Architecture et hyperparamètres

Backbone ConvNeXt-Tiny sans tête ImageNet **27,82 M** · tête résiduelle **460 801** ·
**modèle complet 28,3 M**, tous entraînés.

`lr = 1e-4` · **`batch = 64`** · `epochs = 20 max` · **`weight_decay = 1e-5`** ·
patience 4 · AdamW · CosineAnnealingLR · Focal Loss (α = 0,25, γ = 2,0) · AMP.

## Latence mesurée

Space HuggingFace, `cpu-basic` (2 vCPU), TTA ×5 comprise, aller-retour réseau inclus :
**environ 0,8 seconde par patch en régime chaud** (mesures : 1,09 / 0,76 / 0,78 / 0,69 s).
Le premier appel après inactivité est bien plus long, le Space redémarre.

## Chiffres cliniques et de contexte, tous sourcés

**Variabilité inter-observateurs**, Elmore et al., *JAMA* 2015;313(11):1122-32.
115 pathologistes, 240 cas, 6 900 interprétations. Concordance globale **75,3 %**
(IC 95 % 73,4–77,0), **96 %** sur carcinome infiltrant, **84 %** sur CCIS,
**48 %** sur hyperplasie canalaire atypique. DOI 10.1001/jama.2015.1405.

**Gain de l'assistance sur ganglion sentinelle** : Steiner et al., *Am J Surg Pathol* 2018.
Micrométastase : sensibilité **83,3 % → 91,2 %** (p = 0,023), temps **116 s → 61 s**.
Lame négative : **137 s → 111 s**. Aucun gain sur les macrométastases.

**Démographie**, CNOM, Atlas au 1ᵉʳ janvier 2026 : **1 573 pathologistes** en activité
régulière, densité **1,72 pour 100 000 habitants**, 61,5 % de salariés.
Rapport ministériel de novembre 2024 : **223 structures**, **28,9 millions de lames par an**,
**une dizaine de structures** numérisées en mai 2024.

**Seuils de stadification** : cellules tumorales isolées ≤ 0,2 mm → pN0(i+), aucune
conséquence thérapeutique · micrométastase 0,2 à 2 mm → pN1mi · macrométastase > 2 mm.

**Reproductibilité CTI / micrométastase**, Cserni, EWGBSP : **kappa 0,39 à 0,62** entre
experts européens. Il n'existe pas de vérité terrain reproductible sur cette tâche.

## Affirmations interdites

| Interdit | Pourquoi |
|---|---|
| « Top 1 % Kaggle », un rang, un classement | Le projet n'a **jamais** été soumis. Aucun `submission.csv`. |
| « 87 % de feature importance » | N'existe dans aucun fichier de résultats. |
| « 27 % de micrométastases manquées sous fatigue » | Aucune source. Utiliser Elmore 75,3 %. |
| « 6 min par lame », « plusieurs minutes d'examen manuel » | Aucune mention de durée dans le mémoire. |
| « 100K+ lames par laboratoire » | Non sourcé. |
| Une fourchette de résultats communautaires PatchCamelyon | Aucune publication centralisée. Seule référence citable : Veeling et al. 2018, AUC 0,963. |
| Le mot « souche » pour une tumeur | Terme de microbiologie. Dire type histologique, grade, ou sous-type moléculaire. |
| Un typage tumoral à partir de CAMELYON17 | CAMELYON17 ne fournit que des catégories de **taille** de métastase, agrégées en stade pN. |
| Arrondir 0,9979 en 0,998 | - |

## Formulations à préférer

« neutraliser les écarts de teinte » → **réduire la dispersion des teintes**. Aucune méthode
de normalisation ne neutralise.

« l'incertitude est maximale dans la zone ambiguë » → **les erreurs se concentrent près du
seuil de décision**.

Toute AUC principale s'affiche avec son intervalle de confiance. C'est ce qui distingue un
chiffre mesuré d'un chiffre annoncé.

## Expérience B : ABMIL sur H-optimus-0 (Apache 2.0), même protocole que le run UNI

Terminée le 4 octobre 2026, Kaggle. AUC test **0,9880 ± 0,0026** sur 5 plis, 129 lames
(min 0,9847, max 0,9918). Sensibilité à 0,50 **0,886 ± 0,016**, spécificité **1,000**.
Différence contre UNI pli à pli : −0,0092, −0,0097, −0,0044, −0,0092, −0,0043, moyenne
**−0,0074**, même signe sur les cinq plis. Ensemble des 5 plis : AUC 0,9908.

Source : `experiments/pipeline_v2/kaggle/RESULTATS_B.md` et dépôt HF `hakim78/pathos-abmil-hoptimus0`
(`metrics_cv.json`). Ne jamais présenter H-optimus-0 comme « équivalent » à UNI : il est
0,7 point en dessous, de façon systématique. Le seuil 0,50 est mal calibré (6 positives sur
49 manquées) : ne pas citer la sensibilité à 0,50 sans le dire.
