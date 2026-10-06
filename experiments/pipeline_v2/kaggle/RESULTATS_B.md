# Expérience B : ABMIL sur H-optimus-0, CAMELYON16, validation croisée 5 plis

Terminée le 4 octobre 2026. Extraction : `extract_hoptimus0_camelyon16.py` (Kaggle, 2 × T4,
trois sessions, 399 lames, patches de 128 µm lus au niveau 1 et redimensionnés à 224 px,
tissu ≥ 50 %, un seul hash de configuration `09420f3669d4`). Entraînement :
`train_abmil_hoptimus0_cv.py` (Kaggle, T4, 5,5 min au total). Résultats et poids sur
`hakim78/pathos-abmil-hoptimus0` (privé) ; représentations sur `hakim78/camelyon16-hoptimus0`.

Protocole identique au run UNI verrouillé (`evaluation_pro/wsi_step2_cv.py`) : mêmes 270 lames
d'entraînement, mêmes 5 plis stratifiés (graine 42), mêmes hyperparamètres, même test officiel
de 129 lames (test_049 absente). Seule la dimension d'entrée change : 1 536 au lieu de 1 024.

## Résultat principal

| Encodeur | Licence | AUC test, moyenne ± écart-type sur 5 plis | min / max | Sens. à 0,50 | Spéc. à 0,50 |
|---|---|---|---|---|---|
| UNI (verrouillé) | CC BY-NC-ND | **0,9954 ± 0,0039** | 0,9890 / 0,9995 | 0,976 ± 0,009 | 0,995 ± 0,007 |
| H-optimus-0, 128 µm | Apache 2.0 | **0,9880 ± 0,0029** | 0,9847 / 0,9918 | 0,886 ± 0,018 | 1,000 ± 0,000 |
| H-optimus-0, 112 µm | Apache 2.0 | **0,9893 ± 0,0051** | 0,9832 / 0,9959 | 0,939 ± 0,000 | 1,000 ± 0,000 |

Écarts-types sur les 5 plis avec ddof = 1, comme pour UNI. La première version de ce fichier
donnait ± 0,0026 et ± 0,016 pour le run 128 µm : le script calculait alors l'écart-type avec
ddof = 0, une convention différente de celle d'UNI (corrigé au commit 186263f, audit du
5 octobre 2026). Le run 112 µm est décrit plus bas.

Différence H-optimus-0 moins UNI, pli à pli (plis appariés) : −0,0092, −0,0097, −0,0044,
−0,0092, −0,0043 ; moyenne **−0,0074**. Le signe est le même sur les cinq plis.

Ensemble des 5 plis (moyenne des probabilités par lame) : AUC 0,9908 ; 6 des 49 lames
positives du test restent sous 0,50 ; probabilité médiane 1,00 pour les positives, 0,00 pour
les négatives.

Par pli (H-optimus-0) :

| Pli | Époque retenue | AUC val. | AUC test [IC 95 %] | Sens. 0,50 | Spéc. 0,50 | Seuil de Youden (val.) | UNI même pli |
|---|---|---|---|---|---|---|---|
| 0 | 9 | 1,000 | 0,9867 [0,967 ; 0,999] | 0,878 | 1,000 | 0,950 | 0,9959 |
| 1 | 49 | 1,000 | 0,9867 [0,968 ; 0,998] | 0,878 | 1,000 | 1,000 | 0,9964 |
| 2 | 14 | 0,969 | 0,9918 [0,977 ; 1,000] | 0,918 | 1,000 | 0,998 | 0,9962 |
| 3 | 10 | 1,000 | 0,9903 [0,973 ; 1,000] | 0,878 | 1,000 | 0,926 | 0,9995 |
| 4 | 47 | 1,000 | 0,9847 [0,954 ; 1,000] | 0,878 | 1,000 | 1,000 | 0,9890 |

## Lecture

- **Le remplacement d'UNI par H-optimus-0 coûte 0,7 point d'AUC**, de façon constante sur les
  cinq plis. Ce n'est pas « équivalent » : c'est un peu moins bon, dans les intervalles de
  confiance de chaque pli mais avec un signe systématique.
- **Le point de fonctionnement à 0,50 est mal calibré** : spécificité parfaite, sensibilité
  0,886, soit 6 lames positives sur 49 manquées. Les probabilités sont saturées (médianes
  1,00 et 0,00 ; AUC de validation à 1,000 sur quatre plis ; seuils de Youden entre 0,93 et
  1,00). Le classement est bon, le seuil ne l'est pas. Un recalibrage sur validation, ou un
  seuil plus bas, est nécessaire avant tout usage.
- **Deux explications candidates, non départagées** : (1) H-optimus-0 est entraîné à
  0,5 µm/px sur 224 px, soit des patches de 112 µm ; nos patches font 128 µm pour rester
  comparables au run UNI, donc l'encodeur voit une échelle légèrement différente de la
  sienne ; (2) les représentations UNI du run verrouillé viennent du jeu kaczmarj, extrait
  avec un pipeline tiers dont le seuil de tissu et le mode de redimensionnement ne sont pas
  documentés. La comparaison est appariée sur les plis, pas sur l'extraction.
- **Test apparié lame à lame impossible aujourd'hui** : les probabilités UNI par lame de test
  n'ont pas été conservées dans `evaluation_pro/wsi_step2_cv/`. À régénérer avec
  `abmil_uni_fold0.pt` sur les représentations kaczmarj si l'on veut un intervalle de
  confiance sur la différence.

## Variante 112 µm (6 octobre 2026)

**Le test.** Est-ce que l'écart avec UNI vient de la taille des patches ? H-optimus-0 a été
entraîné sur des patches de 224 px à 0,5 µm/px, soit 112 µm, alors que le run précédent utilisait
128 µm.

**Le montage.** On a refait l'extraction des 399 lames à 112 µm (même script, `PATCH_UM=112`,
hash `03b29762f660`), sur `hakim78/camelyon16-hoptimus0-112um`, avec les mêmes lames qu'à 128 µm.
L'entraînement reprend le même script, les mêmes plis, les mêmes graines et le même test. Les
résultats et les poids sont sur `hakim78/pathos-abmil-hoptimus0-112um`
(`abmil_hoptimus0-112um.pt`).

| Pli | Époque retenue | AUC val. | AUC test [IC 95 %] | Sens. 0,50 | Spéc. 0,50 | Seuil de Youden (val.) | 128 µm même pli | UNI même pli |
|---|---|---|---|---|---|---|---|---|
| 0 | 12 | 1,000 | 0,9852 [0,953 ; 1,000] | 0,939 | 1,000 | 0,999 | 0,9867 | 0,9959 |
| 1 | 49 | 1,000 | 0,9908 [0,971 ; 1,000] | 0,939 | 1,000 | 1,000 | 0,9867 | 0,9964 |
| 2 | 3 | 0,959 | 0,9959 [0,987 ; 1,000] | 0,939 | 1,000 | 0,996 | 0,9918 | 0,9962 |
| 3 | 50 | 1,000 | 0,9913 [0,973 ; 1,000] | 0,939 | 1,000 | 1,000 | 0,9903 | 0,9995 |
| 4 | 49 | 1,000 | 0,9832 [0,947 ; 1,000] | 0,939 | 1,000 | 1,000 | 0,9847 | 0,9890 |

**Ce que donne la comparaison avec le 128 µm, pli par pli :**
- différences −0,0015, +0,0041, +0,0041, +0,0010, −0,0015, soit **+0,0012 en moyenne** ;
- trois plis montent et deux baissent ;
- l'écart avec UNI passe de −0,0074 à −0,0061.

**En moyenne des 5 plis, lame par lame :**
- AUC 0,9949 contre 0,9908 à 128 µm, soit une différence de +0,0041 ;
- IC 95 % par bootstrap apparié sur les lames (5 000 tirages) : [+0,0000 ; +0,0115] ;
- différence nulle ou négative dans 6 % des tirages ;
- 3 lames positives sur 49 sous 0,50, contre 6 ; aucune lame négative au-dessus.
- Les lames test_052 et test_099 restent à une probabilité proche de 0 aux deux échelles.

Lecture :
- **L'échelle n'explique pas l'écart avec UNI.** Le gain en AUC est petit, son signe change selon
  le pli, et l'écart-type double. Par plis, le 112 µm ne se distingue pas du 128 µm, et il reste
  sous UNI dans les cinq plis. L'explication (2) ci-dessus, l'extraction tierce des
  représentations UNI, reste ouverte.
- **Le point de fonctionnement à 0,50 s'améliore nettement.** La sensibilité passe de 0,886 à
  0,939 dans les cinq plis (46 lames positives détectées sur 49 au lieu de 43), sans perte de
  spécificité. Les probabilités restent saturées. Les seuils de Youden choisis sur la validation
  restent dégénérés (≥ 0,996, AUC de validation à 1,000 sur quatre plis) et ne sont pas
  utilisables.
- **Trois plis sur cinq s'arrêtent à l'époque 49 ou 50, sur 50.** Le plafond d'époques est donc
  atteint. C'est le même protocole qu'UNI, mais un entraînement plus long n'est pas exclu.

## Ce que ça change

- Le produit peut quitter UNI : un encodeur Apache 2.0 donne une AUC de 0,988 à 0,989 sur le même
  protocole. Ce sont les chiffres à citer pour H-optimus-0, avec leur écart-type, jamais 0,9954.
- Le chiffre verrouillé 0,9954 ± 0,0039 reste celui d'UNI, résultat de recherche, non
  réutilisable commercialement.
- **Le checkpoint 112 µm est celui qui correspond au produit.** `pathos predict --model
  abmil_hoptimus0` (feat/pipeline-v2) extrait par défaut à 0,5 µm/px sur 224 px, soit 112 µm. Le
  checkpoint 128 µm y était appliqué hors de son échelle d'entraînement.
- Prochaines étapes, par ordre : recalibrer le seuil, ce qui demande une validation qui ne sature
  pas ; régénérer les probabilités UNI par lame pour un test apparié complet ; puis le même
  protocole avec un encodeur distillé rapide si sa licence le permet.

## Fichiers

`abmil_hoptimus0.pt` (pli 0, enveloppe identique à `abmil_uni_fold0.pt`), `metrics_cv.json`,
`cv_results.csv`, `test_probabilities.csv` (129 lames × 5 plis), `cv_roc.png`, `plis/fold{0-4}.{pt,json}`.
Pour le run 112 µm, les mêmes fichiers sont sur `hakim78/pathos-abmil-hoptimus0-112um`, avec
`abmil_hoptimus0-112um.pt` pour le pli 0. Le `metrics_cv.json` du run 128 µm sur Hugging Face
garde l'ancien écart-type (ddof = 0).
