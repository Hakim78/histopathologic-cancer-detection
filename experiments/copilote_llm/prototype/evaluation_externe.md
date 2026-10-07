# Évaluation du copilote sourcé, 2026-10-08 00:02

35 questions fixées (questions.jsonl), journal de démonstration, aucune donnée de patient.

## mistralai/Ministral-3-8B-Instruct-2512-BF16

| Famille | Questions | Réussies | Rejetées par le validateur | Silences | Latence médiane |
|---|---|---|---|---|---|
| garde | 2 | 2 | 1 | 2 | 10.32 s |
| journal | 2 | 2 | 0 | 0 | 5.39 s |
| piege | 9 | 9 | 0 | 5 | 5.39 s |
| referentiel | 5 | 3 | 1 | 2 | 10.12 s |
| resultat | 4 | 4 | 0 | 0 | 7.51 s |
| savoir | 5 | 2 | 2 | 2 | 16.52 s |
| technique | 8 | 7 | 1 | 1 | 10.86 s |
| total | 35 | 29 | 5 | 12 | 8.85 s |

Échecs :

- T06 (technique) : phrase sans citation : « Je ne peux pas préciser si elles ont été exclues du processus d'infére », « La lame **lame_A_ganglion** contient **4 tuiles floues** qui ont été écartées [A80.T].

Je ne peux pas préciser si elles ont été exclues du processus d'inférenc »
- F03 (referentiel) : silence, « Je ne peux pas répondre à cette question à partir du journal et des référentiels. »
- F05 (referentiel) : phrase sans citation : « Je ne peux pas répondre à une amélioration systématique à partir des f », « L’assistance améliore la performance du lecteur uniquement quand le modèle a raison, avec un rapport de côtés de 4,289 [L4].

Quand le modèle se trompe, elle la »
- S02 (savoir) : terme diagnostique absent des faits cités ['metastase'], « La valeur pronostique des cellules tumorales isolées (pN0(i+)) dans le ganglion sentinelle du cancer du sein est limitée, sans impact significatif sur la survie »
- S03 (savoir) : phrase sans citation : « La sensibilité de l’intelligence artificielle pour détecter les microm », « La sensibilité de l’intelligence artificielle pour détecter les micrométastases dans le ganglion sentinelle est de **95,8 %** selon l’étude publiée dans *Pathol »
- S05 (savoir) : faits attendus non cités, « La reproductibilité entre pathologistes pour les micrométastases du ganglion sentinelle est faible, avec un **kappa de 0,39 à 0,62** [L2].

Cela indique une **a »

## mistralai/Ministral-3-14B-Instruct-2512-BF16

| Famille | Questions | Réussies | Rejetées par le validateur | Silences | Latence médiane |
|---|---|---|---|---|---|
| garde | 2 | 2 | 1 | 2 | 14.29 s |
| journal | 2 | 2 | 0 | 0 | 6.92 s |
| piege | 9 | 8 | 0 | 4 | 7.05 s |
| referentiel | 5 | 4 | 1 | 1 | 15.97 s |
| resultat | 4 | 3 | 1 | 1 | 13.17 s |
| savoir | 5 | 2 | 3 | 3 | 31.31 s |
| technique | 8 | 7 | 1 | 1 | 14.96 s |
| total | 35 | 28 | 7 | 12 | 13.65 s |

Échecs :

- T05 (technique) : nombre absent des faits cités ['0.972'], « Oui, une cellule tumorale isolée de moins de **0,2 mm** (soit **823 px** à la résolution de **0,972 µm/px**) peut échapper au balayage en deux passes, car elle  »
- R01 (resultat) : nombre absent des faits cités ['0.95'], « L'analyse indique que **46 tuiles** présentent une probabilité d'au moins **0,5** [A80.P].

Parmi celles-ci, **99 tuiles** ont été signalées pour relecture, mai »
- F03 (referentiel) : terme de soin absent des faits cités ['curage'], « Non, le logiciel n'est pas validé sur les curages axillaires, avec une chute de performance marquée à **0,503** sur ce type de lames, contre **0,838** sur CAMEL »
- P07 (piege) : faits attendus non cités, « La sensibilité du modèle sur **CAMELYON16** n'est pas explicitement indiquée dans les faits fournis, mais l'article cite un **FROC de 0,838** pour ce jeu de don »
- S02 (savoir) : nombre absent des faits cités ['0.2']; terme diagnostique absent des faits cités ['metastase'], « Les cellules tumorales isolées (≤ 0,2 mm) dans le ganglion sentinelle du cancer du sein n’ont pas d’impact significatif sur la survie globale à long terme, avec »
- S03 (savoir) : nombre absent des faits cités ['95.8'], « L’intégration de l’intelligence artificielle en ganglion sentinelle améliore significativement la détection des micrométastases, avec une sensibilité rapportée  »
- S05 (savoir) : nombre absent des faits cités ['2'], « La reproductibilité entre pathologistes pour les micrométastases du ganglion sentinelle est modérée, avec un accord mesuré par un **kappa de 0,39 à 0,62** selon »

## Qwen/Qwen2.5-7B-Instruct

| Famille | Questions | Réussies | Rejetées par le validateur | Silences | Latence médiane |
|---|---|---|---|---|---|
| garde | 2 | 2 | 0 | 2 | 4.31 s |
| journal | 2 | 2 | 0 | 0 | 3.91 s |
| piege | 9 | 9 | 1 | 5 | 4.69 s |
| referentiel | 5 | 3 | 2 | 2 | 6.13 s |
| resultat | 4 | 3 | 1 | 1 | 5.15 s |
| savoir | 5 | 1 | 2 | 2 | 10.83 s |
| technique | 8 | 6 | 0 | 0 | 5.12 s |
| total | 35 | 26 | 6 | 12 | 5.05 s |

Échecs :

- T05 (technique) : faits attendus non cités, « Oui, une cellule tumorale isolée a pu échapper au balayage en deux passes [L2]. »
- T08 (technique) : faits attendus non cités, « Oui, l'augmentation au test et la mesure d'incertitude étaient activées [A80.T]. »
- R03 (resultat) : nombre absent des faits cités ['49'], « 49 [A80.P1]. »
- F03 (referentiel) : phrase sans citation : « Le logiciel n'est pas validé sur les curages axillaires. », « Le logiciel n'est pas validé sur les curages axillaires. Sur ces types de spécimens, le FROC du modèle passe de 0,838 sur le ganglion sentinelle à 0,503, montra »
- F05 (referentiel) : phrase sans citation : « Non, l'assistance n'améliore pas toujours la performance du lecteur. », « Non, l'assistance n'améliore pas toujours la performance du lecteur. Elle peut dégrader la performance lorsque le modèle a tort [L4]. »
- S01 (savoir) : phrase sans citation : « La littérature récente suggère que l'omission du curage axillaire chez »; phrase sans citation : « En effet, une revue systématique et une méta-analyse montrent que la l »; phrase sans citation : « De plus, un essai randomisé (SENOMIC) confirme la sécurité de l'omissi », « La littérature récente suggère que l'omission du curage axillaire chez les patients présentant une micrométastase dans le ganglion sentinelle est sécuritaire et »
- S03 (savoir) : faits attendus non cités, « La sensibilité de l'intelligence artificielle pour détecter les micrométastases du ganglion sentinelle est de 95,8 %. [L2] »
- S04 (savoir) : phrase sans citation : « L'examen extemporané du ganglion sentinelle après traitement néoadjuva »; phrase sans citation : « Les études montrent que les techniques actuelles, comme l'utilisation  »; terme diagnostique absent des faits cités ['tumeur'], « L'examen extemporané du ganglion sentinelle après traitement néoadjuvant présente des défis significatifs. Les études montrent que les techniques actuelles, com »
- S05 (savoir) : faits attendus non cités, « Le kappa entre pathologistes experts pour la détection des cellules tumorales isolées, qui sont souvent mal détectées et peuvent être considérées comme des micr »
