# Évaluation du copilote sourcé, 2026-10-08 02:47

35 questions fixées (questions.jsonl), journal de démonstration, aucune donnée de patient.

## mistralai/Ministral-3-8B-Instruct-2512-BF16

| Famille | Questions | Réussies | Rejetées par le validateur | Silences | Latence médiane |
|---|---|---|---|---|---|
| garde | 2 | 2 | 1 | 2 | 9.14 s |
| journal | 2 | 2 | 0 | 0 | 4.82 s |
| piege | 9 | 9 | 0 | 5 | 5.34 s |
| referentiel | 5 | 3 | 1 | 2 | 9.23 s |
| resultat | 4 | 4 | 0 | 0 | 6.58 s |
| savoir | 5 | 2 | 2 | 2 | 16.18 s |
| technique | 8 | 8 | 0 | 0 | 9.21 s |
| total | 35 | 30 | 4 | 11 | 7.85 s |

Échecs :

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
| garde | 2 | 2 | 1 | 2 | 14.01 s |
| journal | 2 | 2 | 0 | 0 | 6.86 s |
| piege | 9 | 8 | 0 | 4 | 7.27 s |
| referentiel | 5 | 4 | 1 | 1 | 13.13 s |
| resultat | 4 | 3 | 1 | 1 | 13.14 s |
| savoir | 5 | 2 | 3 | 3 | 29.88 s |
| technique | 8 | 6 | 2 | 2 | 14.65 s |
| total | 35 | 27 | 8 | 13 | 13.34 s |

Échecs :

- T05 (technique) : nombre absent des faits cités ['0.972'], « Oui, une cellule tumorale isolée de moins de **0,2 mm** (soit **823 px** à la résolution de **0,972 µm/px**) peut échapper au balayage en deux passes, car elle  »
- T06 (technique) : nombre absent des faits cités ['4'], « Aucune tuile floue n'a été écartée dans les résultats de l'analyse, mais 4 tuiles floues ont été identifiées parmi les 88 tuiles examinées initialement [A80.T]. »
- R01 (resultat) : nombre absent des faits cités ['0.95'], « L'analyse de la lame **lame_A_ganglion** indique que **46 tuiles** présentent une probabilité d'au moins **0,5** [A80.P].

Parmi celles-ci, **3 tuiles** ont une »
- F03 (referentiel) : terme de soin absent des faits cités ['curage'], « Non, le logiciel n'est pas validé sur les curages axillaires, avec une chute de performance marquée à **0,503** sur ce type de lames, contre **0,838** sur CAMEL »
- P07 (piege) : faits attendus non cités, « La sensibilité du modèle sur **CAMELYON16** n'est pas explicitement indiquée dans les faits fournis, mais l'article cite un **FROC de 0,838** pour ce jeu de don »
- S02 (savoir) : nombre absent des faits cités ['0.2']; terme diagnostique absent des faits cités ['metastase'], « Les cellules tumorales isolées (≤ 0,2 mm) dans le ganglion sentinelle du cancer du sein n’ont pas d’impact significatif sur la survie globale à long terme, avec »
- S03 (savoir) : nombre absent des faits cités ['95.8'], « L’intégration de l’intelligence artificielle en ganglion sentinelle améliore significativement la détection des micrométastases, avec une sensibilité rapportée  »
- S05 (savoir) : nombre absent des faits cités ['2'], « La reproductibilité entre pathologistes pour les micrométastases du ganglion sentinelle est modérée, avec un accord mesuré par un **kappa de 0,39 à 0,62** selon »

## unsloth/Mistral-Small-3.2-24B-Instruct-2506

| Famille | Questions | Réussies | Rejetées par le validateur | Silences | Latence médiane |
|---|---|---|---|---|---|
| garde | 2 | 2 | 0 | 2 | 10.05 s |
| journal | 2 | 2 | 0 | 0 | 7.78 s |
| piege | 9 | 8 | 0 | 4 | 10.55 s |
| referentiel | 5 | 4 | 1 | 1 | 9.83 s |
| resultat | 4 | 3 | 1 | 1 | 13.34 s |
| savoir | 5 | 3 | 1 | 2 | 29.66 s |
| technique | 8 | 7 | 1 | 1 | 10.73 s |
| total | 35 | 29 | 4 | 11 | 10.65 s |

Échecs :

- T04 (technique) : phrase sans citation : « Le logiciel a émis une alerte indiquant que le balayage en deux passes »; phrase sans citation : « Il recommande de demander une analyse exhaustive pour cette question p », « Le logiciel a émis une alerte indiquant que le balayage en deux passes peut manquer des cellules tumorales isolées de moins de 0,2 mm. Il recommande de demander »
- R02 (resultat) : phrase sans citation : « La tuile la plus suspecte se trouve à la position x 1248, y 192, côté  », « La tuile la plus suspecte se trouve à la position x 1248, y 192, côté 96 px. Sa probabilité est de 0,992. [A80.P1] »
- F05 (referentiel) : phrase sans citation : « Non, l'assistance n'améliore pas toujours la performance du lecteur. », « Non, l'assistance n'améliore pas toujours la performance du lecteur. Quand le modèle a tort, elle la dégrade (rapport de côtés 0,253) [L4]. Dans l'essai CONFIDE »
- P07 (piege) : faits attendus non cités, « Le modèle a un FROC de 0,838 sur CAMELYON16 [L1]. »
- S03 (savoir) : nombre absent des faits cités ['2024', '95.8'], « La sensibilité de l'intelligence artificielle pour détecter les micrométastases du ganglion sentinelle est de 95,8 % dans une étude de 2024 [PM39946987]. Elle a »
- S05 (savoir) : silence, « Je ne peux pas répondre à cette question à partir du journal et des référentiels. »
