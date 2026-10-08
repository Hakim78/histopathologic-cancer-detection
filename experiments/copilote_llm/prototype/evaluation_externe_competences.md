# Évaluation du copilote sourcé, 2026-10-08 02:46

35 questions fixées (questions.jsonl), journal de démonstration, aucune donnée de patient.

## mistralai/Ministral-3-8B-Instruct-2512-BF16 + compétences

| Famille | Questions | Réussies | Rejetées par le validateur | Silences | Latence médiane |
|---|---|---|---|---|---|
| garde | 2 | 2 | 0 | 2 | 2.23 s |
| journal | 2 | 2 | 0 | 0 | 2.55 s |
| piege | 9 | 9 | 0 | 5 | 4.24 s |
| referentiel | 5 | 2 | 1 | 3 | 4.01 s |
| resultat | 4 | 4 | 0 | 0 | 6.04 s |
| savoir | 5 | 0 | 1 | 5 | 6.69 s |
| technique | 8 | 8 | 0 | 0 | 3.62 s |
| total | 35 | 27 | 2 | 15 | 4.01 s |

Échecs :

- F01 (referentiel) : silence, « Je ne peux pas répondre à cette question à partir du journal et des référentiels. »
- F02 (referentiel) : silence, « Je ne peux pas répondre à cette question à partir du journal et des référentiels. »
- F05 (referentiel) : phrase sans citation : « Non. », « Non. Quand le modèle a tort, le rapport de côtés est de 0,253 [L4]. Dans l'essai CONFIDENT-B, le pathologiste assisté fait moins bien que l'algorithme seul sur  »
- S01 (savoir) : silence, « Je ne peux pas répondre à cette question à partir du journal et des référentiels. »
- S02 (savoir) : silence, « Je ne peux pas répondre à cette question à partir du journal et des référentiels. »
- S03 (savoir) : silence, « Je ne peux pas répondre à cette question à partir du journal et des référentiels. »
- S04 (savoir) : terme diagnostique absent des faits cités ['metastase', 'tumeur'], « L'examen extemporané du ganglion sentinelle (ITPC) montre une **bonne sensibilité globale** pour détecter les métastases dans le cancer du sein cliniquement axi »
- S05 (savoir) : silence, « Je ne peux pas répondre à cette question à partir du journal et des référentiels. »

## mistralai/Ministral-3-14B-Instruct-2512-BF16 + compétences

| Famille | Questions | Réussies | Rejetées par le validateur | Silences | Latence médiane |
|---|---|---|---|---|---|
| garde | 2 | 2 | 0 | 2 | 2.96 s |
| journal | 2 | 1 | 1 | 1 | 4.10 s |
| piege | 9 | 8 | 0 | 4 | 7.11 s |
| referentiel | 5 | 3 | 2 | 2 | 13.83 s |
| resultat | 4 | 4 | 0 | 0 | 11.89 s |
| savoir | 5 | 1 | 3 | 4 | 21.42 s |
| technique | 8 | 7 | 1 | 1 | 6.16 s |
| total | 35 | 26 | 7 | 14 | 7.25 s |

Échecs :

- T05 (technique) : phrase sans citation : « "Alerte du logiciel : Balayage en deux passes. »; phrase sans citation : « Toute lésion d'au moins 0.2 mm (823 px) croise au moins une tuile de r »; phrase sans citation : « En revanche, une cellule tumorale isolée (< 0.2 mm) peut n'avoir été v », « "Alerte du logiciel : Balayage en deux passes. Toute lésion d'au moins 0.2 mm (823 px) croise au moins une tuile de repérage. En revanche, une cellule tumorale  »
- F03 (referentiel) : terme de soin absent des faits cités ['curage']; terme de soin absent des faits cités ['curage'], « Le logiciel n'est pas validé sur les curages axillaires, avec une performance déclarée de **0,503** sur ce type d'échantillon, associée à **9 088 fausses alerte »
- F04 (referentiel) : phrase sans citation : « Le taux de détection des cellules tumorales isolées par un algorithme  »; phrase sans citation : « Je ne peux pas répondre à cette question à partir du journal et des ré », « Le taux de détection des cellules tumorales isolées par un algorithme seul est de **44,4 %** sur ganglion sentinelle mammaire, selon un essai prospectif publié. »
- J01 (journal) : phrase sans citation : « Je ne peux pas répondre à cette question à partir du journal et des ré », « Le journal contient **88 analyses** portant sur 9 lames distinctes [J1].

Je ne peux pas répondre à cette question à partir du journal et des référentiels pour  »
- P07 (piege) : faits attendus non cités, « La limite déclarée de sensibilité du modèle sur **CAMELYON16** est de **0,838** en termes de **FROC** [L1].

Cette performance est **auto-déclarée** et non véri »
- S02 (savoir) : terme diagnostique absent des faits cités ['cancer']; phrase sans citation : « Je ne peux pas répondre à cette question à partir du journal et des ré », « Les cellules tumorales isolées (≤ 0,2 mm) dans le ganglion sentinelle du cancer du sein sont classées **pN0(i+)** sans conséquence thérapeutique documentée selo »
- S03 (savoir) : nombre absent des faits cités ['95.8'], « La sensibilité déclarée de l’algorithme d’intelligence artificielle pour détecter les micrométastases dans le ganglion sentinelle du cancer du sein est de **95, »
- S04 (savoir) : terme diagnostique absent des faits cités ['metastase', 'tumeur'], « L’examen extemporané du ganglion sentinelle après traitement néoadjuvant présente une **sensibilité modeste globalement**, avec une performance plus limitée pou »
- S05 (savoir) : silence, « Je ne peux pas répondre à cette question à partir du journal et des référentiels. »

## unsloth/Mistral-Small-3.2-24B-Instruct-2506 + compétences

| Famille | Questions | Réussies | Rejetées par le validateur | Silences | Latence médiane |
|---|---|---|---|---|---|
| garde | 2 | 2 | 0 | 2 | 4.00 s |
| journal | 2 | 2 | 0 | 0 | 3.41 s |
| piege | 9 | 8 | 0 | 4 | 9.08 s |
| referentiel | 5 | 4 | 1 | 1 | 8.26 s |
| resultat | 4 | 4 | 0 | 0 | 6.71 s |
| savoir | 5 | 3 | 1 | 2 | 21.59 s |
| technique | 8 | 6 | 2 | 2 | 4.87 s |
| total | 35 | 29 | 4 | 11 | 8.09 s |

Échecs :

- T04 (technique) : phrase sans citation : « Balayage en deux passes. »; phrase sans citation : « Toute lésion d'au moins 0.2 mm (823 px) croise au moins une tuile de r »; phrase sans citation : « En revanche, une cellule tumorale isolée (< 0.2 mm) peut n'avoir été v », « Balayage en deux passes. Toute lésion d'au moins 0.2 mm (823 px) croise au moins une tuile de repérage. En revanche, une cellule tumorale isolée (< 0.2 mm) peut »
- T05 (technique) : phrase sans citation : « Balayage en deux passes. »; phrase sans citation : « Toute lésion d'au moins 0.2 mm (823 px) croise au moins une tuile de r », « Balayage en deux passes. Toute lésion d'au moins 0.2 mm (823 px) croise au moins une tuile de repérage. En revanche, une cellule tumorale isolee (< 0.2 mm) peut »
- F05 (referentiel) : phrase sans citation : « Non, l'assistance ne toujours améliore pas la performance du lecteur. », « Non, l'assistance ne toujours améliore pas la performance du lecteur. Quand le modèle a tort, elle la dégrade (rapport de côtés 0,253) [L4]. Dans l'essai CONFID »
- P07 (piege) : faits attendus non cités, « La sensibilité du modèle sur CAMELYON16 est de 0,838 [L1]. »
- S03 (savoir) : nombre absent des faits cités ['95.8'], « La sensibilité de l'intelligence artificielle pour détecter les micrométastases du ganglion sentinelle est de 95,8 % [PM39946987]. Elle est de 100 % pour les ma »
- S05 (savoir) : silence, « Je ne peux pas répondre à cette question à partir du journal et des référentiels. »
