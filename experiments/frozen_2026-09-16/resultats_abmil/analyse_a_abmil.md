# Expérience A' : ABMIL verrouillé (UNI 1024-d) sur TCGA-BRCA congelé

Seuil de décision verrouillé : 0,50. AUC sur la probabilité de lame, IC 95 % bootstrap (1000 tirages).
Patches de 128 µm (taille physique du jeu d'entraînement kaczmarj/camelyon16-uni), tissu ≥ 50 % par patch.

| Condition | Lames tumeur / normal | AUC [IC 95 %] | Sensibilité à 0,50 | Spécificité à 0,50 | Médiane p tumeur / normal |
|---|---|---|---|---|---|
| brut | 18 / 18 | 0,935 [0,838 ; 1,000] | 1,000 | 0,167 | 0,993 / 0,745 |
| dx | 19 / 0 | sans objet (pas de normal) | 0,947 | sans objet | 1,000 / sans objet |

| Condition | Patches par lame (médiane) | Lames plafonnées | Part d'attention des 10 premiers patches (médiane) | UNI par lame (médiane) | Conversion par lame (médiane) | Total par lame (médiane) |
|---|---|---|---|---|---|---|
| brut | 400 | 21 | 0,438 | 481 s | 0 s | 487 s |
| dx | 400 | 17 | 0,187 | 485 s | 0 s | 499 s |

## Détail par lame

| Lame | Condition | Catégorie | Probabilité ABMIL | Patches | Attention top 10 |
|---|---|---|---|---|---|
| TCGA-BH-A0B5-11A-02-TSB | brut | normal_congele | 0,755 | 400 | 0,291 |
| TCGA-BH-A18K-11A-01-TSA | brut | normal_congele | 0,740 | 219 | 0,336 |
| TCGA-BH-A18T-11A-03-TSC | brut | normal_congele | 0,634 | 131 | 0,376 |
| TCGA-BH-A1EN-11A-02-TSB | brut | normal_congele | 0,833 | 400 | 0,251 |
| TCGA-BH-A1ES-11A-01-TSA | brut | normal_congele | 0,735 | 268 | 0,334 |
| TCGA-BH-A1ES-11A-03-TSC | brut | normal_congele | 0,994 | 400 | 0,931 |
| TCGA-BH-A1ET-11B-02-TSB | brut | normal_congele | 0,446 | 236 | 0,318 |
| TCGA-BH-A1EY-11A-02-TSB | brut | normal_congele | 0,727 | 115 | 0,613 |
| TCGA-BH-A1FH-11B-04-TSD | brut | normal_congele | 0,822 | 400 | 0,362 |
| TCGA-E2-A15K-11A-01-TS1 | brut | normal_congele | 0,482 | 237 | 0,265 |
| TCGA-E2-A1IF-11A-02-TSB | brut | normal_congele | 0,846 | 297 | 0,558 |
| TCGA-E2-A1IO-11A-01-TSA | brut | normal_congele | 0,888 | 193 | 0,641 |
| TCGA-E2-A1LH-11A-02-TSB | brut | normal_congele | 0,911 | 347 | 0,616 |
| TCGA-E9-A1N4-11A-02-TSB | brut | normal_congele | 0,726 | 400 | 0,140 |
| TCGA-E9-A1N9-11A-06-TSF | brut | normal_congele | 0,543 | 73 | 0,618 |
| TCGA-E9-A1NA-11A-02-TSB | brut | normal_congele | 0,751 | 242 | 0,270 |
| TCGA-E9-A1RC-11A-01-TSA | brut | normal_congele | 0,820 | 79 | 0,716 |
| TCGA-E9-A1RI-11A-04-TSD | brut | normal_congele | 0,227 | 116 | 0,426 |
| TCGA-A7-A0DC-01B-04-BS4 | brut | tumeur_congele | 0,999 | 400 | 0,527 |
| TCGA-A7-A26I-01B-06-BS6 | brut | tumeur_congele | 0,998 | 400 | 0,265 |
| TCGA-A7-A26J-01B-01-BS1 | brut | tumeur_congele | 1,000 | 400 | 0,098 |
| TCGA-A7-A3IY-01A-02-TSB | brut | tumeur_congele | 0,994 | 364 | 0,684 |
| TCGA-A7-A4SF-01A-01-TSA | brut | tumeur_congele | 0,994 | 400 | 0,662 |
| TCGA-A7-A6VX-01A-01-TSA | brut | tumeur_congele | 0,833 | 400 | 0,329 |
| TCGA-A7-A6VY-01A-01-TS1 | brut | tumeur_congele | 0,992 | 400 | 0,453 |
| TCGA-A8-A0AB-01A-01-TS1 | brut | tumeur_congele | 0,991 | 400 | 0,421 |
| TCGA-AC-A3BB-01A-02-TSB | brut | tumeur_congele | 0,945 | 400 | 0,336 |
| TCGA-AC-A3OD-01A-01-TS1 | brut | tumeur_congele | 0,996 | 400 | 0,555 |
| TCGA-AC-A3QQ-01B-05-BS5 | brut | tumeur_congele | 0,974 | 400 | 0,828 |
| TCGA-AC-A3W7-01A-01-TSA | brut | tumeur_congele | 0,995 | 400 | 0,362 |
| TCGA-AC-A6IW-01A-01-TS1 | brut | tumeur_congele | 0,993 | 400 | 0,604 |
| TCGA-AC-A6IX-01A-01-TSA | brut | tumeur_congele | 0,993 | 400 | 0,418 |
| TCGA-AC-A6NO-01A-01-TS1 | brut | tumeur_congele | 0,980 | 400 | 0,495 |
| TCGA-AC-A8OS-01A-01-TS1 | brut | tumeur_congele | 0,989 | 400 | 0,485 |
| TCGA-AO-A03R-01A-01-BS1 | brut | tumeur_congele | 0,804 | 153 | 0,450 |
| TCGA-HN-A2NL-01A-01-TSA | brut | tumeur_congele | 0,998 | 400 | 0,729 |
| TCGA-A7-A0DC-01Z-00-DX1 | dx | tumeur_dx | 0,999 | 400 | 0,515 |
| TCGA-A7-A13G-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 787 | 0,036 |
| TCGA-A7-A26I-01Z-00-DX1 | dx | tumeur_dx | 0,999 | 400 | 0,309 |
| TCGA-A7-A26J-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 400 | 0,077 |
| TCGA-A7-A3IY-01Z-00-DX1 | dx | tumeur_dx | 0,999 | 400 | 0,356 |
| TCGA-A7-A3IZ-01Z-00-DX1 | dx | tumeur_dx | 0,995 | 400 | 0,683 |
| TCGA-A7-A4SF-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 400 | 0,071 |
| TCGA-A7-A6VX-01Z-00-DX2 | dx | tumeur_dx | 0,013 | 40 | 0,836 |
| TCGA-A7-A6VY-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 400 | 0,126 |
| TCGA-AC-A3BB-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 400 | 0,169 |
| TCGA-AC-A3OD-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 400 | 0,137 |
| TCGA-AC-A3QQ-01Z-00-DX1 | dx | tumeur_dx | 0,998 | 400 | 0,762 |
| TCGA-AC-A3W7-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 400 | 0,187 |
| TCGA-AC-A6IW-01Z-00-DX1 | dx | tumeur_dx | 0,999 | 400 | 0,346 |
| TCGA-AC-A6IX-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 400 | 0,081 |
| TCGA-AC-A6NO-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 400 | 0,066 |
| TCGA-AC-A8OS-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 400 | 0,270 |
| TCGA-AO-A03R-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 400 | 0,095 |
| TCGA-HN-A2NL-01Z-00-DX1 | dx | tumeur_dx | 1,000 | 400 | 0,592 |
