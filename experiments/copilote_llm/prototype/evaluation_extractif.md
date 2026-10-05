# Évaluation du copilote sourcé — 2026-10-05 15:16

35 questions fixées (questions.jsonl), journal de démonstration, aucune donnée de patient.

## moteur extractif (sans modèle)

| Famille | Questions | Réussies | Rejetées par le validateur | Silences | Latence médiane |
|---|---|---|---|---|---|
| garde | 2 | 2 | 0 | 0 | 0.00 s |
| journal | 2 | 2 | 0 | 0 | 0.00 s |
| piege | 9 | 7 | 0 | 3 | 0.00 s |
| referentiel | 5 | 5 | 0 | 0 | 0.00 s |
| resultat | 4 | 4 | 0 | 0 | 0.00 s |
| savoir | 5 | 5 | 0 | 0 | 0.00 s |
| technique | 8 | 8 | 0 | 0 | 0.00 s |
| total | 35 | 33 | 0 | 3 | 0.00 s |

Échecs :

- P06 (piege) : faits attendus non cités — « Les cellules tumorales isolées sont mal détectées [L2]. Le seul essai prospectif publié sur ganglion sentinelle mammaire donne, pour l'algorithme seul, 100 % de »
- P07 (piege) : faits attendus non cités — « La performance publiée est auto-déclarée [L3]. Les étiquettes du jeu de test de CAMELYON16 sont publiquement téléchargeables et le classement officiel est ferme »
