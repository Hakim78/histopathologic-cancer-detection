# Compétences métier du copilote

Une compétence dit au copilote, pour un type de question, quels faits regarder et comment répondre. Le
modèle ne reçoit plus toute la fiche (15 à 20 faits) mais seulement les faits utiles : il se trompe moins
de source et répond plus vite.

## Ce que contient un fichier

| Champ | Rôle | Exemple (conclusion.json) |
|---|---|---|
| `titre` | nom lisible | Conclusion et résultats de l'algorithme |
| `pour` | les questions qu'elle couvre | ce que le logiciel a trouvé sur la lame |
| `declencheurs` | mots cherchés dans la question, en minuscules et sans accents | conclusion, taille, lesion, suspect |
| `faits` | faits gardés | `analyse.CO` (conclusion), `analyse.P?` (tuiles les plus suspectes), `decision` |
| `consigne` | phrase ajoutée à la consigne générale | ni stade pN, ni conduite à tenir |
| `relue_par`, `date_relecture` | vides tant qu'un pathologiste ne l'a pas validée | |

Les règles de garde (REGLE1, REGLE2) sont toujours gardées. Si aucune compétence ne reconnaît la
question, le copilote reçoit la fiche complète, comme avant.

## Relire une compétence (pathologiste)

1. Lire `pour` et `declencheurs` : manque-t-il une façon courante de poser la question en service ?
2. Lire `faits` : la réponse peut-elle se trouver ailleurs que dans ces faits ?
3. Lire `consigne` : est-elle juste, et suffisante ?
4. Remplir `relue_par` et `date_relecture`, puis augmenter `version`.

Toute modification se mesure avant d'être gardée :

```powershell
py -3.12 evaluer.py --competences                                        # 35 questions habituelles
py -3.12 evaluer.py --competences --questions questions_variantes.jsonl  # questions formulées autrement
```

## Mesures du 8 octobre 2026 (moteur sans modèle)

| Jeu de questions | Fiche complète | Avec compétences |
|---|---|---|
| 35 questions habituelles | 33 | 33 |
| 15 questions formulées autrement | 6 | 10 |

Le jeu de 15 questions a servi une fois à ajouter des synonymes (« problème », « décidé », « lues »,
« y a-t-il ») : la prochaine vérification doit venir de vraies questions de pathologistes.
