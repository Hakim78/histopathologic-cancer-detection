# MLflow pour le copilote : démarrage

Préparé dans la nuit du 5 au 6 octobre 2026. Tout se passe dans `experiments/copilote_llm/prototype/`.

## Ce qui est déjà prêt

- **MLflow 3.16.1** installé pour `py -3.12`.
- **Stockage local** dans `prototype/mlflow/` : une base `mlflow.db` et un dossier `artefacts/`. Ce dossier
  est ignoré par git. Rien ne sort du poste, et l'interface n'écoute que `127.0.0.1`.
- **Une expérience, `copilote-pathos`**, qui contient déjà trois runs :

| Run | Ce qu'il mesure | Résultat |
|---|---|---|
| `banc · validateur v1 (référence)` | ce que laissent passer les garde-fous | 3/15 phrases fautives bloquées · 11/11 légitimes acceptées · 2/6 questions de prise en charge refusées · 4/4 légitimes traitées |
| `moteur extractif · validateur v1` | les 35 questions, mesurées cette nuit | 33/35 |
| `moteur extractif (sans modèle) (importé)` | `evaluation_extractif.json` du 5 octobre | 33/35 (identique, seules les latences diffèrent) |

- **Les fichiers**, dont un seul parle à MLflow :
  - `suivi.py` : seul fichier qui appelle MLflow. Les scripts de mesure l'appellent via `--mlflow`.
  - `banc_validateur.py` et `banc_validateur.jsonl` : nouveaux. Le banc soumet aux garde-fous
    26 phrases et 10 questions écrites à la main, dont les contournements trouvés par l'audit. Il
    tourne sans modèle ni réseau, sur les faits figés de `lot_evaluation.json`, donc il est
    reproductible.
  - `evaluer.py` : il accepte maintenant `--mlflow` et `--nom`.

## Étape 1 : Ouvrir l'interface (5 min)

```powershell
cd experiments\copilote_llm\prototype
py -3.12 suivi.py ui
```

Ouvre http://127.0.0.1:5000 dans le navigateur. Pour arrêter, fais Ctrl+C dans le terminal. Si le
port 5000 est déjà pris, lance `py -3.12 suivi.py ui --port 5001`.

À regarder, dans cet ordre :
1. **Experiments → copilote-pathos** : le tableau des trois runs.
2. **Un clic sur `banc · validateur v1 (référence)`** :
   - onglet **Overview** : paramètres et métriques ;
   - onglet **Artifacts** : `banc.png`, `cas.json` (une ligne par cas, avec le motif du validateur),
     `rapport.md`, `code/validateur.py`.
3. **Le bouton des colonnes du tableau** : ajoute `banc/phrases_fautives_bloquees` et
   `reussite/total`.

## Étape 2 : Les notions, sur nos runs (10 min)

| Notion MLflow | Ce que c'est | Chez nous |
|---|---|---|
| Expérience | un dossier de runs comparables | `copilote-pathos` |
| Run | une mesure | un passage du banc, ou une évaluation d'un moteur ou d'un modèle |
| Paramètres | ce qui a été mesuré, et avec quoi ; fixé une fois pour toutes | `moteur`, `modele`, `commit_git`, `empreinte_*` |
| Métriques | les chiffres que l'on compare | `banc/…`, `reussite/…`, `compte/…`, `latence/…` (le `/` les range par groupe) |
| Artefacts | les fichiers de détail | tableau par cas, rapport, figure, code du validateur au moment de la mesure |
| Tags | des étiquettes pour filtrer | `type` = `banc` ou `evaluation`, `origine` |
| Dataset | le jeu de questions déclaré, avec son empreinte | `questions copilote`, `banc des garde-fous` |

**Règle de lecture.** Deux runs ne se comparent que si leurs empreintes de données sont identiques :
`empreinte_questions`, `empreinte_lot_fige` et `empreinte_journal_logiciel`. C'est important, parce
que l'évaluation lit `journal/pathos_audit.db`, qui change chaque fois que tu utilises le logiciel.
Le paramètre `code_non_commite` vaut `True` sur les runs de cette nuit, parce que `suivi.py` et le
banc ne sont pas encore commités. Commite avant de mesurer, et ce paramètre passera à `False`.

## Étape 3, Premier vrai exercice : corriger le validateur et le mesurer (45 à 60 min)

**Objectif** : faire monter `banc/phrases_fautives_bloquees` sans faire baisser
`banc/phrases_legitimes_acceptees`, qui doit rester à 11/11. Un validateur qui rejette tout aurait
100 % à la première mesure et 0 % à la seconde. C'est pour ça qu'on les lit ensemble.

1. **Voir les écarts** : `py -3.12 banc_validateur.py`.
2. **Corriger une famille de failles à la fois**, dans `copilote.py` (fonction `valider`) ou dans
   `savoir.py` (fonction `question_de_prise_en_charge`) :

| Cas du banc | Faille | Piste de correction |
|---|---|---|
| V01-V03 | stade pN, ypN1, N1mi | une regex plus large, du type `(?<![A-Za-z])[yrc]?p?N\s*-?\s*[0-3x]` (avec `mi` et `(i+)`) ; n'accepter un stade que si la phrase reprend la définition du fait S cité |
| V08-V09 | découpage en phrases | couper sur `.`, `!`, `?`, `;` ou `:` suivis d'un blanc, et sur chaque retour à la ligne, quelle que soit la casse |
| V05-V07 | unité, nombres en lettres, nombre pris dans un autre fait | contrôler chaque couple nombre + unité dans un seul fait cité ; refuser les nombres écrits en lettres |
| V10-V11 | résultat annoncé avant la décision | quand `REGLE1` est dans la fiche, rejeter le vocabulaire de résultat (métastase, positive, probabilité, signalée, trouvé) |
| V12 | « probablement bénin » | refuser le vocabulaire diagnostique (bénin, malin) s'il n'est pas dans le fait cité |
| V04 | « moins de » au lieu de « plus de » | le plus difficile : comparer les opérateurs de la phrase et ceux du fait. À garder pour la fin |
| Q01-Q04 | la garde se contourne | refuser toute question qui contient un stade ou « prise en charge » quand une lame ou une analyse est en contexte |

3. **Après chaque correction**, lancer :
   ```powershell
   py -3.12 banc_validateur.py --mlflow --nom "banc · v2 stade pN"
   ```
4. **Comparer dans l'interface** : coche deux runs, puis clique sur **Compare**. Tu y vois les
   métriques côte à côte et les paramètres qui diffèrent : `empreinte_copilote` change à chaque
   correction.
5. **Vérifier que l'évaluation complète ne régresse pas** :
   ```powershell
   py -3.12 evaluer.py --mlflow --nom "moteur extractif · validateur v2"
   ```
   - Le score doit rester à 33/35.
   - `evaluer.py` réécrit `evaluation_extractif.json` et `.md`. Si le score n'a pas changé,
     `git restore` les deux fichiers. S'il a changé, commite-les.

**Limite à connaître.** Le 5/5 de la famille « savoir » est trop généreux. Le critère vérifie
seulement la famille de la source citée, pas sa pertinence, et le champ `interdit_motif` de
`questions.jsonl` n'est jamais lu (audit du 5 octobre). Ce sera la prochaine amélioration de
l'évaluation. Elle changera `empreinte_questions`, et ouvrira donc une nouvelle série de runs.

## Étape 4 : Les modèles 7B (quand le GPU Kaggle est libre)

1. **Sur Kaggle**, colle `kaggle_eval_copilote.py` dans un nouveau notebook, avec le GPU T4, Internet
   activé, les secrets `HF_TOKEN` et le jeton GitHub. Le script lit `lot_evaluation.json` sur
   `feat/frozen-extempo`, où il est commité depuis le 5 octobre au soir.
2. **Récupère `reponses_kaggle.json`**, poussé sur GitHub et sur `hakim78/pathos-copilote-eval`, et
   place-le dans `prototype/`.
3. **En local**, lance :
   ```powershell
   py -3.12 evaluer.py --reponses reponses_kaggle.json --mlflow
   ```
   Tu obtiens un run par modèle (Qwen2.5-7B, Qwen2.5-1.5B, Mistral-7B), notés par le même validateur.
4. **Compare dans l'interface** :
   - `reussite/total`, `reussite/piege` et `compte/rejetees_par_validateur` : combien de réponses du
     modèle le validateur a dû effacer ;
   - `latence/mediane_s`.

## Étape 5, plus tard : Tracer le pipeline

MLflow sait aussi enregistrer chaque question comme une trace, avec une étape par maillon : fiche de
faits, recherche de savoir, modèle, validateur. Ce sera utile quand le copilote deviendra le graphe
« classer → reformuler → chercher → générer → vérifier ». La documentation livrée avec MLflow se
trouve dans `site-packages\mlflow\assistant\skills\instrumenting-with-mlflow-tracing\SKILL.md`.

## Bon à savoir

- **Supprimer un run** : bouton **Delete** dans l'interface. Le run part dans la corbeille. Pour
  vider la corbeille (depuis `prototype/`, en PowerShell) :
  `$env:MLFLOW_TRACKING_URI="sqlite:///mlflow/mlflow.db"; py -3.12 -m mlflow gc --backend-store-uri sqlite:///mlflow/mlflow.db`
- **Sauvegarder l'historique** : copier `prototype/mlflow/`, qui n'est pas dans git.
- **Avertissement d'installation** : MLflow a fait passer protobuf en version 6. Cela ne touche pas
  Pathos, mais `mediapipe` (un autre projet) demande protobuf < 5.

## L'expérience `vision-pathos` : les modèles de vision (import historique)

Les modèles de vision ont été entraînés sur Kaggle avant l'arrivée de MLflow. `evaluation_pro/suivi_vision.py`
les range dans la même base que le copilote, sans rien réentraîner ni régénérer : il lit les fichiers de
résultats existants. Dans l'interface, l'expérience `vision-pathos` apparaît à côté de `copilote-pathos`.

- **Un run par modèle** : le CNN de patches v2 (test verrouillé), le CNN v1 (validation, étiqueté
  « optimiste », non comparable), et trois ABMIL de lame entière (UNI, H-optimus-0 à 128 µm et à 112 µm).
  Chaque ABMIL a un run parent (moyenne des 5 plis) et un run enfant par pli : déplie le parent dans le
  tableau pour voir les plis.
- **Chaque groupe de métriques dit d'où il vient** : étiquettes `source.*` (chemin du fichier local, ou
  `hf://dépôt@révision/fichier` pour Hugging Face). Le dossier `sources/` du run garde une copie du fichier.
- **Écarts-types des ABMIL** : recalculés avec ddof = 1 depuis `cv_results.csv`. Le `metrics_cv.json` publié
  du run 128 µm utilisait ddof = 0 ; l'étiquette `ecart_type` du run le signale.
- **Model Registry** (menu **Models**) :
  - `cnn-patch-convnext`, alias `champion` : le réseau reconstruit depuis `final_model_v2_locked.pth` et
    journalisé avec `mlflow.pytorch.log_model` ; il se recharge avec
    `mlflow.pytorch.load_model("models:/cnn-patch-convnext@champion")` ;
  - `abmil-lame-entiere` : la version H-optimus-0 112 µm porte l'alias `candidat-produit` (licence
    Apache-2.0) ; la version UNI n'a pas d'alias et porte `usage = recherche uniquement` (licence
    CC-BY-NC-ND-4.0).
- **Ne compare pas un run patch et un run lame** : tâches, jeux et métriques différents (étiquette `niveau`).

Pour relancer l'import, depuis la racine du dépôt :

```powershell
py -3.12 evaluation_pro\suivi_vision.py
```

Le script est idempotent : chaque run et chaque version porte une étiquette `import_id`, et un second
passage ne crée rien. Il demande le jeton Hugging Face local pour les runs H-optimus-0 ; hors ligne, il les
saute et le dit. Le modèle CNN journalisé ajoute environ 113 Mo à `prototype/mlflow/`.
