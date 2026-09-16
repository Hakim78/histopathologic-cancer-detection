# Rapport de la session « pipeline v2 en salle blanche », 17 septembre 2026

Branche `feat/pipeline-v2`, créée depuis `feat/frozen-extempo`. Aucun commit sur `main`,
aucun push, aucune action publique. Détection de clones exécutée (jscpd 5.2.1, deux
seuils) : voir section 3, aucun doublon avec CORAL, TRIDENT ni CLAM.

## 1. Résumé en dix lignes

1. La v2 existe : `src/pathos/` (13 modules), commande `pathos` avec huit sous-commandes
   (`ingest`, `tissue`, `patch`, `extract`, `predict`, `report`, `benchmark`, `status`),
   un store Zarr v2 par lame, machine d'états avec verrous et reprise idempotente.
2. `pytest tests/test_synthetic.py` : 3 tests passés en 19,5 s sur CPU, pipeline complet
   sur une lame synthétique de 2 000 px, idempotence, périmation de l'aval, verrou vivant,
   `status` sur un `state.json` corrompu.
3. Les poids ABMIL verrouillés (361 346 paramètres) se chargent en mode strict dans la
   réimplémentation ; le seuil de décision 0,50 est figé ; MC Dropout, attention et plus
   grand foyer en millimètres sont produits ; aucune catégorie pN.
4. H-optimus-0 est implémenté d'après sa fiche publique mais n'a pas pu être exécuté :
   dépôt Hugging Face « gated », aucun jeton sur ce poste, aucun GPU. Les tests utilisent
   des encodeurs factices nommés `fake1024` et `fake1536`, et le disent.
5. Aucune projection 1 536 vers 1 024 : `predict` refuse un encodeur incompatible avec le
   modèle (code de retour 2) ; le modèle `abmil_hoptimus0` est déclaré mais absent tant
   que l'expérience B ne l'a pas entraîné.
6. Salle blanche prouvée par jscpd : 0 clone entre `src/pathos` et CORAL, TRIDENT ou
   CLAM à 30 puis 20 jetons (305 et 951 clones internes aux dépôts tiers), 0 bloc réécrit.
7. Licences des dépendances (`docs/LICENSES.md`, pip-licenses) : MIT, BSD, Apache 2.0,
   ISC, PSF, Unlicense, et LGPL en liaison dynamique pour OpenSlide ; aucune GPL, AGPL,
   CC-NC ni absence de licence.
8. CORAL installé dans un environnement propre (uv, Python 3.12, l'installation 3.11
   étant absente du poste) et exercé sur une cohorte multiplexée synthétique : cinq
   constats reproductibles rédigés en brouillons d'issues, deux correctifs minimaux
   testés et exportés en `format-patch`.
9. Les tutoriels 0 à 5 de CORAL n'ont pas été exécutés : jeu de données Zenodo de 3,4 Go,
   disque libre de 6 Go (budget de 50 Go inapplicable sur ce poste).
10. Conteneurs `Dockerfile.cpu` et `Dockerfile.gpu` écrits, non construits (disque).

## 2. État de la v2

### Commandes fonctionnelles

Déroulées de bout en bout sur deux lames synthétiques dans un dossier neuf (script
`cli_v2.py`, journal de la session) : `ingest`, `tissue`, `patch --mpp 0.5 --size 224`,
`extract --encoder fake1024 --device auto` (device résolu `cpu`, précision `fp32` affichée
à la place de `fp16`), `predict --model abmil_uni_v1 --mc-passes 20`, `report` (avec
`cohort.csv`), `benchmark --labels labels.csv --out resultats.csv` (AUC avec IC 95 %
bootstrap 1 000 tirages, sensibilité et spécificité au seuil 0,50, temps par étape),
`status` (tableau lames x étapes avec glyphes et durées). Relancer `patch` sur le même
store : 2 lames « sautées, déjà faite, configuration identique, sorties présentes ».
`predict --encoder fake1536 --model abmil_uni_v1` : refus explicite, code 2.

Contraintes du brief vérifiées : chaque étape écrit ses sorties dans le store et met à
jour `state.json` ; relancer ne refait rien ; `status --job-dir` affiche le tableau ; les
features sont extraites une fois et relues par `predict` ; sans GPU tout tourne en CPU
sans erreur ; `pytest` passe en CPU en moins de dix minutes.

### Résultat de pytest

```
py -3.12 -m pytest tests/test_synthetic.py -q
3 passed in 19.50s
```

### Temps par étape sur la lame synthétique (2 000 x 2 000 px, 0,5 µm/px, CPU 4 fils)

| Étape | Temps | Détail |
|---|---|---|
| ingest | 0,62 s | ouverture OpenSlide, vignette 2 048 px, empreinte du fichier |
| tissue | 1,67 s | Otsu sur luminance, morphologie OpenCV, GeoJSON, PNG, superposition (29,7 s avant le passage sur OpenCV) |
| patch | 0,74 s | 73 patches de 224 px à 0,5 µm/px sur la première lame |
| extract | 0,60 s | encodeur factice 1 024-d, Macenko calibré sur 64 patches |
| predict | 0,23 s | ABMIL verrouillé, 5 passes MC dans le test (20 dans la CLI) |
| report | 0,71 s | report.json, summary.png, attention.png |

Temps GPU : non mesurés, aucun GPU sur ce poste. Temps H-optimus-0 : non mesurés, poids
inaccessibles.

## 3. Détection de clones

Voir `docs/CLEANROOM_REPORT.md`. jscpd 5.2.1 par `npx`, format Python.

| Passage | Dépôts comparés à `src/pathos` | Clones au total | Clones impliquant `src/pathos` | Blocs réécrits |
|---|---|---|---|---|
| 30 jetons, 3 lignes | CORAL, TRIDENT | 305 (tous internes aux dépôts tiers) | 0 | 0 |
| 20 jetons, 2 lignes | CORAL, TRIDENT, CLAM | 951 | 0 | 0 |

Procédure : lecture puis `docs/DESIGN.md` en langage naturel (sources d'inspiration avec
fichiers, URL et hachages), coupure par déplacement des dépôts vers
`/tmp/third_party_readonly` avant la première ligne de code, aucune réouverture pendant
l'implémentation.

## 4. Matrice de licences des dépendances

Fichier complet : `docs/LICENSES.md` (pip-licenses 5.5.5). Résumé des dépendances
directes de `pyproject.toml` :

| Dépendance | Licence | Statut |
|---|---|---|
| numpy 2.5.1 | BSD-3-Clause (et 0BSD, MIT, Zlib, CC0 de composants) | acceptée |
| zarr 3.3.0, numcodecs 0.16.5 | MIT | acceptée |
| typer 0.24.1, rich 14.3.3 | MIT | acceptée |
| pillow 11.3.0 | MIT-CMU | acceptée |
| tifffile 2026.9.9 | BSD-3-Clause | acceptée |
| scikit-image 0.25.2, scipy 1.16.2 | BSD | acceptée |
| opencv-python 4.11 | Apache 2.0 | acceptée |
| openslide-python 1.4.6, openslide-bin 4.0.1.2 | LGPL 2.1 (composants BSD, MIT, libtiff, libpng, IJG, Zlib) | acceptée, liaison dynamique |
| torch 2.13 | BSD-3-Clause et Apache 2.0 de composants | acceptée |
| timm 1.0.28, huggingface_hub 0.36.0, safetensors | Apache 2.0 | acceptée |
| Modèle H-optimus-0 | Apache 2.0 | seul encodeur autorisé |
| UNI, CONCH, TITAN, KRONOS | non commerciales | exclus du produit |

Aucune dépendance retirée : aucune GPL, AGPL, CC-NC ni sans licence n'était présente.

## 5. Écarts entre DESIGN.md et l'implémentation

| Écart | Raison |
|---|---|
| Option `--workers` non implémentée : traitement séquentiel des lames | temps ; les verrous et la reprise sont prêts pour un lancement parallèle par plusieurs processus |
| `pathos benchmark` lit les `report.json` existants et n'enchaîne pas le pipeline depuis un dossier de WSI | temps ; enchaînement à écrire dans la CLI |
| Le temps de l'étape `report` n'apparaît pas dans `benchmark` (`report.json` est écrit avant la clôture de l'étape) | ordre d'écriture ; à corriger en lisant l'état après coup |
| Foyer principal calculé sur l'attention normalisée, pas sur un score par instance | l'ABMIL verrouillé n'a pas de tête par instance ; le seuil (0,5 du maximum) est déclaré dans la configuration |
| Routage en incertain : changement de côté du seuil entre passes MC ou écart-type > 0,05 | valeur déclarée, non calibrée ; à étalonner sur un lot réel |
| Polygones GeoJSON sous-échantillonnés à 2 000 points par contour | taille des fichiers ; précision suffisante pour QuPath |
| Pixels non copiés dans le store (référence au fichier d'origine avec empreinte) | choix de conception (section 1 de DESIGN.md), disque de 6 Go |
| Extracteur H-optimus-0 écrit mais non exécuté | dépôt gated, pas de jeton, pas de GPU |
| Deux paquets homonymes : `pathos/` (application) et `src/pathos/` (v2) | structure imposée par le brief ; les tests insèrent `src` en tête de `sys.path`, la CLI tourne depuis `src/` ; à renommer |
| `third_party/AI-FFPE` laissé en place lors de la coupure | licence BSD, importé par la branche extemporané |

## 6. Issues et correctifs CORAL préparés

Brouillons dans `coral_issues/`, correctifs dans `coral_patches/` (appliqués et testés
sur une copie, vérifiés par `git apply --check` sur `a73af75`). Rien n'est publié.

- 01 : `coral tissue`, `patch`, `cell` et `ingest` ignorent les `.lock` ; seul `extract`
  les consulte, contrairement au README.
- 02 : Windows, `coral extract` plante (`OSError [WinError 87]`) dès qu'un `.lock` du
  même hôte existe ; un verrou périmé n'est jamais réclamé. Correctif 0001
  (`_pid_is_running`, branche `OSError`, 4 lignes), vérifié.
- 03 : `--device cuda:0` sans torch avec `mean_marker` : arrêt au lieu du repli CPU
  promis. Correctif 0002 (`cli/extract.py`, avertissement et CPU, 8 lignes), vérifié.
- 04 : KRONOS2 sans l'extra : trace Rich complète avant le message d'installation.
- 05 : `ingest` imprime « Done » et « No manual review needed » avant « 1 image(s)
  failed ».

Vérifié et non retenu : `os.kill(pid, 0)` sur un pid vivant ne termine pas le processus
sous Python 3.12 Windows (testé avec un processus enfant).

## 7. Ce qui n'a pas marché

- Tutoriels CORAL 0 à 5 : téléchargement Zenodo de 3,4 Go, disque libre de 6 Go ; non
  lancés, remplacés par une cohorte synthétique de deux lames à quatre canaux.
- `uv venv --python 3.11` : Python 3.11 absent du poste ; environnement en 3.12.11
  (accepté par le README de CORAL).
- H-optimus-0 : `resolve/main/...` renvoie 401 sans jeton (dépôt gated) ; extraction
  réelle impossible.
- Une commande de test de la CLI contenant `rm -rf` sur un dossier temporaire a été
  refusée par les permissions de la session ; remplacée par un script Python créant un
  dossier neuf.
- Premier test des verrous CORAL fait au mauvais emplacement (`<store>/tissue.lock` au
  lieu de `<store>.zarr.lock`) ; refait au bon emplacement avant toute conclusion.
- Morphologie scikit-image sur la vignette : 29,7 s par lame ; remplacée par OpenCV
  (1,7 s).
- Conteneurs non construits (disque).

## 8. Trois prochaines actions

1. Poser un jeton Hugging Face avec accès à H-optimus-0 sur une machine à GPU, lancer
   `pathos extract --encoder hoptimus0` sur les lames publiques de `lames_fabricants/`,
   entraîner l'ABMIL 1 536-d (expérience B) et enregistrer ses poids sous
   `experiments/pipeline_v2/poids/abmil_hoptimus0.pt`.
2. Renommer l'un des deux paquets `pathos` (par exemple `pathos_pro` pour la v2), ajouter
   `--workers` sur les verrous existants, faire enchaîner le pipeline complet par
   `pathos benchmark`, et construire les deux images Docker.
3. Faire relire les cinq brouillons d'issues, ouvrir les issues 01 et 02 sur le dépôt
   CORAL et proposer les deux correctifs en pull request depuis un fork.
