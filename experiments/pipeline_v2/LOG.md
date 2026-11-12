# LOG pipeline v2, salle blanche

## 2026-09-17 00:30 démarrage
- Heure de démarrage : 2026-09-17 00:30:13. Branche `feat/pipeline-v2` créée depuis `feat/frozen-extempo` (c85f63a). Aucun commit sur main, aucun push.
- Licences constatées : CORAL `LICENSE` = « Attribution-NonCommercial-NoDerivatives 4.0 International » (CC BY-NC-ND 4.0) ; TRIDENT `LICENSE` = idem CC BY-NC-ND 4.0. Règle appliquée aux deux : lecture seule, aucune copie de code, de docstring, de nom de fonction, de structure ni de message.
- Hachages : CORAL a73af75ce3adcbbfe6601ae1399ce4cd958a0cb3 (2026-08-27), TRIDENT e4c98b2280d5b905fe83b00f01afac0f76755880 (2026-09-15, clone de la session précédente réutilisé).
- Contraintes du poste : disque libre 6,4 Go (budget de 50 Go impossible ; aucun téléchargement lourd), aucun GPU, aucun jeton Hugging Face (H-optimus-0 gated : extraction validée avec un encodeur factice de dimension 1536, dit dans le rapport).

## 2026-09-17 00:35 phase 1, lecture et conception
- Lu dans CORAL (a73af75) : README (« Under the hood », arborescence du store, device, reprise, statut), `src/coral/cli/status.py`, `src/coral/cli/_cohort.py`, `src/coral/io/atomic.py`, options de device de `cli/extract.py` et `cli/cell.py`. Lu dans TRIDENT (e4c98b2) : `trident/Processor.py`, `trident/IO.py` (verrous JSON pid/hôte/heure, nettoyage des verrous morts, h5), `trident/wsi_objects/WSI.py` (segmentation, coordonnées, GeoJSON). Aucune copie.
- `docs/DESIGN.md` écrit (8 sections, sources d'inspiration avec fichiers, URL, hachages).
- Outils disponibles : zarr 3.3.0 (écriture en format v2 vérifiée), typer 0.24.1, rich 14.3.3, shapely 2.1.1, scikit-image 0.25.2, opencv 4.11, openslide-python 1.4.6, torch 2.13 CPU, jscpd 5.2.1 via npx, uv 0.8.12, docker 29.6.1. Absents : pip-licenses (à installer), Python 3.11 (CORAL sera installé sous 3.12, accepté par son README).
- Seuil verrouillé de l'ABMIL : 0,50 (metrics_cv.json : acc@0.5, sens@0.5, spec@0.5). Architecture lue dans le checkpoint : 1024 vers 256 (ReLU, dropout), attention à porte 256 vers 128 (Tanh et Sigmoid) vers 1, classifieur 256 vers 128 vers 1 ; 361 346 paramètres ; le checkpoint porte `state_dict`, `config`, `seed`.

## 2026-09-17 00:35 coupure
- `third_party/{CORAL,TRIDENT,CLAM,UNI,CHIEF,TransMIL,GAS,releases}` déplacés vers `/tmp/third_party_readonly/` (C:\Users\willi\AppData\Local\Temp	hird_party_readonly). Ils ne sont plus rouverts pendant l'implémentation. `third_party/AI-FFPE` (BSD, importé par la branche extemporané) reste en place : écart documenté dans DESIGN.md section 8.

## 2026-09-17 00:36 coupure
- third_party/CORAL, TRIDENT, CLAM, UNI, CHIEF, TransMIL, GAS, releases déplacés vers /tmp/third_party_readonly (soit C:/Users/willi/AppData/Local/Temp/third_party_readonly). Plus jamais rouverts pendant l'implémentation. third_party/AI-FFPE (BSD, importé par la branche extemporané) reste en place : écart documenté dans DESIGN.md section 8.
- zarr 3.3.0 en format v2 vérifié : .zattrs et .zgroup écrits, create_array avec overwrite, groupes imbriqués, float16 relu.

## 2026-09-17 00:45 phase 2, implémentation
- Écrits dans src/pathos/ : store.py (Zarr v2, écritures atomiques, empreintes, structure.txt), state.py (états, verrous JSON pid/hôte, reprise idempotente, exécuteur d'étape), device.py (auto/cuda/mps/cpu, repli mémoire), ingest.py, tissue.py, patch.py, normalize.py (notre Macenko), extract.py (hoptimus0 + encodeurs factices fake1536/fake1024), predict.py (ABMIL identique au checkpoint, MC Dropout, foyer en mm), report.py, benchmark.py, cli.py (typer). tests/test_synthetic.py, pyproject.toml, Dockerfile.cpu, Dockerfile.gpu.
- Piège rencontré : à la racine du dépôt, l'ancien paquet pathos/ (application) masque src/pathos ; les tests insèrent src en tête de sys.path et le sous-processus de la CLI tourne depuis src/. À documenter dans le rapport (écart : deux paquets homonymes).

## 2026-09-17 00:51 phase 2, validation
- `py -3.12 -m pytest tests/test_synthetic.py -q` : 3 passed en 19,5 s (CPU). Temps par étape sur la lame synthétique de 2 000 px : ingest 0,62 s, tissue 1,67 s (29,7 s avant passage des morphologies sur OpenCV), patch 0,74 s, extract 0,60 s (encodeur factice 1024), predict 0,23 s (ABMIL verrouillé, 5 passes MC), report 0,71 s.
- CLI déroulée de bout en bout (script cli_v2.py, deux lames synthétiques, dossier neuf) : ingest, tissue, patch, extract (device auto = cpu, précision fp32), predict (20 passes MC), report (cohort.csv), benchmark (AUC, IC, sensibilité, spécificité, temps), status (tableau lames x étapes), relance de patch = 2 lames sautées « déjà faite, configuration identique, sorties présentes », predict avec fake1536 sur abmil_uni_v1 = refus, code 2.
- ABMIL verrouillé chargé en strict par la réimplémentation : 361 346 paramètres, empreinte du fichier 4bd9c59b0ab867c3.
- `docs/LICENSES.md` généré avec pip-licenses 5.5.5 : aucune dépendance GPL, AGPL, CC-NC ni sans licence ; openslide en LGPL par liaison dynamique.

## 2026-09-17 00:55 preuve de salle blanche et phase 3
- jscpd 5.2.1, seuil 30 jetons : 162 fichiers, 38 521 lignes, 305 clones, tous internes à CORAL et TRIDENT ; 0 clone entre src/pathos et un dépôt tiers ; 0 interne à src/pathos. Second passage à 20 jetons avec CLAM : 951 clones, 0 croisé. `docs/CLEANROOM_REPORT.md` écrit.
- Phase 3 : CORAL copié dans /tmp/coral_contrib, environnement uv (Python 3.12, l'installation 3.11 est absente du poste), `uv pip install -e .` réussi, `coral --help` fonctionne. Les tutoriels 0 à 5 exigent un téléchargement Zenodo de 3,4 Go : impossible avec 6 Go libres. Remplacé par une cohorte multiplexée synthétique (2 lames, 4 canaux uint16 768 px) : ingest, tissue (otsu), patch (grille 64), extract (mean_marker, CPU), status : tout passe. Sondes lancées sur les cas limites (repli device, options exclusives, dossiers vides, verrou mort, state.json corrompu, encodage Windows).

## 2026-09-17 00:59 phase 3, constats sur CORAL (copie /tmp/coral_contrib, uv, Python 3.12.11)
- Passent : ingest (2 lames synthétiques, 4 canaux), tissue otsu, patch grille 64, extract mean_marker CPU, status ; relance de tissue et d'extract = « skipped, already done » ; status avec state.json corrompu = avertissement clair, pas de plantage ; patch --mode cell sans cellules et patch avant tissue = erreurs claires ; --device et --gpu ensemble = refus clair ; ingest sans mpp sur des TIFF par canal = erreur claire ; sous-dossier vide dans la cohorte = échec de cette entrée seule.
- Constats à instruire : (1) `--device cuda:0` sur l'installation de base (sans torch) avec l'extracteur mean_marker (numpy seul) : arrêt « torch is not installed » alors que le README promet un repli CPU automatique ; (2) un verrou mort (pid 999999, même hôte) sur une étape à faire est bien réclamé mais le fichier `tissue.lock` subsiste après une exécution réussie ; (3) `_pid_is_running` repose sur `os.kill(pid, 0)` sans garde Windows, où ce signal termine le processus : test en cours ; (4) KRONOS2 sans l'extra : ImportError correct mais précédé d'une trace Rich complète ; (5) ingest : « Done », « No manual review needed » puis « 1 image(s) failed » dans la même sortie.
- Tutoriels 0 à 5 non exécutés : jeu de données de 3,4 Go sur Zenodo, disque libre 6 Go.

## 2026-09-17 01:06 phase 3, résultats
- Correction d'un test précédent : les verrous de CORAL sont des fichiers `<store>.zarr.lock` à côté du store (utils/locks.py, `_lock_path`), pas dans le store ; les tests refaits au bon emplacement.
- Constats reproductibles (brouillons d'issues dans `coral_issues/`) : 01 tissue, patch, cell et ingest ignorent les `.lock` (seul extract les consulte) ; 02 sous Windows, `coral extract` plante (`OSError [WinError 87]`) dès qu'un `.lock` du même hôte existe, un verrou périmé ne peut donc jamais être réclamé ; 03 `--device cuda:0` sans torch avec mean_marker : arrêt au lieu du repli CPU promis ; 04 KRONOS2 sans extra : trace Rich complète avant le message ; 05 ingest : bannière de succès imprimée avant « 1 image(s) failed ».
- Deux correctifs minimaux appliqués sur une branche de la copie, testés (verrou périmé réclamé, extraction faite, verrou retiré ; repli CPU avec avertissement), exportés par `git format-patch` dans `coral_patches/` et vérifiés par `git apply --check` sur a73af75. Vérifié aussi que `os.kill(pid, 0)` sur un pid vivant ne termine pas le processus sous Python 3.12 Windows (donc pas d'issue sur ce point).
- Aucune action publique : rien d'ouvert sur GitHub, rien poussé.

## 2026-09-17 01:08 rapport final
- `experiments/pipeline_v2/REPORT.md` écrit (8 sections). Disque libre en fin de session : 5.9 Go. Durée de la session : démarrage 00:30, fin 01:08.
- Commit de l'ensemble sur `feat/pipeline-v2` à suivre ; aucun push.
