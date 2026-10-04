# LOG session de nuit télé-extemporané

## 2026-09-16 00:17 démarrage
- Heure de démarrage : 2026-09-16 00:17:56 (horloge du poste).
- Branche `feat/frozen-extempo` créée depuis `main` (f527f7a). Aucun commit sur main, aucun push.

## 2026-09-16 00:20 phase 0, environnement
- `nvidia-smi` : commande absente. `torch.cuda.is_available()` : False. **Aucun GPU** : torch 2.13.0+cpu, 4 fils. RAM 16,4 Go, 6,4 Go libres au démarrage.
- Python 3.12.6, Windows 11 10.0.26200, timm 1.0.28, openslide (libopenslide) 4.0.1, huggingface_hub 0.36.0.
- Disque C : 458,2 Go, **34,1 Go libres** (budget du brief : 150 Go ; réserve d'arrêt 15 Go, donc au plus ~15 Go de téléchargements).
- Jeton Hugging Face : aucun (variable d'environnement absente, aucun jeton stocké). Cache HF : aucun modèle UNI ni H-optimus.
- Dépôt de travail présent sur la machine, branche `feat/frozen-extempo` créée.
- Pipeline verrouillé sur place : `evaluation_pro/wsi_step2_cv/abmil_uni_fold0.pt` (1 450 383 octets), `metrics_cv.json`, `cv_roc.png`. Les features UNI Camelyon16 (kaczmarj/camelyon16-uni) ne sont **pas** stockées localement ; les lames Camelyon16 non plus (`donnees/camelyon16/lames/test_064.tif` seulement, 1,3 Go).
- Commande : `git clone --depth 1` des 7 dépôts dans `third_party/` (en cours).
- Commande : requête GDC `files?filters=TCGA-BRCA & data_type=Slide Image` : 3 112 fichiers, tous en accès ouvert ; 1 979 « Tissue Slide » (congelées, médiane 217 Mo), 1 133 « Diagnostic Slide » (FFPE, médiane 968 Mo). Sauvé dans `gdc_slides_tcga_brca.json`.
- Décision prudente : sans GPU ni jeton UNI, l'expérience A ne peut pas appliquer l'ABMIL verrouillé (il attend des features UNI 1024-d ; aucune extraction UNI possible). Voir REPORT pour l'option retenue.

## 2026-09-16 00:35 phase 1, clonage et licences
- `git clone --depth 1` terminé : AI-FFPE 6aca67a (2024-10-06), CLAM 53e2409 (2025-04-14), TRIDENT e4c98b2 (2026-09-15), bioptimus/releases 218eb7e (2024-08-08), UNI 42715ef (2025-03-25), TransMIL 9d6aee5 (2023-06-14), CHIEF 1abed33 (2026-01-07). Tous dans `third_party/`, jamais modifiés.
- Licences lues en premier : AI-FFPE `LICENSE` = BSD (licence de CUT, Park et Zhu 2020) : importable avec mention. CLAM `LICENSE.md` = GPLv3 : aucun import. TRIDENT `LICENSE` = CC BY-NC-ND 4.0 : **usage commercial et dérivés interdits, aucun import** (le brief supposait une licence permissive : ce n'est pas le cas). UNI `LICENSE` = CC BY-NC-ND 4.0 : aucun import. TransMIL : **aucun fichier LICENSE** (tous droits réservés par défaut) : aucun import. CHIEF `LICENSE` = AGPLv3 : aucun import. H-optimus-0 `models/h-optimus/v0/LICENSE.md` = Apache 2.0 : importable.
- Hugging Face : `MahmoodLab/UNI` et `bioptimus/H-optimus-0` sont tous deux « gated » (accès sur acceptation des conditions, jeton requis). Sans jeton sur ce poste, `resolve/main/...` renvoie 401. **Aucun des deux encodeurs n'est téléchargeable cette nuit.**
- AI-FFPE, poids pré-entraînés : lien Dropbox du README (ligne 7 et 93), archive « Pretrained Models.zip » de 1 208 928 470 octets confirmée par en-tête HTTP. Téléchargement lancé dans `experiments/frozen_2026-09-16/poids/ai_ffpe/`.
- GDC : sélection de 20 cas tumeur (congelée 01 TS/BS + FFPE 01Z DX, plus petites paires plausibles entre 40 et 600 Mo) et 20 normaux congelés (11 TS/BS, 40 à 300 Mo), 7,51 Go au total, `selection_tcga_brca.json`. Téléchargement séquentiel lancé (`api.gdc.cancer.gov/data/<file_id>`, reprise, garde-fou disque à 16 Go).
- Deux audits (CLAM, TRIDENT) délégués à des agents de lecture avec gabarit imposé ; AI-FFPE et H-optimus-0 audités directement.

## 2026-09-16 15:23 reprise après interruption, état des phases 1 et 2
- Interruption : session bloquée par la limite de l'API entre environ 00:45 et 15:20 (aucune commande lancée dans l'intervalle ; les téléchargements de fond ont continué jusqu'à 03:12). Le budget de 8 h de calcul court sur le calcul effectif, pas sur l'horloge.
- Les deux agents d'audit (CLAM, TRIDENT) ont été interrompus par une limite de session de l'API (HTTP 429, réinitialisation à 4 h 30). Audits repris en direct, par lecture ciblée (grep) des fichiers.
- Téléchargement GDC terminé à 03:12 : le journal de la boucle affichait « INCOMPLET » à tort (retour chariot Windows dans la liste), vérification par script Python ci-dessous.
- Archive « Pretrained Models.zip » d'AI-FFPE téléchargée ; contenu listé (Brain et Lung, variantes wAtt_wLoss = AI-FFPE complet, wAtt_woLoss, etc.).
- Contrainte confirmée : aucune lame FFPE de tissu normal (code 11, DX) dans TCGA-BRCA (0 sur 1 133 DX). La condition 3 (FFPE DX) ne contient donc que des tumeurs : elle sert de domaine de référence pour le décalage de features, pas de tâche tumeur/normal.
- Vérification Python des lames : **53/60 complètes, 6,75 Go** ; 7 manquantes ou tronquées (relance ciblée). Disque libre 24,5 Go.
- Archive AI-FFPE complète : 1 208 928 470 octets, 78 entrées. Modèles : Brain (CUT, FastCUT, FrozGanModels wAtt_wLoss Case-I/II/III, wAtt_woLoss, woAtt_wLoss) et Lung (CUT, FastCUT, FrozGAN wAtt_wLoss, wAtt_woLoss, woAtt_wLoss). `Lung/FrozGAN/wAtt_wLoss/train_opt.txt` : netG resnet_9blocks, ngf 64, normG instance, no_antialias False, self_regularization 0.05, nce_layers 0,4,8,12,16, load_size et crop_size 512, preprocess none, 200 + 200 époques ; checkpoint fourni « 5_net_G.pth » (45 576 414 octets). Choix : **poumon** (carcinome, glandulaire) comme organe le plus proche du sein, cerveau en comparaison si le temps le permet.
- 15:30 : second incident, le classificateur de sécurité des commandes a expiré une fois (écriture du LOG rejouée).

## 2026-09-16 16:30 phase 3, code et essai
- `src/pathos/extempo/conversion.py` : générateur AI-FFPE importé depuis third_party (BSD), poids poumon extraits de l'archive, `load_state_dict(strict=True)` réussi. Commande `py -3.12 src/pathos/extempo/conversion.py` : sortie (8, 192, 192, 3) uint8, **1 045 ms par tuile de 192 px sur CPU (4 fils)**.
- `src/pathos/extempo/experience_a.py` : trois conditions (brut, converti_poumon, dx) sur la branche fragment verrouillée ; 100 tuiles par lame tirées au sort (graine 20260916) parmi les tuiles porteuses de tissu du tuilage du pipeline ; Macenko estimé par condition sur la mosaïque des tuiles ; TTA x5, MC Dropout 30 passes, représentations 768-d ; temps par étape. Décision : 100 tuiles par lame pour tenir le budget CPU, le générateur coûtant 1 s par tuile.
- Commande lancée : `py -3.12 src/pathos/extempo/experience_a.py --limite 3 --organes poumon` (essai sur trois lames avant le lot complet).
- Téléchargement de rattrapage : la lame TCGA-A7-A13G-01B-03-BS3 renvoie 0 octet à deux reprises ; les six autres sont en cours.
- Audits écrits : AUDIT_AI-FFPE.md, AUDIT_H-optimus-0.md. Vérifié par grep : aucune occurrence de « macenko » ni « reinhard » dans CLAM, TRIDENT et AI-FFPE (aucune normalisation de couleur chez eux).
- 16:45 : le classificateur de sécurité des outils a de nouveau expiré sur deux appels (journal, recherche web) ; rejoués.

## 2026-09-16 16:50 phase 3, essai réussi et lot complet lancé
- Essai sur 3 lames terminé (journal `resultats/experience_a.log`). Premiers chiffres, 100 tuiles par lame : FFPE DX TCGA-A7-A13G : top10 0,999, moyenne 0,878, part à relire 0,24. Congelée brute TCGA-A7-A4SF : top10 0,808, moyenne 0,399, **part à relire 0,90**. Même lame convertie (poumon) : top10 0,998, moyenne 0,702, part à relire 0,52.
- Temps mesurés par lame de 100 tuiles (CPU, 4 fils) : tuilage 0,5 à 1,4 s, lecture 1,7 à 2,3 s, conversion AI-FFPE 97,2 s, inférence TTA + MC 62,8 à 105,8 s, représentations 2,5 à 4,2 s.
- Commande lancée : `py -3.12 src/pathos/extempo/experience_a.py --organes poumon` sur les 53 lames présentes (les 3 de l'essai sont reprises telles quelles). Durée prévue : environ 3,5 à 4 h de CPU.
- Décision : pas de fine-tuning d'AI-FFPE sur nos tuiles (impossible sur CPU dans le budget) ; la comparaison poumon contre cerveau sera lancée après le lot si le budget le permet.

## 2026-09-16 16:42 phase 1 terminée, audits et articles
- Audits écrits dans `audits/` : AI-FFPE, H-optimus-0, CLAM, TRIDENT, UNI, TransMIL, CHIEF (chaque affirmation cite fichier:ligne).
- Articles : CONFIDENT-B (PMC11358151) : « No specific code was designed for this trial. We used the CE-IVD-approved (certified under IVDR) deep-learning Metastasis Detection app by Visiopharm. » Données sur demande raisonnable. Sensibilité algorithme seul : macro 17/17, micro 23/24 (95,8 %), CTI 8/18 (44,4 %). GAS (npj Digital Medicine 2025, PMC12277390) : pages nature.com et PMC inaccessibles aux requêtes automatiques (redirection cookies, reCAPTCHA) ; texte intégral tenté via Europe PMC. Challenge coréen HeLP 2018 (CRT 2020) : 297 lames congelées, aucun lien de code ni de données dans l'article. CNN sur 954 coupes congelées (Pathology Research and Practice 2025, Chang et al., PubMed 39946987) : plateforme interne « EasyPath » (R 4.1.3 et Python 3.7), aucun dépôt de code trouvé.
- Rattrapage GDC : 3 fichiers renvoient 0 octet à chaque tentative (TCGA-A7-A13G BS3, TCGA-A7-A3IZ TSA, TCGA-E2-A1IF TSA) ; `analyse_a.py` exclut toute lame dont la taille sur disque diffère de celle publiée.

## 2026-09-16 16:47 article GAS : code public, dépôt cloné
- Europe PMC (texte intégral) : « The source code for model training is publicly available on GitHub (https://github.com/LexieK7/GAS) ». Cloné : LexieK7/GAS `0b3bce84c15988131b3e2663ab7ce86da181c100` (2025-07-21), 119 Mo, `third_party/GAS/`. Aucune licence à la racine ; module FS2FFPE sous licence BSD de CUT ; module Qualité bâti sur UNI (`2.Quality/train_adapter.py:143-144`) ; poids du générateur absents du dépôt (`3.GAS platform/checkpoints/F2HE_512_fast/` ne contient que `test_opt.txt`). Audit : `audits/AUDIT_GAS.md`.
- Moniteur du lot réarmé (le premier s'était déclenché sur le « terminé » de l'essai).

## 2026-09-16 16:53 données, bilan final du téléchargement
- 55 lames complètes sur 60 (retraitement des 7 manquantes terminé) ; 5 fichiers renvoient 0 octet à chaque appel `api.gdc.cancer.gov/data/<file_id>` : TCGA-A7-A13G BS3, TCGA-A7-A3IZ TSA, TCGA-E2-A1IF TSA, TCGA-A8-A0AB DX1, TCGA-E9-A1N4 TSD. Bilan : 18 cas avec paire congelée + DX exploitable, 18 normaux congelés (à confirmer par `analyse_a.py`).
- TCGA-AC-A3OD TS1 a été traitée par le lot alors que son fichier était tronqué (27 Mo sur 81) : ses fichiers `.npz` seront supprimés et la lame rejouée après le lot.
- Observation en cours de lot : sur certaines lames congelées brutes, la normalisation Macenko n'est appliquée qu'à une minorité de tuiles (exemple 18/100), le filtre de qualité du ratio H:E rejetant les autres ; à quantifier dans l'analyse.

## 2026-09-16 19:40 phase 3, lot terminé
- Lot complet terminé à 19:38 : 55 lames sur 55 traitées en 179,2 min de CPU, 0 échec (`resultats/experience_a.log`). Fichiers `.npz` par lame et condition, `resumes.jsonl`.
- Lame TCGA-AC-A3OD TS1 (traitée sur fichier tronqué) : fichiers `.npz` supprimés, relance ciblée en cours ; l'analyse écarte tout résumé sans `.npz`.

## 2026-09-16 19:45 analyse du lot, commit
- `py -3.12 src/pathos/extempo/analyse_a.py` : 35 lames congelées (17 tumeurs, 18 normales), 19 FFPE DX. AUC tumeur/normal (score top 10) : brut 0,935 [0,815 ; 1,000], converti poumon 0,931 [0,793 ; 1,000]. MMD² aux tuiles FFPE (tumeurs seulement) : brut 0,090, converti 0,027, référence FFPE/FFPE -0,0004. Part de tuiles à relire : brut 0,76, converti 0,71, FFPE 0,52 ; 100 % des lames ont au moins 10 % de tuiles signalées dans les trois conditions. Temps médians par lame de 100 tuiles : brut 97,3 s, converti 172,7 s (dont conversion 80,5 s), FFPE 74,9 s. Histogrammes : `resultats/histogrammes_scores.png`.
- Commit `bf7792d` sur `feat/frozen-extempo` (151 fichiers ; clones, lames et poids exclus par .gitignore) à la demande de l'utilisateur ; `git push` refusé par les permissions de la session, à faire par l'utilisateur.

## 2026-09-16 19:47 comparaison cerveau lancée
- Lame TCGA-AC-A3OD TS1 rejouée sur fichier complet (brut et converti poumon). Analyse relancée : voir tableau ci-dessous dans REPORT.
- Commande lancée : `py -3.12 src/pathos/extempo/experience_a.py --organes cerveau` (condition converti_cerveau sur les 36 lames congelées ; brut et dx déjà faits sont sautés). Budget de calcul consommé avant ce lancement : environ 3,4 h sur 8.

## 2026-09-16 21:31 comparaison cerveau terminée, rapport final
- `--organes cerveau` terminé à 21:29 : 55 entrées (36 lames congelées converties, FFPE sautées), 103,0 min de CPU, 0 échec. Analyse relancée : AUC top 10 cerveau 0,944 [0,824 ; 1,000] contre poumon 0,935 et brut 0,938 ; MMD² aux tuiles FFPE (tumeurs) 0,028 contre 0,026 et 0,090 ; tuiles à relire 0,70 contre 0,71 et 0,76 ; conversion 79,7 s par 100 tuiles.
- Budget de calcul consommé : environ 5 h sur 8. Disque libre : voir `shutil.disk_usage` en fin de session.
- REPORT.md complété (lignes cerveau, résumé) et commité.

## 2026-09-16 21:33 fin de session, disque
- Disque libre passé de 24,5 Go (15:23) à 5,1 Go (21:35) alors que la session n'a ajouté qu'environ 1 Go depuis (GAS 119 Mo, poids extraits 90 Mo, résultats 22 Mo, reprises GDC). La consommation vient d'ailleurs sur le poste (non identifiée, rien supprimé hors périmètre). Sous le seuil de 15 Go : aucun téléchargement supplémentaire ; l'archive `Pretrained_Models.zip` (1,2 Go) est supprimée, les deux générateurs extraits sont conservés.
- Session terminée : phases 0 à 5 faites, expérience B documentée comme non faisable. Commits bf7792d, 3680a45, 9f29cce sur `feat/frozen-extempo`, non poussés (permissions).

## 2026-09-17 13:00 reprise : accès UNI et H-optimus-0, expérience A' (ABMIL verrouillé)
- Hakim a accepté les conditions des deux modèles gated ; jeton stocké dans le profil (jamais dans le dépôt). Accès vérifié : bioptimus/H-optimus-0 (poids 4,54 Go) et MahmoodLab/UNI (1,21 Go). Disque libre 5,6 Go avant, 4,4 Go après le téléchargement d'UNI : H-optimus-0 ne tient pas en local, il est reporté sur Kaggle (scripts dans experiments/pipeline_v2/kaggle/).
- Fiche du jeu d'entraînement de l'ABMIL verrouillé (kaczmarj/camelyon16-uni) : « Patches are 128x128 micrometers », CLAM modifié pour une taille physique constante. L'expérience A (tuiles de 192 px, branche fragment) ne peut donc pas être rejouée telle quelle avec l'ABMIL : nouveau script `src/pathos/extempo/experience_a_abmil.py`, grille de 128 µm au niveau 0, tissu ≥ 50 % (Otsu saturation sur vignette 4 px par patch), lecture niveau 0, redimensionnement bilinéaire 224 px, normalisation ImageNet, UNI puis `abmil_uni_fold0.pt` inchangé.
- Comptage préalable : 54 963 patches de tissu sur les 55 lames (de 40 à 3 414 par lame).
- Mesure sur TCGA-A7-A13G DX1 (787 patches, 8 fils torch) : lecture 22 s, UNI 1 145 s soit 1,45 s par patch, ABMIL 0,09 s ; verdict p = 0,9998. Les 55 000 patches feraient 22 h de CPU : lot lancé à 13:45 avec `--max-patches 400` (tirage aléatoire, graine 20260917), soit environ 18 700 patches et 7 à 8 h. Limite à documenter : sacs plafonnés au lieu du sac entier (même argument que TUILES_MAX_SAC dans lame_entiere.py : estimateur sans biais, variance accrue). La lame A13G DX1 déjà faite reste à 787 patches (champ `echantillonne` = false).
- main et feat/frozen-extempo sont désormais sur origin (poussés par Hakim) ; feat/pipeline-v2 reste à pousser.

## 2026-09-18 01:39 lot A' terminé (rédigé le 27 septembre à la reprise de session)
- 55 lames, 0 échec, 713,7 min de CPU (13:45 → 01:38). Analyse : AUC congelée 0,935 [0,838 ; 1,000] (18 tumeurs / 18 normales), sensibilité 1,000, spécificité 0,167 au seuil 0,50 (15 normales sur 18 déclarées positives, médiane 0,745) ; FFPE 18/19 positives, la négative (A6VX DX2, p = 0,013) n'a que 40 patches de tissu. Attention top 10 : 0,438 congelé, 0,187 FFPE. Section ajoutée au REPORT (2, A').
- Disque à 0 octet libre le 27 septembre (résultats A' : 70 Mo ; le reste est hors périmètre) : l'analyse a échoué une fois faute d'espace, poids UNI supprimés du cache HF (1,2 Go, re-téléchargeables), disque libre 3,9 Go, analyse rejouée.
- Condition converti (AI-FFPE) non rejouée avec l'ABMIL : hors budget à 2,9 s par patch.
