# Retrouver Pathos Pro sur un nouveau poste

Rien ne doit dépendre d'un ordinateur. Voici où vit chaque partie du projet, et comment tout remonter.

## Où est quoi

| Quoi | Où | Accès |
|---|---|---|
| Code, documentation, banc d'essai, veille, skills et agents Claude (`.claude/`) | GitHub `Hakim78/histopathologic-cancer-detection`, branche `feat/frozen-extempo` | privé |
| Poids que charge le logiciel (`kaggle_v2/`), lames de démonstration, vidéos, base MLflow, sources 3D, poids et représentations de l'expérience extempo, journal de démonstration | Hugging Face `hakim78/pathos-sauvegarde` (dataset) | privé |
| Modèles publiés | Hugging Face `hakim78/Cancer_pathos` (CNN, public), `hakim78/pathos-abmil-hoptimus0` et `-112um` (ABMIL, privés) | |
| Représentations H-optimus-0 de CAMELYON16 | Hugging Face `hakim78/camelyon16-hoptimus0` et `-112um` | privés |
| Démonstration en ligne | Space `hakim78/Cancer_pathos_demo` (code dans le dépôt `cancer-portfolio`) | public |
| Notebooks d'entraînement | Kaggle, compte `hakim78` | privé |
| Mémoire (docx, PDF), synopsis CHV, notes nominatives, rapport d'audit, étude Paige, mémoire de Claude sur le projet | archive `sauvegarde_pathos_confidentiel_AAAA-MM-JJ.zip` sur le stockage personnel (Google Drive) | personnel |

Ce qui ne se sauvegarde pas, parce que ça se retélécharge :

| Dossier | Source | Commande |
|---|---|---|
| `donnees/` (tuiles CAMELYON17) | AWS Open Data `camelyon-dataset` | `py -3.12 telecharger_camelyon17.py` puis `extraire_tuiles_itc.py` |
| `lames_reelles/`, `lames_fabricants/` | openslide-testdata (openslide.cs.cmu.edu) | voir `tests/test_lecture_formats.py` |
| `experiments/frozen_2026-09-16/lames_tcga/` | GDC, TCGA-BRCA | listes `a_telecharger*.txt` du même dossier |
| `third_party/` | dépôts git publics (AI-FFPE…) | `git clone` |

## Remonter un poste (environ 30 min, hors téléchargements)

```powershell
# 1. Outils : Python 3.12, Git, puis
git clone https://github.com/Hakim78/histopathologic-cancer-detection.git CNN_Cancer_classification
cd CNN_Cancer_classification
git checkout feat/frozen-extempo
py -3.12 -m pip install -r requirements.txt -r requirements-serveur.txt mlflow huggingface_hub

# 2. Jeton Hugging Face (lecture et écriture sur tes dépôts)
hf auth login

# 3. Fichiers lourds : poids du logiciel, lames de démo, vidéos, base MLflow…
hf download hakim78/pathos-sauvegarde --repo-type dataset --local-dir sauvegarde_hf
```

Puis remettre chaque dossier à sa place (le chemin d'origine est rappelé dans `outils/sauvegarde_hf.py`) :

| Dans `sauvegarde_hf/` | Va dans |
|---|---|
| `kaggle_v2/` | `kaggle_v2/` |
| `lames_demo/` | `lames_demo/` |
| `presentation_video/` | `presentation_video/` |
| `mlflow/` | `experiments/copilote_llm/prototype/mlflow/` |
| `extempo/poids/`, `extempo/resultats_abmil/` | `experiments/frozen_2026-09-16/poids/`, `.../resultats_abmil/` |
| `wsi_step2_cv/abmil_uni_fold0.pt` | `evaluation_pro/wsi_step2_cv/` |
| `journal/*.db` | `journal/` |
| `blender_scenes/`, `presentation_3d/blend/`, `memoire_annexes/`, `export/`, `exemple_image/`, `owkin/` | même chemin |

**La base MLflow note des chemins absolus.** Sur un nouveau poste, le plus simple est de garder le même
dossier `C:\Users\<toi>\Documents\CNN_Cancer_classification`. Sinon, l'interface affiche les runs mais
pas leurs fichiers : on corrige les chemins dans la base ou on relance les imports.

## Vérifier que tout marche

```powershell
py -3.12 tests/lancer_tous.py --sans-ecran                       # 4 scripts, 27 tests
py -3.12 -m pathos.serveur --lames lames_demo --port 8000        # le logiciel, sur http://127.0.0.1:8000
cd experiments\copilote_llm\prototype
py -3.12 banc_validateur.py                                      # le banc des garde-fous
py -3.12 suivi.py ui                                             # MLflow, sur http://127.0.0.1:5000
```

## Claude Code

Les skills et les agents écrits pour le projet sont dans `.claude/` (versionnés). Les skills de tiers ne le
sont pas, on les réinstalle :

| Skill | Source | Commande |
|---|---|---|
| `remotion-*` (vidéo) | `remotion-dev/skills`, liste exacte dans `skills-lock.json` | `npx skills add remotion-dev/skills` |
| `ui-ux-pro-max` | Next Level Builder, licence MIT | depuis son dépôt GitHub |
| `slides` | claudekit | depuis claudekit |

La mémoire de Claude sur le projet est
dans l'archive confidentielle (`memoire_claude/`). Pour la retrouver, copier son contenu dans le dossier de
mémoire du projet sur le nouveau poste. Claude Code l'indique au démarrage, dans
`C:\Users\<toi>\.claude\projects\<chemin du projet>\memory\`.

## Avant de rendre un poste

```powershell
git status                                   # rien de non commité qui compte
git push origin feat/frozen-extempo
py -3.12 outils/sauvegarde_hf.py             # n'envoie que ce qui a changé
```

Recréer l'archive confidentielle si un document personnel a changé, puis effacer `.env` et les jetons
enregistrés (`hf auth logout`, identifiants Git).
