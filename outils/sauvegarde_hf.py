"""Sauvegarde, sur un dépôt Hugging Face PRIVÉ, de ce qui n'existe que sur le poste de travail.

Le code et la documentation vivent sur GitHub ; les données publiques se retéléchargent (voir RESTAURER.md).
Restent les fichiers lourds produits ici, introuvables ailleurs : poids que charge le logiciel, lames de
démonstration, vidéos, base MLflow, sources 3D, poids et représentations de l'expérience extempo.
Les documents personnels (mémoire, synopsis, notes nominatives) n'y vont PAS : ils sont dans l'archive
confidentielle, à garder sur un stockage personnel.

Rejouable : Hugging Face déduplique par empreinte, une relance n'envoie que ce qui a changé.

  py -3.12 outils/sauvegarde_hf.py              # envoie
  py -3.12 outils/sauvegarde_hf.py --liste      # montre ce qui partirait, sans rien envoyer
"""
import argparse
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DEPOT = 'hakim78/pathos-sauvegarde'

# (dossier ou fichier local, chemin dans le dépôt, motifs exclus)
ELEMENTS = [
    ('kaggle_v2', 'kaggle_v2', []),                                       # poids chargés par pathos/modele.py
    ('lames_demo', 'lames_demo', []),
    ('presentation_video', 'presentation_video', ['*.py', '*.html', '.gitignore']),
    ('experiments/copilote_llm/prototype/mlflow', 'mlflow', []),
    ('experiments/frozen_2026-09-16/poids', 'extempo/poids', []),
    ('experiments/frozen_2026-09-16/resultats_abmil', 'extempo/resultats_abmil', ['*.md', '*.json', '*.log']),
    ('evaluation_pro/wsi_step2_cv/abmil_uni_fold0.pt', 'wsi_step2_cv/abmil_uni_fold0.pt', []),
    ('blender_scenes', 'blender_scenes', ['*.blend1', '*.py', '*.png', '*.mp4', '__pycache__/*', '.gitignore']),
    ('presentation_3d/blend', 'presentation_3d/blend', ['*.blend1']),
    ('journal/pathos_audit.db', 'journal/pathos_audit.db', []),           # journal de démonstration du copilote
    ('journal/annotations.db', 'journal/annotations.db', []),
    ('memoire_annexes', 'memoire_annexes', ['memoire_docx/*']),           # le .docx du mémoire reste dans l'archive privée
    ('export', 'export', []),
    ('exemple_image', 'exemple_image', []),
    ('owkin', 'owkin', []),
]


def taille(chemin):
    return chemin.stat().st_size if chemin.is_file() else sum(f.stat().st_size for f in chemin.rglob('*') if f.is_file())


if __name__ == '__main__':
    analyseur = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    analyseur.add_argument('--liste', action='store_true')
    arguments = analyseur.parse_args()
    presents = [(RACINE / local, distant, exclus) for local, distant, exclus in ELEMENTS if (RACINE / local).exists()]
    for local, distant, _ in presents:
        print(f'{taille(local) / 1e6:8.1f} Mo  {local.relative_to(RACINE).as_posix()}  ->  {distant}')
    print(f'{sum(taille(l) for l, _, _ in presents) / 1e6:8.1f} Mo au total (avant exclusions)')
    if arguments.liste:
        raise SystemExit
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(DEPOT, repo_type='dataset', private=True, exist_ok=True)
    assert api.repo_info(DEPOT, repo_type='dataset').private, 'le dépôt de sauvegarde doit rester privé'
    for local, distant, exclus in presents:
        if local.is_file():
            api.upload_file(path_or_fileobj=str(local), path_in_repo=distant, repo_id=DEPOT, repo_type='dataset',
                            commit_message=f'sauvegarde : {distant}')
        else:
            api.upload_folder(folder_path=str(local), path_in_repo=distant, repo_id=DEPOT, repo_type='dataset',
                              ignore_patterns=exclus or None, commit_message=f'sauvegarde : {distant}')
        print('envoyé :', distant, flush=True)
    print(f'terminé : https://huggingface.co/datasets/{DEPOT} (privé)')
