"""Relance l'extraction CAMELYON17 sur Kaggle, session après session, jusqu'aux 500 lames.

    py -3.12 experiments/pipeline_v2/kaggle/relancer_extraction.py                 # boucle complète
    py -3.12 experiments/pipeline_v2/kaggle/relancer_extraction.py --etat          # où en est-on, sans rien lancer
    py -3.12 experiments/pipeline_v2/kaggle/relancer_extraction.py --sessions 1    # une seule session

Prérequis (une fois) :
- `py -3.12 -m pip install kaggle`, et le jeton d'API Kaggle : kaggle.com > Settings > API > Create New Token, fichier
  kaggle.json dans C:\\Users\\<vous>\\.kaggle\\ (ou KAGGLE_USERNAME et KAGGLE_KEY dans le .env du projet) ;
- le notebook existe déjà sur Kaggle, avec les secrets HF_TOKEN et GITHUB_TOKEN cochés dans ses réglages : l'API ne
  sait pas attacher un secret, elle envoie une nouvelle version du même notebook, qui garde ses réglages ;
- la branche est poussée : le notebook relit le script et le produit sur GitHub.

Chaque tour :
1. lit l'état sur Hugging Face (lames faites par classe) : rien ne reste, la boucle s'arrête ;
2. attend que la session en cours se termine (kaggle kernels status) ;
3. récupère ses sorties (kaggle kernels output : manifestes CSV, etat_extraction.json) et les publie comme jeu de
   données Kaggle privé, branché en ENTRÉE de la session suivante (dataset_sources) : le notebook saute ces lames
   même si le dépôt Hugging Face n'avait pas encore reçu le dernier envoi ;
4. pousse une nouvelle version du notebook (kaggle kernels push), qui démarre aussitôt.
Arrêt de sécurité : deux sessions de suite sans aucune lame nouvelle (secret décoché, quota épuisé, erreur de code).
"""
import argparse
import collections
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = ICI.parents[2]
SCRIPT = ICI / 'extract_hoptimus0_camelyon17.py'
DEPOT_FEATURES = 'hakim78/camelyon17-hoptimus0-112um'
ETAT_LOCAL = RACINE / 'kaggle_sorties' / 'extraction_camelyon17'
TERMINES = ('complete', 'error', 'cancelacknowledged', 'cancelled')


def charger_env():
    chemin = RACINE / '.env'
    if chemin.exists():
        for ligne in chemin.read_text(encoding='utf-8').splitlines():
            if '=' in ligne and not ligne.lstrip().startswith('#'):
                cle, valeur = ligne.split('=', 1)
                os.environ.setdefault(cle.strip(), valeur.strip().strip('"').strip("'"))


def kaggle(*arguments, verifier=True):
    commande = [sys.executable, '-m', 'kaggle', *arguments]
    resultat = subprocess.run(commande, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if verifier and resultat.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(arguments)} a échoué :\n{resultat.stdout}\n{resultat.stderr}")
    return resultat.stdout.strip()


def etat_hf():
    """Lames faites par classe, lues sur le dépôt Hugging Face (fichiers + manifestes) et sur S3 (classes)."""
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    from huggingface_hub import HfApi, hf_hub_download
    s3 = boto3.client('s3', region_name='eu-west-1', config=Config(signature_version=UNSIGNED))
    texte = s3.get_object(Bucket='camelyon-dataset', Key='CAMELYON17/stages.csv')['Body'].read().decode()
    stades = {l['patient'][:-4]: l['stage'] for l in csv.DictReader(io.StringIO(texte)) if l['patient'].endswith('.tif')}
    api = HfApi()
    fichiers = api.list_repo_files(DEPOT_FEATURES, repo_type='dataset')
    faites = {os.path.basename(f)[:-3] for f in fichiers if f.startswith('features/') and f.endswith('.pt')}
    for f in fichiers:
        if f.startswith('manifestes/') and f.endswith('.csv'):
            with open(hf_hub_download(DEPOT_FEATURES, f, repo_type='dataset'), encoding='utf-8') as flux:
                faites |= {l['lame'] for l in csv.DictReader(flux)}
    faites &= set(stades)
    return stades, faites


def afficher(stades, faites):
    classes = ('negative', 'micro', 'macro', 'itc')
    fait = collections.Counter(stades[l] for l in faites)
    total = collections.Counter(stades.values())
    print(f"{time.strftime('%d/%m %H:%M')}  {len(faites)}/{len(stades)} lames : "
          + ', '.join(f"{c} {fait.get(c, 0)}/{total.get(c, 0)}" for c in classes), flush=True)


def statut(identifiant):
    sortie = kaggle('kernels', 'status', identifiant, verifier=False).lower()
    for mot in ('running', 'queued', *TERMINES):
        if mot in sortie:
            return mot
    return sortie or 'inconnu'


def publier_entrees(utilisateur, dossier_sorties):
    """Manifestes de la session précédente -> jeu de données Kaggle privé, branché en entrée de la suivante."""
    jeu = f'{utilisateur}/pathos-extraction-etat'
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(dossier_sorties / 'manifestes', Path(tmp) / 'manifestes', dirs_exist_ok=True)
        if (dossier_sorties / 'etat_extraction.json').exists():
            shutil.copy(dossier_sorties / 'etat_extraction.json', tmp)
        (Path(tmp) / 'dataset-metadata.json').write_text(json.dumps(
            {'title': 'pathos-extraction-etat', 'id': jeu, 'licenses': [{'name': 'other'}]}), encoding='utf-8')
        existe = kaggle('datasets', 'status', jeu, verifier=False)
        if 'ready' in existe.lower():
            kaggle('datasets', 'version', '-p', tmp, '-m', f"manifestes {time.strftime('%Y-%m-%d %H:%M')}", '--dir-mode', 'zip')
        else:
            kaggle('datasets', 'create', '-p', tmp, '--dir-mode', 'zip')
    return jeu


def pousser(identifiant, titre, accelerateur, entrees):
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(SCRIPT, Path(tmp) / SCRIPT.name)
        metadonnees = {'id': identifiant, 'title': titre, 'code_file': SCRIPT.name, 'language': 'python',
                       'kernel_type': 'script', 'is_private': True, 'enable_gpu': True, 'enable_internet': True,
                       'machine_shape': accelerateur, 'dataset_sources': entrees, 'kernel_sources': [],
                       'competition_sources': []}
        (Path(tmp) / 'kernel-metadata.json').write_text(json.dumps(metadonnees, indent=1), encoding='utf-8')
        print(kaggle('kernels', 'push', '-p', tmp), flush=True)


def main():
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument('--notebook', default='extraction-camelyon17', help='slug du notebook Kaggle')
    analyseur.add_argument('--titre', default='extraction_camelyon17')
    analyseur.add_argument('--accelerateur', default='NvidiaTeslaT4', help='machine_shape Kaggle (T4 x2 par défaut)')
    analyseur.add_argument('--sessions', type=int, default=6, help='nombre maximum de sessions à lancer')
    analyseur.add_argument('--attente', type=int, default=600, help='secondes entre deux vérifications du statut')
    analyseur.add_argument('--etat', action='store_true', help="afficher l'état et s'arrêter")
    options = analyseur.parse_args()

    charger_env()
    stades, faites = etat_hf()
    afficher(stades, faites)
    if options.etat:
        return
    utilisateur = os.environ.get('KAGGLE_USERNAME') or json.loads(
        (Path.home() / '.kaggle' / 'kaggle.json').read_text(encoding='utf-8'))['username']
    identifiant = f'{utilisateur}/{options.notebook}'
    sans_progres, lancees = 0, 0
    while len(faites) < len(stades) and lancees < options.sessions:
        etat = statut(identifiant)
        while etat in ('running', 'queued'):
            print(f"{time.strftime('%H:%M')}  session en cours ({etat}), prochaine vérification dans {options.attente // 60} min",
                  flush=True)
            time.sleep(options.attente)
            etat = statut(identifiant)
        print(f"session précédente : {etat}", flush=True)

        sorties = ETAT_LOCAL / time.strftime('%Y%m%d-%H%M')
        sorties.mkdir(parents=True, exist_ok=True)
        kaggle('kernels', 'output', identifiant, '-p', str(sorties), verifier=False)
        entrees = [publier_entrees(utilisateur, sorties)] if (sorties / 'manifestes').exists() else []

        avant = len(faites)
        stades, faites = etat_hf()
        afficher(stades, faites)
        if len(faites) >= len(stades):
            break
        sans_progres = sans_progres + 1 if lancees and len(faites) == avant else 0
        if sans_progres >= 2:
            raise SystemExit("Deux sessions sans lame nouvelle : vérifier les secrets du notebook, le quota GPU et le "
                             f"journal de la dernière session ({sorties}).")
        pousser(identifiant, options.titre, options.accelerateur, entrees)
        lancees += 1
        time.sleep(120)
    stades, faites = etat_hf()
    afficher(stades, faites)
    print('Extraction terminée.' if len(faites) >= len(stades) else f'{lancees} session(s) lancée(s), extraction incomplète.')


if __name__ == '__main__':
    main()
