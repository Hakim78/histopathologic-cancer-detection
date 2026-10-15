"""Représentations H-optimus-0 des 500 lames étiquetées de CAMELYON17, par le code du PRODUIT, reprenables.

Pourquoi (15 oct. 2026) : l'ABMIL n'a appris que sur les lames de deux hôpitaux (CAMELYON16 : Radboud et Utrecht).
Sur SLN-Breast (MSK), il perd des points et se laisse prendre par des amas de grandes cellules pâles et des tuiles
floues. CAMELYON17 apporte cinq centres néerlandais (dont les deux de CAMELYON16) : 318 lames négatives,
59 micrométastases, 87 macrométastases, 36 cellules tumorales isolées, dont 50 lames annotées au contour.

À lancer sur Kaggle : GPU T4 x2, Internet ON, secrets `HF_TOKEN` (H-optimus-0 et dépôts hakim78) et `GITHUB_TOKEN`
(lecture de pathos/lame_entiere.py sur la branche indiquée : pousser la branche avant). « Save Version »,
« Save & Run All ». Environ 3 To à lire sur S3 public : deux à trois sessions de 12 h ; chaque session reprend
où la précédente s'est arrêtée (les lames déjà dans le dépôt sont sautées). SHARD / N_SHARDS pour répartir.

Sortie : dépôt de données privé hakim78/camelyon17-hoptimus0-112um, `features/<lame>.pt` au format du produit
(features, coords, nettete, config_hash), et `features/manifest.jsonl`.
"""
import subprocess
import sys

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.25', 'timm>=1.0.9', 'boto3',
                'openslide-python', 'openslide-bin'], check=True)

import base64     # noqa: E402
import csv        # noqa: E402
import importlib.util  # noqa: E402
import io         # noqa: E402
import json       # noqa: E402
import os         # noqa: E402
import shutil     # noqa: E402
import time       # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import boto3      # noqa: E402
import requests   # noqa: E402
import torch      # noqa: E402
from botocore import UNSIGNED  # noqa: E402
from botocore.config import Config  # noqa: E402
from boto3.s3.transfer import TransferConfig  # noqa: E402
from huggingface_hub import CommitScheduler, HfApi, login  # noqa: E402

DEPOT_GITHUB = os.environ.get('DEPOT_GITHUB', 'Hakim78/histopathologic-cancer-detection')
BRANCHE = os.environ.get('BRANCHE_GITHUB', 'feat/frozen-extempo')
DEPOT_FEATURES = 'hakim78/camelyon17-hoptimus0-112um'
BUCKET, REGION = 'camelyon-dataset', 'eu-west-1'
MAX_HEURES = float(os.environ.get('MAX_HEURES', '11.3'))
SHARD, N_SHARDS = int(os.environ.get('SHARD', '0')), int(os.environ.get('N_SHARDS', '1'))
TMP, FEATURES = '/kaggle/tmp/c17_lames', '/kaggle/tmp/c17_features'
os.makedirs(TMP, exist_ok=True)
os.makedirs(FEATURES, exist_ok=True)
DEBUT = time.time()


def journal(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def secret(nom):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(nom)
    except Exception:
        return os.environ.get(nom)


JETON_HF, JETON_GITHUB = secret('HF_TOKEN'), secret('GITHUB_TOKEN')
assert JETON_HF, "HF_TOKEN introuvable : Add-ons > Secrets > HF_TOKEN."
login(token=JETON_HF, add_to_git_credential=False)
api = HfApi()

# ----------------------------------------------------------------------------- module du produit
entetes = {'Accept': 'application/vnd.github+json'}
if JETON_GITHUB:
    entetes['Authorization'] = f'Bearer {JETON_GITHUB}'
reponse = requests.get(f'https://api.github.com/repos/{DEPOT_GITHUB}/contents/pathos/lame_entiere.py',
                       headers=entetes, params={'ref': BRANCHE}, timeout=30)
assert reponse.ok, f"GitHub {reponse.status_code} : pousser la branche {BRANCHE}, ou poser le secret GITHUB_TOKEN."
os.makedirs('/kaggle/tmp/produit', exist_ok=True)
with open('/kaggle/tmp/produit/lame_entiere.py', 'wb') as flux:
    flux.write(base64.b64decode(reponse.json()['content']))
specification = importlib.util.spec_from_file_location('lame_entiere', '/kaggle/tmp/produit/lame_entiere.py')
produit = importlib.util.module_from_spec(specification)
specification.loader.exec_module(produit)
assert hasattr(produit, 'nettete'), "Module du produit trop ancien (pas de nettete) : pousser la branche."
journal(f"module du produit lu sur {DEPOT_GITHUB}@{BRANCHE}, configuration {produit.EMPREINTE_CONFIG}")

# ----------------------------------------------------------------------------- lames étiquetées
s3 = boto3.client('s3', region_name=REGION, config=Config(signature_version=UNSIGNED))
stades = list(csv.DictReader(io.StringIO(s3.get_object(Bucket=BUCKET, Key='CAMELYON17/stages.csv')['Body'].read().decode())))
lames = sorted(l['patient'][:-4] for l in stades if l['patient'].endswith('.tif'))
lames = [l for i, l in enumerate(lames) if i % N_SHARDS == SHARD]
api.create_repo(DEPOT_FEATURES, repo_type='dataset', private=True, exist_ok=True)
faites = {os.path.basename(f)[:-3] for f in api.list_repo_files(DEPOT_FEATURES, repo_type='dataset')
          if f.startswith('features/') and f.endswith('.pt')}
a_faire = [l for l in lames if l not in faites]
journal(f"{len(lames)} lames étiquetées dans ce shard, {len(faites)} déjà faites, {len(a_faire)} à faire")

# ----------------------------------------------------------------------------- modèle
extracteur = produit.ExtracteurHOptimus0('cuda', lot=128, travailleurs=8)
reseau = extracteur._charger()
if torch.cuda.device_count() > 1:
    extracteur._reseau = torch.nn.DataParallel(reseau)
journal(f"H-optimus-0 chargé sur {torch.cuda.device_count()} GPU")

transfert = TransferConfig(max_concurrency=8, multipart_chunksize=64 * 1024 * 1024)


def telecharger(lame):
    destination = f'{TMP}/{lame}.tif'
    while shutil.disk_usage(TMP).free < 12e9:
        time.sleep(30)
    s3.download_file(BUCKET, f'CAMELYON17/images/{lame}.tif', destination + '.partiel', Config=transfert)
    os.replace(destination + '.partiel', destination)
    return destination


planificateur = CommitScheduler(repo_id=DEPOT_FEATURES, repo_type='dataset', folder_path=FEATURES,
                                path_in_repo='features', every=5, private=True, token=JETON_HF)
executeur = ThreadPoolExecutor(max_workers=1)
prochaine = executeur.submit(telecharger, a_faire[0]) if a_faire else None
reussies, echecs = 0, 0
for numero, lame in enumerate(a_faire):
    if (time.time() - DEBUT) / 3600 > MAX_HEURES:
        journal(f"garde-fou {MAX_HEURES} h : arrêt propre, relancer une session pour continuer")
        break
    chemin = None
    try:
        chemin = prochaine.result()
        if numero + 1 < len(a_faire):
            prochaine = executeur.submit(telecharger, a_faire[numero + 1])
        _, resultat = extracteur.extraire(chemin, f'{FEATURES}/{lame}.pt')
        n = len(resultat['coords'])
        with open(f'{FEATURES}/manifest_{SHARD}_{int(DEBUT)}.jsonl', 'a', encoding='utf-8') as flux:   # un fichier par session : rien n'est écrasé
            flux.write(json.dumps({'lame': lame, 'tuiles': n, 'mpp': resultat['mpp'], 'secondes': resultat['secondes'],
                                   'config_hash': resultat['config_hash']}) + '\n')
        reussies += 1
        journal(f"[{numero + 1}/{len(a_faire)}] {lame} : {n} tuiles en {resultat['secondes']:.0f} s")
        if reussies % 10 == 0:
            planificateur.trigger().result()
            distantes = {os.path.basename(f) for f in api.list_repo_files(DEPOT_FEATURES, repo_type='dataset')
                         if f.startswith('features/') and f.endswith('.pt')}
            for fichier in os.listdir(FEATURES):
                if fichier.endswith('.pt') and fichier in distantes:
                    os.remove(f'{FEATURES}/{fichier}')
    except Exception as erreur:
        echecs += 1
        journal(f"ECHEC {lame} : {type(erreur).__name__}: {erreur}")
    finally:
        if chemin and os.path.exists(chemin):
            os.remove(chemin)
planificateur.trigger().result()
planificateur.stop()
journal(f"session terminée : {reussies} lames, {echecs} échecs ; relancer s'il en reste")
