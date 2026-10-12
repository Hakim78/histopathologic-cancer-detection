"""Vérification de bout en bout : le code du PRODUIT (pathos/lame_entiere.py) refait l'extraction H-optimus-0
d'une lame brute de CAMELYON16 et retrouve ce que l'entraînement a vu.

À lancer sur Kaggle : GPU T4, Internet ON, secrets `HF_TOKEN` (accès à bioptimus/H-optimus-0 et aux dépôts
privés hakim78) et `GITHUB_TOKEN` (lecture du dépôt, le module est lu sur la branche indiquée).

Ce que le script vérifie, sur test_070 (lame négative) par défaut :
1. même empreinte de configuration que les représentations d'entraînement (03b29762f660) ;
2. même grille de tuiles (coordonnées identiques à celles du dépôt hakim78/camelyon16-hoptimus0-112um) ;
3. représentations quasi identiques (similarité cosinus médiane et minimale, tuile à tuile) ;
4. même verdict ABMIL : probabilité du pli 0 = 2,030971e-05 (test_probabilities.csv).
Il mesure aussi la durée d'extraction d'une lame entière sur T4, chiffre qui manque au dossier hôpital.
"""
import subprocess
import sys

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.25', 'timm>=1.0.9',
                'boto3', 'openslide-python', 'openslide-bin'], check=True)

import base64     # noqa: E402
import importlib.util  # noqa: E402
import json       # noqa: E402
import os         # noqa: E402
import time       # noqa: E402

import boto3      # noqa: E402
import requests   # noqa: E402
import torch      # noqa: E402
from botocore import UNSIGNED  # noqa: E402
from botocore.config import Config  # noqa: E402
from huggingface_hub import hf_hub_download, login  # noqa: E402

LAME = os.environ.get('LAME', 'test_070')
DEPOT_GITHUB = os.environ.get('DEPOT_GITHUB', 'Hakim78/histopathologic-cancer-detection')
BRANCHE = os.environ.get('BRANCHE_GITHUB', 'feat/frozen-extempo')
REFERENCES = {'test_070': 2.030971518252045e-05}


def secret(nom):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(nom)
    except Exception:
        return os.environ.get(nom)


JETON_HF, JETON_GITHUB = secret('HF_TOKEN'), secret('GITHUB_TOKEN')
assert JETON_HF, "HF_TOKEN introuvable : Add-ons > Secrets > HF_TOKEN."
login(token=JETON_HF, add_to_git_credential=False)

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
print(f"module du produit lu sur {DEPOT_GITHUB}@{BRANCHE}, empreinte de configuration {produit.EMPREINTE_CONFIG}")

# ----------------------------------------------------------------------------- lame brute
os.makedirs('/kaggle/tmp/lames', exist_ok=True)
chemin_lame = f'/kaggle/tmp/lames/{LAME}.tif'
if not os.path.exists(chemin_lame):
    t0 = time.time()
    s3 = boto3.client('s3', region_name='eu-west-1', config=Config(signature_version=UNSIGNED))
    s3.download_file('camelyon-dataset', f'CAMELYON16/images/{LAME}.tif', chemin_lame)
    print(f"{LAME}.tif téléchargée en {time.time() - t0:.0f} s ({os.path.getsize(chemin_lame) / 1e9:.2f} Go)")

# ----------------------------------------------------------------------------- extraction par le produit
extracteur = produit.ExtracteurHOptimus0('cuda', lot=128)
sortie, resultat = extracteur.extraire(chemin_lame, f'/kaggle/working/{LAME}_hoptimus0.pt')
n = len(resultat['coords'])
print(f"extraction : {n} tuiles en {resultat['secondes']} s ({n / max(resultat['secondes'], 1e-9):.0f} tuiles/s)")

# ----------------------------------------------------------------------------- comparaison
reference = torch.load(hf_hub_download('hakim78/camelyon16-hoptimus0-112um', f'features/{LAME}.pt',
                                       repo_type='dataset'), weights_only=False)
constats = {}
constats['empreinte_identique'] = resultat['config_hash'] == reference['config_hash'] == produit.EMPREINTE_REFERENCE
constats['grille_identique'] = torch.equal(resultat['coords'], reference['coords'])
if constats['grille_identique']:
    cosinus = torch.nn.functional.cosine_similarity(resultat['features'].float(), reference['features'].float(), dim=1)
    constats['cosinus_median'] = round(float(cosinus.median()), 6)
    constats['cosinus_min'] = round(float(cosinus.min()), 6)

modele = produit.VerdictLame(hf_hub_download(produit.DEPOT_ABMIL, produit.FICHIER_ABMIL), appareil='cpu')
verdict = modele.predire(resultat['features'].float().numpy(), empreinte=resultat['config_hash'])
constats['probabilite_produit'] = verdict['probabilite']
if LAME in REFERENCES:
    constats['probabilite_reference'] = REFERENCES[LAME]
    constats['ecart_relatif'] = abs(verdict['probabilite'] - REFERENCES[LAME]) / REFERENCES[LAME]
constats['tuiles'] = n
constats['secondes_extraction_t4'] = resultat['secondes']
constats['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'aucun'

print(json.dumps(constats, indent=1))
with open(f'/kaggle/working/verification_{LAME}.json', 'w', encoding='utf-8') as flux:
    json.dump(constats, flux, indent=1)
reussi = (constats['empreinte_identique'] and constats['grille_identique']
          and constats.get('cosinus_min', 0) > 0.99 and constats.get('ecart_relatif', 0) < 1e-2)
print('VERIFICATION', 'REUSSIE' if reussi else 'EN ECHEC')
