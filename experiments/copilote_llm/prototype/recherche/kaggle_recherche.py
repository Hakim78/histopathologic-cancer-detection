"""Recherche documentaire sur GPU (Kaggle) : représentations bge-m3, reclassement, mesure des quatre configurations.

À lancer sur Kaggle : GPU T4 (une suffit), Internet ON, secret `HF_TOKEN` (droit d'écriture).

Le notebook ne contient aucune logique propre : il télécharge depuis le dépôt Hugging Face PRIVÉ
`hakim78/pathos-corpus` le code de la recherche (recherche/*.py, le même que sur le poste), l'index des passages
(corpus/index/passages.sqlite) et le jeu de questions, puis :
  1. calcule la représentation bge-m3 de chaque passage ;
  2. mesure bm25, dense, hybride et hybride+reclassement sur les mêmes questions ;
  3. renvoie sur le dépôt les vecteurs (corpus/index/vecteurs_bge-m3.npy) et les résultats
     (resultats_recherche_kaggle.json).
En local ensuite : hf download hakim78/pathos-corpus --repo-type dataset --local-dir <prototype>, puis
  py -3.12 -m recherche.evaluer_recherche --importer corpus/index/resultats_recherche_kaggle.json --mlflow
"""
import socket
import subprocess
import sys

try:
    socket.gethostbyname('pypi.org')
except OSError:
    raise SystemExit("Internet est coupé dans cette session Kaggle. Panneau de droite : Session options > Internet > On, "
                     "puis Save Version > Save & Run All.")

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.45', 'huggingface_hub>=0.25'], check=True)

import json   # noqa: E402
import os     # noqa: E402
import time   # noqa: E402

from huggingface_hub import HfApi, login, snapshot_download  # noqa: E402

DEPOT = 'hakim78/pathos-corpus'
TRAVAIL = '/kaggle/working/prototype'


def secret(nom):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(nom)
    except Exception:
        return os.environ.get(nom)


JETON = secret('HF_TOKEN')
assert JETON, "HF_TOKEN introuvable : Add-ons > Secrets."
login(token=JETON, add_to_git_credential=False)
snapshot_download(DEPOT, repo_type='dataset', local_dir=TRAVAIL, token=JETON,
                  allow_patterns=['recherche/*', 'corpus/index/passages.sqlite'])
sys.path.insert(0, TRAVAIL)
os.environ['PATHOS_TELECHARGER_MODELES'] = '1'

from recherche import evaluer_recherche, modeles, pipeline  # noqa: E402

debut = time.perf_counter()
encodeur = modeles.Encodeur()
reclasseur = modeles.Reclasseur()
print(f"modèles chargés sur {encodeur.appareil} en {time.perf_counter() - debut:.0f} s", flush=True)
debut = time.perf_counter()
n = pipeline.construire_vecteurs(encodeur)
print(f"{n} passages représentés en {time.perf_counter() - debut:.0f} s", flush=True)

resultats = evaluer_recherche.evaluer(encodeur=encodeur, reclasseur=reclasseur, origine='Kaggle GPU')
sortie = os.path.join(pipeline.INDEX, 'resultats_recherche_kaggle.json')
with open(sortie, 'w', encoding='utf-8') as flux:
    json.dump(resultats, flux, ensure_ascii=False, indent=1)
print(evaluer_recherche.rapport(resultats), flush=True)

api = HfApi()
for chemin in (pipeline.VECTEURS, pipeline.IDS_VECTEURS, sortie):
    api.upload_file(path_or_fileobj=chemin, path_in_repo=os.path.relpath(chemin, TRAVAIL).replace(os.sep, '/'),
                    repo_id=DEPOT, repo_type='dataset', commit_message='recherche : vecteurs bge-m3 et mesures Kaggle')
print('terminé : vecteurs et résultats envoyés sur', DEPOT)
