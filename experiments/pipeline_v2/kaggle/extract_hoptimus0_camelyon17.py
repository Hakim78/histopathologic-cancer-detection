"""Représentations H-optimus-0 des 500 lames étiquetées de CAMELYON17, par le code du PRODUIT : robuste et reprenable.

Pourquoi (15 oct. 2026) : l'ABMIL n'a appris que sur les lames de deux hôpitaux (CAMELYON16). CAMELYON17 apporte cinq
centres néerlandais : 318 lames négatives, 59 micrométastases, 87 macrométastases, 36 cellules tumorales isolées.

Fonctionnement (16 oct. 2026)
-----------------------------
- Un processus PAR GPU (deux sur T4 x2), sans DataParallel : chaque processus voit un seul GPU
  (CUDA_VISIBLE_DEVICES), traite la moitié des lames restantes et calcule en float16 (autocast du produit).
  Mesuré le 15 oct. avec DataParallel : environ 17 lames par heure ; le parent affiche le débit réel.
- Reprise : chaque lame terminée est écrite tout de suite (`features/<lame>.pt`, envoyée sur Hugging Face toutes les
  5 min) et inscrite dans un manifeste CSV par GPU (`manifestes/`). Au démarrage, sont sautées les lames déjà sur le
  dépôt, celles des manifestes du dépôt, et celles des manifestes d'une session précédente passés en entrée du
  notebook (/kaggle/input/…, fournis par relancer_extraction.py).
- Toutes les 5 min, le parent affiche lames faites par classe, lames par heure (total et par GPU) et l'utilisation
  de chaque GPU (nvidia-smi). À la fin, /kaggle/working/etat_extraction.json résume l'état pour le lanceur local.

À lancer sur Kaggle : GPU T4 x2, Internet ON, secrets `HF_TOKEN` et `GITHUB_TOKEN` cochés DANS ce notebook. Le script
lit pathos/lame_entiere.py et se relit lui-même sur GitHub (branche indiquée) : pousser la branche avant.
"""
import subprocess
import sys

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.25', 'timm>=1.0.9', 'boto3',
                'openslide-python', 'openslide-bin'], check=True)

import base64     # noqa: E402
import collections  # noqa: E402
import csv        # noqa: E402
import glob       # noqa: E402
import importlib.util  # noqa: E402
import io         # noqa: E402
import json       # noqa: E402
import os         # noqa: E402
import shutil     # noqa: E402
import time       # noqa: E402

import boto3      # noqa: E402
import requests   # noqa: E402
from botocore import UNSIGNED  # noqa: E402
from botocore.config import Config  # noqa: E402
from huggingface_hub import CommitScheduler, HfApi, hf_hub_download, login  # noqa: E402

DEPOT_GITHUB = os.environ.get('DEPOT_GITHUB', 'Hakim78/histopathologic-cancer-detection')
BRANCHE = os.environ.get('BRANCHE_GITHUB', 'feat/frozen-extempo')
CE_SCRIPT = 'experiments/pipeline_v2/kaggle/extract_hoptimus0_camelyon17.py'
DEPOT_FEATURES = 'hakim78/camelyon17-hoptimus0-112um'
BUCKET, REGION = 'camelyon-dataset', 'eu-west-1'
MAX_HEURES = float(os.environ.get('MAX_HEURES', '11.3'))
SESSION = os.environ.get('SESSION_ID') or time.strftime('%Y%m%d-%H%M')
ROLE = os.environ.get('PATHOS_ROLE', 'parent')
TMP = '/kaggle/tmp/c17'
MANIFESTES = f'{TMP}/manifestes'
COLONNES = ['lame', 'stade', 'tuiles', 'secondes_lame', 'gpu', 'session', 'horodatage']
DEBUT = float(os.environ.get('DEBUT_SESSION', time.time()))
os.makedirs(MANIFESTES, exist_ok=True)


def journal(message):
    print(f"{time.strftime('%H:%M:%S')} [{ROLE}] {message}", flush=True)


def secret(nom):
    if os.environ.get(nom):
        return os.environ[nom]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(nom)
    except Exception as erreur:
        # La raison exacte du refus de Kaggle (secret non attaché à CE notebook, nom différent...) : sans elle, le
        # 17 oct. 2026, deux sessions ont échoué sans qu'on sache pourquoi.
        print(f"secret {nom} indisponible : {type(erreur).__name__} : {str(erreur)[:300]}", flush=True)
        return None


def lire_github(chemin, destination):
    entetes = {'Accept': 'application/vnd.github+json'}
    if secret('GITHUB_TOKEN'):
        entetes['Authorization'] = f"Bearer {secret('GITHUB_TOKEN')}"
    reponse = requests.get(f'https://api.github.com/repos/{DEPOT_GITHUB}/contents/{chemin}', headers=entetes,
                           params={'ref': BRANCHE}, timeout=30)
    assert reponse.ok, f"GitHub {reponse.status_code} sur {chemin} : pousser la branche {BRANCHE}, ou cocher GITHUB_TOKEN."
    with open(destination, 'wb') as flux:
        flux.write(base64.b64decode(reponse.json()['content']))
    return destination


def stades_camelyon17():
    s3 = boto3.client('s3', region_name=REGION, config=Config(signature_version=UNSIGNED))
    texte = s3.get_object(Bucket=BUCKET, Key='CAMELYON17/stages.csv')['Body'].read().decode()
    return {l['patient'][:-4]: l['stage'] for l in csv.DictReader(io.StringIO(texte)) if l['patient'].endswith('.tif')}


def par_stade(lames, stades):
    compte = collections.Counter(stades[l] for l in lames if l in stades)
    return ', '.join(f"{s} {compte.get(s, 0)}" for s in ('negative', 'micro', 'macro', 'itc'))


def lire_manifestes(motifs):
    """Lignes des manifestes CSV trouvés (sessions précédentes, dépôt, session en cours)."""
    lignes = []
    for motif in motifs:
        for chemin in glob.glob(motif, recursive=True):
            with open(chemin, encoding='utf-8') as flux:
                lignes += list(csv.DictReader(flux))
    return lignes


# ===================================================================================== PARENT
def parent():
    jeton = secret('HF_TOKEN')
    assert jeton, "HF_TOKEN introuvable : Add-ons > Secrets > cocher HF_TOKEN DANS ce notebook."
    login(token=jeton, add_to_git_credential=False)
    api = HfApi()
    api.create_repo(DEPOT_FEATURES, repo_type='dataset', private=True, exist_ok=True)
    lire_github(CE_SCRIPT, f'{TMP}/extraction.py')
    stades = stades_camelyon17()

    # Ce qui est déjà fait : fichiers du dépôt, manifestes du dépôt, manifestes passés en entrée du notebook.
    fichiers = api.list_repo_files(DEPOT_FEATURES, repo_type='dataset')
    faites = {os.path.basename(f)[:-3] for f in fichiers if f.startswith('features/') and f.endswith('.pt')}
    for f in fichiers:
        if f.startswith('manifestes/') and f.endswith('.csv'):
            hf_hub_download(DEPOT_FEATURES, f, repo_type='dataset', local_dir=f'{TMP}/depot')
    lignes = lire_manifestes([f'{TMP}/depot/manifestes/*.csv', '/kaggle/input/**/manifestes/*.csv'])
    faites |= {l['lame'] for l in lignes}
    restantes = sorted(l for l in stades if l not in faites)
    journal(f"faites {len(faites & set(stades))}/{len(stades)} ({par_stade(faites, stades)})")
    journal(f"restantes {len(restantes)} ({par_stade(restantes, stades)})")
    if not restantes:
        ecrire_etat(stades, faites)
        return

    n_gpu = len([l for l in subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.splitlines()
                 if l.startswith('GPU')]) or 1
    with open(f'{TMP}/restantes.txt', 'w', encoding='utf-8') as flux:
        flux.write('\n'.join(restantes))
    journal(f"{n_gpu} GPU : un processus par GPU, {len(restantes) // n_gpu} lames chacun environ")
    planificateur = CommitScheduler(repo_id=DEPOT_FEATURES, repo_type='dataset', folder_path=MANIFESTES,
                                    path_in_repo='manifestes', every=5, private=True, token=jeton)
    processus = []
    for gpu in range(n_gpu):
        env = {**os.environ, 'PATHOS_ROLE': 'worker', 'CUDA_VISIBLE_DEVICES': str(gpu), 'GPU_INDEX': str(gpu),
               'N_GPU': str(n_gpu), 'SESSION_ID': SESSION, 'DEBUT_SESSION': str(DEBUT), 'HF_TOKEN': jeton,
               'GITHUB_TOKEN': secret('GITHUB_TOKEN') or ''}
        processus.append(subprocess.Popen([sys.executable, f'{TMP}/extraction.py'], env=env))

    while any(p.poll() is None for p in processus):
        time.sleep(300)
        session = lire_manifestes([f'{MANIFESTES}/*.csv'])
        heures = max((time.time() - DEBUT) / 3600, 1e-6)
        par_gpu = collections.Counter(l['gpu'] for l in session)
        utilisation = subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used',
                                      '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
        journal(f"session : {len(session)} lames en {heures:.2f} h = {len(session) / heures:.1f} lames/h "
                f"({', '.join(f'GPU {g} : {n / heures:.1f}/h' for g, n in sorted(par_gpu.items()))}) ; "
                f"total {len(faites) + len(session)}/{len(stades)} ({par_stade(faites | {l['lame'] for l in session}, stades)})")
        journal('utilisation GPU (index, %, mémoire) : ' + ' | '.join(utilisation.splitlines()))
    planificateur.trigger().result()
    planificateur.stop()
    session = lire_manifestes([f'{MANIFESTES}/*.csv'])
    ecrire_etat(stades, faites | {l['lame'] for l in session})
    shutil.copytree(MANIFESTES, '/kaggle/working/manifestes', dirs_exist_ok=True)
    journal(f"fin de session : {len(session)} lames, codes de sortie {[p.returncode for p in processus]}")


def ecrire_etat(stades, faites):
    restantes = [l for l in stades if l not in faites]
    etat = {'faites': len(faites & set(stades)), 'total': len(stades), 'restantes': len(restantes),
            'faites_par_stade': dict(collections.Counter(stades[l] for l in faites if l in stades)),
            'restantes_par_stade': dict(collections.Counter(stades[l] for l in restantes)),
            'session': SESSION, 'heures': round((time.time() - DEBUT) / 3600, 2)}
    with open('/kaggle/working/etat_extraction.json', 'w', encoding='utf-8') as flux:
        json.dump(etat, flux, indent=1)
    journal(f"état : {json.dumps(etat, ensure_ascii=False)}")


# ===================================================================================== PROCESSUS PAR GPU
def worker():
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from boto3.s3.transfer import TransferConfig

    gpu, n_gpu = int(os.environ['GPU_INDEX']), int(os.environ['N_GPU'])
    jeton = os.environ['HF_TOKEN']
    login(token=jeton, add_to_git_credential=False)
    api = HfApi()
    produit_chemin = lire_github('pathos/lame_entiere.py', f'{TMP}/lame_entiere_gpu{gpu}.py')
    specification = importlib.util.spec_from_file_location('lame_entiere', produit_chemin)
    produit = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(produit)
    assert hasattr(produit, 'nettete'), "Module du produit trop ancien (pas de nettete) : pousser la branche."

    stades = stades_camelyon17()
    with open(f'{TMP}/restantes.txt', encoding='utf-8') as flux:
        restantes = [l for l in flux.read().split('\n') if l]
    mes_lames = restantes[gpu::n_gpu]
    dossier = f'{TMP}/features_gpu{gpu}'
    lames_tmp = f'{TMP}/lames_gpu{gpu}'
    os.makedirs(dossier, exist_ok=True)
    os.makedirs(lames_tmp, exist_ok=True)
    manifeste = f'{MANIFESTES}/terminees_{SESSION}_gpu{gpu}.csv'
    if not os.path.exists(manifeste):
        with open(manifeste, 'w', encoding='utf-8', newline='') as flux:
            csv.writer(flux).writerow(COLONNES)

    extracteur = produit.ExtracteurHOptimus0('cuda', lot=128, travailleurs=4)   # 4 processeurs Kaggle partagés
    extracteur._charger()
    journal(f"GPU {gpu} ({torch.cuda.get_device_name(0)}) : {len(mes_lames)} lames ({par_stade(mes_lames, stades)})")

    s3 = boto3.client('s3', region_name=REGION, config=Config(signature_version=UNSIGNED))
    transfert = TransferConfig(max_concurrency=4, multipart_chunksize=64 * 1024 * 1024)

    def telecharger(lame):
        destination = f'{lames_tmp}/{lame}.tif'
        while shutil.disk_usage(lames_tmp).free < 20e9:
            time.sleep(30)
        s3.download_file(BUCKET, f'CAMELYON17/images/{lame}.tif', destination + '.partiel', Config=transfert)
        os.replace(destination + '.partiel', destination)
        return destination

    planificateur = CommitScheduler(repo_id=DEPOT_FEATURES, repo_type='dataset', folder_path=dossier,
                                    path_in_repo='features', every=5, private=True, token=jeton)
    executeur = ThreadPoolExecutor(max_workers=1)
    prochaine = executeur.submit(telecharger, mes_lames[0]) if mes_lames else None
    for numero, lame in enumerate(mes_lames):
        if (time.time() - DEBUT) / 3600 > MAX_HEURES:
            journal(f"garde-fou {MAX_HEURES} h : arrêt propre")
            break
        chemin = None
        try:
            chemin = prochaine.result()
            if numero + 1 < len(mes_lames):
                prochaine = executeur.submit(telecharger, mes_lames[numero + 1])
            _, resultat = extracteur.extraire(chemin, f'{dossier}/{lame}.pt')    # écrit tout de suite, lame par lame
            with open(manifeste, 'a', encoding='utf-8', newline='') as flux:
                csv.writer(flux).writerow([lame, stades.get(lame), len(resultat['coords']), resultat['secondes'], gpu,
                                           SESSION, time.strftime('%Y-%m-%dT%H:%M:%S')])
            journal(f"GPU {gpu} [{numero + 1}/{len(mes_lames)}] {lame} ({stades.get(lame)}) : "
                    f"{len(resultat['coords'])} tuiles en {resultat['secondes']:.0f} s")
            if (numero + 1) % 10 == 0:                                   # libère le disque : ce qui est sur le dépôt part
                planificateur.trigger().result()
                distantes = {os.path.basename(f) for f in api.list_repo_files(DEPOT_FEATURES, repo_type='dataset')
                             if f.startswith('features/')}
                for fichier in os.listdir(dossier):
                    if fichier.endswith('.pt') and fichier in distantes:
                        os.remove(f'{dossier}/{fichier}')
        except Exception as erreur:
            journal(f"GPU {gpu} ECHEC {lame} : {type(erreur).__name__}: {erreur}")
        finally:
            if chemin and os.path.exists(chemin):
                os.remove(chemin)
    planificateur.trigger().result()
    planificateur.stop()
    journal(f"GPU {gpu} terminé")


if __name__ == '__main__':
    worker() if ROLE == 'worker' else parent()
