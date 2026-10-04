"""Expérience B bis (112 µm, échelle native de H-optimus-0 : 0,5 µm/px × 224 px), étape 1 : représentations H-optimus-0 de CAMELYON16, sur Kaggle, reprenable.

À lancer sur Kaggle : GPU T4 (x2 si proposé), Internet ON, secret Kaggle `HF_TOKEN`
(jeton Hugging Face à droits d'écriture sur le dépôt de données ci-dessous ; jamais dans le code).

Ce que fait le script
---------------------
1. Liste les 399 lames CAMELYON16 (normal_*, tumor_*, test_*) sur le bucket public
   s3://camelyon-dataset/CAMELYON16/images/ (accès anonyme, région eu-west-1).
2. Pour chaque lame absente du dépôt Hugging Face : télécharge le .tif dans /kaggle/tmp
   (la lame suivante est préchargée pendant le calcul), tuile en patches de 128 µm × 128 µm
   (même taille physique que kaczmarj/camelyon16-uni, jeu d'entraînement de l'ABMIL
   verrouillé), garde les patches dont au moins 50 % de la surface est du tissu (Otsu sur
   la saturation d'une vignette à 4 px par patch), lit au niveau pyramidal le plus proche
   de 224 px, redimensionne à 224 px, normalise avec les moyennes et écarts-types publiés
   par Bioptimus, passe H-optimus-0 en float16 (autocast), garde le jeton CLS (1 536-d).
3. Écrit `features/<lame>.pt` (float16) + une ligne de `features/manifest.jsonl`, puis supprime
   le .tif. Un CommitScheduler pousse le dossier sur le dépôt de données toutes les 5 min :
   une session coupée ne perd que les lames des dernières minutes. Toutes les 10 lames, les
   fichiers déjà présents dans le dépôt sont effacés localement (le disque Kaggle est borné).
4. Au redémarrage, les lames déjà dans le dépôt sont sautées. Garde-fou de temps : aucune
   nouvelle lame n'est commencée après MAX_HEURES (les sessions Kaggle s'arrêtent à 12 h).

Licences : CAMELYON16 est en CC0, H-optimus-0 en Apache 2.0 : les représentations dérivées
peuvent être publiées (contrairement aux features UNI de kaczmarj, CC BY-NC-SA).
Le dépôt est créé privé par défaut ; passer PRIVE à False pour le rendre public.

Variables d'environnement facultatives : SHARD et N_SHARDS pour répartir les lames entre
plusieurs sessions (SHARD=0 N_SHARDS=2 traite une lame sur deux), MAX_HEURES.
"""
import subprocess
import sys

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.25', 'timm>=1.0.9',
                'boto3', 'openslide-python', 'openslide-bin'], check=True)

import hashlib   # noqa: E402
import json      # noqa: E402
import os        # noqa: E402
import shutil    # noqa: E402
import threading  # noqa: E402
import time      # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import boto3     # noqa: E402
import numpy as np  # noqa: E402
import openslide  # noqa: E402
import timm      # noqa: E402
import torch     # noqa: E402
from botocore import UNSIGNED  # noqa: E402
from botocore.config import Config  # noqa: E402
from boto3.s3.transfer import TransferConfig  # noqa: E402
from huggingface_hub import CommitScheduler, HfApi, login  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

# ----------------------------------------------------------------------------- réglages
COTE_UM = float(os.environ.get('PATCH_UM', '112'))   # taille physique des patches : 128 (jeu kaczmarj) ou 112 (échelle native H-optimus-0, 0,5 µm/px × 224)
DEPOT_FEATURES = os.environ.get('DEPOT_FEATURES', 'hakim78/camelyon16-hoptimus0' + ('' if COTE_UM == 128 else f'-{COTE_UM:g}um'))
DEPOT_GITHUB = os.environ.get('DEPOT_GITHUB', 'Hakim78/histopathologic-cancer-detection')   # journal et manifeste poussés ici
BRANCHE_GITHUB = os.environ.get('BRANCHE_GITHUB', 'main')
PRIVE = True
BUCKET, PREFIXE, REGION = 'camelyon-dataset', 'CAMELYON16/images/', 'eu-west-1'
MODELE = 'hf-hub:bioptimus/H-optimus-0'
MOYENNE = (0.707223, 0.578729, 0.703617)             # fiche modèle Bioptimus
ECART_TYPE = (0.211883, 0.230117, 0.177517)
COTE_ENTREE = 224
COUVERTURE_MIN = 0.5
SATURATION_MIN = 20
LOT = 128
TRAVAILLEURS = max(2, min(4, os.cpu_count() or 2))
MAX_HEURES = float(os.environ.get('MAX_HEURES', '11.4'))
SHARD, N_SHARDS = int(os.environ.get('SHARD', '0')), int(os.environ.get('N_SHARDS', '1'))
TMP = '/kaggle/tmp/lames'
SORTIE = '/kaggle/tmp/hoptimus0'                     # hors de /kaggle/working (plafond 20 Go) : le depot HF est la persistance
FEATURES = f'{SORTIE}/features'
os.makedirs(TMP, exist_ok=True)
os.makedirs(FEATURES, exist_ok=True)
DEBUT = time.time()

CONFIG_EXTRACTION = {'modele': 'bioptimus/H-optimus-0', 'patch_um': COTE_UM, 'entree_px': COTE_ENTREE,
                     'couverture_min': COUVERTURE_MIN, 'saturation_min': SATURATION_MIN,
                     'moyenne': MOYENNE, 'ecart_type': ECART_TYPE, 'redimensionnement': 'bilineaire',
                     'tissu': 'otsu saturation, vignette 4 px par patch'}
EMPREINTE_CONFIG = hashlib.sha256(json.dumps(CONFIG_EXTRACTION, sort_keys=True).encode()).hexdigest()[:12]


def journal(message):
    ligne = f"{time.strftime('%H:%M:%S')} {message}"
    print(ligne, flush=True)
    LIGNES_JOURNAL.append(ligne)


# ----------------------------------------------------------------------------- Hugging Face
def jeton_hf():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        return os.environ.get('HF_TOKEN')


def jeton_github():
    for nom in ('GITHUB_TOKEN', 'GH_TOKEN', 'GITHUB_PAT'):
        try:
            from kaggle_secrets import UserSecretsClient
            return UserSecretsClient().get_secret(nom)
        except Exception:
            if os.environ.get(nom):
                return os.environ[nom]
    return None


TOKEN = jeton_hf()
TOKEN_GITHUB = jeton_github()
LIGNES_JOURNAL = []
assert TOKEN, "HF_TOKEN introuvable : Add-ons > Secrets > HF_TOKEN (jeton à droits d'écriture)."
login(token=TOKEN, add_to_git_credential=False)
api = HfApi()
api.create_repo(DEPOT_FEATURES, repo_type='dataset', private=PRIVE, exist_ok=True)
deja_faites = {os.path.basename(f)[:-3] for f in api.list_repo_files(DEPOT_FEATURES, repo_type='dataset')
               if f.startswith('features/') and f.endswith('.pt')}
journal(f"dépôt {DEPOT_FEATURES} : {len(deja_faites)} lames déjà présentes (patches de {COTE_UM:g} µm, config {EMPREINTE_CONFIG})")
try:
    from huggingface_hub import hf_hub_download
    import shutil
    shutil.copy(hf_hub_download(DEPOT_FEATURES, 'features/manifest.jsonl', repo_type='dataset', token=TOKEN),
                f'{FEATURES}/manifest.jsonl')
    journal("manifeste existant récupéré : les nouvelles lignes s'y ajoutent")
except Exception:
    journal('pas de manifeste distant : nouveau manifeste')


def pousser_github(chemin_local, chemin_depot, message):
    """Dépose un fichier dans le dépôt GitHub par l'API contents (création ou mise à jour). Sans jeton : ignoré."""
    if not TOKEN_GITHUB:
        return
    import base64
    import requests
    url = f'https://api.github.com/repos/{DEPOT_GITHUB}/contents/{chemin_depot}'
    entetes = {'Authorization': f'Bearer {TOKEN_GITHUB}', 'Accept': 'application/vnd.github+json'}
    with open(chemin_local, 'rb') as flux:
        contenu = base64.b64encode(flux.read()).decode()
    corps = {'message': message, 'content': contenu, 'branch': BRANCHE_GITHUB}
    existant = requests.get(url, headers=entetes, params={'ref': BRANCHE_GITHUB}, timeout=30)
    if existant.status_code == 200:
        corps['sha'] = existant.json()['sha']
    reponse = requests.put(url, headers=entetes, json=corps, timeout=60)
    if reponse.status_code not in (200, 201):
        print(f'GitHub : {reponse.status_code} {reponse.text[:200]}', flush=True)


def synchroniser_github(message):
    dossier = f"experiments/pipeline_v2/kaggle/runs/{DEPOT_FEATURES.split('/')[-1]}"
    with open(f'{SORTIE}/journal.log', 'w', encoding='utf-8') as flux:
        flux.write(chr(10).join(LIGNES_JOURNAL) + chr(10))
    pousser_github(f'{SORTIE}/journal.log', f'{dossier}/journal.log', message)
    if os.path.exists(f'{FEATURES}/manifest.jsonl'):
        pousser_github(f'{FEATURES}/manifest.jsonl', f'{dossier}/manifest.jsonl', message)


journal('GitHub : ' + (f'synchronisation vers {DEPOT_GITHUB}' if TOKEN_GITHUB else 'aucun jeton (GITHUB_TOKEN), synchronisation désactivée'))

# ----------------------------------------------------------------------------- lames
s3 = boto3.client('s3', region_name=REGION, config=Config(signature_version=UNSIGNED))
lames = []
jeton_page = {}
while True:
    reponse = s3.list_objects_v2(Bucket=BUCKET, Prefix=PREFIXE, **jeton_page)
    lames += [(o['Key'], o['Size']) for o in reponse.get('Contents', []) if o['Key'].endswith('.tif')]
    if not reponse.get('IsTruncated'):
        break
    jeton_page = {'ContinuationToken': reponse['NextContinuationToken']}
lames.sort()
journal(f"{len(lames)} lames .tif sur s3://{BUCKET}/{PREFIXE} ({sum(t for _, t in lames) / 1e9:.0f} Go)")
lames = [(cle, taille) for i, (cle, taille) in enumerate(lames) if i % N_SHARDS == SHARD]
a_faire = [(cle, taille) for cle, taille in lames if os.path.basename(cle)[:-4] not in deja_faites]
journal(f"shard {SHARD}/{N_SHARDS} : {len(lames)} lames, {len(a_faire)} à faire")

# ----------------------------------------------------------------------------- modèle
appareil = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
modele = timm.create_model(MODELE, pretrained=True, init_values=1e-5, dynamic_img_size=False)
modele.eval().to(appareil)
n_gpu = torch.cuda.device_count()
if n_gpu > 1:
    modele = torch.nn.DataParallel(modele)
journal(f"H-optimus-0 chargé sur {appareil} ({n_gpu} GPU), lot {LOT}, {TRAVAILLEURS} travailleurs")


# ----------------------------------------------------------------------------- tuilage
def seuil_otsu(valeurs):
    histogramme = np.bincount(valeurs.ravel(), minlength=256).astype(float)
    p = histogramme / max(histogramme.sum(), 1)
    poids = np.cumsum(p)
    moyenne = np.cumsum(p * np.arange(256))
    variance = (moyenne[-1] * poids - moyenne) ** 2 / (poids * (1 - poids) + 1e-12)
    return int(np.argmax(variance))


def grille_tissu(source, mpp):
    largeur, hauteur = source.dimensions
    cote = COTE_UM / mpp
    nx, ny = int(largeur // cote), int(hauteur // cote)
    vignette = source.get_thumbnail((nx * 4, ny * 4)).convert('HSV')
    saturation = np.asarray(vignette)[..., 1]
    seuil = max(seuil_otsu(saturation), SATURATION_MIN)
    tissu = (saturation > seuil).astype(np.float32)
    h, w = tissu.shape[0] // 4 * 4, tissu.shape[1] // 4 * 4
    couverture = tissu[:h, :w].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3))
    lignes, colonnes = np.nonzero(couverture >= COUVERTURE_MIN)
    coords = np.stack([np.round(colonnes * cote), np.round(lignes * cote)], axis=1).astype(np.int64)
    return coords, int(round(cote)), seuil


class Patches(Dataset):
    """Lit les patches d'une lame ; chaque travailleur ouvre son propre descripteur OpenSlide."""

    def __init__(self, chemin, coords, cote0, niveau, cote_niveau):
        self.chemin, self.coords, self.cote0, self.niveau, self.cote_niveau = chemin, coords, cote0, niveau, cote_niveau
        self.source = None
        self.moyenne = torch.tensor(MOYENNE).view(3, 1, 1)
        self.ecart_type = torch.tensor(ECART_TYPE).view(3, 1, 1)

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        if self.source is None:
            self.source = openslide.OpenSlide(self.chemin)
        x, y = self.coords[i]
        image = self.source.read_region((int(x), int(y)), self.niveau, (self.cote_niveau, self.cote_niveau)).convert('RGB')
        if self.cote_niveau != COTE_ENTREE:
            image = image.resize((COTE_ENTREE, COTE_ENTREE), Image.BILINEAR)
        tenseur = torch.from_numpy(np.asarray(image, dtype=np.uint8)).permute(2, 0, 1).float() / 255.0
        return (tenseur - self.moyenne) / self.ecart_type


@torch.inference_mode()
def extraire(chemin):
    source = openslide.OpenSlide(chemin)
    mpp = float(source.properties.get('openslide.mpp-x', 'nan'))
    if not np.isfinite(mpp):
        raise ValueError('mpp absent des métadonnées')
    coords, cote0, seuil = grille_tissu(source, mpp)
    niveau = source.get_best_level_for_downsample(cote0 / COTE_ENTREE)
    reduction = source.level_downsamples[niveau]
    cote_niveau = int(round(cote0 / reduction))
    source.close()
    if len(coords) == 0:
        raise ValueError('aucun patch de tissu')
    chargeur = DataLoader(Patches(chemin, coords, cote0, niveau, cote_niveau), batch_size=LOT, shuffle=False,
                          num_workers=TRAVAILLEURS, pin_memory=True, prefetch_factor=4, persistent_workers=False)
    sorties = []
    t0 = time.perf_counter()
    for lot in chargeur:
        lot = lot.to(appareil, non_blocking=True)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=appareil.type == 'cuda'):
            sorties.append(modele(lot).half().cpu())
    duree = time.perf_counter() - t0
    features = torch.cat(sorties)
    assert features.shape == (len(coords), 1536), features.shape
    return {'features': features, 'coords': torch.from_numpy(coords.astype(np.int32)),
            'patch_px_niveau0': cote0, 'niveau_lu': niveau, 'cote_lu_px': cote_niveau, 'mpp': mpp,
            'seuil_saturation': seuil, 'config': CONFIG_EXTRACTION, 'config_hash': EMPREINTE_CONFIG}, duree


# ----------------------------------------------------------------------------- téléchargement S3
transfert = TransferConfig(max_concurrency=8, multipart_chunksize=64 * 1024 * 1024)


def telecharger(cle, taille):
    destination = os.path.join(TMP, os.path.basename(cle))
    if os.path.exists(destination) and os.path.getsize(destination) == taille:
        return destination
    while shutil.disk_usage(TMP).free < taille + 2e9:
        journal('disque plein dans /kaggle/tmp, attente 60 s')
        time.sleep(60)
    t0 = time.perf_counter()
    s3.download_file(BUCKET, cle, destination + '.partiel', Config=transfert)
    os.replace(destination + '.partiel', destination)
    journal(f"téléchargé {os.path.basename(cle)} : {taille / 1e9:.2f} Go en {time.perf_counter() - t0:.0f} s")
    return destination


# ----------------------------------------------------------------------------- boucle principale
planificateur = CommitScheduler(repo_id=DEPOT_FEATURES, repo_type='dataset', folder_path=FEATURES,
                                path_in_repo='features', every=5, private=PRIVE, token=TOKEN)
verrou_manifest = threading.Lock()


def noter(entree):
    with verrou_manifest, open(f'{FEATURES}/manifest.jsonl', 'a', encoding='utf-8') as flux:
        flux.write(json.dumps(entree) + '\n')


executeur = ThreadPoolExecutor(max_workers=1)
prochaine = executeur.submit(telecharger, *a_faire[0]) if a_faire else None
faites, echecs = 0, 0
for numero, (cle, taille) in enumerate(a_faire):
    if (time.time() - DEBUT) / 3600 > MAX_HEURES:
        journal(f"garde-fou {MAX_HEURES} h atteint : arrêt propre avant la lame {numero + 1}/{len(a_faire)}")
        break
    nom = os.path.basename(cle)[:-4]
    try:
        chemin = prochaine.result()
        if numero + 1 < len(a_faire):
            prochaine = executeur.submit(telecharger, *a_faire[numero + 1])
        journal(f"[{numero + 1}/{len(a_faire)}] {nom} : extraction")
        resultat, duree = extraire(chemin)
        torch.save(resultat, f'{FEATURES}/{nom}.pt.tmp')
        os.replace(f'{FEATURES}/{nom}.pt.tmp', f'{FEATURES}/{nom}.pt')
        n = len(resultat['coords'])
        noter({'lame': nom, 'patches': n, 'mpp': resultat['mpp'], 'niveau_lu': resultat['niveau_lu'],
               'cote_lu_px': resultat['cote_lu_px'], 'secondes_gpu': round(duree, 1),
               'patches_par_s': round(n / max(duree, 1e-9), 1), 'config_hash': EMPREINTE_CONFIG,
               'horodatage': time.strftime('%Y-%m-%dT%H:%M:%S')})
        journal(f"{nom} : {n} patches, {n / max(duree, 1e-9):.0f} patches/s, "
                f"{(time.time() - DEBUT) / 3600:.2f} h écoulées")
        faites += 1
        if faites % 10 == 0:
            planificateur.trigger().result()
            synchroniser_github(f'extraction {DEPOT_FEATURES.split("/")[-1]} : {len(deja_faites) + faites} lames')
            distantes = {os.path.basename(f) for f in api.list_repo_files(DEPOT_FEATURES, repo_type='dataset')
                         if f.startswith('features/') and f.endswith('.pt')}
            for fichier in os.listdir(FEATURES):
                if fichier.endswith('.pt') and fichier in distantes:
                    os.remove(os.path.join(FEATURES, fichier))
    except Exception as erreur:
        echecs += 1
        noter({'lame': nom, 'echec': f"{type(erreur).__name__}: {erreur}"[:300],
               'horodatage': time.strftime('%Y-%m-%dT%H:%M:%S')})
        journal(f"ECHEC {nom} : {type(erreur).__name__}: {erreur}")
    finally:
        chemin_local = os.path.join(TMP, os.path.basename(cle))
        if os.path.exists(chemin_local):
            os.remove(chemin_local)

journal(f"{faites} lames extraites, {echecs} échecs ; dernier envoi vers {DEPOT_FEATURES}")
planificateur.trigger().result()
planificateur.stop()
journal('terminé')
synchroniser_github(f'extraction {DEPOT_FEATURES.split("/")[-1]} : fin de session, {faites} lames, {echecs} échecs')
