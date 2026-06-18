"""
ETAPE 1 (WSI-Lite Camelyon16) - Preparation des donnees : features UNI + coords.
Source : HuggingFace kaczmarj/camelyon16-uni (licence CC-BY-NC-SA 4.0, academique, attribution).

PREREQUIS (dataset GATED) :
  1. Avec ton compte HF, accepter la licence sur
     https://huggingface.co/datasets/kaczmarj/camelyon16-uni  (bouton "Agree and access").
  2. Sur Kaggle : Add-ons > Secrets > ajouter HF_TOKEN (un token HF avec acces read).
     (Le script lit le secret Kaggle, sinon la variable d'environnement HF_TOKEN.)

Telecharge SEULEMENT les 270 lames d'entrainement (embeddings ~6-9 Go) + TOUTES les coords
(petites), construit labels + manifest, et verifie l'alignement features<->coords.
AUCUN entrainement ici. A lancer sur Kaggle (Internet ON). Pas besoin de GPU.
"""
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.23', 'h5py'], check=True)

import os, glob, time, shutil
import pandas as pd
import torch
import h5py
from huggingface_hub import snapshot_download, login

REPO = 'kaczmarj/camelyon16-uni'
OUT = '/kaggle/working'
DATA = f'{OUT}/camelyon16_uni'
EMB_DIR = f'{DATA}/embeddings'
COORD_DIR = f'{DATA}/patches/patches'
os.makedirs(DATA, exist_ok=True)

# ---- Authentification HF (dataset gated) ----
def get_hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        return os.environ.get('HF_TOKEN')

HF_TOKEN = get_hf_token()
assert HF_TOKEN, ("HF_TOKEN introuvable. Dataset GATED : (1) accepte la licence sur "
                  "https://huggingface.co/datasets/kaczmarj/camelyon16-uni avec ton compte, "
                  "(2) ajoute HF_TOKEN dans Kaggle Add-ons > Secrets (ou variable d'env HF_TOKEN).")
login(token=HF_TOKEN)
print('[auth] HF login OK')

# ---- Labels TEST officiels (49 tumor / 81 normal) ; train derive du nom de fichier ----
CAMELYON16_TEST_LABELS = {
    'test_001': 1, 'test_002': 1, 'test_003': 0, 'test_004': 1, 'test_005': 0,
    'test_006': 0, 'test_007': 0, 'test_008': 1, 'test_009': 0, 'test_010': 1,
    'test_011': 1, 'test_012': 0, 'test_013': 1, 'test_014': 0, 'test_015': 0,
    'test_016': 1, 'test_017': 0, 'test_018': 0, 'test_019': 0, 'test_020': 0,
    'test_021': 1, 'test_022': 0, 'test_023': 0, 'test_024': 0, 'test_025': 0,
    'test_026': 1, 'test_027': 1, 'test_028': 0, 'test_029': 1, 'test_030': 1,
    'test_031': 0, 'test_032': 0, 'test_033': 1, 'test_034': 0, 'test_035': 0,
    'test_036': 0, 'test_037': 0, 'test_038': 1, 'test_039': 0, 'test_040': 1,
    'test_041': 0, 'test_042': 0, 'test_043': 0, 'test_044': 0, 'test_045': 0,
    'test_046': 1, 'test_047': 0, 'test_048': 1, 'test_049': 0, 'test_050': 0,
    'test_051': 1, 'test_052': 1, 'test_053': 0, 'test_054': 0, 'test_055': 0,
    'test_056': 0, 'test_057': 0, 'test_058': 0, 'test_059': 0, 'test_060': 0,
    'test_061': 1, 'test_062': 0, 'test_063': 0, 'test_064': 1, 'test_065': 1,
    'test_066': 1, 'test_067': 0, 'test_068': 1, 'test_069': 1, 'test_070': 0,
    'test_071': 1, 'test_072': 0, 'test_073': 1, 'test_074': 1, 'test_075': 1,
    'test_076': 0, 'test_077': 0, 'test_078': 0, 'test_079': 1, 'test_080': 0,
    'test_081': 0, 'test_082': 1, 'test_083': 0, 'test_084': 1, 'test_085': 0,
    'test_086': 0, 'test_087': 0, 'test_088': 0, 'test_089': 0, 'test_090': 1,
    'test_091': 0, 'test_092': 1, 'test_093': 0, 'test_094': 1, 'test_095': 0,
    'test_096': 0, 'test_097': 1, 'test_098': 0, 'test_099': 1, 'test_100': 0,
    'test_101': 0, 'test_102': 1, 'test_103': 0, 'test_104': 1, 'test_105': 1,
    'test_106': 0, 'test_107': 0, 'test_108': 1, 'test_109': 0, 'test_110': 1,
    'test_111': 0, 'test_112': 0, 'test_113': 1, 'test_114': 1, 'test_115': 0,
    'test_116': 1, 'test_117': 1, 'test_118': 0, 'test_119': 0, 'test_120': 0,
    'test_121': 1, 'test_122': 1, 'test_123': 0, 'test_124': 0, 'test_125': 0,
    'test_126': 0, 'test_127': 0, 'test_128': 0, 'test_129': 0, 'test_130': 0,
}

def train_label(slide_id):
    # Convention Camelyon16 train : le nom de fichier porte la classe.
    return 1 if slide_id.startswith('tumor') else 0

# ---- Telechargement selectif (avec retry) : embeddings train (270) + toutes les coords ----
print('\n[download] features UNI train + coords depuis', REPO, '(~6-9 Go, ~5-20 min selon bande passante)...')
for attempt in range(3):
    try:
        snapshot_download(
            repo_id=REPO, repo_type='dataset', local_dir=DATA, token=HF_TOKEN,
            allow_patterns=['embeddings/tumor_*.pt', 'embeddings/normal_*.pt', 'patches/patches/*.h5'],
        )
        break
    except Exception as e:
        print(f'  tentative {attempt+1}/3 echouee : {e}')
        if attempt == 2:
            raise
        time.sleep(8)

emb_files = sorted(glob.glob(f'{EMB_DIR}/*.pt'))
assert len(emb_files) > 0, ("Aucun embedding telecharge. Dataset gated : verifie que la licence est "
                            "acceptee sur la page HF avec le compte du HF_TOKEN, et que HF_TOKEN est valide.")
train_ids = [os.path.splitext(os.path.basename(p))[0] for p in emb_files]

# ---- Labels (train derives des fichiers reels + test depuis la reference) ----
labels_df = pd.DataFrame(
    [{'slide_id': s, 'label': train_label(s), 'split': 'train'} for s in train_ids] +
    [{'slide_id': s, 'label': l, 'split': 'test'} for s, l in CAMELYON16_TEST_LABELS.items()]
)
labels_df.to_csv(f'{OUT}/camelyon16_labels.csv', index=False)

# ---- Manifest ----
rows, total = [], 0
for p, sid in zip(emb_files, train_ids):
    coord = f'{COORD_DIR}/{sid}.h5'
    sz = os.path.getsize(p); total += sz
    rows.append({'slide_id': sid, 'label': train_label(sid), 'split': 'train',
                 'embedding_path': p, 'coords_path': coord, 'coords_exists': os.path.exists(coord),
                 'size_mb': round(sz / 1e6, 2)})
mdf = pd.DataFrame(rows)
mdf.to_csv(f'{OUT}/feature_manifest.csv', index=False)

# ---- Comptes + controles ----
n_tumor = int((mdf['label'] == 1).sum()); n_normal = int((mdf['label'] == 0).sum())
print(f'\n[manifest] lames train telechargees = {len(mdf)} | tumor(1)={n_tumor} | normal(0)={n_normal}')
print(f'[manifest] taille embeddings train = {total/1e9:.2f} Go')
du = shutil.disk_usage(OUT)
print(f'[disk] /kaggle/working : libre {du.free/1e9:.1f} Go / total {du.total/1e9:.1f} Go')
assert mdf['label'].notna().all(), 'labels None dans le manifest'
missing_coords = mdf.loc[~mdf['coords_exists'], 'slide_id'].tolist()
print(f'[manifest] coords manquantes : {len(missing_coords)}' + (f' -> {missing_coords[:5]}' if missing_coords else ''))
if len(mdf) != 270:
    print(f'[warn] {len(mdf)} lames train (attendu 270 pour Camelyon16) : a verifier avant entrainement.')

# ---- Verification alignement features <-> coords (2 lames) ----
def coords_dataset(h):
    return h['coords'] if 'coords' in h else h[list(h.keys())[0]]

print('\n=== Verification alignement features <-> coords ===')
checks = [s for s in ['tumor_001', 'normal_001'] if s in set(mdf.slide_id)]
for sid in checks:
    obj = torch.load(f'{EMB_DIR}/{sid}.pt', map_location='cpu', weights_only=True)
    feat = obj if isinstance(obj, torch.Tensor) else obj.get('features', obj.get('embeddings'))
    assert isinstance(feat, torch.Tensor) and feat.ndim == 2, f'{sid}: tenseur features 2D attendu'
    n_pt, dim = feat.shape
    with h5py.File(f'{COORD_DIR}/{sid}.h5', 'r') as h:
        cds = coords_dataset(h)
        n_co, cshape, cdtype = cds.shape[0], tuple(cds.shape), cds.dtype
        psize = dict(cds.attrs).get('patch_size', 'NA')
        h5keys = list(h.keys())
    assert dim == 1024, f'{sid}: n_features={dim} != 1024 (UNI attendu)'
    assert n_pt == n_co, f'DESALIGNEMENT {sid}: {n_pt} (.pt) != {n_co} (.h5)'
    print(f'  {sid}: .pt ({n_pt}, {dim}) | .h5 keys={h5keys} coords{cshape} dtype={cdtype} '
          f'patch_size={psize} | ALIGNE=True')

print('\n[OK] Etape 1 terminee. Fichiers : camelyon16_labels.csv, feature_manifest.csv. Alignement verifie.')
