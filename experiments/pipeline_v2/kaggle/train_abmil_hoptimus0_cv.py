"""Expérience B, étape 2 : ABMIL sur représentations H-optimus-0, validation croisée 5 plis.

À lancer sur Kaggle après `extract_hoptimus0_camelyon16.py` : GPU T4 (facultatif, le CPU
suffit en 1 à 2 h), Internet ON, secret Kaggle `HF_TOKEN` (lecture du dépôt de features,
écriture sur le dépôt de modèle).

Protocole : copie à l'identique de `evaluation_pro/wsi_step2_cv.py` (le run UNI verrouillé,
AUC test 0,9954 ± 0,0039), seule la dimension d'entrée change (1 536 au lieu de 1 024) :
  - StratifiedKFold(5, shuffle, graine 42) sur les 270 lames d'entraînement, dans le même
    ordre de lames que le run UNI : les plis sont donc les mêmes, la comparaison est appariée ;
  - par pli : ABMIL à attention portée (Ilse et al. 2018), graine 42 + pli, AdamW lr 1e-4,
    weight decay 1e-5, cosinus sur 50 époques, BCE avec pos_weight = négatifs / positifs,
    écrêtage du gradient à 1,0, sac plafonné à 10 000 patches tirés au hasard à l'entraînement,
    sac entier à l'évaluation ; sélection sur l'AUC de validation avec départage par la perte
    de validation, patience 10 ;
  - chaque modèle de pli évalué sur le même test officiel (reference.csv du bucket CAMELYON16,
    129 lames : test_049 en est absente, comme dans le run UNI) ;
  - chiffre principal : AUC test moyenne ± écart-type sur les 5 plis ; métriques au seuil 0,50
    et au seuil de Youden choisi sur la validation du pli ; IC 95 % bootstrap par pli.

Reprise : les résultats et poids de chaque pli terminé sont poussés sur le dépôt de modèle ;
au redémarrage, les plis déjà faits sont rechargés, pas réentraînés.

Sorties (dossier `abmil_hoptimus0<suffixe>/`, poussé sur le dépôt de modèle ; suffixe '' en
128 µm, '-112um' en 112 µm, tiré de DEPOT_FEATURES) :
  abmil_hoptimus0<suffixe>.pt : modèle du pli 0, enveloppe identique à abmil_uni_fold0.pt
                        (state_dict, config, fold0_test_auc, cv_test_auc_mean, cv_test_auc_std,
                        seed), chargeable en strict par `pathos predict --model abmil_hoptimus0` ;
  metrics_cv.json, cv_results.csv, test_probabilities.csv (probabilité de chaque lame test
  pour chaque pli : permet le test apparié contre UNI a posteriori), cv_roc.png.
"""
import subprocess
import sys

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.25', 'boto3', 'scikit-learn'],
               check=True)

import glob      # noqa: E402
import json      # noqa: E402
import os        # noqa: E402
import random    # noqa: E402
import time      # noqa: E402

import boto3     # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch     # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from botocore import UNSIGNED  # noqa: E402
from botocore.config import Config  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download, login, snapshot_download  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# ----------------------------------------------------------------------------- réglages (= wsi_step2_cv.py)
DEPOT_FEATURES = os.environ.get('DEPOT_FEATURES', 'hakim78/camelyon16-hoptimus0')      # ou hakim78/camelyon16-hoptimus0-112um
SUFFIXE = DEPOT_FEATURES.split('hoptimus0')[-1]      # '' (128 µm) ou '-112um' : sépare dépôts, dossiers et poids
DEPOT_MODELE = os.environ.get('DEPOT_MODELE', 'hakim78/pathos-abmil-hoptimus0' + SUFFIXE)
PRIVE = True
SEED = 42
N_SPLITS = 5
EMBED_DIM = 1536
HIDDEN_DIM = 256
DROPOUT = 0.25
LR = 1e-4
WEIGHT_DECAY = 1e-5
EPOCHS = 50
PATIENCE = 10
MAX_PATCHES_TRAIN = 10000
TIRAGES_BOOTSTRAP = 1000
UNI_PAR_PLI = [0.9959, 0.9964, 0.9962, 0.9995, 0.9890]     # evaluation_pro/wsi_step2_cv/metrics_cv.json
UNI_MOYENNE, UNI_ECART_TYPE = 0.9954, 0.0039

OUT = '/kaggle/working'
DATA = f'{OUT}/camelyon16_hoptimus0{SUFFIXE}'
RUN = f'{OUT}/abmil_hoptimus0{SUFFIXE}'
POIDS = f'abmil_hoptimus0{SUFFIXE}.pt'
os.makedirs(RUN, exist_ok=True)


def journal(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


set_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ----------------------------------------------------------------------------- Hugging Face
try:
    from kaggle_secrets import UserSecretsClient
    TOKEN = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    TOKEN = os.environ.get('HF_TOKEN')
assert TOKEN, "HF_TOKEN introuvable : Add-ons > Secrets > HF_TOKEN."
login(token=TOKEN, add_to_git_credential=False)
api = HfApi()
api.create_repo(DEPOT_MODELE, repo_type='model', private=PRIVE, exist_ok=True)

journal(f"téléchargement des features depuis {DEPOT_FEATURES}")
snapshot_download(repo_id=DEPOT_FEATURES, repo_type='dataset', local_dir=DATA,
                  allow_patterns=['features/*.pt', 'features/manifest.jsonl'], token=TOKEN)
chemins = {os.path.basename(p)[:-3]: p for p in sorted(glob.glob(f'{DATA}/features/*.pt'))}

# ----------------------------------------------------------------------------- étiquettes
s3 = boto3.client('s3', region_name='eu-west-1', config=Config(signature_version=UNSIGNED))
reference = s3.get_object(Bucket='camelyon-dataset', Key='CAMELYON16/evaluation/reference.csv')['Body'].read().decode()
ref = pd.read_csv(__import__('io').StringIO(reference))
ref['slide_id'] = ref['image'].str.replace('.tif', '', regex=False)
labels = {r.slide_id: int(r['type'] == 'tumor') for _, r in ref.iterrows()}
train_ids = sorted(s for s in labels if s.startswith(('normal_', 'tumor_')))
test_ids = sorted(s for s in labels if s.startswith('test_'))
manquantes = [s for s in train_ids + test_ids if s not in chemins]
journal(f"reference.csv : {len(train_ids)} lames train, {len(test_ids)} lames test ; "
        f"{len(chemins)} fichiers de features ; manquantes : {len(manquantes)}")
if manquantes:
    journal('extraction incomplète, lames manquantes : ' + ', '.join(manquantes[:20]) + (' …' if len(manquantes) > 20 else ''))
    sys.exit(1)
assert len(train_ids) == 270 and len(test_ids) == 129, (len(train_ids), len(test_ids))
# wsi_step2_cv.py (UNI) tirait l'étiquette du nom de fichier : les deux sources doivent concorder
# pour que les plis, et donc la comparaison pli à pli, soient les mêmes
discordantes = [s for s in train_ids if labels[s] != int(s.startswith('tumor_'))]
assert not discordantes, f'reference.csv et noms de fichiers en désaccord : {discordantes[:10]}'

# ----------------------------------------------------------------------------- features + modèle (= step 2)
config_hashes = set()
echelles_um = set()


class FeatureStore:
    def __init__(self, paths):
        self.paths, self.cache = paths, {}

    def get(self, sid):
        t = self.cache.get(sid)
        if t is None:
            obj = torch.load(self.paths[sid], map_location='cpu', weights_only=True)
            config_hashes.add(obj.get('config_hash'))
            echelles_um.add((obj.get('config') or {}).get('patch_um'))
            # une seule extraction par run : sinon deux échelles se mélangent sans erreur
            assert len(config_hashes) == 1 and len(echelles_um) == 1, \
                f'{sid}: extractions mélangées, config_hash {sorted(map(str, config_hashes))}, patch_um {sorted(map(str, echelles_um))}'
            t = obj['features']
            assert t.ndim == 2 and t.shape[1] == EMBED_DIM, f'{sid}: tenseur (N, {EMBED_DIM}) attendu, {tuple(t.shape)}'
            self.cache[sid] = t.half()
            t = self.cache[sid]
        return t


store = FeatureStore(chemins)


class GatedAttention(nn.Module):
    def __init__(self, embed_dim, hidden_dim, dropout=0.25):
        super().__init__()
        self.attention_V = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.Sigmoid())
        self.attention_w = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gated = self.dropout(self.attention_V(x) * self.attention_U(x))
        return F.softmax(self.attention_w(gated), dim=0), gated


class ABMIL(nn.Module):
    def __init__(self, embed_dim=1536, hidden_dim=256, n_classes=1, dropout=0.25):
        super().__init__()
        self.feature_extractor = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.attention = GatedAttention(hidden_dim, hidden_dim // 2, dropout)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
                                        nn.Linear(hidden_dim // 2, n_classes))

    def forward(self, bag, return_attention=False):
        h = self.feature_extractor(bag)
        attn, _ = self.attention(h)
        logits = self.classifier(torch.sum(attn * h, dim=0))
        out = {'logits': logits}
        if return_attention:
            out['attention'] = attn.squeeze(-1)
        return out


@torch.no_grad()
def infer(model, sid):
    model.eval()
    feat = store.get(sid).to(device).float()
    return torch.sigmoid(model(feat)['logits'].view(1)).item()


def train_fold(tr_ids, va_ids, fold_seed):
    set_seed(fold_seed)
    model = ABMIL(EMBED_DIM, HIDDEN_DIM, 1, DROPOUT).to(device)
    n_pos = sum(labels[s] for s in tr_ids)
    n_neg = len(tr_ids) - n_pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / max(n_pos, 1)], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best = {'auc': -1.0, 'loss': float('inf'), 'state': None, 'epoch': -1, 'vprob': None, 'vy': None}
    patience = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = tr_ids.copy()
        np.random.shuffle(order)
        for sid in order:
            feat = store.get(sid).to(device).float()
            if feat.shape[0] > MAX_PATCHES_TRAIN:
                feat = feat[torch.randperm(feat.shape[0], device=feat.device)[:MAX_PATCHES_TRAIN]]
            y = torch.tensor([labels[sid]], dtype=torch.float32, device=device)
            opt.zero_grad()
            loss = crit(model(feat)['logits'].view(1), y.view(1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()

        model.eval()
        vloss, vprob, vy = 0.0, [], []
        with torch.no_grad():
            for sid in va_ids:
                feat = store.get(sid).to(device).float()
                y = torch.tensor([labels[sid]], dtype=torch.float32, device=device)
                logit = model(feat)['logits'].view(1)
                vloss += crit(logit, y.view(1)).item()
                vprob.append(torch.sigmoid(logit).item())
                vy.append(labels[sid])
        vloss /= len(va_ids)
        vauc = roc_auc_score(vy, vprob) if len(set(vy)) > 1 else float('nan')
        better = (vauc > best['auc'] + 1e-6) or (abs(vauc - best['auc']) <= 1e-6 and vloss < best['loss'] - 1e-9)
        if better:
            best.update(auc=vauc, loss=vloss, epoch=epoch, vprob=list(vprob), vy=list(vy),
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    model.load_state_dict(best['state'])
    return model, best


def auc_bootstrap(y, p, tirages=TIRAGES_BOOTSTRAP, graine=0):
    aleatoire = np.random.default_rng(graine)
    y, p = np.asarray(y), np.asarray(p)
    valeurs = []
    for _ in range(tirages):
        idx = aleatoire.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            valeurs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(valeurs, 2.5)), float(np.percentile(valeurs, 97.5))


# ----------------------------------------------------------------------------- reprise : plis déjà faits
def pli_deja_fait(fold):
    try:
        chemin_json = hf_hub_download(DEPOT_MODELE, f'plis/fold{fold}.json', token=TOKEN)
        chemin_pt = hf_hub_download(DEPOT_MODELE, f'plis/fold{fold}.pt', token=TOKEN)
    except Exception:
        return None
    with open(chemin_json, encoding='utf-8') as flux:
        resultat = json.load(flux)
    state = torch.load(chemin_pt, map_location='cpu', weights_only=True)
    return resultat, state


# ----------------------------------------------------------------------------- validation croisée
y_strat = np.array([labels[s] for s in train_ids])
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
y_test = np.array([labels[s] for s in test_ids])
fold_rows, roc_data, probas_test, fold0 = [], [], {}, None
os.makedirs(f'{RUN}/plis', exist_ok=True)
journal(f'{N_SPLITS} plis stratifiés (graine {SEED}), chaque pli évalué sur les {len(test_ids)} lames test')

for fold, (tr_idx, va_idx) in enumerate(skf.split(train_ids, y_strat)):
    tr_ids = [train_ids[i] for i in tr_idx]
    va_ids = [train_ids[i] for i in va_idx]
    repris = pli_deja_fait(fold)
    if repris:
        ligne, state = repris
        model = ABMIL(EMBED_DIM, HIDDEN_DIM, 1, DROPOUT).to(device)
        model.load_state_dict(state)
        y_prob = np.array([infer(model, s) for s in test_ids])
        journal(f"pli {fold} repris depuis {DEPOT_MODELE} (AUC test {ligne['test_auc']})")
        best = {'epoch': ligne['best_epoch'], 'auc': ligne['val_auc'], 'state': state}
    else:
        t0 = time.time()
        model, best = train_fold(tr_ids, va_ids, SEED + fold)
        y_prob = np.array([infer(model, s) for s in test_ids])
        test_auc = roc_auc_score(y_test, y_prob)
        bas, haut = auc_bootstrap(y_test, y_prob)
        youden_thr = 0.5
        if len(set(best['vy'])) > 1:
            fpr_v, tpr_v, thr_v = roc_curve(best['vy'], best['vprob'])
            youden_thr = float(thr_v[np.argmax(tpr_v - fpr_v)])
        pred05, predJ = (y_prob >= 0.5).astype(int), (y_prob >= youden_thr).astype(int)
        ligne = {
            'fold': fold, 'best_epoch': best['epoch'], 'val_auc': round(float(best['auc']), 4),
            'test_auc': round(float(test_auc), 4), 'test_auc_ic95': [round(bas, 4), round(haut, 4)],
            'acc@0.5': round(float((pred05 == y_test).mean()), 4),
            'sens@0.5': round(float(pred05[y_test == 1].mean()), 4),
            'spec@0.5': round(float(1 - pred05[y_test == 0].mean()), 4),
            'youden_thr': round(youden_thr, 4),
            'sens@J': round(float(predJ[y_test == 1].mean()), 4),
            'spec@J': round(float(1 - predJ[y_test == 0].mean()), 4),
            'minutes': round((time.time() - t0) / 60, 1), 'uni_test_auc': UNI_PAR_PLI[fold],
        }
        torch.save(best['state'], f'{RUN}/plis/fold{fold}.pt')
        with open(f'{RUN}/plis/fold{fold}.json', 'w', encoding='utf-8') as flux:
            json.dump(ligne, flux, indent=1)
        api.upload_folder(folder_path=f'{RUN}/plis', path_in_repo='plis', repo_id=DEPOT_MODELE, repo_type='model',
                          allow_patterns=[f'fold{fold}.*'], commit_message=f'pli {fold}', token=TOKEN)
        journal(f"pli {fold} | ep*={best['epoch']:2d} val_auc={best['auc']:.4f} -> test AUC {test_auc:.4f} "
                f"[{bas:.4f} ; {haut:.4f}] (UNI même pli : {UNI_PAR_PLI[fold]:.4f}) en {ligne['minutes']} min")
    fold_rows.append(ligne)
    probas_test[f'fold{fold}'] = y_prob
    roc_data.append((fold, y_prob.copy(), ligne['test_auc']))
    if fold == 0:
        fold0 = {'state': best['state'], 'test_auc': ligne['test_auc']}

# ----------------------------------------------------------------------------- bilan
cv = pd.DataFrame(fold_rows)
cv.to_csv(f'{RUN}/cv_results.csv', index=False)
pd.DataFrame({'slide_id': test_ids, 'label': y_test, **probas_test}).to_csv(f'{RUN}/test_probabilities.csv', index=False)
# ddof=1 comme wsi_step2_cv.py (UNI 0,9954 ± 0,0039) : sinon les deux « ± » ne sont pas comparables
auc_m, auc_s = float(cv['test_auc'].mean()), float(cv['test_auc'].std(ddof=1))
difference = cv['test_auc'].values - np.array(UNI_PAR_PLI)
PATCH_UM = next(iter(echelles_um))
metrics = {
    'protocol': f'{N_SPLITS}-fold StratifiedKFold (seed {SEED}), chaque pli évalué sur le test commun ; '
                f'identique à wsi_step2_cv.py, encodeur H-optimus-0 (1536-d, patches {PATCH_UM:g} µm)',
    'patch_um': PATCH_UM, 'features_repo': DEPOT_FEATURES,
    'encoder': 'bioptimus/H-optimus-0', 'extraction_config_hash': sorted(h for h in config_hashes if h),
    'n_train': len(train_ids), 'n_test': len(test_ids), 'missing_test': ['test_049'],
    'test_auc_mean': auc_m, 'test_auc_std': auc_s,
    'test_auc_min': float(cv['test_auc'].min()), 'test_auc_max': float(cv['test_auc'].max()),
    **{f"{c}_mean": float(cv[c].mean()) for c in ('acc@0.5', 'sens@0.5', 'spec@0.5', 'sens@J', 'spec@J')},
    **{f"{c}_std": float(cv[c].std(ddof=1)) for c in ('acc@0.5', 'sens@0.5', 'spec@0.5', 'sens@J', 'spec@J')},
    'uni_reference': {'test_auc_mean': UNI_MOYENNE, 'test_auc_std': UNI_ECART_TYPE, 'per_fold': UNI_PAR_PLI},
    'difference_vs_uni_per_fold': [round(float(d), 4) for d in difference],
    'difference_vs_uni_mean': round(float(difference.mean()), 4),
    'per_fold': fold_rows, 'seed': SEED,
}
with open(f'{RUN}/metrics_cv.json', 'w', encoding='utf-8') as flux:
    json.dump(metrics, flux, indent=1)

fig, ax = plt.subplots(figsize=(5, 5))
for fold, yp, a in roc_data:
    fpr, tpr, _ = roc_curve(y_test, yp)
    ax.plot(fpr, tpr, lw=1, alpha=0.6, label=f'pli {fold} (AUC={a:.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=0.5)
ax.set_xlabel('1 - spécificité')
ax.set_ylabel('sensibilité')
ax.set_title(f'ABMIL + H-optimus-0, test CAMELYON16 (n={len(test_ids)})\nAUC {auc_m:.4f} ± {auc_s:.4f}')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f'{RUN}/cv_roc.png', dpi=150)

torch.save({'state_dict': fold0['state'],
            'config': {'embed_dim': EMBED_DIM, 'hidden_dim': HIDDEN_DIM, 'dropout': DROPOUT, 'n_classes': 1,
                       'model': 'ABMIL_gated', 'fold': 0, 'encoder': 'bioptimus/H-optimus-0',
                       'patch_um': PATCH_UM, 'input_px': 224,
                       'extraction_config_hash': metrics['extraction_config_hash']},
            'fold0_test_auc': float(fold0['test_auc']), 'cv_test_auc_mean': auc_m, 'cv_test_auc_std': auc_s,
            'seed': SEED}, f'{RUN}/{POIDS}')

api.upload_folder(folder_path=RUN, path_in_repo='.', repo_id=DEPOT_MODELE, repo_type='model',
                  commit_message='validation croisée terminée', token=TOKEN)
journal(f"AUC test H-optimus-0 : {auc_m:.4f} ± {auc_s:.4f} (UNI : {UNI_MOYENNE:.4f} ± {UNI_ECART_TYPE:.4f}) ; "
        f"différence par pli : {[round(float(d), 4) for d in difference]}")
journal(f"fichiers poussés sur {DEPOT_MODELE} : {POIDS}, metrics_cv.json, cv_results.csv, "
        f"test_probabilities.csv, cv_roc.png, plis/")
