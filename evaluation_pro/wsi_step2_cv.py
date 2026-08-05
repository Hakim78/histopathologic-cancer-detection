"""
ETAPE 2-bis (WSI-Lite Camelyon16) - Validation croisee 5 plis : ABMIL + UNI.
Source features : HuggingFace kaczmarj/camelyon16-uni (UNI 1024-d, CC-BY-NC-SA 4.0).

But : convertir le run unique en chiffre robuste, comparable a la litterature.
  - StratifiedKFold(5, seed 42) sur les 270 lames train.
  - Chaque pli : entraine ABMIL gated independamment (seed 42+pli), early stopping sur
    l'AUC val AVEC departage par val-loss (l'AUC val sature a 1.0, peu informatif seul).
  - Evalue chaque modele de pli sur le MEME test officiel Camelyon16 (129/130 lames ;
    test_049 absent du release UNI).
  - Chiffre principal : AUC test MOYEN +/- ecart-type sur les 5 plis (variance d'entrainement).
  - Metriques au seuil 0.5 ET a un seuil de Youden choisi sur la validation de chaque pli.
  - Sauvegarde le modele du pli 0 + la lame heatmap (entree Etape 3).

A lancer sur Kaggle : GPU T4 ON, Internet ON, Secret HF_TOKEN attache. ~1 h.
"""
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.23', 'h5py'], check=True)

import os, glob, time, json, math, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from huggingface_hub import snapshot_download, login
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix, roc_curve

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
SEED = 42
N_SPLITS = 5
EMBED_DIM = 1024
HIDDEN_DIM = 256
DROPOUT = 0.25
LR = 1e-4
WEIGHT_DECAY = 1e-5
EPOCHS = 50
PATIENCE = 10
MAX_PATCHES_TRAIN = 10000
TOPK_FRAC = 0.01

REPO = 'kaczmarj/camelyon16-uni'
OUT = '/kaggle/working'
DATA = f'{OUT}/camelyon16_uni'
EMB_DIR = f'{DATA}/embeddings'
COORD_DIR = f'{DATA}/patches/patches'
RUN = f'{OUT}/wsi_step2_cv'
os.makedirs(DATA, exist_ok=True)
os.makedirs(RUN, exist_ok=True)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


set_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':
    print(f'[GPU] {torch.cuda.get_device_name(0)} '
          f'({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} Go)')
else:
    print('[WARN] Pas de GPU : entrainement lent. Active GPU T4 dans Settings.')

# --------------------------------------------------------------------------- #
# Labels test officiels Camelyon16 (49 tumor / 81 normal) ; train derive du nom
# --------------------------------------------------------------------------- #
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


def slide_label(slide_id):
    if slide_id.startswith('tumor'):
        return 1
    if slide_id.startswith('normal'):
        return 0
    return CAMELYON16_TEST_LABELS[slide_id]


def get_hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        return os.environ.get('HF_TOKEN')


def ensure_data():
    have_train = len(glob.glob(f'{EMB_DIR}/tumor_*.pt')) + len(glob.glob(f'{EMB_DIR}/normal_*.pt'))
    have_test = len(glob.glob(f'{EMB_DIR}/test_*.pt'))
    if have_train >= 270 and have_test >= 129:    # 129/130 (test_049 absent du release)
        print(f'[data] deja present : train={have_train}, test={have_test} (pas de download)')
        return
    token = get_hf_token()
    assert token, ("HF_TOKEN introuvable. Accepte la licence kaczmarj/camelyon16-uni et ajoute "
                   "HF_TOKEN dans Kaggle Add-ons > Secrets.")
    login(token=token)
    print('[auth] HF login OK ; [download] features UNI train+test + coords (idempotent)...')
    for attempt in range(3):
        try:
            snapshot_download(
                repo_id=REPO, repo_type='dataset', local_dir=DATA, token=token,
                allow_patterns=['embeddings/tumor_*.pt', 'embeddings/normal_*.pt',
                                'embeddings/test_*.pt', 'patches/patches/*.h5'])
            break
        except Exception as e:
            print(f'  tentative {attempt+1}/3 echouee : {e}')
            if attempt == 2:
                raise
            time.sleep(8)


ensure_data()


def build_manifest():
    rows = []
    for p in sorted(glob.glob(f'{EMB_DIR}/*.pt')):
        sid = os.path.splitext(os.path.basename(p))[0]
        split = 'test' if sid.startswith('test') else 'train'
        rows.append({'slide_id': sid, 'label': slide_label(sid), 'split': split,
                     'embedding_path': p, 'coords_path': f'{COORD_DIR}/{sid}.h5'})
    df = pd.DataFrame(rows)
    assert df['label'].notna().all(), 'label None dans le manifest'
    return df


mdf = build_manifest()
train_all = mdf[mdf.split == 'train'].reset_index(drop=True)
test_df = mdf[mdf.split == 'test'].reset_index(drop=True)
labels = dict(zip(mdf.slide_id, mdf.label))
print(f'[manifest] train={len(train_all)} (tumor={int((train_all.label==1).sum())}, '
      f'normal={int((train_all.label==0).sum())}) | test={len(test_df)} '
      f'(tumor={int((test_df.label==1).sum())}, normal={int((test_df.label==0).sum())})')
assert len(train_all) == 270, f'train attendu 270, recu {len(train_all)}'
missing_test = sorted(set(CAMELYON16_TEST_LABELS) - set(test_df.slide_id))
if missing_test:
    print(f'[warn] {len(missing_test)} lame(s) test sans features UNI : {missing_test} '
          f'-> evaluation sur {len(test_df)}/130 lames.')
assert len(test_df) >= 125, f'trop peu de lames test ({len(test_df)})'
test_ids = test_df.slide_id.tolist()

# --------------------------------------------------------------------------- #
# Feature store (cache CPU float16) + modele ABMIL gated (identique au repo)
# --------------------------------------------------------------------------- #
class FeatureStore:
    def __init__(self, paths):
        self.paths = paths
        self.cache = {}

    def get(self, sid):
        t = self.cache.get(sid)
        if t is None:
            obj = torch.load(self.paths[sid], map_location='cpu', weights_only=True)
            if isinstance(obj, torch.Tensor):
                t = obj
            elif isinstance(obj, dict):
                t = obj.get('features', obj.get('embeddings'))
                if t is None:
                    t = next(v for v in obj.values() if isinstance(v, torch.Tensor) and v.ndim == 2)
            assert t.ndim == 2 and t.shape[1] == EMBED_DIM, f'{sid}: tenseur 2D dim {EMBED_DIM} attendu'
            t = t.half()
            self.cache[sid] = t
        return t


store = FeatureStore(dict(zip(mdf.slide_id, mdf.embedding_path)))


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
    def __init__(self, embed_dim=1024, hidden_dim=256, n_classes=1, dropout=0.25):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.attention = GatedAttention(hidden_dim, hidden_dim // 2, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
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
def infer(model, sid, max_patches=None, return_attention=False):
    model.eval()
    feat = store.get(sid).to(device).float()
    if max_patches and feat.shape[0] > max_patches:
        idx = torch.randperm(feat.shape[0], device=feat.device)[:max_patches]
        feat = feat[idx]
    out = model(feat, return_attention=return_attention)
    prob = torch.sigmoid(out['logits']).item()
    att = out['attention'].detach().cpu().numpy() if return_attention else None
    return prob, att


@torch.no_grad()
def predict(model, ids):
    model.eval()
    probs, ys = [], []
    for sid in ids:                                  # AUCUN sous-echantillonnage a l'inference
        p, _ = infer(model, sid)
        probs.append(p); ys.append(labels[sid])
    return np.array(ys), np.array(probs)


def train_fold(tr_ids, va_ids, fold_seed):
    """Entraine un pli ; selection par AUC val avec departage par val-loss."""
    set_seed(fold_seed)
    model = ABMIL(EMBED_DIM, HIDDEN_DIM, 1, DROPOUT).to(device)
    n_pos = sum(labels[s] for s in tr_ids); n_neg = len(tr_ids) - n_pos
    pos_w = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best = {'auc': -1.0, 'loss': float('inf'), 'state': None, 'epoch': -1,
            'vprob': None, 'vy': None}
    patience = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = tr_ids.copy(); np.random.shuffle(order)
        for sid in order:
            feat = store.get(sid).to(device).float()
            if feat.shape[0] > MAX_PATCHES_TRAIN:
                idx = torch.randperm(feat.shape[0], device=feat.device)[:MAX_PATCHES_TRAIN]
                feat = feat[idx]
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
                vprob.append(torch.sigmoid(logit).item()); vy.append(labels[sid])
        vloss /= len(va_ids)
        vauc = roc_auc_score(vy, vprob) if len(set(vy)) > 1 else 0.5
        # selection : AUC primaire, val-loss en departage (l'AUC sature a 1.0)
        better = (vauc > best['auc'] + 1e-6) or \
                 (abs(vauc - best['auc']) <= 1e-6 and vloss < best['loss'] - 1e-9)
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


def metrics_at(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        'threshold': float(thr),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'sensitivity': float(tp / (tp + fn)) if (tp + fn) else 0.0,
        'specificity': float(tn / (tn + fp)) if (tn + fp) else 0.0,
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }


# --------------------------------------------------------------------------- #
# Validation croisee 5 plis
# --------------------------------------------------------------------------- #
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
y_strat = train_all.label.values
sids = train_all.slide_id.values

fold_rows, roc_data, fold0 = [], [], None
print(f'\n[cv] {N_SPLITS} plis stratifies (seed {SEED}) ; chaque pli evalue sur le test commun ({len(test_ids)} lames)\n')
for fold, (tr_idx, va_idx) in enumerate(skf.split(sids, y_strat)):
    tr_ids = sids[tr_idx].tolist()
    va_ids = sids[va_idx].tolist()
    model, best = train_fold(tr_ids, va_ids, SEED + fold)

    # seuil de Youden sur la validation de CE pli
    if len(set(best['vy'])) > 1:
        fpr_v, tpr_v, thr_v = roc_curve(best['vy'], best['vprob'])
        youden = float(thr_v[int(np.argmax(tpr_v - fpr_v))])
        youden = min(max(youden, 1e-4), 1 - 1e-4)
    else:
        youden = 0.5

    y_true, y_prob = predict(model, test_ids)
    test_auc = roc_auc_score(y_true, y_prob)
    m05 = metrics_at(y_true, y_prob, 0.5)
    mj = metrics_at(y_true, y_prob, youden)
    roc_data.append((fold, y_true.copy(), y_prob.copy(), test_auc))
    fold_rows.append({
        'fold': fold, 'best_epoch': best['epoch'], 'val_auc': round(best['auc'], 4),
        'test_auc': round(test_auc, 4),
        'acc@0.5': round(m05['accuracy'], 4), 'sens@0.5': round(m05['sensitivity'], 4),
        'spec@0.5': round(m05['specificity'], 4), 'f1@0.5': round(m05['f1'], 4),
        'youden_thr': round(youden, 3), 'sens@J': round(mj['sensitivity'], 4),
        'spec@J': round(mj['specificity'], 4),
    })
    print(f'  pli {fold} | ep*={best["epoch"]:2d} val_auc={best["auc"]:.4f} -> '
          f'TEST auc={test_auc:.4f} | acc={m05["accuracy"]:.4f} '
          f'sens={m05["sensitivity"]:.4f} spec={m05["specificity"]:.4f} '
          f'(Youden thr={youden:.3f}: sens={mj["sensitivity"]:.4f} spec={mj["specificity"]:.4f})')

    if fold == 0:
        fold0 = {'model': model, 'y_true': y_true, 'y_prob': y_prob,
                 'test_auc': test_auc, 'val_auc': best['auc'], 'best_epoch': best['epoch'],
                 'state': best['state']}

cv = pd.DataFrame(fold_rows)
cv.to_csv(f'{RUN}/cv_results.csv', index=False)


def ms(col):
    return float(cv[col].mean()), float(cv[col].std(ddof=1))


auc_m, auc_s = ms('test_auc')
acc_m, acc_s = ms('acc@0.5')
sens_m, sens_s = ms('sens@0.5')
spec_m, spec_s = ms('spec@0.5')
sensj_m, sensj_s = ms('sens@J')
specj_m, specj_s = ms('spec@J')

print('\n[cv] ===== RESULTATS 5 PLIS (test officiel commun, ' + f'{len(test_ids)}/130 lames) =====')
print(cv.to_string(index=False))
print(f'\n[cv] AUC test = {auc_m:.4f} +/- {auc_s:.4f}  '
      f'[min {cv.test_auc.min():.4f}, max {cv.test_auc.max():.4f}]')
print(f'[cv] seuil 0.5  : acc {acc_m:.4f}+/-{acc_s:.4f} | sens {sens_m:.4f}+/-{sens_s:.4f} '
      f'| spec {spec_m:.4f}+/-{spec_s:.4f}')
print(f'[cv] seuil Youden(val) : sens {sensj_m:.4f}+/-{sensj_s:.4f} | spec {specj_m:.4f}+/-{specj_s:.4f}')
print('[cv] reference ABMIL+UNI publie ~0.97-0.977 (protocole different ; CIs qui se recouvrent)')

metrics = {
    'protocol': f'{N_SPLITS}-fold StratifiedKFold (seed {SEED}), chaque pli evalue sur le test commun',
    'n_test': len(test_ids), 'missing_test': missing_test,
    'test_auc_mean': auc_m, 'test_auc_std': auc_s,
    'test_auc_min': float(cv.test_auc.min()), 'test_auc_max': float(cv.test_auc.max()),
    'acc05_mean': acc_m, 'acc05_std': acc_s,
    'sens05_mean': sens_m, 'sens05_std': sens_s, 'spec05_mean': spec_m, 'spec05_std': spec_s,
    'sensJ_mean': sensj_m, 'sensJ_std': sensj_s, 'specJ_mean': specj_m, 'specJ_std': specj_s,
    'per_fold': fold_rows, 'seed': SEED,
    'ref_abmil_uni_published': 0.970,
    'note': 'eval sur 129/130 lames (test_049 absent du release UNI) ; AUC seul threshold-free.',
}
with open(f'{RUN}/metrics_cv.json', 'w') as f:
    json.dump(metrics, f, indent=2)

# --------------------------------------------------------------------------- #
# Figure : ROC par pli sur le test + AUC moyen
# --------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(7, 7))
mean_fpr = np.linspace(0, 1, 200)
tprs = []
for fold, yt, yp, a in roc_data:
    fpr, tpr, _ = roc_curve(yt, yp)
    tprs.append(np.interp(mean_fpr, fpr, tpr)); tprs[-1][0] = 0.0
    ax.plot(fpr, tpr, lw=1, alpha=0.5, label=f'pli {fold} (AUC={a:.3f})')
mean_tpr = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
ax.plot(mean_fpr, mean_tpr, color='#1976D2', lw=2.5,
        label=f'moyenne (AUC={auc_m:.3f} +/- {auc_s:.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
ax.set_xlabel('1 - spécificité'); ax.set_ylabel('sensibilité')
ax.set_title(f'ABMIL + UNI sur Camelyon16 - ROC {N_SPLITS} plis (test {len(test_ids)}/130)')
ax.legend(loc='lower right', fontsize=9); ax.grid(alpha=.3); ax.set_aspect('equal')
plt.tight_layout()
plt.savefig(f'{RUN}/cv_roc.png', dpi=200, bbox_inches='tight', facecolor='white')
print(f'\n[save] cv_results.csv, metrics_cv.json, cv_roc.png dans {RUN}')

# --------------------------------------------------------------------------- #
# Modele du pli 0 : checkpoint + lame heatmap (entree Etape 3)
# --------------------------------------------------------------------------- #
torch.save({'state_dict': fold0['state'],
            'config': {'embed_dim': EMBED_DIM, 'hidden_dim': HIDDEN_DIM,
                       'dropout': DROPOUT, 'n_classes': 1, 'model': 'ABMIL_gated', 'fold': 0},
            'fold0_test_auc': float(fold0['test_auc']), 'cv_test_auc_mean': auc_m,
            'cv_test_auc_std': auc_s, 'seed': SEED}, f'{RUN}/abmil_uni_fold0.pt')

m = fold0['model']
print('\n[heatmap] selection d une lame tumor de test (modele du pli 0)...')
cands = []
for sid in test_df[test_df.label == 1].slide_id.tolist():
    prob, att = infer(m, sid, return_attention=True)
    n = len(att); k = max(1, int(math.ceil(TOPK_FRAC * n)))
    cands.append({'slide_id': sid, 'prob': float(prob), 'correct': bool(prob > 0.5),
                  'n_patches': int(n), 'max_att': float(att.max()),
                  'h_norm': float(-(att * np.log(att + 1e-12)).sum() / math.log(n)) if n > 1 else 0.0,
                  'top1pct_mass': float(np.sort(att)[::-1][:k].sum())})
cand_df = pd.DataFrame(cands).sort_values(
    ['correct', 'top1pct_mass', 'prob'], ascending=[False, False, False]).reset_index(drop=True)
cand_df.to_csv(f'{RUN}/heatmap_candidates.csv', index=False)
print('  top 5 candidates (correct / concentration top-1% / proba) :')
print(cand_df.head(5).to_string(index=False))
if not bool(cand_df.iloc[0]['correct']):
    print('  [warn] aucune lame tumor classee >0.5 par le pli 0 : heatmap illustrative.')

chosen = cand_df.iloc[0]['slide_id']
chosen_prob, chosen_att = infer(m, chosen, return_attention=True)
with h5py.File(f'{COORD_DIR}/{chosen}.h5', 'r') as h:
    cds = h['coords'] if 'coords' in h else h[list(h.keys())[0]]
    coords = cds[:]
    patch_size = int(dict(cds.attrs).get('patch_size', 0))
assert coords.ndim == 2 and coords.shape[1] == 2, f'{chosen}: coords (N,2) attendu, recu {coords.shape}'
assert np.issubdtype(coords.dtype, np.integer), f'{chosen}: coords entieres attendues, recu {coords.dtype}'
assert len(coords) == len(chosen_att), f'desalignement {chosen}: {len(coords)} != {len(chosen_att)}'
np.savez(f'{RUN}/heatmap_input_{chosen}.npz', slide_id=chosen, coords=coords, attention=chosen_att,
         prob=chosen_prob, label=1, patch_size=patch_size, fold=0,
         order_note='row i of coords matches row i of UNI features (kaczmarj/camelyon16-uni CLAM extraction)')
print(f'  lame retenue (Etape 3) : {chosen} | prob={chosen_prob:.4f} | '
      f'n_patches={len(chosen_att)} | patch_size={patch_size}')

print('\n[OK] Etape 2-bis (CV) terminee. Fichiers dans', RUN, ':')
for f in ['cv_results.csv', 'metrics_cv.json', 'cv_roc.png', 'abmil_uni_fold0.pt',
          'heatmap_candidates.csv', f'heatmap_input_{chosen}.npz']:
    print('   -', f)
print(f'\n=> Chiffre principal : AUC test = {auc_m:.4f} +/- {auc_s:.4f} sur {N_SPLITS} plis '
      f'({len(test_ids)}/130 lames). Heatmap : {chosen}.')
