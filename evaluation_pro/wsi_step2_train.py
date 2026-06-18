"""
ETAPE 2 (WSI-Lite Camelyon16) - Entrainement ABMIL + UNI (un seul run / un fold).
Source features : HuggingFace kaczmarj/camelyon16-uni (UNI 1024-d, CC-BY-NC-SA 4.0).

Pipeline :
  1. S'assure que les features sont la (270 train + 129 test ; test_049 absent du release UNI) ;
     re-telecharge si /kaggle/working a ete vide entre deux sessions Kaggle (idempotent).
  2. Split interne stratifie 85/15 des 270 lames train (seed 42) pour l'early stopping.
  3. Entraine ABMIL gated (embed_dim=1024) : BCEWithLogitsLoss + pos_weight (desequilibre 111/159),
     AdamW(1e-4, wd 1e-5), CosineAnnealingLR, early stopping sur l'AUC val.
  4. Evalue le meilleur modele sur le TEST OFFICIEL Camelyon16 (129/130 lames jamais vues ;
     test_049 absent du release UNI) : AUC + IC bootstrap + accuracy/F1/sensibilite/specificite.
     A situer par rapport a l'ABMIL+UNI publie (~0.97-0.977), pas comme un record.
  5. Repere UNE lame tumor de test bien classee a attention concentree (entree de l'Etape 3),
     et sauvegarde checkpoint + predictions + courbe + attention/coords de cette lame.

A lancer sur Kaggle : GPU T4 ON, Internet ON, Secret HF_TOKEN attache. Pas d'input dataset Kaggle.
"""
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.23', 'h5py'], check=True)

import os, glob, time, json, math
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
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
SEED = 42
EMBED_DIM = 1024
HIDDEN_DIM = 256
DROPOUT = 0.25
LR = 1e-4
WEIGHT_DECAY = 1e-5
EPOCHS = 50
PATIENCE = 10
MAX_PATCHES_TRAIN = 10000   # sous-echantillonnage UNIQUEMENT a l'entrainement (memoire)
VAL_FRAC = 0.15
TOPK_FRAC = 0.01            # part de tuiles pour le score de concentration d'attention

REPO = 'kaczmarj/camelyon16-uni'
OUT = '/kaggle/working'
DATA = f'{OUT}/camelyon16_uni'
EMB_DIR = f'{DATA}/embeddings'
COORD_DIR = f'{DATA}/patches/patches'
RUN = f'{OUT}/wsi_step2'
os.makedirs(DATA, exist_ok=True)
os.makedirs(RUN, exist_ok=True)


def set_seed(seed=42):
    import random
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

# --------------------------------------------------------------------------- #
# Authentification + telechargement (train + test + coords) ; idempotent
# --------------------------------------------------------------------------- #
def get_hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        return os.environ.get('HF_TOKEN')


def ensure_data():
    have_train = len(glob.glob(f'{EMB_DIR}/tumor_*.pt')) + len(glob.glob(f'{EMB_DIR}/normal_*.pt'))
    have_test = len(glob.glob(f'{EMB_DIR}/test_*.pt'))
    # le dataset ne fournit les features que pour 129/130 lames test (1 normal sans embedding)
    if have_train >= 270 and have_test >= 129:
        print(f'[data] deja present : train={have_train}, test={have_test} (pas de download)')
        return
    token = get_hf_token()
    assert token, ("HF_TOKEN introuvable. Accepte la licence sur "
                   "https://huggingface.co/datasets/kaczmarj/camelyon16-uni et ajoute HF_TOKEN "
                   "dans Kaggle Add-ons > Secrets.")
    login(token=token)
    print('[auth] HF login OK')
    print('[download] features UNI train+test + coords (idempotent)...')
    for attempt in range(3):
        try:
            snapshot_download(
                repo_id=REPO, repo_type='dataset', local_dir=DATA, token=token,
                allow_patterns=['embeddings/tumor_*.pt', 'embeddings/normal_*.pt',
                                'embeddings/test_*.pt', 'patches/patches/*.h5'],
            )
            break
        except Exception as e:
            print(f'  tentative {attempt+1}/3 echouee : {e}')
            if attempt == 2:
                raise
            time.sleep(8)


ensure_data()

# --------------------------------------------------------------------------- #
# Manifest train + test
# --------------------------------------------------------------------------- #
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
print(f'[manifest] train={len(train_all)} (tumor={int((train_all.label==1).sum())}, '
      f'normal={int((train_all.label==0).sum())}) | test={len(test_df)} '
      f'(tumor={int((test_df.label==1).sum())}, normal={int((test_df.label==0).sum())})')
# Train doit etre complet (270). Pour le test, le dataset peut ne pas fournir toutes les
# features (1 lame normal absente) : on evalue sur les lames disponibles et on signale.
assert len(train_all) == 270, f'train attendu 270, recu {len(train_all)}'
missing_test = sorted(set(CAMELYON16_TEST_LABELS) - set(test_df.slide_id))
if missing_test:
    print(f'[warn] {len(missing_test)} lame(s) test sans features UNI dans le dataset : '
          f'{missing_test} -> evaluation sur {len(test_df)}/130 lames.')
assert len(test_df) >= 125, f'trop peu de lames test disponibles ({len(test_df)})'

# Split interne stratifie (un seul fold), seed 42
tr_ids, va_ids = train_test_split(
    train_all.slide_id.tolist(), test_size=VAL_FRAC, random_state=SEED,
    stratify=train_all.label.tolist())
labels = dict(zip(mdf.slide_id, mdf.label))
n_pos_tr = sum(labels[s] for s in tr_ids)
n_neg_tr = len(tr_ids) - n_pos_tr
print(f'[split] train_fit={len(tr_ids)} (pos={n_pos_tr}/neg={n_neg_tr}) | val={len(va_ids)} '
      f'(pos={sum(labels[s] for s in va_ids)})')

# --------------------------------------------------------------------------- #
# Feature store (cache CPU en float16 : ~8 Go pour 400 lames, charge a la demande)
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

# --------------------------------------------------------------------------- #
# Modele ABMIL gated (identique a mil_model.ABMIL / kaggle_utils.ABMIL)
# --------------------------------------------------------------------------- #
class GatedAttention(nn.Module):
    def __init__(self, embed_dim, hidden_dim, dropout=0.25):
        super().__init__()
        self.attention_V = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.Sigmoid())
        self.attention_w = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gated = self.dropout(self.attention_V(x) * self.attention_U(x))
        scores = self.attention_w(gated)
        return F.softmax(scores, dim=0), gated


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
        slide_emb = torch.sum(attn * h, dim=0)
        logits = self.classifier(slide_emb)
        out = {'logits': logits}
        if return_attention:
            out['attention'] = attn.squeeze(-1)
        return out


model = ABMIL(EMBED_DIM, HIDDEN_DIM, 1, DROPOUT).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f'[model] ABMIL gated | embed_dim={EMBED_DIM} hidden={HIDDEN_DIM} dropout={DROPOUT} '
      f'| params={n_params:,}')

pos_weight = torch.tensor([n_neg_tr / max(n_pos_tr, 1)], device=device)
print(f'[loss] BCEWithLogitsLoss pos_weight={pos_weight.item():.3f}')
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# --------------------------------------------------------------------------- #
# Inference d'une lame
# --------------------------------------------------------------------------- #
@torch.no_grad()
def infer(sid, max_patches=None, return_attention=False):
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
def evaluate(slide_ids):
    probs, ys = [], []
    for sid in slide_ids:                       # AUCUN sous-echantillonnage a l'inference
        p, _ = infer(sid)
        probs.append(p); ys.append(labels[sid])
    auc = roc_auc_score(ys, probs) if len(set(ys)) > 1 else 0.5
    return auc, np.array(ys), np.array(probs)

# --------------------------------------------------------------------------- #
# Entrainement avec early stopping sur l'AUC val
# --------------------------------------------------------------------------- #
print('\n[train] demarrage...')
hist = {'train_loss': [], 'val_loss': [], 'val_auc': []}
best_auc, best_state, best_epoch, patience_ctr = -1.0, None, -1, 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    order = tr_ids.copy(); np.random.shuffle(order)
    run_loss = 0.0
    for sid in order:
        feat = store.get(sid).to(device).float()
        if feat.shape[0] > MAX_PATCHES_TRAIN:
            idx = torch.randperm(feat.shape[0], device=feat.device)[:MAX_PATCHES_TRAIN]
            feat = feat[idx]
        y = torch.tensor([labels[sid]], dtype=torch.float32, device=device)
        optimizer.zero_grad()
        logits = model(feat)['logits'].view(1)
        loss = criterion(logits, y.view(1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        run_loss += loss.item()
    scheduler.step()

    # Validation (toutes les tuiles)
    model.eval()
    v_loss, v_probs, v_ys = 0.0, [], []
    with torch.no_grad():
        for sid in va_ids:
            feat = store.get(sid).to(device).float()
            y = torch.tensor([labels[sid]], dtype=torch.float32, device=device)
            logits = model(feat)['logits'].view(1)
            v_loss += criterion(logits, y.view(1)).item()
            v_probs.append(torch.sigmoid(logits).item()); v_ys.append(labels[sid])
    v_auc = roc_auc_score(v_ys, v_probs) if len(set(v_ys)) > 1 else 0.5
    hist['train_loss'].append(run_loss / len(order))
    hist['val_loss'].append(v_loss / len(va_ids))
    hist['val_auc'].append(v_auc)
    print(f'  epoch {epoch:02d} | train_loss={hist["train_loss"][-1]:.4f} '
          f'| val_loss={hist["val_loss"][-1]:.4f} | val_auc={v_auc:.4f}')

    if v_auc > best_auc:
        best_auc, best_epoch, patience_ctr = v_auc, epoch, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience_ctr += 1
        if patience_ctr >= PATIENCE:
            print(f'  early stopping (pas d amelioration depuis {PATIENCE} epochs)')
            break

print(f'[train] meilleur val_auc={best_auc:.4f} a l epoch {best_epoch}')
model.load_state_dict(best_state)

# --------------------------------------------------------------------------- #
# Evaluation sur le TEST OFFICIEL (130 lames jamais vues)
# --------------------------------------------------------------------------- #
print(f'\n[test] evaluation sur le test officiel Camelyon16 ({len(test_df)}/130 lames ; test_049 absent)...')
test_auc, y_true, y_prob = evaluate(test_df.slide_id.tolist())

# IC bootstrap (1000) sur l'AUC test
rng = np.random.RandomState(SEED)
boot = []
for _ in range(1000):
    idx = rng.randint(0, len(y_true), len(y_true))
    if len(np.unique(y_true[idx])) < 2:
        continue
    boot.append(roc_auc_score(y_true[idx], y_prob[idx]))
ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

y_pred = (y_prob > 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
specificity = tn / (tn + fp) if (tn + fp) else 0.0
metrics = {
    'test_auc': float(test_auc), 'auc_ci95': [float(ci_lo), float(ci_hi)],
    'accuracy': float(accuracy_score(y_true, y_pred)), 'f1': float(f1_score(y_true, y_pred)),
    'sensitivity': float(sensitivity), 'specificity': float(specificity),
    'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    'val_auc_best': float(best_auc), 'best_epoch': int(best_epoch), 'seed': SEED,
    'n_test': int(len(y_true)), 'ref_abmil_uni_published': 0.970,
    'note': 'eval sur 129/130 lames (test_049 absent du release UNI) ; run unique seed 42',
}
print(f'[test] AUC = {test_auc:.4f}  (IC95 {ci_lo:.4f}-{ci_hi:.4f})  | ABMIL+UNI publie ~0.97-0.977 (protocole different)')
print(f'[test] accuracy={metrics["accuracy"]:.4f} F1={metrics["f1"]:.4f} '
      f'sensibilite={sensitivity:.4f} specificite={specificity:.4f} '
      f'(TP={tp} FP={fp} FN={fn} TN={tn})')

# --------------------------------------------------------------------------- #
# Sauvegardes PRIORITAIRES (avant la heatmap, pour ne jamais perdre un run long)
# --------------------------------------------------------------------------- #
ckpt = f'{RUN}/abmil_uni_fold0.pt'
torch.save({'state_dict': best_state,
            'config': {'embed_dim': EMBED_DIM, 'hidden_dim': HIDDEN_DIM,
                       'dropout': DROPOUT, 'n_classes': 1, 'model': 'ABMIL_gated'},
            'val_auc': float(best_auc), 'test_auc': float(test_auc),
            'best_epoch': int(best_epoch), 'seed': SEED}, ckpt)

pred_df = test_df[['slide_id', 'label']].copy()
pred_df['prob'] = y_prob
pred_df['pred'] = y_pred
pred_df.to_csv(f'{RUN}/test_predictions.csv', index=False)

with open(f'{RUN}/metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ep = range(1, len(hist['train_loss']) + 1)
ax[0].plot(ep, hist['train_loss'], label='train loss')
ax[0].plot(ep, hist['val_loss'], label='val loss', linestyle='--')
ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss'); ax[0].set_title('Loss'); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(ep, hist['val_auc'], color='#1976D2', label='val AUC')
ax[1].axvline(best_epoch, color='green', linestyle=':')
ax[1].scatter([best_epoch], [best_auc], color='green', s=90, marker='*', zorder=5)
ax[1].axhline(0.970, color='gray', linestyle=':', alpha=.6)
ax[1].text(1, 0.972, 'ABMIL+UNI publie ~0.97 (protocole different)', fontsize=8, color='gray')
ax[1].set_xlabel('epoch'); ax[1].set_ylabel('AUC'); ax[1].set_title('Validation AUC')
ax[1].legend(loc='lower right'); ax[1].grid(alpha=.3)
plt.suptitle(f'ABMIL + UNI sur Camelyon16 (test AUC={test_auc:.4f})', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{RUN}/learning_curve.png', dpi=200, bbox_inches='tight', facecolor='white')
print(f'[save] checkpoint + predictions + metrics + courbe ecrits dans {RUN}')

# --------------------------------------------------------------------------- #
# Reperage d'une lame tumor de test pour la heatmap Etape 3 (NON bloquant)
# Toutes les lames tumor de test sont evaluees ; on prefere une lame bien classee
# (prob > 0.5) a attention concentree, sinon repli sur la plus probable.
# --------------------------------------------------------------------------- #
print('\n[heatmap] selection d une lame tumor de test (bien classee + attention piquee)...')
cands = []
for sid in test_df[test_df.label == 1].slide_id.tolist():
    prob, att = infer(sid, return_attention=True)
    n = len(att)
    k = max(1, int(math.ceil(TOPK_FRAC * n)))
    top_mass = float(np.sort(att)[::-1][:k].sum())  # concentration (att somme a 1)
    ent = float(-(att * np.log(att + 1e-12)).sum())
    h_norm = ent / math.log(n) if n > 1 else 0.0
    cands.append({'slide_id': sid, 'prob': float(prob), 'correct': bool(prob > 0.5),
                  'n_patches': int(n), 'max_att': float(att.max()),
                  'h_norm': h_norm, 'top1pct_mass': top_mass})

cand_df = pd.DataFrame(cands).sort_values(
    ['correct', 'top1pct_mass', 'prob'], ascending=[False, False, False]).reset_index(drop=True)
cand_df.to_csv(f'{RUN}/heatmap_candidates.csv', index=False)
print('  top 5 candidates (correct / concentration top-1% / proba) :')
print(cand_df.head(5).to_string(index=False))
if not bool(cand_df.iloc[0]['correct']):
    print('  [warn] aucune lame tumor de test classee >0.5 : heatmap illustrative '
          '(lame la plus probable), pas un vrai positif. Verifier l AUC test.')

chosen = cand_df.iloc[0]['slide_id']
chosen_prob, chosen_att = infer(chosen, return_attention=True)
with h5py.File(f'{COORD_DIR}/{chosen}.h5', 'r') as h:
    cds = h['coords'] if 'coords' in h else h[list(h.keys())[0]]
    coords = cds[:]
    patch_size = int(dict(cds.attrs).get('patch_size', 0))
# Garde-fous handoff Etape 3 : grille (N,2) entiere + meme nombre de lignes que
# l attention (ordre natif .pt == ordre .h5, convention d extraction CLAM du dataset).
assert coords.ndim == 2 and coords.shape[1] == 2, f'{chosen}: coords (N,2) attendu, recu {coords.shape}'
assert np.issubdtype(coords.dtype, np.integer), f'{chosen}: coords entieres attendues, recu {coords.dtype}'
assert len(coords) == len(chosen_att), \
    f'desalignement {chosen}: {len(coords)} coords != {len(chosen_att)} attentions'
np.savez(f'{RUN}/heatmap_input_{chosen}.npz', slide_id=chosen, coords=coords,
         attention=chosen_att, prob=chosen_prob, label=1, patch_size=patch_size,
         order_note='row i of coords matches row i of UNI features (kaczmarj/camelyon16-uni CLAM extraction)')
print(f'  lame retenue (Etape 3) : {chosen} | prob={chosen_prob:.4f} | '
      f'n_patches={len(chosen_att)} | patch_size={patch_size}')

print('\n[OK] Etape 2 terminee. Fichiers dans', RUN, ':')
for f in ['abmil_uni_fold0.pt', 'test_predictions.csv', 'metrics.json',
          'learning_curve.png', 'heatmap_candidates.csv', f'heatmap_input_{chosen}.npz']:
    print('   -', f)
print(f'\n=> Etape 3 utilisera : heatmap_input_{chosen}.npz (coords + attention de la lame {chosen}).')
