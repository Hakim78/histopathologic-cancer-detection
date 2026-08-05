"""
Regeneration des figures d'explicabilite AVEC LES POIDS v2 (test verrouille).

A executer sur Kaggle (GPU + dataset histopathologic-cancer-detection attache).
Colle ce fichier dans une cellule, ou :  !python regen_v2_kaggle.py

Pourquoi ce script existe
-------------------------
Les figures Grad-CAM et t-SNE du depot proviennent du run v1 (janvier, split 80/20,
AUC de validation 0.9983). Le memoire documente le modele v2 (split 70/15/15, test
verrouille, AUC 0.9979). Ce script refait ces figures avec les poids v2, telecharges
depuis hakim78/Cancer_pathos, et sur le TEST VERROUILLE uniquement.

Produit (300 dpi) dans figures_v2/ :
  gradcam/01_gradcam_comparison.png       cancer vs sain
  gradcam/02_gradcam_with_center.png      superposition region 32x32
  gradcam/03_center_attention_analysis.png  ratio centre/peripherie
  gradcam/04_counterfactual_large.png     contrefactuel sur >=200 patches
  gradcam/05_gradcam_errors.png           faux positifs / faux negatifs
  gradcam/06_gradcam_faiss_cases.png      3 cas : cancer sur, sain sur, ambigu 0.5
  embeddings/01_tsne_2d.png               projection t-SNE
  uncertainty/04_triage_curve.png         tri par incertitude (MC Dropout)

Et un JSON de tracabilite : results/explainability_v2.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

# ----------------------------------------------------------------- parametres
SEED = 42
IMG_SIZE = 96
BATCH_SIZE = 64
NUM_WORKERS = 2
DROPOUT = 0.3

N_COUNTERFACTUAL = 250      # >= 200 demande
MASK_TOP_PCT = 20           # % des pixels de plus forte attention masques
DROP_THRESHOLDS = (0.10, 0.50)
N_MCDROPOUT = 20000         # patches du test pour l'analyse MC Dropout complete
                            # (20 000 -> ~300 erreurs : estimation stable du tri.
                            #  2 000 ne donnait que ~30 erreurs, trop bruite pour
                            #  etre cite dans un memoire.)
MC_PASSES = 30
N_TSNE = 5000

# FAISS (protocole identique a faiss_similarity.py:63-65)
N_BASE_PER_CLASS = 10000    # base d'index = 20 000 patches du TRAIN
N_QUERY_PER_CLASS = 500     # requetes    = 1 000 patches du TEST VERROUILLE
K_FAISS = 5

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DATA = '/kaggle/input/histopathologic-cancer-detection'
if not os.path.isdir(DATA):
    DATA = '/kaggle/input/competitions/histopathologic-cancer-detection'
TRAIN_DIR = os.path.join(DATA, 'train')
LABELS = os.path.join(DATA, 'train_labels.csv')

# Le script tourne aussi bien en .py qu'colle dans une cellule de notebook,
# ou __file__ n'existe pas.
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()


def find_files(basename, roots=('/kaggle/input', '/kaggle/working', _HERE, '.'),
               max_depth=6):
    """Cherche recursivement un fichier par nom. Evite de dependre du point de
    montage exact du dataset Kaggle, qui varie selon la façon dont il a ete cree."""
    import glob
    hits = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for d in range(1, max_depth + 1):
            hits += glob.glob(os.path.join(root, *(['*'] * d), basename))
        hits += glob.glob(os.path.join(root, basename))
    seen, uniq = set(), []
    for h in hits:
        r = os.path.normpath(h)
        if r not in seen:
            seen.add(r); uniq.append(r)
    return uniq

OUT = '/kaggle/working'
FIG = os.path.join(OUT, 'figures_v2')
RES = os.path.join(OUT, 'evaluation_pro', 'results')
for d in ('gradcam', 'embeddings', 'uncertainty', 'similarity'):
    os.makedirs(os.path.join(FIG, d), exist_ok=True)
os.makedirs(RES, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(SEED); np.random.seed(SEED)

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'font.size': 11, 'axes.titlesize': 13,
    'axes.titleweight': 'bold', 'axes.grid': True, 'grid.alpha': 0.3,
    'axes.facecolor': 'white', 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})
BLUE, RED, GREEN, ORANGE = '#4C72B0', '#C44E52', '#55A868', '#DD8452'

print(f'[env] device={DEVICE} | data={DATA}')

# ------------------------------------------------------------------ le modele
class ResidualHead(nn.Module):
    def __init__(self, in_features, hidden_dim=256, dropout=DROPOUT):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim); self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim); self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 1); self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU(); self.shortcut = nn.Linear(in_features, hidden_dim)

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.dropout(self.gelu(self.bn1(self.fc1(x))))
        out = self.bn2(self.fc2(out)); out = out + identity
        out = self.dropout(self.gelu(out))
        return self.fc_out(out)


class CancerClassifier(nn.Module):
    def __init__(self, model_name='convnext_tiny', pretrained=False, dropout=DROPOUT):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained,
                                          num_classes=0, drop_rate=dropout)
        self.head = ResidualHead(self.backbone.num_features, 256, dropout)

    def forward(self, x):
        return self.head(self.backbone(x))


def load_v2_model():
    """Charge les poids v2 (state_dict NU, cf. build_notebook.py:392).

    Priorite au fichier local s'il est present, sinon telechargement HuggingFace.
    Verifie : le final_model.pth de la sortie Kaggle et le
    final_model_v2_locked.pth de hakim78/Cancer_pathos sont identiques au bit pres
    (meme SHA256 b08447ab..., 198 tenseurs, memes CRC32).
    """
    cand = find_files('final_model.pth') + find_files('final_model_v2_locked.pth')
    path = cand[0] if cand else None
    if path is None:
        print('[poids] aucun .pth local -> telechargement HuggingFace '
              '(necessite Internet active dans le notebook)')
        from huggingface_hub import hf_hub_download
        path = hf_hub_download('hakim78/Cancer_pathos', 'models/final_model_v2_locked.pth')
    print(f'[poids] {path}')
    obj = torch.load(path, map_location='cpu', weights_only=False)
    state = obj.get('model_state_dict', obj) if isinstance(obj, dict) else obj
    model = CancerClassifier(pretrained=False).to(DEVICE)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f'  ATTENTION  manquants={len(missing)} inattendus={len(unexpected)}')
        if missing:
            print('   ex. manquants :', missing[:5])
    else:
        print('  state_dict charge sans ecart.')
    model.eval()
    return model


# ------------------------------------------------------------------- donnees
def val_transform():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


class PCam(Dataset):
    def __init__(self, df, root, tf):
        self.df = df.reset_index(drop=True); self.root = root; self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = np.array(Image.open(os.path.join(self.root, f"{r['id']}.tif")).convert('RGB'))
        return self.tf(image=img)['image'], np.float32(r['label'])


def raw_image(img_id):
    return np.array(Image.open(os.path.join(TRAIN_DIR, f'{img_id}.tif')).convert('RGB'))


def to_tensor(img_rgb):
    return val_transform()(image=img_rgb)['image'].unsqueeze(0).to(DEVICE)


def build_splits():
    """Charge le decoupage REELLEMENT utilise par le run v2, depuis les CSV.

    On ne recalcule pas le split : train_test_split depend de la version de
    scikit-learn, et un decoupage recalcule ne serait pas garanti identique a celui
    qui a produit final_model.pth. Les CSV sont la source de verite.

    Effectifs attendus (sortie de la cellule 4 du notebook v2) :
        train 154 017 | val 33 004 | test 33 004, chacun a 40,50 % de cancer.
    """
    found = [os.path.dirname(p) for p in find_files('test.csv')
             if os.path.exists(os.path.join(os.path.dirname(p), 'train.csv'))
             and os.path.exists(os.path.join(os.path.dirname(p), 'val.csv'))]
    if len(found) > 1:
        print(f'[split] {len(found)} dossiers candidats, le premier est retenu :')
        for f in found:
            print('   ', f)
    for d in found:
        p = os.path.join(d, 'test.csv')
        if os.path.exists(p):
            train = pd.read_csv(os.path.join(d, 'train.csv'))
            val = pd.read_csv(os.path.join(d, 'val.csv'))
            test = pd.read_csv(os.path.join(d, 'test.csv'))
            print(f'[split] charge depuis {d}')
            print(f'  train={len(train):,} val={len(val):,} TEST LOCK={len(test):,} '
                  f'| cancer test {test.label.mean() * 100:.2f} %')
            expected = {'train': 154017, 'val': 33004, 'test': 33004}
            got = {'train': len(train), 'val': len(val), 'test': len(test)}
            if got != expected:
                print(f'  ATTENTION : effectifs inattendus {got}, attendu {expected}')
            # aucun recouvrement possible entre le test et le reste
            inter = set(test['id']) & (set(train['id']) | set(val['id']))
            if inter:
                sys.exit(f'ERREUR : {len(inter)} identifiants du test presents dans '
                         'train/val. Le test n\'est pas verrouille.')
            print('  verification : aucun recouvrement test / (train + val).')
            return train, val, test

    sys.exit(
        'ERREUR : aucun dossier contenant train.csv + val.csv + test.csv trouve sous '
        '/kaggle/input.\n'
        'Les CSV du run v2 sont indispensables : recalculer le decoupage avec '
        'train_test_split dependrait de la version de scikit-learn et ne redonnerait '
        'pas forcement le meme test verrouille.\n'
        'Verifie que le dataset est bien attache au notebook.')


@torch.no_grad()
def predict(model, df, desc='predict'):
    ld = DataLoader(PCam(df, TRAIN_DIR, val_transform()), batch_size=BATCH_SIZE,
                    shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    model.eval(); P, Y = [], []
    for x, y in tqdm(ld, desc=desc):
        with torch.cuda.amp.autocast():
            o = model(x.to(DEVICE)).squeeze(1)
        P.extend(torch.sigmoid(o).float().cpu().numpy()); Y.extend(y.numpy())
    return np.array(Y), np.array(P)


# ------------------------------------------------------------------ Grad-CAM
class GradCAM:
    """Grad-CAM maison sur la derniere etape du backbone ConvNeXt.
    Pas de dependance a pytorch-grad-cam / captum."""

    def __init__(self, model):
        self.model = model
        self.layer = model.backbone.stages[-1]
        self.acts = None; self.grads = None
        self.layer.register_forward_hook(self._fwd)
        self.layer.register_full_backward_hook(self._bwd)

    def _fwd(self, _m, _i, out):
        self.acts = out.detach()

    def _bwd(self, _m, _gi, go):
        self.grads = go[0].detach()

    def __call__(self, x):
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).squeeze()
        logit.backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode='bilinear',
                            align_corners=False)[0, 0].cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam, float(torch.sigmoid(logit).item())


def overlay(img_rgb, cam, alpha=0.45):
    img = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    hm = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * img + alpha * hm)


def center_ratio(cam, c=32):
    """Attention moyenne dans la region diagnostique centrale / peripherie."""
    o = (IMG_SIZE - c) // 2
    center = cam[o:o + c, o:o + c]
    mask = np.ones_like(cam, bool); mask[o:o + c, o:o + c] = False
    peri = cam[mask]
    return float(center.mean() / (peri.mean() + 1e-8))


# =============================================================================
def main():
    model = load_v2_model()
    train_df, _, test_df = build_splits()

    # predictions sur le test verrouille (echantillon pour tenir dans la session)
    sample = test_df.sample(n=min(20000, len(test_df)), random_state=SEED)
    y, p = predict(model, sample, 'test verrouille')
    sample = sample.reset_index(drop=True)
    sample['prob'] = p; sample['y'] = y
    print(f'[test] n={len(sample):,} | AUC sans TTA {roc_auc_score(y, p):.4f}')

    cam_engine = GradCAM(model)
    trace = {'n_test_sample': int(len(sample))}

    # ---------------------------------------------- 01 comparaison cancer/sain
    canc = sample[(sample.y == 1)].nlargest(8, 'prob')
    sain = sample[(sample.y == 0)].nsmallest(8, 'prob')
    fig, axs = plt.subplots(2, 8, figsize=(20, 6.6))
    for j, (_, r) in enumerate(canc.iterrows()):
        img = raw_image(r['id']); cam, pr = cam_engine(to_tensor(img))
        axs[0, j].imshow(overlay(img, cam)); axs[0, j].set_title(f'P={pr:.3f}', color=RED,
                                                                fontsize=10, fontweight='bold')
        axs[0, j].axis('off')
    for j, (_, r) in enumerate(sain.iterrows()):
        img = raw_image(r['id']); cam, pr = cam_engine(to_tensor(img))
        axs[1, j].imshow(overlay(img, cam)); axs[1, j].set_title(f'P={pr:.3f}', color=GREEN,
                                                                fontsize=10, fontweight='bold')
        axs[1, j].axis('off')
    fig.suptitle('Grad-CAM (poids v2) — cancer (haut) vs sain (bas), test verrouillé',
                 fontweight='bold', fontsize=15)
    plt.tight_layout()
    # tight_layout ne tient pas compte des titres sur des axes en axis('off') :
    # sans cet ajustement, les titres du bas passent sous les images du haut.
    fig.subplots_adjust(hspace=0.20)
    plt.savefig(f'{FIG}/gradcam/01_gradcam_comparison.png', bbox_inches='tight'); plt.close()
    print('[OK] 01_gradcam_comparison.png')

    # ------------------------------------------- 02 superposition region 32x32
    fig, axs = plt.subplots(2, 8, figsize=(20, 7.0))
    ratios = []
    for j, (_, r) in enumerate(canc.iterrows()):
        img = raw_image(r['id']); cam, pr = cam_engine(to_tensor(img))
        ratio = center_ratio(cam); ratios.append(ratio)
        o = (IMG_SIZE - 32) // 2
        for row, pic in ((0, cv2.resize(img, (IMG_SIZE, IMG_SIZE))), (1, overlay(img, cam))):
            axs[row, j].imshow(pic)
            axs[row, j].add_patch(plt.Rectangle((o, o), 32, 32, fill=False,
                                                ec='yellow', lw=1.8, ls='--'))
            axs[row, j].axis('off')
        axs[0, j].set_title(f'P={pr:.3f}', fontsize=10)
        axs[1, j].set_title(f'ratio {ratio:.2f}', fontsize=10, fontweight='bold',
                            color=(GREEN if ratio > 1 else RED))
    fig.suptitle('Grad-CAM (poids v2) et région diagnostique centrale 32×32 (cadre jaune)',
                 fontweight='bold', fontsize=15)
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.22)
    plt.savefig(f'{FIG}/gradcam/02_gradcam_with_center.png', bbox_inches='tight'); plt.close()
    print('[OK] 02_gradcam_with_center.png')

    # -------------------------------- 03 ratio centre/peripherie sur N patches
    N_RATIO = 300
    sub = pd.concat([sample[sample.y == 1].sample(N_RATIO // 2, random_state=SEED),
                     sample[sample.y == 0].sample(N_RATIO // 2, random_state=SEED)])
    rc, rn = [], []
    for _, r in tqdm(sub.iterrows(), total=len(sub), desc='ratios'):
        cam, _ = cam_engine(to_tensor(raw_image(r['id'])))
        (rc if r['y'] == 1 else rn).append(center_ratio(cam))
    rc, rn = np.array(rc), np.array(rn)
    trace['center_ratio'] = {'cancer_mean': float(rc.mean()), 'noncancer_mean': float(rn.mean()),
                             'n_per_class': N_RATIO // 2}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5))
    bins = np.linspace(0, max(rc.max(), rn.max()), 36)
    a1.hist(rc, bins=bins, color=RED, alpha=0.62, density=True, label='Cancer')
    a1.hist(rn, bins=bins, color=GREEN, alpha=0.62, density=True, label='Sain')
    a1.axvline(1.0, color='black', ls='--', lw=1.6, label='attention égale')
    a1.axvline(rc.mean(), color=RED, lw=2); a1.axvline(rn.mean(), color=GREEN, lw=2)
    a1.set_xlabel('Ratio attention centre / périphérie'); a1.set_ylabel('Densité')
    a1.set_title('Distribution du ratio'); a1.legend(fontsize=9.5)
    a2.bar([0, 1], [rc.mean(), rn.mean()], color=[RED, GREEN], edgecolor='black', width=0.55)
    a2.axhline(1.0, color='black', ls='--', lw=1.5)
    for i, v in enumerate([rc.mean(), rn.mean()]):
        a2.text(i, v + 0.04, f'{v:.2f}', ha='center', fontweight='bold', fontsize=13)
    a2.set_xticks([0, 1]); a2.set_xticklabels(['Cancer', 'Sain'])
    a2.set_ylabel('Ratio moyen'); a2.set_title(f'Moyenne par classe (n={N_RATIO // 2} par classe)')
    fig.suptitle('Le modèle regarde-t-il la région centrale ? (poids v2, test verrouillé)',
                 fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{FIG}/gradcam/03_center_attention_analysis.png', bbox_inches='tight'); plt.close()
    print('[OK] 03_center_attention_analysis.png')

    # ------------------------- 04 contrefactuel sur >=200 patches (histogramme)
    cf = sample[(sample.y == 1) & (sample.prob > 0.9)].sample(
        n=min(N_COUNTERFACTUAL, int(((sample.y == 1) & (sample.prob > 0.9)).sum())),
        random_state=SEED)
    drops = []
    for _, r in tqdm(cf.iterrows(), total=len(cf), desc='contrefactuel'):
        img = raw_image(r['id'])
        cam, p0 = cam_engine(to_tensor(img))
        thr = np.percentile(cam, 100 - MASK_TOP_PCT)
        small = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).copy()
        small[cam >= thr] = 128                      # gris neutre
        with torch.no_grad():
            p1 = float(torch.sigmoid(model(to_tensor(small)).squeeze()).item())
        drops.append(p0 - p1)
    drops = np.array(drops)
    med, mean = float(np.median(drops)), float(drops.mean())
    props = {f'>{t}': float((drops > t).mean()) for t in DROP_THRESHOLDS}
    trace['counterfactual'] = {'n': int(len(drops)), 'mask_top_pct': MASK_TOP_PCT,
                               'median': med, 'mean': mean, 'proportions': props}

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.hist(drops, bins=44, color=BLUE, edgecolor='white', lw=0.5)
    ax.axvline(med, color=RED, lw=2.4, label=f'médiane = {med:.3f}')
    ax.axvline(mean, color=ORANGE, lw=2.4, ls='--', label=f'moyenne = {mean:.3f}')
    for t in DROP_THRESHOLDS:
        ax.axvline(t, color='grey', lw=1.2, ls=':')
    ax.set_xlabel(f'Chute de probabilité après masquage des {MASK_TOP_PCT} % de pixels '
                  'de plus forte attention')
    ax.set_ylabel('Nombre de patches')
    ax.set_title(f'Test contrefactuel sur {len(drops)} patches (poids v2, test verrouillé)')
    txt = '\n'.join([f'Δ > {t:.2f} : {props[f">{t}"] * 100:.1f} % des patches'
                     for t in DROP_THRESHOLDS])
    ax.text(0.97, 0.72, txt, transform=ax.transAxes, ha='right', va='top', fontsize=11,
            bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='grey'))
    ax.legend(loc='upper right', fontsize=10)
    ax.text(0.5, -0.20,
            "La médiane est plus honnête que la moyenne : quelques patches à forte chute\n"
            "suffisent à tirer la moyenne vers le haut sans que la majorité soit affectée.",
            transform=ax.transAxes, ha='center', va='top', fontsize=9.5, color='#333333')
    plt.tight_layout()
    plt.savefig(f'{FIG}/gradcam/04_counterfactual_large.png', bbox_inches='tight'); plt.close()
    print(f'[OK] 04_counterfactual_large.png  (n={len(drops)}, médiane={med:.3f})')

    # ------------------------------------------------ 05 erreurs (FP et FN)
    fp = sample[(sample.y == 0) & (sample.prob > 0.5)].nlargest(6, 'prob')
    fn = sample[(sample.y == 1) & (sample.prob < 0.5)].nsmallest(6, 'prob')
    fig, axs = plt.subplots(2, 6, figsize=(16, 7.2))
    for j, (_, r) in enumerate(fp.iterrows()):
        img = raw_image(r['id']); cam, pr = cam_engine(to_tensor(img))
        axs[0, j].imshow(overlay(img, cam)); axs[0, j].axis('off')
        axs[0, j].set_title(f'FP : P={pr:.3f}\nratio={center_ratio(cam):.2f}',
                            color=RED, fontsize=10, fontweight='bold')
    for j, (_, r) in enumerate(fn.iterrows()):
        img = raw_image(r['id']); cam, pr = cam_engine(to_tensor(img))
        axs[1, j].imshow(overlay(img, cam)); axs[1, j].axis('off')
        axs[1, j].set_title(f'FN : P={pr:.3f}\nratio={center_ratio(cam):.2f}',
                            color=ORANGE, fontsize=10, fontweight='bold')
    fig.suptitle('Grad-CAM des erreurs (poids v2) — faux positifs (haut), faux négatifs (bas)',
                 fontweight='bold', fontsize=15)
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.26)
    plt.savefig(f'{FIG}/gradcam/05_gradcam_errors.png', bbox_inches='tight'); plt.close()
    print('[OK] 05_gradcam_errors.png')

    # ------------------------- 06 trois cas types (memes patches que FAISS)
    cas = [('cancer confiant', sample[sample.y == 1].nlargest(1, 'prob').iloc[0], RED),
           ('sain confiant', sample[sample.y == 0].nsmallest(1, 'prob').iloc[0], GREEN),
           ('ambigu (P proche de 0.5)',
            sample.iloc[(sample.prob - 0.5).abs().argsort().iloc[0]], ORANGE)]
    fig, axs = plt.subplots(2, 3, figsize=(12, 8.4))
    for j, (nom, r, col) in enumerate(cas):
        img = raw_image(r['id']); cam, pr = cam_engine(to_tensor(img))
        axs[0, j].imshow(cv2.resize(img, (IMG_SIZE, IMG_SIZE))); axs[0, j].axis('off')
        axs[0, j].set_title(f'{nom}\nvérité = {"cancer" if r["y"] == 1 else "sain"}',
                            color=col, fontsize=12, fontweight='bold')
        axs[1, j].imshow(overlay(img, cam)); axs[1, j].axis('off')
        axs[1, j].set_title(f'P = {pr:.3f}   ratio = {center_ratio(cam):.2f}',
                            fontsize=11, fontweight='bold')
    # NE PAS ecrire que ce sont les memes patches que la figure FAISS : celle-ci
    # tire ses requetes d'un echantillon equilibre distinct (500 par classe), les
    # patches ne coincident pas.
    fig.suptitle('Trois cas types (poids v2) — cancer sûr, sain sûr, cas ambigu',
                 fontweight='bold', fontsize=14)
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.16)
    plt.savefig(f'{FIG}/gradcam/06_gradcam_faiss_cases.png', bbox_inches='tight'); plt.close()
    print('[OK] 06_gradcam_faiss_cases.png')

    # ------------------------------------------------------- t-SNE 2D (v2)
    feats, labs, probs = [], [], []
    tsub = sample.sample(n=min(N_TSNE, len(sample)), random_state=SEED)
    ld = DataLoader(PCam(tsub, TRAIN_DIR, val_transform()), batch_size=BATCH_SIZE,
                    shuffle=False, num_workers=NUM_WORKERS)
    with torch.no_grad():
        for x, yy in tqdm(ld, desc='features'):
            x = x.to(DEVICE)
            f = model.backbone(x)
            o = model.head(f).squeeze(1)
            feats.append(f.float().cpu().numpy()); labs.extend(yy.numpy())
            probs.extend(torch.sigmoid(o).float().cpu().numpy())
    feats = np.concatenate(feats); labs = np.array(labs); probs = np.array(probs)
    print(f'[t-SNE] {feats.shape} -> projection 2D')
    xy = TSNE(n_components=2, random_state=SEED, perplexity=30, init='pca').fit_transform(feats)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.5, 6.2))
    for lab, col, nom in ((0, GREEN, 'Sain'), (1, RED, 'Cancer')):
        m = labs == lab
        a1.scatter(xy[m, 0], xy[m, 1], s=5, c=col, alpha=0.5, label=nom, linewidths=0)
    a1.legend(markerscale=3, fontsize=11); a1.set_title('Coloré par la vérité terrain')
    a1.set_xlabel('t-SNE 1'); a1.set_ylabel('t-SNE 2')
    sc = a2.scatter(xy[:, 0], xy[:, 1], s=5, c=probs, cmap='RdYlGn_r', alpha=0.65, linewidths=0)
    plt.colorbar(sc, ax=a2, label='P(cancer)')
    a2.set_title('Coloré par la probabilité prédite')
    a2.set_xlabel('t-SNE 1'); a2.set_ylabel('t-SNE 2')
    n_fmt = f'{len(labs):,}'.replace(',', ' ')
    fig.suptitle(f'Espace de représentation 768-d projeté en 2D (poids v2, n={n_fmt})',
                 fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{FIG}/embeddings/01_tsne_2d.png', bbox_inches='tight'); plt.close()
    print('[OK] embeddings/01_tsne_2d.png')

    # ---------------------------------------- courbe de tri par incertitude
    def enable_dropout(m):
        """eval() partout, SAUF les couches Dropout : BN et LayerNorm restent figees."""
        m.eval()
        for mod in m.modules():
            if isinstance(mod, nn.Dropout):
                mod.train()

    msub = sample.sample(n=min(N_MCDROPOUT, len(sample)), random_state=SEED).reset_index(drop=True)
    ld = DataLoader(PCam(msub, TRAIN_DIR, val_transform()), batch_size=BATCH_SIZE,
                    shuffle=False, num_workers=NUM_WORKERS)
    enable_dropout(model)
    allp = []
    with torch.no_grad():
        for _ in tqdm(range(MC_PASSES), desc=f'MC Dropout x{MC_PASSES}'):
            cur = []
            for x, _yy in ld:
                o = model(x.to(DEVICE)).squeeze(1)
                cur.extend(torch.sigmoid(o).float().cpu().numpy())
            allp.append(cur)
    model.eval()
    allp = np.array(allp)                      # (passes, n)
    mp, sd = allp.mean(0), allp.std(0)
    yv = msub['label'].values.astype(int)
    pred = (mp > 0.5).astype(int)
    err = pred != yv
    n_err = int(err.sum())
    n_tot = int(len(yv))
    accuracy = float((pred == yv).mean())

    # --- dispersion des predictions : correctes vs erronees -------------------
    sd_ok, sd_ko = sd[~err], sd[err]
    std_correct = float(sd_ok.mean())
    std_error = float(sd_ko.mean())
    ratio = float(std_error / std_correct) if std_correct else float('nan')
    mw_p = welch_p = None
    try:
        from scipy.stats import mannwhitneyu, ttest_ind
        # unilateral : on teste que les erreurs sont PLUS dispersees
        mw_p = float(mannwhitneyu(sd_ko, sd_ok, alternative='greater').pvalue)
        # welch_p n'etait pas demande, mais le mc_dropout.json v1 le contenait :
        # si la section 2.4.2 le cite, la valeur v2 est ici.
        welch_p = float(ttest_ind(sd_ko, sd_ok, equal_var=False,
                                  alternative='greater').pvalue)
    except Exception as e:                     # scipy absent : on ne bloque pas
        print(f'  ATTENTION : tests statistiques non calcules ({e})')

    # --- tri par incertitude --------------------------------------------------
    order = np.argsort(-sd)                    # plus incertain d'abord
    captured = np.cumsum(err[order]) / max(n_err, 1) * 100
    reviewed = np.arange(1, n_tot + 1) / n_tot * 100
    k10 = max(int(round(0.10 * n_tot)), 1)
    flagged = order[:k10]
    cap10 = float(captured[k10 - 1])
    err_flagged = float(err[flagged].mean())
    err_global = float(err.mean())
    enrichment = float(err_flagged / err_global) if err_global else float('nan')

    trace['mc_dropout'] = {
        'n_patches': n_tot,
        'n_passes': MC_PASSES,
        'accuracy': accuracy,
        'std_correct': std_correct,
        'std_error': std_error,
        'ratio_error_over_correct': ratio,
        'mannwhitney_p': mw_p,
        'welch_p': welch_p,
        'n_errors': n_err,
        'pct_errors_captured_at_10pct': cap10,
        'error_rate_in_flagged_10pct': err_flagged,
        'error_rate_global': err_global,
        'enrichment_factor': enrichment,
    }
    print(f'  n={n_tot:,} | erreurs={n_err} | exactitude={accuracy:.4f}')
    msg = (f'  ecart-type  correct={std_correct:.5f}  erreur={std_error:.5f}  '
           f'ratio={ratio:.2f}')
    if mw_p is not None:
        msg += f'  Mann-Whitney p={mw_p:.3g}'
    print(msg)
    print(f'  10 % signales -> {cap10:.1f} % des erreurs | taux d\'erreur signale '
          f'{err_flagged * 100:.2f} % vs global {err_global * 100:.2f} % '
          f'(x{enrichment:.1f})')

    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    ax.plot(reviewed, captured, color=BLUE, lw=2.6, label='Tri par incertitude (MC Dropout)')
    ax.plot([0, 100], [0, 100], color='grey', ls='--', lw=1.6, label='Relecture aléatoire')
    ax.axvline(10, color=RED, lw=1.1, ls=':')
    ax.scatter([10], [cap10], s=120, color=RED, zorder=5)
    ax.annotate(f'10 % des patches relus\n→ {cap10:.1f} % des erreurs captées\n'
                f'taux d\'erreur {err_flagged * 100:.1f} % contre {err_global * 100:.2f} % '
                f'globalement (×{enrichment:.1f})',
                xy=(10, cap10), xytext=(0.30, 0.30), textcoords='axes fraction',
                fontsize=11,
                arrowprops=dict(arrowstyle='->', color=RED, lw=1.7),
                bbox=dict(boxstyle='round,pad=0.5', fc='white', ec=RED, alpha=0.95))
    ax.set_xlabel('Part des patches relus par un pathologiste (%)')
    ax.set_ylabel('Part des erreurs du modèle captées (%)')
    n_fmt2 = f'{n_tot:,}'.replace(',', ' ')
    ax.set_title(f'Tri par incertitude — {n_err} erreurs sur {n_fmt2} patches '
                 f'({MC_PASSES} passes)')
    ax.set_xlim(0, 100); ax.set_ylim(0, 101); ax.legend(loc='lower right', fontsize=10.5)
    plt.tight_layout()
    plt.savefig(f'{FIG}/uncertainty/04_triage_curve.png', bbox_inches='tight'); plt.close()
    print(f'[OK] uncertainty/04_triage_curve.png  (10 % -> {cap10:.1f} %)')

    # ---- 01 : dispersion correctes vs erronees (remplace la version anglaise n=2000)
    fig, ax = plt.subplots(figsize=(8.6, 6))
    bp = ax.boxplot([sd_ok, sd_ko], patch_artist=True, widths=0.55, showmeans=True,
                    medianprops=dict(color=ORANGE, lw=2),
                    meanprops=dict(marker='^', markerfacecolor=GREEN,
                                   markeredgecolor='black', markersize=9),
                    # sans cet allegement, les ~19 600 points corrects forment
                    # une colonne noire opaque qui ecrase la boite
                    flierprops=dict(marker='o', markersize=2.2, alpha=0.20,
                                    markerfacecolor='none', markeredgecolor='#555555'))
    for patch, col in zip(bp['boxes'], [GREEN, RED]):
        patch.set_facecolor(col); patch.set_alpha(0.55); patch.set_edgecolor('black')
    # set_xticklabels plutot que l'argument labels/tick_labels de boxplot,
    # dont le nom a change selon les versions de matplotlib.
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f'Correctes\n(n = {len(sd_ok):,})'.replace(',', ' '),
                        f'Erronées\n(n = {len(sd_ko):,})'.replace(',', ' ')])
    ax.set_ylabel("Écart-type des 30 passes (incertitude)")
    ax.set_title('Incertitude selon que la prédiction est juste ou fausse')
    boite = f'moyennes : {std_correct:.4f} contre {std_error:.4f}  (×{ratio:.2f})'
    if mw_p is not None:
        boite += f'\nMann-Whitney unilatéral : p = {mw_p:.1e}'
    ax.text(0.97, 0.96, boite,
            transform=ax.transAxes, ha='right', va='top', fontsize=10.5,
            bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='grey'))
    ax.text(0.5, -0.16, 'Le triangle vert marque la moyenne, le trait orange la médiane.',
            transform=ax.transAxes, ha='center', va='top', fontsize=9.5, color='#333333')
    plt.tight_layout()
    plt.savefig(f'{FIG}/uncertainty/01_uncertainty_correct_vs_error.png',
                bbox_inches='tight'); plt.close()
    print('[OK] uncertainty/01_uncertainty_correct_vs_error.png')

    # ---- 02 : incertitude en fonction de la probabilite moyenne (U inverse)
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    ax.scatter(mp[~err], sd[~err], s=6, c=GREEN, alpha=0.30, linewidths=0, label='Correctes')
    ax.scatter(mp[err], sd[err], s=26, c=RED, alpha=0.85, linewidths=0, label='Erronées')
    ax.axvline(0.5, color='black', ls='--', lw=1.5, label='Seuil 0,5')
    ax.set_xlabel('Probabilité moyenne P(cancer) sur les 30 passes')
    ax.set_ylabel("Écart-type des 30 passes (incertitude)")
    # Titre volontairement descriptif : la courbe n'a PAS un maximum au seuil, elle
    # forme un double pic (vers 0,2 et 0,85) avec un creux a 0,5. Ce sont les ERREURS
    # qui se concentrent au centre, pas l'incertitude maximale.
    ax.set_title('Incertitude selon la probabilité prédite — '
                 'les erreurs se concentrent près du seuil')
    ax.legend(loc='upper right', fontsize=10, markerscale=2)
    ax.text(0.5, -0.155,
            f"Les {n_err} erreurs (en rouge) se concentrent dans la zone centrale, "
            "là où le modèle hésite.",
            transform=ax.transAxes, ha='center', va='top', fontsize=9.5, color='#333333')
    plt.tight_layout()
    plt.savefig(f'{FIG}/uncertainty/02_uncertainty_vs_confidence.png',
                bbox_inches='tight'); plt.close()
    print('[OK] uncertainty/02_uncertainty_vs_confidence.png')

    # ---- 03 : patches confiants vs ambigus, avec la dispersion des 30 passes
    idx_sure = np.argsort(sd)[:3]
    idx_amb = np.argsort(-sd)[:3]
    cols = list(idx_sure) + list(idx_amb)
    fig, axs = plt.subplots(2, 6, figsize=(18, 7.4))
    for j, i in enumerate(cols):
        r = msub.iloc[int(i)]
        img = cv2.resize(raw_image(r['id']), (IMG_SIZE, IMG_SIZE))
        confiant = j < 3
        col = GREEN if confiant else ORANGE
        axs[0, j].imshow(img); axs[0, j].axis('off')
        axs[0, j].set_title(('CONFIANT' if confiant else 'AMBIGU') +
                            f'\nvérité = {"cancer" if int(r["label"]) == 1 else "sain"}',
                            color=col, fontsize=11, fontweight='bold')
        axs[1, j].hist(allp[:, int(i)], bins=np.linspace(0, 1, 26), color=col,
                       edgecolor='white', lw=0.4)
        axs[1, j].axvline(0.5, color='black', ls='--', lw=1.2)
        axs[1, j].set_xlim(0, 1); axs[1, j].set_xlabel('P(cancer)', fontsize=9)
        axs[1, j].set_title(f'moy. {mp[int(i)]:.3f}\nécart-type {sd[int(i)]:.4f}',
                            fontsize=10, fontweight='bold')
        if j == 0:
            axs[1, j].set_ylabel('Nombre de passes', fontsize=9)
    fig.suptitle(f'Monte Carlo Dropout — {MC_PASSES} passes sur un même patch '
                 '(3 cas confiants à gauche, 3 cas ambigus à droite)',
                 fontweight='bold', fontsize=14)
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.42)
    plt.savefig(f'{FIG}/uncertainty/03_mc_dropout_examples.png',
                bbox_inches='tight'); plt.close()
    print('[OK] uncertainty/03_mc_dropout_examples.png')

    # ====================================================================
    # FAISS : recherche par similarite (annexe 8), en francais
    # Protocole identique a faiss_similarity.py : base = 10 000 par classe
    # tirees du TRAIN, requetes = 500 par classe tirees du TEST VERROUILLE,
    # cosinus sur embeddings 768-d normalises L2, k = 5.
    # ====================================================================
    def balanced(df, n_per_class):
        return pd.concat([df[df.label == c].sample(n=n_per_class, random_state=SEED)
                          for c in (0, 1)]).reset_index(drop=True)

    @torch.no_grad()
    def embed(df, desc):
        ld = DataLoader(PCam(df, TRAIN_DIR, val_transform()), batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=NUM_WORKERS)
        model.eval(); E, P = [], []
        for x, _ in tqdm(ld, desc=desc):
            x = x.to(DEVICE)
            f = model.backbone(x)
            E.append(f.float().cpu().numpy())
            P.extend(torch.sigmoid(model.head(f).squeeze(1)).float().cpu().numpy())
        return np.concatenate(E), np.array(P)

    base_df = balanced(train_df, N_BASE_PER_CLASS)
    query_df = balanced(test_df, N_QUERY_PER_CLASS)
    base_emb, _ = embed(base_df, 'index FAISS')
    query_emb, query_prob = embed(query_df, 'requêtes')

    def l2norm(a):
        a = np.ascontiguousarray(a, dtype='float32')
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)

    base_emb, query_emb = l2norm(base_emb), l2norm(query_emb)
    try:
        import faiss
        index = faiss.IndexFlatIP(base_emb.shape[1])
        index.add(base_emb)
        # NE PAS nommer cette variable 'nn' : elle masquerait torch.nn dans toute
        # la fonction main(), y compris dans enable_dropout().
        sims, nn_idx = index.search(query_emb, K_FAISS)
        moteur = 'faiss.IndexFlatIP (exact)'
    except Exception as e:
        # repli numpy : sur vecteurs normalises L2, le produit interne EST le cosinus,
        # donc le resultat est identique a IndexFlatIP, seule la vitesse change.
        print(f'  faiss indisponible ({e}) -> repli numpy (resultat identique)')
        S = query_emb @ base_emb.T
        nn_idx = np.argsort(-S, axis=1)[:, :K_FAISS]
        sims = np.take_along_axis(S, nn_idx, axis=1)
        moteur = 'numpy (produit interne exact, equivalent a IndexFlatIP)'

    base_lab = base_df['label'].values.astype(int)
    q_lab = query_df['label'].values.astype(int)
    nn_lab = base_lab[nn_idx]
    p1 = (nn_lab[:, 0] == q_lab)
    p5 = (nn_lab == q_lab[:, None]).mean(axis=1)
    prec = {
        'global': {'p@1': float(p1.mean()), 'p@5': float(p5.mean())},
        'cancer': {'p@1': float(p1[q_lab == 1].mean()), 'p@5': float(p5[q_lab == 1].mean())},
        'sain': {'p@1': float(p1[q_lab == 0].mean()), 'p@5': float(p5[q_lab == 0].mean())},
    }
    trace['faiss'] = {'moteur': moteur, 'n_indexed': int(len(base_df)),
                      'n_queries': int(len(query_df)), 'k': K_FAISS,
                      'base_source': 'train', 'query_source': 'test verrouille',
                      'precision': prec}
    print(f"  indexes={len(base_df):,} requetes={len(query_df):,} | "
          f"p@1={prec['global']['p@1']:.3f} p@5={prec['global']['p@5']:.3f}")

    # ---- FAISS 01 : requete + 5 voisins, trois cas types -------------------
    i_canc = int(np.argmax(np.where(q_lab == 1, query_prob, -1)))
    i_sain = int(np.argmin(np.where(q_lab == 0, query_prob, 2)))
    i_amb = int(np.argmin(np.abs(query_prob - 0.5)))
    cas = [('requête CANCER sûre', i_canc, RED),
           ('requête SAINE sûre', i_sain, GREEN),
           ('requête AMBIGUË', i_amb, ORANGE)]
    fig, axs = plt.subplots(3, 6, figsize=(19, 10.2))
    for r, (nom, qi, col) in enumerate(cas):
        q = query_df.iloc[qi]
        axs[r, 0].imshow(cv2.resize(raw_image(q['id']), (IMG_SIZE, IMG_SIZE)))
        axs[r, 0].axis('off')
        axs[r, 0].set_title(f'{nom}\nP = {query_prob[qi]:.2f}  '
                            f'(vérité : {"cancer" if q_lab[qi] == 1 else "sain"})',
                            color=col, fontsize=11.5, fontweight='bold')
        for j in range(K_FAISS):
            bi = int(nn_idx[qi, j])
            b = base_df.iloc[bi]
            a = axs[r, j + 1]
            a.imshow(cv2.resize(raw_image(b['id']), (IMG_SIZE, IMG_SIZE)))
            juste = base_lab[bi] == q_lab[qi]
            for s in a.spines.values():
                s.set_edgecolor(RED if base_lab[bi] == 1 else GREEN); s.set_linewidth(4)
            a.set_xticks([]); a.set_yticks([])
            a.set_title(f'voisin {j + 1} — cos {sims[qi, j]:.2f}\n'
                        f'{"cancer" if base_lab[bi] == 1 else "sain"}'
                        f'{"" if juste else "  (≠ requête)"}',
                        fontsize=10, fontweight='bold',
                        color=(RED if base_lab[bi] == 1 else GREEN))
    fig.suptitle('Recherche par similarité — requête (à gauche) et ses 5 plus proches '
                 'voisins (cosinus, embeddings ConvNeXt 768-d)',
                 fontweight='bold', fontsize=15)
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.30)
    plt.savefig(f'{FIG}/similarity/01_similarity_retrieval.png', bbox_inches='tight')
    plt.close()
    print('[OK] similarity/01_similarity_retrieval.png')

    # ---- FAISS 02 : precision par classe ----------------------------------
    fig, ax = plt.subplots(figsize=(9.6, 6))
    grp = ['cancer', 'sain', 'global']
    lib = ['Cancer', 'Sain', 'Global']
    x = np.arange(3); w = 0.36
    v1 = [prec[g]['p@1'] for g in grp]
    v5 = [prec[g]['p@5'] for g in grp]
    ax.bar(x - w / 2, v1, w, color=BLUE, edgecolor='black', lw=0.7, label='précision au rang 1')
    ax.bar(x + w / 2, v5, w, color=RED, edgecolor='black', lw=0.7, label='précision au rang 5')
    for i in range(3):
        ax.text(i - w / 2, v1[i] + 0.004, f'{v1[i]:.3f}', ha='center', fontweight='bold', fontsize=11)
        ax.text(i + w / 2, v5[i] + 0.004, f'{v5[i]:.3f}', ha='center', fontweight='bold', fontsize=11)
    ax.set_xticks(x); ax.set_xticklabels(lib)
    ax.set_ylabel('Précision de la recherche'); ax.set_ylim(0.90, 1.005)
    n_b = f'{len(base_df):,}'.replace(',', ' '); n_q = f'{len(query_df):,}'.replace(',', ' ')
    ax.set_title(f'Précision aux rangs 1 et 5  (base : {n_b} patches, {n_q} requêtes)')
    ax.legend(loc='lower right', fontsize=10.5)
    ax.text(0.5, -0.155,
            "Base d'index tirée du train, requêtes tirées du test verrouillé. "
            "Index plat exact : aucune approximation.",
            transform=ax.transAxes, ha='center', va='top', fontsize=9.5, color='#333333')
    plt.tight_layout()
    plt.savefig(f'{FIG}/similarity/02_retrieval_precision.png', bbox_inches='tight')
    plt.close()
    print('[OK] similarity/02_retrieval_precision.png')

    json.dump(trace, open(f'{RES}/explainability_v2.json', 'w'), indent=2)
    print(f'\n[trace] {RES}/explainability_v2.json')
    print(json.dumps(trace, indent=2))

    # ------------------------------------------------- archive telechargeable
    import shutil
    stage = os.path.join(OUT, 'export')
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage, exist_ok=True)
    shutil.copytree(FIG, os.path.join(stage, 'figures_v2'), dirs_exist_ok=True)
    shutil.copy(f'{RES}/explainability_v2.json', stage)
    zp = shutil.make_archive(os.path.join(OUT, 'regen_v2_output'), 'zip', stage)
    n_files = sum(len(f) for _, _, f in os.walk(stage))
    print(f'\n[zip] {zp}  ({os.path.getsize(zp) / 1e6:.1f} Mo, {n_files} fichiers)')
    print('      Output -> /kaggle/working -> regen_v2_output.zip')
    print(f'\nTermine -> {FIG}')


if __name__ == '__main__':
    main()
