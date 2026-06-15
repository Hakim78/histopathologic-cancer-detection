"""
Monte Carlo Dropout — quantification d'incertitude sur le modele FINAL v2
(re-split 70/15/15, test verrouille). A lancer sur Kaggle (GPU T4) avec le
dataset histopathologic-cancer-detection en input.

Checkpoint : hakim78/Cancer_pathos -> models/final_model_v2_locked.pth (state_dict brut).
Principe : a l'inference, on garde le Dropout ACTIF (BN/LayerNorm restent en eval),
N passes forward -> distribution de probas. moyenne = prediction, ecart-type = incertitude.

Sorties : figures dans /kaggle/working/figures/uncertainty/ + results/mc_dropout.json
"""
import os, json, random
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from scipy.stats import mannwhitneyu, ttest_ind
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from huggingface_hub import hf_hub_download
import warnings
warnings.filterwarnings('ignore')

# ----------------------------- config -----------------------------
SEED = 42
def seed_everything(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed(s)
seed_everything(SEED)

_CAND = ['/kaggle/input/competitions/histopathologic-cancer-detection',
         '/kaggle/input/histopathologic-cancer-detection']
DATA_DIR = next((p for p in _CAND if os.path.exists(f'{p}/train_labels.csv')), _CAND[0])
TRAIN_DIR = f'{DATA_DIR}/train'
LABELS = f'{DATA_DIR}/train_labels.csv'
OUT = '/kaggle/working'
FIG = f'{OUT}/figures/uncertainty'
RES = f'{OUT}/results'
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

IMG_SIZE, BATCH, NUM_WORKERS = 96, 64, 2
N_PASSES = 30          # passes MC Dropout
N_SAMPLES = 2000       # patches du test verrouille
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 300, 'font.size': 11,
                     'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.grid': True,
                     'grid.alpha': 0.3, 'axes.facecolor': 'white', 'figure.facecolor': 'white',
                     'savefig.facecolor': 'white'})

# ----------------------- composants (= repo) ----------------------
def val_tf():
    return A.Compose([A.Resize(IMG_SIZE, IMG_SIZE),
                      A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])

class PCamDataset(Dataset):
    def __init__(self, df, img_dir, tf):
        self.tf = tf
        self.paths = [os.path.join(img_dir, f"{i}.tif") for i in df['id'].values]
        self.labels = df['label'].values.astype(np.float32)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB)
        return self.tf(image=img)['image'], torch.tensor(self.labels[i], dtype=torch.float32)

class ResidualHead(nn.Module):
    def __init__(self, in_features, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim); self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim); self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 1); self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU(); self.shortcut = nn.Linear(in_features, hidden_dim)
    def forward(self, x):
        identity = self.shortcut(x)
        out = self.dropout(self.gelu(self.bn1(self.fc1(x))))
        out = self.gelu(self.bn2(self.fc2(out)) + identity)
        return self.fc_out(self.dropout(out))

class CancerClassifier(nn.Module):
    def __init__(self, pretrained=False, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model('convnext_tiny', pretrained=pretrained,
                                           num_classes=0, drop_rate=dropout)
        self.head = ResidualHead(self.backbone.num_features, hidden_dim=256, dropout=dropout)
    def forward(self, x): return self.head(self.backbone(x))

def denormalize(t):
    mean = np.array(IMAGENET_MEAN); std = np.array(IMAGENET_STD)
    img = t.detach().cpu().numpy().transpose(1, 2, 0) * std + mean
    return np.clip(img, 0, 1)

# --------------------------- ETAPE A ------------------------------
def enable_mc_dropout(model):
    model.eval()                            # BN + LayerNorm GELES (running stats)
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Dropout):       # on ne reactive QUE le Dropout
            m.train(); n += 1
    return model, n

@torch.no_grad()
def mc_dropout_predict(model, x, n_passes=N_PASSES):
    enable_mc_dropout(model)
    probs = [torch.sigmoid(model(x).squeeze(-1)).float().cpu().numpy() for _ in range(n_passes)]
    probs = np.stack(probs, 0)              # [N, B]
    return probs.mean(0), probs.std(0), probs

# --------------------------- modele -------------------------------
print("[1/5] Chargement du checkpoint v2 depuis HuggingFace...")
ckpt = hf_hub_download("hakim78/Cancer_pathos", "models/final_model_v2_locked.pth")
model = CancerClassifier(pretrained=False).to(DEVICE)
model.load_state_dict(torch.load(ckpt, map_location=DEVICE))   # state_dict brut
print("    ->", ckpt)

# verif ETAPE A (au runtime)
_, n_drop = enable_mc_dropout(model)
norms = [m.training for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm))]
print(f"[VERIF MC] nn.Dropout reactives = {n_drop} | Norm layers (BN/LN) TOUTES en eval = {all(not t for t in norms)} ({len(norms)} couches)")

# ------------------- test verrouille + echantillon ----------------
print("[2/5] Reproduction du split verrouille (seed 42) + echantillon...")
df = pd.read_csv(LABELS)
_, test_df = train_test_split(df, test_size=0.15, stratify=df['label'], random_state=SEED)
samp = test_df.sample(n=min(N_SAMPLES, len(test_df)), random_state=SEED).reset_index(drop=True)
print(f"    Test verrouille = {len(test_df):,} | echantillon MC = {len(samp):,}")

# --------------------- MC Dropout sur l'echantillon ---------------
print(f"[3/5] MC Dropout (N={N_PASSES} passes)...")
ds = PCamDataset(samp, TRAIN_DIR, val_tf())
ld = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
means, stds, labels = [], [], []
for x, y in tqdm(ld, desc="MC"):
    mu, sd, _ = mc_dropout_predict(model, x.to(DEVICE), N_PASSES)
    means.append(mu); stds.append(sd); labels.append(y.numpy())
mean = np.concatenate(means); std = np.concatenate(stds); y = np.concatenate(labels).astype(int)
pred = (mean > 0.5).astype(int); correct = (pred == y)
print(f"    Accuracy (proba moyenne MC) = {correct.mean():.4f} | erreurs = {(~correct).sum()}")

# --------------------------- ETAPE B ------------------------------
print("\n========== ETAPE B — ANALYSE ==========")
# B1 : incertitude corrects vs erreurs
sc, se = std[correct], std[~correct]
U, p_mw = mannwhitneyu(se, sc, alternative='greater')
t, p_tt = ttest_ind(se, sc, equal_var=False)
print(f"[B1] std moyen  CORRECTS = {sc.mean():.4f}  |  ERREURS = {se.mean():.4f}  "
      f"(x{se.mean()/sc.mean():.2f})")
print(f"     Mann-Whitney U (erreurs > corrects) p = {p_mw:.3e} | Welch t-test p = {p_tt:.3e}")

# B2 : zone ambigue vs zones extremes
amb = (mean >= 0.3) & (mean <= 0.7)
ext = (mean <= 0.1) | (mean >= 0.9)
print(f"[B2] std moyen  AMBIGU [0.3-0.7] = {std[amb].mean():.4f} (n={int(amb.sum())})  |  "
      f"EXTREME [0-0.1]U[0.9-1] = {std[ext].mean():.4f} (n={int(ext.sum())})")

# B3 : seuil de tri (90e percentile du std)
thr = float(np.percentile(std, 90))
flag = std >= thr
prec_err = float((~correct)[flag].mean() * 100) if flag.sum() else 0.0   # % d'erreurs parmi signales
recall_err = float(flag[~correct].mean() * 100) if (~correct).sum() else 0.0  # % d'erreurs capturees
print(f"[B3] seuil std (90e pct) = {thr:.4f} | patches signales = {flag.mean()*100:.1f}% "
      f"| parmi signales: {prec_err:.1f}% sont des erreurs | erreurs capturees (rappel) = {recall_err:.1f}%")

# --------------------------- ETAPE C ------------------------------
print("\n[4/5] Figures...")
# C1 : boxplot std corrects vs erreurs
fig, ax = plt.subplots(figsize=(7, 5))
bp = ax.boxplot([sc, se], patch_artist=True, showmeans=True, widths=0.6)
for b, c in zip(bp['boxes'], ['#2ecc71', '#e74c3c']):
    b.set_facecolor(c); b.set_alpha(0.6)
ax.set_xticks([1, 2]); ax.set_xticklabels([f'Correct (n={correct.sum()})', f'Error (n={(~correct).sum()})'])
ax.set_ylabel('Predictive std (MC Dropout uncertainty)')
ax.set_title('Uncertainty: correct vs. misclassified patches')
plt.tight_layout(); plt.savefig(f'{FIG}/01_uncertainty_correct_vs_error.png', bbox_inches='tight'); plt.close()
print("    [OK] 01_uncertainty_correct_vs_error.png")

# C2 : scatter mean vs std (U inverse)
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(mean[correct], std[correct], s=8, alpha=0.4, c='#2ecc71', label='Correct')
ax.scatter(mean[~correct], std[~correct], s=14, alpha=0.7, c='#e74c3c', label='Error')
ax.axvline(0.5, color='black', ls='--', lw=1, label='Threshold 0.5')
ax.set_xlabel('Mean predicted P(Cancer)'); ax.set_ylabel('Predictive std (uncertainty)')
ax.set_title('Uncertainty vs. mean probability (inverted-U)'); ax.legend(loc='upper right')
plt.tight_layout(); plt.savefig(f'{FIG}/02_uncertainty_vs_confidence.png', bbox_inches='tight'); plt.close()
print("    [OK] 02_uncertainty_vs_confidence.png")

# C3 : exemples confiants (std bas) vs ambigus (std haut)
order = np.argsort(std)
idx_conf = order[:4]; idx_amb = order[-4:][::-1]
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for j, i in enumerate(idx_conf):
    img, _ = ds[int(i)]
    axes[0, j].imshow(denormalize(img)); axes[0, j].axis('off')
    axes[0, j].set_title(f'P={mean[i]:.2f} ± {std[i]:.3f}\n(true={int(y[i])})', fontsize=10, color='#2ecc71', fontweight='bold')
for j, i in enumerate(idx_amb):
    img, _ = ds[int(i)]
    axes[1, j].imshow(denormalize(img)); axes[1, j].axis('off')
    axes[1, j].set_title(f'P={mean[i]:.2f} ± {std[i]:.3f}\n(true={int(y[i])})', fontsize=10, color='#e74c3c', fontweight='bold')
axes[0, 0].set_ylabel('CONFIDENT', fontsize=12, fontweight='bold')
fig.suptitle('MC Dropout: confident (low std, top) vs. ambiguous (high std, bottom)', fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/03_mc_dropout_examples.png', bbox_inches='tight'); plt.close()
print("    [OK] 03_mc_dropout_examples.png")

# --------------------------- save json ----------------------------
print("[5/5] Sauvegarde...")
summary = {
    'n_passes': N_PASSES, 'n_samples': int(len(samp)), 'accuracy': float(correct.mean()),
    'B1': {'std_correct': float(sc.mean()), 'std_error': float(se.mean()),
           'ratio': float(se.mean()/sc.mean()), 'mannwhitney_p': float(p_mw), 'welch_p': float(p_tt)},
    'B2': {'std_ambiguous': float(std[amb].mean()), 'n_ambiguous': int(amb.sum()),
           'std_extreme': float(std[ext].mean()), 'n_extreme': int(ext.sum())},
    'B3': {'threshold_std_p90': thr, 'pct_flagged': float(flag.mean()*100),
           'pct_errors_among_flagged': prec_err, 'pct_errors_captured': recall_err},
}
json.dump(summary, open(f'{RES}/mc_dropout.json', 'w'), indent=2)
print(json.dumps(summary, indent=2))
print("\nFigures ->", FIG)
print("DONE")
