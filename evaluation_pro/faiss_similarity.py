"""
Recherche par similarite (FAISS) comme explicabilite par analogie, sur le modele
FINAL v2 verrouille. A lancer sur Kaggle (GPU T4) avec le dataset
histopathologic-cancer-detection en input.

Principe : on extrait les embeddings 768-d du backbone ConvNeXt (les memes features
que le t-SNE), on indexe une base de reference (echantillon du TRAIN) avec FAISS,
puis pour des patches requetes (echantillon du TEST verrouille) on recupere les k
plus proches voisins par similarite cosinus. La "retrieval precision@k" mesure si
les voisins partagent la vraie classe de la requete.

Checkpoint : hakim78/Cancer_pathos -> models/final_model_v2_locked.pth (state_dict brut).
Aucun reentrainement, aucune modification d'architecture.

Sorties : figures dans /kaggle/working/figures_v2/similarity/ + results/faiss_similarity.json
"""
# faiss n'est pas dans l'image Kaggle par defaut : on l'installe tot pour echouer vite
# (avant l'extraction GPU). faiss-cpu suffit largement pour ~20k vecteurs (recherche instantanee).
import subprocess, sys
try:
    import faiss
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'faiss-cpu'], check=True)
    import faiss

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
FIG = f'{OUT}/figures_v2/similarity'
RES = f'{OUT}/results'
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

IMG_SIZE, BATCH, NUM_WORKERS = 96, 128, 2
EMBED_DIM = 768
N_BASE_PER_CLASS = 10000   # base d'index = echantillon equilibre du TRAIN (20 000 au total)
N_QUERY_PER_CLASS = 500    # requetes = echantillon equilibre du TEST verrouille (1000 au total)
K = 5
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
    img = t.detach().cpu().numpy().transpose(1, 2, 0) * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(img, 0, 1)

# --------------------------- modele -------------------------------
print("[1/6] Chargement du checkpoint v2 depuis HuggingFace...")
ckpt = hf_hub_download("hakim78/Cancer_pathos", "models/final_model_v2_locked.pth")
model = CancerClassifier(pretrained=False).to(DEVICE)
model.load_state_dict(torch.load(ckpt, map_location=DEVICE))   # state_dict brut
model.eval()
print("    ->", ckpt)

@torch.no_grad()
def extract(df, want_prob=False):
    """Embeddings 768-d (= sortie backbone, comme le t-SNE). Optionnel: proba du modele."""
    ld = DataLoader(PCamDataset(df, TRAIN_DIR, val_tf()), batch_size=BATCH,
                    shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    feats, probs = [], []
    for x, _ in tqdm(ld, desc="embeddings"):
        x = x.to(DEVICE)
        with torch.amp.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == 'cuda')):
            f = model.backbone(x)                       # [B, 768]
            feats.append(f.float().cpu().numpy())
            if want_prob:
                logit = model.head(f).squeeze(-1)
                probs.append(torch.sigmoid(logit).float().cpu().numpy())
    feats = np.concatenate(feats).astype('float32')
    probs = np.concatenate(probs) if want_prob else None
    return feats, probs

# ------------------- splits : base (train) vs requetes (test) ------
print("[2/6] Reproduction des splits (seed 42) et echantillonnage...")
df = pd.read_csv(LABELS)
trainval_df, test_df = train_test_split(df, test_size=0.15, stratify=df['label'], random_state=SEED)
train_df, _ = train_test_split(trainval_df, test_size=0.15/0.85, stratify=trainval_df['label'], random_state=SEED)

def balanced_sample(d, n_per_class, seed=SEED):
    parts = [d[d['label'] == c].sample(n=min(n_per_class, (d['label'] == c).sum()), random_state=seed)
             for c in (0, 1)]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)

base_df = balanced_sample(train_df, N_BASE_PER_CLASS)     # base d'index, issue du TRAIN
query_df = balanced_sample(test_df, N_QUERY_PER_CLASS)    # requetes, issues du TEST verrouille
# base (train) et requetes (test) sont DISJOINTES -> aucun self-match possible.
base_ids = set(base_df['id'].values)
assert len(base_ids & set(query_df['id'].values)) == 0, "Recouvrement base/requetes inattendu"
print(f"    Base d'index (train) = {len(base_df):,} | Requetes (test) = {len(query_df):,}")

# --------------------------- embeddings ----------------------------
print("[3/6] Extraction des embeddings 768-d...")
base_emb, _ = extract(base_df, want_prob=False)
query_emb, query_prob = extract(query_df, want_prob=True)
base_lab = base_df['label'].values.astype(int)
query_lab = query_df['label'].values.astype(int)

# --------------------------- index FAISS ---------------------------
print("[4/6] Construction de l'index FAISS...")
# Normalisation L2 -> le produit interne (IndexFlatIP) devient la similarite cosinus,
# plus adaptee a des features de CNN que la distance euclidienne brute.
base_emb = np.ascontiguousarray(base_emb, dtype='float32'); faiss.normalize_L2(base_emb)
query_emb = np.ascontiguousarray(query_emb, dtype='float32'); faiss.normalize_L2(query_emb)
# Index plat EXACT (IndexFlatIP) : a quelques dizaines de milliers de vecteurs, la recherche
# exacte est instantanee et sans perte ; inutile de recourir a IVF/PQ (approximatifs).
index = faiss.IndexFlatIP(EMBED_DIM)
index.add(base_emb)
print(f"    Index : IndexFlatIP (exact, cosinus) | vecteurs indexes = {index.ntotal:,}")

# recherche des k voisins (base disjointe des requetes -> pas de self-match a exclure)
sims, nn_idx = index.search(query_emb, K)                 # [Nq, K]
nn_lab = base_lab[nn_idx]                                 # classes vraies des voisins

# --------------------------- ETAPE 2 : metriques -------------------
print("\n========== RETRIEVAL PRECISION ==========")
match = (nn_lab == query_lab[:, None])                    # [Nq, K] voisin partage la classe ?
p_at_5 = match.mean(axis=1)                               # precision@5 par requete
p_at_1 = match[:, 0].astype(float)                        # precision@1 par requete
def block(mask, name):
    print(f"  {name:12s} (n={int(mask.sum()):4d}) : precision@1 = {p_at_1[mask].mean():.4f} | "
          f"precision@5 = {p_at_5[mask].mean():.4f}")
print(f"  GLOBAL       (n={len(query_lab):4d}) : precision@1 = {p_at_1.mean():.4f} | "
      f"precision@5 = {p_at_5.mean():.4f}")
block(query_lab == 1, 'Cancer')
block(query_lab == 0, 'Non-Cancer')

# --------------------------- ETAPE 3 : figures ---------------------
print("\n[5/6] Figures...")
COL = {1: '#e74c3c', 0: '#2ecc71'}   # rouge=cancer, vert=non-cancer

# 3.1 grille qualitative : requetes confiante-cancer / confiante-non-cancer / ambigue
def pick(cond):
    cand = np.where(cond)[0]
    return int(cand[0]) if len(cand) else None
qi_cancer = pick((query_lab == 1) & (query_prob > 0.95))
qi_noncan = pick((query_lab == 0) & (query_prob < 0.05))
qi_ambig = int(np.argmin(np.abs(query_prob - 0.5)))
_picks = [(qi_cancer, 'Confident Cancer'), (qi_noncan, 'Confident Non-Cancer'), (qi_ambig, 'Ambiguous')]
rows, labels_row = [], {}
for _idx, _lab in _picks:
    if _idx is not None and _idx not in labels_row:
        labels_row[_idx] = _lab; rows.append(_idx)

base_imgs = PCamDataset(base_df, TRAIN_DIR, val_tf())
query_imgs = PCamDataset(query_df, TRAIN_DIR, val_tf())
fig, axes = plt.subplots(len(rows), K + 1, figsize=(2.2 * (K + 1), 2.4 * len(rows)))
if len(rows) == 1:
    axes = axes[None, :]
for r, qi in enumerate(rows):
    img, _ = query_imgs[qi]
    ax = axes[r, 0]; ax.imshow(denormalize(img)); ax.axis('off')
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f'QUERY\n{labels_row.get(qi, "")}\nP={query_prob[qi]:.2f} (true={query_lab[qi]})',
                 fontsize=9, color=COL[int(query_lab[qi])], fontweight='bold')
    for j in range(K):
        bi = int(nn_idx[qi, j]); im, _ = base_imgs[bi]
        a = axes[r, j + 1]; a.imshow(denormalize(im))
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(COL[int(base_lab[bi])]); sp.set_linewidth(3)
        a.set_title(f'NN{j+1} sim={sims[qi, j]:.2f}\n({"Cancer" if base_lab[bi] else "Non-Cancer"})',
                    fontsize=8, color=COL[int(base_lab[bi])])
fig.suptitle('Similarity retrieval: query (left) and its 5 nearest neighbours (cosine, ConvNeXt 768-d)',
             fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/01_similarity_retrieval.png', bbox_inches='tight'); plt.close()
print("    [OK] 01_similarity_retrieval.png")

# 3.2 barplot precision@1 / @5, par classe + global
groups = ['Cancer', 'Non-Cancer', 'Global']
masks = [query_lab == 1, query_lab == 0, np.ones(len(query_lab), bool)]
p1 = [p_at_1[m].mean() for m in masks]
p5 = [p_at_5[m].mean() for m in masks]
x = np.arange(len(groups)); w = 0.38
fig, ax = plt.subplots(figsize=(8, 5))
b1 = ax.bar(x - w/2, p1, w, label='precision@1', color='#8172B3')
b2 = ax.bar(x + w/2, p5, w, label='precision@5', color='#C44E52')
ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(0, 1.05)
ax.set_ylabel('Retrieval precision'); ax.set_title(f'Retrieval precision (k={K}, base={index.ntotal:,} train patches)')
ax.legend()
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f'{b.get_height():.3f}',
            ha='center', fontsize=9)
plt.tight_layout(); plt.savefig(f'{FIG}/02_retrieval_precision.png', bbox_inches='tight'); plt.close()
print("    [OK] 02_retrieval_precision.png")

# --------------------------- ETAPE 4 : sauvegarde ------------------
print("[6/6] Sauvegarde...")
summary = {
    'index_type': 'IndexFlatIP (exact, cosine on L2-normalized 768-d embeddings)',
    'n_indexed': int(index.ntotal), 'n_queries': int(len(query_lab)), 'k': K,
    'base_source': 'train split (balanced sample)', 'query_source': 'locked test split (balanced sample)',
    'precision_at_1': {'global': float(p_at_1.mean()),
                       'cancer': float(p_at_1[query_lab == 1].mean()),
                       'non_cancer': float(p_at_1[query_lab == 0].mean())},
    'precision_at_5': {'global': float(p_at_5.mean()),
                       'cancer': float(p_at_5[query_lab == 1].mean()),
                       'non_cancer': float(p_at_5[query_lab == 0].mean())},
    'note': 'Patch-level split (not WSI-level): nearby patches from the same slide may sit in both base and queries, which can slightly inflate precision. Index base limited to PatchCamelyon with binary labels. Proof of concept, not a clinical tool.',
}
json.dump(summary, open(f'{RES}/faiss_similarity.json', 'w'), indent=2)
print(json.dumps(summary, indent=2))
print("\nFigures ->", FIG)
print("DONE")
