"""
Generateur du notebook Kaggle 'cancer_eval_pro.ipynb' (evaluation rigoureuse).
Stdlib uniquement. Produit aussi un mirroir .py pour verification de syntaxe.
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))

CELLS = []
def md(t):   CELLS.append(("markdown", t))
def code(t): CELLS.append(("code", t))

# ----------------------------------------------------------------------------
md(r"""# Evaluation rigoureuse — PatchCamelyon / ConvNeXt-Tiny

**Protocole pro** : split **70/15/15 stratifie** (test **VERROUILLE**), **5-fold CV** (mean ± std),
**modele final** + ouverture unique du test, puis **8 figures** niveau publication.

> Architecture et hyperparametres **IDENTIQUES au repo** (ConvNeXt-Tiny + Residual Head, Focal Loss
> alpha=0.25 gamma=2.0, AdamW lr=1e-4 wd=1e-5, CosineAnnealingLR, AMP, seed=42, TTA x5).
> Seul le **decoupage des donnees** et la **procedure d'evaluation** changent.

**A lancer sur Kaggle (GPU T4)** avec le dataset `histopathologic-cancer-detection` en input.
Conseil : *Save Version -> Save & Run All (Commit)* pour un run de fond robuste au timeout.""")

# ----------------------------------------------------------------------------
code(r"""# Setup Kaggle : on epingle albumentations pour garder l'API d'augmentation IDENTIQUE au repo
!pip install -q "albumentations==1.3.1" """)

# ----------------------------------------------------------------------------
code(r"""import os, json, random, time, pickle
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, brier_score_loss,
                             confusion_matrix, roc_curve, precision_recall_curve,
                             average_precision_score)
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import warnings; warnings.filterwarnings('ignore')   # cache les FutureWarning torch.cuda.amp (le 'rouge' = warnings, PAS des erreurs)

# ---- Reproductibilite (identique a config.seed_everything du repo) ----
SEED = 42
def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
seed_everything(SEED)

# ---- Config ----
# Detection auto du chemin (Kaggle attache la competition sous .../competitions/... OU directement)
_CANDIDATES = [
    '/kaggle/input/competitions/histopathologic-cancer-detection',
    '/kaggle/input/histopathologic-cancer-detection',
]
DATA_DIR  = next((p for p in _CANDIDATES if os.path.exists(f'{p}/train_labels.csv')), _CANDIDATES[0])
TRAIN_DIR = f'{DATA_DIR}/train'
LABELS    = f'{DATA_DIR}/train_labels.csv'
OUT       = '/kaggle/working/evaluation_pro'
print('DATA_DIR =', DATA_DIR)
assert os.path.exists(LABELS), f'train_labels.csv introuvable sous {DATA_DIR}'
for sub in ['splits', 'results', 'results/folds', 'figures']:
    os.makedirs(f'{OUT}/{sub}', exist_ok=True)

IMG_SIZE     = 96
BATCH_SIZE   = 64
NUM_WORKERS  = 2
LR           = 1e-4
WEIGHT_DECAY = 1e-5
# ----- KNOBS (Option B). Reduire si le temps GPU manque -----
N_FOLDS      = 5     # mettre 3 pour aller plus vite
EPOCHS_CV    = 15    # epochs max par pli
EPOCHS_FINAL = 20    # epochs max pour le modele final
PATIENCE     = 4     # early stopping (sur val AUC)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('torch', torch.__version__, '| device', DEVICE)
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))""")

# ----------------------------------------------------------------------------
md(r"""## ETAPE 1 — Split 70 / 15 / 15 stratifie, TEST VERROUILLE
Le test set ne sert **jamais** a l'entrainement, a la selection d'epoch ou au choix d'hyperparametres.
Il est ouvert **une seule fois** a l'ETAPE 3.""")

code(r"""# ============================================================
# ETAPE 1 : split 70/15/15 stratifie, reproductible (seed=42)
# REGLE: le TEST SET est VERROUILLE -> ouvert une seule fois a l'ETAPE 3.
# La selection d'epoch (early stopping) se fait UNIQUEMENT sur la val.
# ============================================================
df = pd.read_csv(LABELS)

# 1) on detache d'abord le TEST (15%), stratifie
trainval_df, test_df = train_test_split(
    df, test_size=0.15, stratify=df['label'], random_state=SEED)

# 2) on coupe trainval en train(70%)/val(15%) du TOTAL
#    val = 0.15/0.85 du trainval pour retomber sur 15% global
val_frac = 0.15 / 0.85
train_df, val_df = train_test_split(
    trainval_df, test_size=val_frac, stratify=trainval_df['label'], random_state=SEED)

train_df.to_csv(f'{OUT}/splits/train.csv', index=False)
val_df.to_csv(f'{OUT}/splits/val.csv', index=False)
test_df.to_csv(f'{OUT}/splits/test.csv', index=False)
trainval_df.to_csv(f'{OUT}/splits/trainval.csv', index=False)

def describe(name, d):
    n = len(d); pos = int(d['label'].sum()); neg = n - pos
    print(f'{name:11s} | n={n:7,} | cancer={pos:7,} ({pos/n*100:5.2f}%) | sain={neg:7,} ({neg/n*100:5.2f}%)')

print('Repartition (verification de la stratification) :')
describe('TOTAL', df)
describe('train(70)', train_df)
describe('val(15)', val_df)
describe('TEST LOCK', test_df)
assert len(train_df) + len(val_df) + len(test_df) == len(df)
print('\n[OK] Splits sauvegardes dans', f'{OUT}/splits/')""")

# ----------------------------------------------------------------------------
md(r"""## Composants partagis — copie FIDELE du repo (datasets.py / model.py / engine.py)
Aucune modification d'architecture ni d'hyperparametres.""")

code(r"""IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def get_transforms(phase='train', img_size=96):
    if phase == 'train':
        return A.Compose([
            A.RandomRotate90(p=0.5), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.Transpose(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=45,
                               border_mode=cv2.BORDER_REFLECT, p=0.5),
            A.OneOf([
                A.ElasticTransform(alpha=120, sigma=120*0.05, p=0.5),
                A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.5),
                A.OpticalDistortion(distort_limit=0.3, shift_limit=0.3, p=0.5),
            ], p=0.3),
            A.OneOf([
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
                A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.5),
            ], p=0.5),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
                A.GaussianBlur(blur_limit=(3, 5), p=0.5),
            ], p=0.2),
            A.CoarseDropout(max_holes=8, max_height=8, max_width=8,
                            min_holes=1, min_height=4, min_width=4, fill_value=0, p=0.2),
            A.Resize(img_size, img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

def get_tta_transforms(img_size=96):
    base = [A.Resize(img_size, img_size), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    return [
        A.Compose(base),
        A.Compose([A.HorizontalFlip(p=1.0)] + base),
        A.Compose([A.VerticalFlip(p=1.0)] + base),
        A.Compose([A.RandomRotate90(p=1.0)] + base),
        A.Compose([A.Transpose(p=1.0)] + base),
    ]

class PCamDataset(Dataset):
    def __init__(self, dframe, img_dir, transform=None):
        self.transform = transform
        self.paths = [os.path.join(img_dir, f'{i}.tif') for i in dframe['id'].values]
        self.labels = dframe['label'].values.astype(np.float32)
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(self.paths[idx]), cv2.COLOR_BGR2RGB)
        if self.transform: img = self.transform(image=img)['image']
        return img, torch.tensor(self.labels[idx], dtype=torch.float32)

class TTADataset(Dataset):
    def __init__(self, dframe, img_dir, tfs):
        self.paths = [os.path.join(img_dir, f'{i}.tif') for i in dframe['id'].values]
        self.labels = dframe['label'].values.astype(np.float32)
        self.tfs = tfs
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(self.paths[idx]), cv2.COLOR_BGR2RGB)
        views = [t(image=img)['image'] for t in self.tfs]
        return torch.stack(views), torch.tensor(self.labels[idx], dtype=torch.float32)

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__(); self.alpha=alpha; self.gamma=gamma; self.reduction=reduction
    def forward(self, inputs, targets):
        if targets.dim()==1: targets=targets.unsqueeze(1)
        if inputs.dim()==1: inputs=inputs.unsqueeze(1)
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce)
        fl = self.alpha*(1-pt)**self.gamma*bce
        return fl.mean() if self.reduction=='mean' else (fl.sum() if self.reduction=='sum' else fl)

class ResidualHead(nn.Module):
    def __init__(self, in_features, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.fc1=nn.Linear(in_features, hidden_dim); self.bn1=nn.BatchNorm1d(hidden_dim)
        self.fc2=nn.Linear(hidden_dim, hidden_dim); self.bn2=nn.BatchNorm1d(hidden_dim)
        self.fc_out=nn.Linear(hidden_dim, 1); self.dropout=nn.Dropout(dropout)
        self.gelu=nn.GELU(); self.shortcut=nn.Linear(in_features, hidden_dim)
    def forward(self, x):
        identity=self.shortcut(x)
        out=self.dropout(self.gelu(self.bn1(self.fc1(x))))
        out=self.bn2(self.fc2(out)); out=out+identity
        out=self.dropout(self.gelu(out))
        return self.fc_out(out)

class CancerClassifier(nn.Module):
    def __init__(self, model_name='convnext_tiny', pretrained=True, dropout=0.3):
        super().__init__()
        self.backbone=timm.create_model(model_name, pretrained=pretrained, num_classes=0, drop_rate=dropout)
        self.head=ResidualHead(self.backbone.num_features, hidden_dim=256, dropout=dropout)
    def forward(self, x): return self.head(self.backbone(x))

def make_loaders(tr_df, va_df):
    tr = DataLoader(PCamDataset(tr_df, TRAIN_DIR, get_transforms('train', IMG_SIZE)),
                    batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    va = DataLoader(PCamDataset(va_df, TRAIN_DIR, get_transforms('val', IMG_SIZE)),
                    batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    return tr, va

def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler):
    model.train(); run=0.0; P=[]; Y=[]
    for images, labels in loader:
        images=images.to(DEVICE, non_blocking=True); labels=labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            out=model(images).squeeze(1); loss=criterion(out, labels)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); scheduler.step()
        run+=loss.item()*images.size(0)
        P.extend(torch.sigmoid(out).detach().float().cpu().numpy()); Y.extend(labels.detach().cpu().numpy())
    P=np.array(P); Y=np.array(Y)
    return run/len(loader.dataset), accuracy_score(Y,(P>0.5).astype(int)), roc_auc_score(Y,P)

@torch.no_grad()
def validate(model, loader, criterion):
    model.eval(); run=0.0; P=[]; Y=[]
    for images, labels in loader:
        images=images.to(DEVICE, non_blocking=True); labels=labels.to(DEVICE, non_blocking=True)
        with torch.cuda.amp.autocast():
            out=model(images).squeeze(1); loss=criterion(out, labels)
        run+=loss.item()*images.size(0)
        P.extend(torch.sigmoid(out).float().cpu().numpy()); Y.extend(labels.cpu().numpy())
    P=np.array(P); Y=np.array(Y)
    return run/len(loader.dataset), accuracy_score(Y,(P>0.5).astype(int)), roc_auc_score(Y,P)

def fit(model, tr_df, va_df, epochs, patience, verbose=True):
    # entrainement avec EARLY STOPPING sur la VAL (jamais sur le test)
    tr, va = make_loaders(tr_df, va_df)
    crit=FocalLoss(0.25, 2.0)
    opt=torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9,0.999))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs*len(tr), eta_min=1e-7)
    scaler=torch.cuda.amp.GradScaler()
    hist={'train_loss':[],'val_loss':[],'train_auc':[],'val_auc':[]}
    best=0.0; best_state=None; wait=0
    for ep in range(1, epochs+1):
        tl,ta,tau = train_one_epoch(model, tr, crit, opt, sched, scaler)
        vl,va_,vau = validate(model, va, crit)
        hist['train_loss'].append(tl); hist['val_loss'].append(vl)
        hist['train_auc'].append(tau); hist['val_auc'].append(vau)
        if verbose: print(f'  ep{ep:02d} train_auc={tau:.4f} val_auc={vau:.4f} val_loss={vl:.4f}')
        if vau>best:
            best=vau; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; wait=0
        else:
            wait+=1
            if wait>=patience:
                if verbose: print(f'  early stop @ ep{ep}')
                break
    model.load_state_dict(best_state)
    return model, best, hist

@torch.no_grad()
def predict_tta(model, dframe):
    ld=DataLoader(TTADataset(dframe, TRAIN_DIR, get_tta_transforms(IMG_SIZE)),
                  batch_size=32, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    model.eval(); probs=[]; ys=[]
    for batch, labels in tqdm(ld, desc='TTA'):
        n=batch.shape[1]; bp=[]
        for i in range(n):
            with torch.cuda.amp.autocast():
                out=model(batch[:,i].to(DEVICE)).squeeze(1)
            bp.append(torch.sigmoid(out).float().cpu().numpy())
        probs.extend(np.mean(bp, axis=0)); ys.extend(labels.numpy())
    return np.array(ys), np.array(probs)

@torch.no_grad()
def predict_plain(model, dframe):
    ld=DataLoader(PCamDataset(dframe, TRAIN_DIR, get_transforms('val', IMG_SIZE)),
                  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    model.eval(); probs=[]; ys=[]
    for images, labels in tqdm(ld, desc='plain'):
        with torch.cuda.amp.autocast():
            out=model(images.to(DEVICE)).squeeze(1)
        probs.extend(torch.sigmoid(out).float().cpu().numpy()); ys.extend(labels.numpy())
    return np.array(ys), np.array(probs)

def metrics_from(y, p, thr=0.5):
    pred=(p>thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        'AUC': float(roc_auc_score(y, p)),
        'Accuracy': float(accuracy_score(y, pred)),
        'F1': float(f1_score(y, pred)),
        'Brier': float(brier_score_loss(y, p)),
        'Sensitivity': float(tp/(tp+fn)),
        'Specificity': float(tn/(tn+fp)),
    }

KEYS=['AUC','Accuracy','F1','Brier','Sensitivity','Specificity']
print('[OK] Composants definis (archi/hyperparametres identiques au repo).')""")

# ----------------------------------------------------------------------------
md(r"""## ETAPE 2 — Stratified 5-fold Cross-Validation (sur train+val, hors test)
Memes hyperparametres. Early stopping sur la val du pli. Metriques **avec TTA x5**.
Sauvegarde **par pli** -> reprise possible si la session coupe.""")

code(r"""# ============================================================
# ETAPE 2 : 5-fold CV sur TRAIN+VAL (le test reste verrouille)
# ============================================================
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
X = trainval_df.reset_index(drop=True); y = X['label'].values

for k,(tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    fp = f'{OUT}/results/folds/fold_{k}.pkl'
    if os.path.exists(fp):
        print(f'FOLD {k}: deja calcule -> skip'); continue
    print(f'\n===== FOLD {k}/{N_FOLDS} =====')
    seed_everything(SEED)                      # meme initialisation a chaque pli
    tr_df = X.iloc[tr_idx]; va_df = X.iloc[va_idx]
    model = CancerClassifier(pretrained=True, dropout=0.3).to(DEVICE)
    model, best_va, hist = fit(model, tr_df, va_df, EPOCHS_CV, PATIENCE)
    yv, pv = predict_tta(model, va_df)          # eval du pli AVEC TTA x5
    m = metrics_from(yv, pv)
    fr, tpr, _ = roc_curve(yv, pv)
    pickle.dump({'metrics':m, 'hist':hist, 'roc':(fr, tpr, m['AUC'])}, open(fp, 'wb'))
    print('  ->', {kk: round(vv,4) for kk,vv in m.items()})
    del model; torch.cuda.empty_cache()

# ---- agregation mean +/- std a partir des fichiers par pli ----
folds = [pickle.load(open(f'{OUT}/results/folds/fold_{k}.pkl','rb')) for k in range(1, N_FOLDS+1)]
fold_metrics   = [f['metrics'] for f in folds]
fold_histories = [f['hist']    for f in folds]
fold_roc       = [f['roc']     for f in folds]
cv_summary = {kk: (float(np.mean([fm[kk] for fm in fold_metrics])),
                   float(np.std ([fm[kk] for fm in fold_metrics]))) for kk in KEYS}

print('\n===== CROSS-VALIDATION (mean +/- std,', N_FOLDS, 'plis) =====')
for kk in KEYS:
    mu, sd = cv_summary[kk]; print(f'  {kk:12s} = {mu:.4f} +/- {sd:.4f}')
json.dump({'folds':fold_metrics, 'summary':cv_summary},
          open(f'{OUT}/results/cv_results.json','w'), indent=2)
print('[OK] CV sauvegardee.')""")

# ----------------------------------------------------------------------------
md(r"""## ETAPE 3 — Modele final + ouverture du TEST VERROUILLE (une seule fois)
Train sur **train (70%)**, early stopping sur **val (15%)**, puis test sur le **test (15%)** — avec et sans TTA.""")

code(r"""# ============================================================
# ETAPE 3 : modele final + test verrouille
# ============================================================
seed_everything(SEED)
final_model = CancerClassifier(pretrained=True, dropout=0.3).to(DEVICE)
final_model, best_val, final_hist = fit(final_model, train_df, val_df, EPOCHS_FINAL, PATIENCE)
print('  best val AUC =', round(best_val, 4))

print('\n>>> OUVERTURE DU TEST VERROUILLE (', len(test_df), 'images ) — une seule fois')
yt, pt_tta = predict_tta(final_model, test_df)
_,  pt_pl  = predict_plain(final_model, test_df)
test_tta = metrics_from(yt, pt_tta)
test_pl  = metrics_from(yt, pt_pl)

np.savez(f'{OUT}/results/test_predictions.npz', y=yt, p_tta=pt_tta, p_plain=pt_pl)
json.dump({'test_tta':test_tta, 'test_plain':test_pl, 'best_val_auc':float(best_val)},
          open(f'{OUT}/results/test_results.json','w'), indent=2)
pickle.dump(final_hist, open(f'{OUT}/results/final_hist.pkl','wb'))
torch.save(final_model.state_dict(), f'{OUT}/results/final_model.pth')

# ---- tableau recap ----
print('\n================= RECAP =================')
print(f'{"Metric":12s} | {"CV (mean+/-std)":>18s} | {"Test TTA":>9s} | {"Test noTTA":>10s}')
rows=[]
for kk in KEYS:
    mu, sd = cv_summary[kk]
    print(f'{kk:12s} | {mu:8.4f}+/-{sd:6.4f} | {test_tta[kk]:9.4f} | {test_pl[kk]:10.4f}')
    rows.append([kk, f'{mu:.4f}+/-{sd:.4f}', f'{test_tta[kk]:.4f}', f'{test_pl[kk]:.4f}'])
pd.DataFrame(rows, columns=['metric','CV_mean_std','Test_TTA','Test_noTTA']).to_csv(
    f'{OUT}/results/recap_table.csv', index=False)
print('[OK] Recap + modele final sauvegardes.')""")

# ----------------------------------------------------------------------------
md(r"""## ETAPE 4 — Figures niveau publication (DPI 300)
Sauvees dans `evaluation_pro/figures/`.""")

code(r"""# Style epure + rechargement des resultats (rend les figures rejouables seules)
plt.rcParams.update({
    'figure.dpi':110, 'savefig.dpi':300, 'font.size':11, 'axes.titlesize':13,
    'axes.titleweight':'bold', 'axes.grid':True, 'grid.alpha':0.3,
    'axes.facecolor':'white', 'figure.facecolor':'white', 'savefig.facecolor':'white',
})
FIG = f'{OUT}/figures'
cv = json.load(open(f'{OUT}/results/cv_results.json'))
fold_metrics = cv['folds']; cv_summary = {k:tuple(v) for k,v in cv['summary'].items()}
folds = [pickle.load(open(f'{OUT}/results/folds/fold_{k}.pkl','rb')) for k in range(1, N_FOLDS+1)]
fold_histories = [f['hist'] for f in folds]; fold_roc = [f['roc'] for f in folds]
tr = np.load(f'{OUT}/results/test_predictions.npz'); yt=tr['y']; pt_tta=tr['p_tta']; pt_pl=tr['p_plain']
res = json.load(open(f'{OUT}/results/test_results.json')); test_tta=res['test_tta']; test_pl=res['test_plain']
KEYS=['AUC','Accuracy','F1','Brier','Sensitivity','Specificity']

# 4.1 boxplot des 6 metriques sur les plis
data=[[fm[k] for fm in fold_metrics] for k in KEYS]
fig,ax=plt.subplots(figsize=(9,5))
bp=ax.boxplot(data, patch_artist=True, showmeans=True)
for patch in bp['boxes']: patch.set_facecolor('#4C72B0'); patch.set_alpha(0.6)
ax.set_xticks(range(1,len(KEYS)+1)); ax.set_xticklabels(KEYS, rotation=20)
ax.set_ylabel('Score'); ax.set_title(f'Cross-Validation Stability across {N_FOLDS} folds')
plt.tight_layout(); plt.savefig(f'{FIG}/01_cv_boxplot.png', bbox_inches='tight'); plt.close()
print('[OK] 01_cv_boxplot.png')

# 4.2 ROC CV + bande +/-1 std
mean_fpr=np.linspace(0,1,200); tprs=[]
fig,ax=plt.subplots(figsize=(7,7))
for i,(fpr,tprr,a) in enumerate(fold_roc,1):
    ax.plot(fpr,tprr,alpha=0.3,lw=1,label=f'Fold {i} (AUC={a:.4f})')
    it=np.interp(mean_fpr,fpr,tprr); it[0]=0.0; tprs.append(it)
mean_tpr=np.mean(tprs,axis=0); mean_tpr[-1]=1.0; std_tpr=np.std(tprs,axis=0)
mu,sd=cv_summary['AUC']
ax.plot(mean_fpr,mean_tpr,color='navy',lw=2.5,label=f'Mean ROC (AUC={mu:.4f}+/-{sd:.4f})')
ax.fill_between(mean_fpr, np.maximum(mean_tpr-std_tpr,0), np.minimum(mean_tpr+std_tpr,1),
                color='grey', alpha=0.3, label='+/-1 std')
ax.plot([0,1],[0,1],'--',color='red',lw=1,label='Random')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC — 5-fold CV with confidence band'); ax.legend(loc='lower right', fontsize=8)
plt.tight_layout(); plt.savefig(f'{FIG}/02_roc_cv_confidence.png', bbox_inches='tight'); plt.close()
print('[OK] 02_roc_cv_confidence.png')""")

code(r"""from matplotlib.gridspec import GridSpec
# 4.3 calibration (reliability) sur le test verrouille + histo des probas dessous
frac_pos, mean_pred = calibration_curve(yt, pt_tta, n_bins=10, strategy='uniform')
fig=plt.figure(figsize=(7,8)); gs=GridSpec(3,1,height_ratios=[3,0.12,1.1],hspace=0.05)
ax=fig.add_subplot(gs[0])
ax.plot([0,1],[0,1],'--',color='grey',label='Perfectly calibrated')
ax.plot(mean_pred,frac_pos,'o-',color='#C44E52',lw=2,label=f"Model (Brier={test_tta['Brier']:.4f})")
ax.set_ylabel('Fraction of positives'); ax.set_title('Calibration — locked test set'); ax.legend(loc='upper left')
plt.setp(ax.get_xticklabels(), visible=False)
ax2=fig.add_subplot(gs[2], sharex=ax)
ax2.hist(pt_tta, bins=20, color='#4C72B0', alpha=0.75)
ax2.set_xlabel('Predicted probability'); ax2.set_ylabel('Count')
plt.savefig(f'{FIG}/03_calibration_reliability.png', bbox_inches='tight'); plt.close()
print('[OK] 03_calibration_reliability.png')

# 4.4 matrice de confusion test (counts + normalisee) + sens/spec
pred=(pt_tta>0.5).astype(int); cm=confusion_matrix(yt,pred); cmn=cm/cm.sum(axis=1,keepdims=True)
fig,axs=plt.subplots(1,2,figsize=(12,5))
for a,(M,mode,title) in zip(axs,[(cm,'d','Counts'),(cmn,'p','Normalized')]):
    a.imshow(M,cmap='Blues'); a.set_xticks([0,1]); a.set_yticks([0,1])
    a.set_xticklabels(['Non-Cancer','Cancer']); a.set_yticklabels(['Non-Cancer','Cancer'])
    a.set_xlabel('Predicted'); a.set_ylabel('Actual'); a.set_title(f'Confusion Matrix ({title})')
    for r in range(2):
        for c in range(2):
            txt=f'{M[r,c]:,}' if mode=='d' else f'{M[r,c]*100:.2f}%'
            a.text(c,r,txt,ha='center',va='center',fontweight='bold',
                   color='white' if M[r,c]>M.max()*0.5 else 'black')
fig.suptitle(f"Locked Test — Sensitivity={test_tta['Sensitivity']:.4f} | Specificity={test_tta['Specificity']:.4f}",
             fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/04_confusion_matrix_test.png', bbox_inches='tight'); plt.close()
print('[OK] 04_confusion_matrix_test.png')""")

code(r"""# 4.5 Precision-Recall (test) + AP
prec,rec,_=precision_recall_curve(yt,pt_tta); ap=average_precision_score(yt,pt_tta)
fig,ax=plt.subplots(figsize=(7,6))
ax.plot(rec,prec,color='#55A868',lw=2,label=f'PR curve (AP={ap:.4f})')
ax.fill_between(rec,prec,alpha=0.2,color='#55A868')
ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_title('Precision-Recall — locked test')
ax.legend(loc='lower left')
plt.tight_layout(); plt.savefig(f'{FIG}/05_precision_recall_test.png', bbox_inches='tight'); plt.close()
print('[OK] 05_precision_recall_test.png')

# 4.6 distribution des probas par classe vraie + seuil 0.5
fig,ax=plt.subplots(figsize=(8,5))
ax.hist(pt_tta[yt==0], bins=50, alpha=0.6, color='#2ecc71', label='True Non-Cancer')
ax.hist(pt_tta[yt==1], bins=50, alpha=0.6, color='#e74c3c', label='True Cancer')
ax.axvline(0.5, color='black', ls='--', lw=2, label='Threshold 0.5')
ax.set_xlabel('Predicted P(Cancer)'); ax.set_ylabel('Count')
ax.set_title('Predicted probability by true class — locked test'); ax.legend()
plt.tight_layout(); plt.savefig(f'{FIG}/06_proba_distribution_by_class.png', bbox_inches='tight'); plt.close()
print('[OK] 06_proba_distribution_by_class.png')

# 4.7 barplot TTA vs sans TTA (6 metriques)
x=np.arange(len(KEYS)); w=0.38
fig,ax=plt.subplots(figsize=(10,5))
b1=ax.bar(x-w/2,[test_pl[k] for k in KEYS],w,label='No TTA',color='#8172B3')
b2=ax.bar(x+w/2,[test_tta[k] for k in KEYS],w,label='TTA x5',color='#C44E52')
ax.set_xticks(x); ax.set_xticklabels(KEYS, rotation=20); ax.set_ylabel('Score')
ax.set_title('Locked test: TTA x5 vs single forward'); ax.legend()
for b in list(b1)+list(b2):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.004, f'{b.get_height():.3f}', ha='center', fontsize=7)
plt.tight_layout(); plt.savefig(f'{FIG}/07_tta_gain_comparison.png', bbox_inches='tight'); plt.close()
print('[OK] 07_tta_gain_comparison.png')""")

code(r"""# 4.8 courbes d'apprentissage CV : Loss et AUC, train vs val, bande +/-std entre plis
def stack(metric):
    curves=[h[metric] for h in fold_histories]; L=min(len(c) for c in curves)
    return np.array([c[:L] for c in curves]), np.arange(1,L+1)
fig,axs=plt.subplots(1,2,figsize=(13,5))
for ax,(mtr,mva,title,ylab) in zip(
        axs,[('train_loss','val_loss','Loss','Loss'),('train_auc','val_auc','AUC','AUC')]):
    Mtr,ep=stack(mtr); Mva,_=stack(mva)
    ax.plot(ep,Mtr.mean(0),color='#4C72B0',lw=2,label='Train')
    ax.fill_between(ep,Mtr.mean(0)-Mtr.std(0),Mtr.mean(0)+Mtr.std(0),color='#4C72B0',alpha=0.2)
    ax.plot(ep,Mva.mean(0),color='#C44E52',lw=2,label='Val')
    ax.fill_between(ep,Mva.mean(0)-Mva.std(0),Mva.mean(0)+Mva.std(0),color='#C44E52',alpha=0.2)
    ax.set_xlabel('Epoch'); ax.set_ylabel(ylab); ax.set_title(f'{title} (mean +/- std across folds)'); ax.legend()
fig.suptitle('Learning curves across CV folds (overfitting check)', fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/08_learning_curves_cv.png', bbox_inches='tight'); plt.close()
print('[OK] 08_learning_curves_cv.png')
print('\nFigures generees :', sorted(os.listdir(FIG)))""")

# ----------------------------------------------------------------------------
md(r"""## ETAPE 5 — Recap
- Tableau : `evaluation_pro/results/recap_table.csv`
- Metriques : `cv_results.json`, `test_results.json`
- 8 figures : `evaluation_pro/figures/01..08_*.png`
- Modele final : `evaluation_pro/results/final_model.pth`

**Pour recuperer le tout** : onglet *Output* du notebook Kaggle -> telecharge le dossier `evaluation_pro/`.""")

code(r"""# ============================================================
# EXPORT : zip leger (figures + tableaux) -> telechargement 1 clic
# ============================================================
import shutil
from IPython.display import FileLink
bundle = '/kaggle/working/evaluation_pro_bundle'
shutil.rmtree(bundle, ignore_errors=True)
shutil.copytree(f'{OUT}/figures', f'{bundle}/figures', dirs_exist_ok=True)
os.makedirs(f'{bundle}/results', exist_ok=True)
for _f in ['cv_results.json', 'test_results.json', 'recap_table.csv']:
    _src = f'{OUT}/results/{_f}'
    if os.path.exists(_src):
        shutil.copy(_src, f'{bundle}/results/{_f}')
zip_path = shutil.make_archive('/kaggle/working/evaluation_pro_bundle', 'zip', bundle)
print('OK ->', zip_path, '(', round(os.path.getsize(zip_path)/1e6, 2), 'MB )')
FileLink(zip_path)""")

# ============================================================================
# Build .ipynb
# ============================================================================
def to_source(t):
    return t.splitlines(keepends=True)

nb = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4, "nbformat_minor": 5,
}
for kind, text in CELLS:
    if kind == "markdown":
        nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": to_source(text)})
    else:
        nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None,
                            "outputs": [], "source": to_source(text)})

ipynb_path = os.path.join(HERE, "cancer_eval_pro.ipynb")
with open(ipynb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

# Mirroir .py (verification de syntaxe ; on neutralise les magics '!')
flat = []
for kind, text in CELLS:
    if kind != "code":
        continue
    for line in text.splitlines():
        flat.append(("# " + line) if line.lstrip().startswith("!") else line)
    flat.append("")
flat_path = os.path.join(HERE, "cancer_eval_pro_flat.py")
with open(flat_path, "w", encoding="utf-8") as f:
    f.write("\n".join(flat))

print("WROTE", ipynb_path)
print("WROTE", flat_path)
print("cells:", len(CELLS))
