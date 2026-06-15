"""
Figures POLIES (niveau publication) pour l'evaluation rigoureuse.
Relit les resultats deja calcules (cv_results.json, results/folds/*.pkl,
test_predictions.npz) et regenere les 8 figures avec :
  - zoom des axes 0.95-1.0 (ROC, boxplot, barplot TTA)
  - Brier separe des metriques "plus haut = mieux"
  - legende "matrice normalisee par ligne (= recall)"
  - ECE (Expected Calibration Error) sur la calibration
  - intervalles de confiance bootstrap (95%) sur le gain TTA

NE NECESSITE NI GPU NI DONNEES : juste numpy / matplotlib / scikit-learn.

Usage script (local) :   python make_figures_pro.py  <chemin/vers/evaluation_pro>
Usage cellule Kaggle  :   colle ce fichier dans une cellule (ROOT = /kaggle/working/evaluation_pro par defaut).
"""
import sys, os, json, pickle, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.metrics import (roc_curve, precision_recall_curve, average_precision_score,
                             confusion_matrix, roc_auc_score, accuracy_score, f1_score,
                             brier_score_loss)
from sklearn.calibration import calibration_curve

# --- racine des resultats (Kaggle par defaut ; override par argument si dossier valide) ---
ROOT = '/kaggle/working/evaluation_pro'
if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
    ROOT = sys.argv[1]
FIG = f'{ROOT}/figures'
os.makedirs(FIG, exist_ok=True)

KEYS = ['AUC', 'Accuracy', 'F1', 'Brier', 'Sensitivity', 'Specificity']
HI   = ['AUC', 'Accuracy', 'F1', 'Sensitivity', 'Specificity']   # plus haut = mieux

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'font.size': 11, 'axes.titlesize': 13,
    'axes.titleweight': 'bold', 'axes.grid': True, 'grid.alpha': 0.3,
    'axes.facecolor': 'white', 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})

# ---------- chargement des resultats ----------
cv = json.load(open(f'{ROOT}/results/cv_results.json'))
fold_metrics = cv['folds']
cv_summary = {k: tuple(v) for k, v in cv['summary'].items()}
fold_files = sorted(glob.glob(f'{ROOT}/results/folds/fold_*.pkl'))
folds = [pickle.load(open(fp, 'rb')) for fp in fold_files]
fold_roc = [f['roc'] for f in folds]
fold_hist = [f['hist'] for f in folds]
N = len(folds)
tr = np.load(f'{ROOT}/results/test_predictions.npz')
yt, pt, pp = tr['y'], tr['p_tta'], tr['p_plain']
tres = json.load(open(f'{ROOT}/results/test_results.json'))
test_tta, test_pl = tres['test_tta'], tres['test_plain']
print(f'[load] {N} plis | test={len(yt):,} images | racine={ROOT}')


# ---------- helpers ----------
def metrics_from(y, p, thr=0.5):
    pred = (p > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {'AUC': roc_auc_score(y, p), 'Accuracy': accuracy_score(y, pred),
            'F1': f1_score(y, pred), 'Brier': brier_score_loss(y, p),
            'Sensitivity': tp / (tp + fn), 'Specificity': tn / (tn + fp)}

def ece(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0; n = len(y)
    for i in range(n_bins):
        m = (p > bins[i]) & (p <= bins[i + 1]) if i > 0 else (p >= bins[i]) & (p <= bins[i + 1])
        if m.sum() == 0:
            continue
        e += abs(y[m].mean() - p[m].mean()) * m.sum() / n
    return e

def bootstrap_ci(y, pred_dict, n=300, seed=42):
    rng = np.random.RandomState(seed); n_obs = len(y)
    acc = {name: {k: [] for k in KEYS} for name in pred_dict}
    for _ in range(n):
        idx = rng.choice(n_obs, n_obs, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        ys = y[idx]
        for name, p in pred_dict.items():
            m = metrics_from(ys, p[idx])
            for k in KEYS:
                acc[name][k].append(m[k])
    return {name: {k: (float(np.percentile(acc[name][k], 2.5)),
                       float(np.percentile(acc[name][k], 97.5))) for k in KEYS}
            for name in pred_dict}

print('[bootstrap] calcul des IC 95% sur le test (peut prendre ~30 s)...')
ci = bootstrap_ci(yt, {'plain': pp, 'tta': pt}, n=300)


# ---------- 01 : boxplot CV (Brier separe + zoom) ----------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={'width_ratios': [5, 1.3]})
bp = axL.boxplot([[fm[k] for fm in fold_metrics] for k in HI], patch_artist=True, showmeans=True)
for b in bp['boxes']:
    b.set_facecolor('#4C72B0'); b.set_alpha(0.6)
axL.set_xticks(range(1, len(HI) + 1)); axL.set_xticklabels(HI, rotation=15)
axL.set_ylim(0.95, 1.0); axL.set_ylabel('Score (higher is better)')
axL.set_title(f'CV stability — {N} folds (zoom 0.95-1.0)')
bpB = axR.boxplot([[fm['Brier'] for fm in fold_metrics]], patch_artist=True, showmeans=True)
for b in bpB['boxes']:
    b.set_facecolor('#C44E52'); b.set_alpha(0.6)
axR.set_xticks([1]); axR.set_xticklabels(['Brier']); axR.set_ylabel('Brier (lower is better)')
axR.set_title('Brier')
fig.suptitle('Cross-Validation Stability across folds', fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/01_cv_boxplot.png', bbox_inches='tight'); plt.close()
print('[OK] 01_cv_boxplot.png')

# ---------- 02 : ROC CV (full + zoom coin) ----------
mean_fpr = np.linspace(0, 1, 500); tprs = []
fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 6))
for i, (fpr, tprr, a) in enumerate(fold_roc, 1):
    a0.plot(fpr, tprr, alpha=0.3, lw=1, label=f'Fold {i} (AUC={a:.4f})')
    it = np.interp(mean_fpr, fpr, tprr); it[0] = 0.0; tprs.append(it)
mean_tpr = np.mean(tprs, 0); mean_tpr[-1] = 1.0; std_tpr = np.std(tprs, 0)
mu, sd = cv_summary['AUC']
for ax in (a0, a1):
    ax.plot(mean_fpr, mean_tpr, color='navy', lw=2.5, label=f'Mean ROC (AUC={mu:.4f}+/-{sd:.4f})')
    ax.fill_between(mean_fpr, np.clip(mean_tpr - std_tpr, 0, 1), np.clip(mean_tpr + std_tpr, 0, 1),
                    color='grey', alpha=0.35, label='+/-1 std')
    ax.plot([0, 1], [0, 1], '--', color='red', lw=1)
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
a0.set_title('ROC — 5-fold CV (full)'); a0.legend(loc='lower right', fontsize=8)
a1.set_xlim(0, 0.10); a1.set_ylim(0.90, 1.0); a1.set_title('ROC — zoom (top-left corner)')
a1.legend(loc='lower right', fontsize=8)
plt.tight_layout(); plt.savefig(f'{FIG}/02_roc_cv_confidence.png', bbox_inches='tight'); plt.close()
print('[OK] 02_roc_cv_confidence.png')

# ---------- 03 : calibration + ECE ----------
e = ece(yt, pt, 10)
frac_pos, mean_pred = calibration_curve(yt, pt, n_bins=10, strategy='uniform')
fig = plt.figure(figsize=(7, 8)); gs = GridSpec(3, 1, height_ratios=[3, 0.12, 1.1], hspace=0.05)
ax = fig.add_subplot(gs[0])
ax.plot([0, 1], [0, 1], '--', color='grey', label='Perfectly calibrated')
ax.plot(mean_pred, frac_pos, 'o-', color='#C44E52', lw=2,
        label=f"Model (Brier={test_tta['Brier']:.4f}, ECE={e:.4f})")
ax.set_ylabel('Fraction of positives'); ax.set_title('Calibration — locked test set')
ax.legend(loc='upper left'); plt.setp(ax.get_xticklabels(), visible=False)
ax2 = fig.add_subplot(gs[2], sharex=ax)
ax2.hist(pt, bins=20, color='#4C72B0', alpha=0.75)
ax2.set_xlabel('Predicted probability'); ax2.set_ylabel('Count')
plt.savefig(f'{FIG}/03_calibration_reliability.png', bbox_inches='tight'); plt.close()
print(f'[OK] 03_calibration_reliability.png (ECE={e:.4f})')

# ---------- 04 : confusion test (legende clarifiee) ----------
pred = (pt > 0.5).astype(int); cm = confusion_matrix(yt, pred); cmn = cm / cm.sum(1, keepdims=True)
fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))
for a, (M, mode, title) in zip(axs, [(cm, 'd', 'Counts'),
                                      (cmn, 'p', 'Normalized by row (= recall per class)')]):
    a.imshow(M, cmap='Blues'); a.set_xticks([0, 1]); a.set_yticks([0, 1])
    a.set_xticklabels(['Non-Cancer', 'Cancer']); a.set_yticklabels(['Non-Cancer', 'Cancer'])
    a.set_xlabel('Predicted'); a.set_ylabel('Actual'); a.set_title(f'Confusion Matrix — {title}')
    for r in range(2):
        for c in range(2):
            txt = f'{M[r, c]:,}' if mode == 'd' else f'{M[r, c] * 100:.2f}%'
            a.text(c, r, txt, ha='center', va='center', fontweight='bold',
                   color='white' if M[r, c] > M.max() * 0.5 else 'black')
fig.suptitle(f"Locked Test — Sensitivity={test_tta['Sensitivity']:.4f} | "
             f"Specificity={test_tta['Specificity']:.4f}\n"
             f"(rows normalized = recall, NOT precision/PPV)", fontweight='bold', fontsize=12)
plt.tight_layout(); plt.savefig(f'{FIG}/04_confusion_matrix_test.png', bbox_inches='tight'); plt.close()
print('[OK] 04_confusion_matrix_test.png')

# ---------- 05 : Precision-Recall + baseline prevalence ----------
prec, rec, _ = precision_recall_curve(yt, pt); ap = average_precision_score(yt, pt); prev = float(yt.mean())
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(rec, prec, color='#55A868', lw=2, label=f'PR curve (AP={ap:.4f})')
ax.fill_between(rec, prec, alpha=0.2, color='#55A868')
ax.axhline(prev, ls='--', color='grey', label=f'Random baseline (prevalence={prev:.3f})')
ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_ylim(0.35, 1.01)
ax.set_title('Precision-Recall — locked test'); ax.legend(loc='lower left')
plt.tight_layout(); plt.savefig(f'{FIG}/05_precision_recall_test.png', bbox_inches='tight'); plt.close()
print('[OK] 05_precision_recall_test.png')

# ---------- 06 : distribution des probas (lineaire + log) ----------
fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 5))
for ax, logy, ttl in [(a0, False, 'linear'), (a1, True, 'log scale (reveals residual errors)')]:
    ax.hist(pt[yt == 0], bins=50, alpha=0.6, color='#2ecc71', label='True Non-Cancer')
    ax.hist(pt[yt == 1], bins=50, alpha=0.6, color='#e74c3c', label='True Cancer')
    ax.axvline(0.5, color='black', ls='--', lw=2, label='Threshold 0.5')
    if logy:
        ax.set_yscale('log')
    ax.set_xlabel('Predicted P(Cancer)'); ax.set_ylabel('Count')
    ax.set_title(f'By true class — {ttl}'); ax.legend()
fig.suptitle('Predicted probability by true class — locked test', fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/06_proba_distribution_by_class.png', bbox_inches='tight'); plt.close()
print('[OK] 06_proba_distribution_by_class.png')

# ---------- 07 : gain TTA (Brier separe + zoom + IC bootstrap 95%) ----------
x = np.arange(len(HI)); w = 0.38
fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={'width_ratios': [5, 1.3]})
for name, off, col, lab in [('plain', -w / 2, '#8172B3', 'No TTA'), ('tta', w / 2, '#C44E52', 'TTA x5')]:
    res = test_pl if name == 'plain' else test_tta
    vals = [res[k] for k in HI]
    lo = np.array([res[k] - ci[name][k][0] for k in HI])
    hi = np.array([ci[name][k][1] - res[k] for k in HI])
    axL.bar(x + off, vals, w, yerr=[lo, hi], capsize=3, label=lab, color=col)
axL.set_xticks(x); axL.set_xticklabels(HI, rotation=15); axL.set_ylim(0.95, 1.0)
axL.set_ylabel('Score (zoom; 95% bootstrap CI)')
axL.set_title('TTA x5 vs single forward (higher = better)'); axL.legend()
for name, off, col, lab in [('plain', -w / 2, '#8172B3', 'No TTA'), ('tta', w / 2, '#C44E52', 'TTA x5')]:
    res = test_pl if name == 'plain' else test_tta
    v = res['Brier']; clo, chi = ci[name]['Brier']
    axR.bar(off, v, w, yerr=[[v - clo], [chi - v]], capsize=3, color=col, label=lab)
axR.set_xlim(-0.5, 0.5); axR.set_xticks([0]); axR.set_xticklabels(['Brier'])
axR.set_title('Brier (lower = better)')
fig.suptitle('Locked test: TTA x5 vs single forward (95% bootstrap CI)', fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/07_tta_gain_comparison.png', bbox_inches='tight'); plt.close()
print('[OK] 07_tta_gain_comparison.png')

# ---------- 08 : courbes d'apprentissage CV (AUC zoomee) ----------
def stack(metric):
    curves = [h[metric] for h in fold_hist]; L = min(len(c) for c in curves)
    return np.array([c[:L] for c in curves]), np.arange(1, L + 1)
fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for ax, (mtr, mva, title, ylab, zoom) in zip(
        axs, [('train_loss', 'val_loss', 'Loss', 'Loss', None),
              ('train_auc', 'val_auc', 'AUC', 'AUC', (0.90, 1.0))]):
    Mtr, ep = stack(mtr); Mva, _ = stack(mva)
    ax.plot(ep, Mtr.mean(0), color='#4C72B0', lw=2, label='Train')
    ax.fill_between(ep, Mtr.mean(0) - Mtr.std(0), Mtr.mean(0) + Mtr.std(0), color='#4C72B0', alpha=0.2)
    ax.plot(ep, Mva.mean(0), color='#C44E52', lw=2, label='Val')
    ax.fill_between(ep, Mva.mean(0) - Mva.std(0), Mva.mean(0) + Mva.std(0), color='#C44E52', alpha=0.2)
    ax.set_xlabel('Epoch'); ax.set_ylabel(ylab); ax.set_title(f'{title} (mean +/- std across folds)')
    ax.legend()
    if zoom:
        ax.set_ylim(*zoom)
fig.suptitle('Learning curves across CV folds (overfitting check)', fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/08_learning_curves_cv.png', bbox_inches='tight'); plt.close()
print('[OK] 08_learning_curves_cv.png')

print('\nFigures POLIES regenerees dans', FIG)
print(sorted(os.listdir(FIG)))
