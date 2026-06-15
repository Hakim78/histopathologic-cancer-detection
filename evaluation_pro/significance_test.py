"""
Test de significativite du gain TTA x5 vs forward simple, sur le TEST VERROUILLE.
Reutilise results/test_predictions.npz (y, p_tta, p_plain) — pas de GPU, pas de donnees.

- Bootstrap APPARIE (meme reechantillon pour les 2 modeles) sur la DIFFERENCE de chaque
  metrique -> IC 95% de la difference + p-value bootstrap bilaterale.
- Test de DeLong (apparie, avec covariance) pour la difference d'AUC -> z + p-value.
  Reference : Sun & Xu, "Fast implementation of DeLong's algorithm" (2014).

Usage script (local) : python significance_test.py <chemin/vers/evaluation_pro>
Usage cellule Kaggle : colle ce fichier dans une cellule (ROOT=/kaggle/working/evaluation_pro par defaut).
"""
import sys, os, json
import numpy as np
from scipy.stats import norm
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                             brier_score_loss, confusion_matrix)

ROOT = '/kaggle/working/evaluation_pro'
if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
    ROOT = sys.argv[1]

tr = np.load(f'{ROOT}/results/test_predictions.npz')
y = tr['y'].astype(int); p_tta = tr['p_tta']; p_plain = tr['p_plain']
print(f'[load] test={len(y):,} images | positifs={int(y.sum()):,} | racine={ROOT}')

KEYS = ['AUC', 'Accuracy', 'F1', 'Brier', 'Sensitivity', 'Specificity']

def metrics_from(yy, p, thr=0.5):
    pred = (p > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yy, pred).ravel()
    return {'AUC': roc_auc_score(yy, p), 'Accuracy': accuracy_score(yy, pred),
            'F1': f1_score(yy, pred), 'Brier': brier_score_loss(yy, p),
            'Sensitivity': tp / (tp + fn), 'Specificity': tn / (tn + fp)}

# ---------- DeLong rapide (Sun & Xu 2014) : difference d'AUC appariee ----------
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N); T2[J] = T
    return T2

def delong_auc_test(y, p1, p2):
    pos = y == 1; m = int(pos.sum())
    preds = np.vstack([np.concatenate([p1[pos], p1[~pos]]),
                       np.concatenate([p2[pos], p2[~pos]])])
    n = preds.shape[1] - m
    tx = np.empty([2, m]); ty = np.empty([2, n]); tz = np.empty([2, m + n])
    for r in range(2):
        tx[r] = _midrank(preds[r, :m]); ty[r] = _midrank(preds[r, m:]); tz[r] = _midrank(preds[r])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    p = 2 * (1 - norm.cdf(abs(z)))
    return float(aucs[0]), float(aucs[1]), float(z), float(p)

# ---------- bootstrap apparie sur la difference de chaque metrique ----------
def paired_bootstrap(y, p_a, p_b, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed); N = len(y)
    diffs = {k: [] for k in KEYS}
    for _ in range(n_boot):
        idx = rng.choice(N, N, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        ma = metrics_from(y[idx], p_a[idx]); mb = metrics_from(y[idx], p_b[idx])
        for k in KEYS:
            diffs[k].append(ma[k] - mb[k])
    out = {}
    for k in KEYS:
        d = np.array(diffs[k]); lo, hi = np.percentile(d, [2.5, 97.5])
        pb = min(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0)   # p bootstrap bilaterale
        out[k] = (float(d.mean()), float(lo), float(hi), float(pb))
    return out

obs_tta = metrics_from(y, p_tta); obs_pl = metrics_from(y, p_plain)
print('[bootstrap] 2000 reechantillonnages apparies (~1-2 min)...')
bs = paired_bootstrap(y, p_tta, p_plain, 2000)
a1, a2, z, p_del = delong_auc_test(y, p_tta, p_plain)

print('\n========= SIGNIFICATIVITE DU GAIN TTA  (TTA x5 - No TTA) =========')
print(f'{"Metrique":12s} | {"TTA":>8s} | {"noTTA":>8s} | {"Delta":>9s} | {"IC95% difference":>22s} | {"p(boot)":>7s} | signif?')
for k in KEYS:
    dmean, lo, hi, pb = bs[k]
    sig = 'OUI' if (lo > 0 or hi < 0) else 'non'
    print(f'{k:12s} | {obs_tta[k]:8.4f} | {obs_pl[k]:8.4f} | {dmean:+9.5f} | [{lo:+.5f}, {hi:+.5f}] | {pb:7.3f} | {sig}')
print(f'\nDeLong (AUC apparie) : AUC_TTA={a1:.5f} vs AUC_noTTA={a2:.5f} | z={z:.3f} | p={p_del:.4f}'
      f' -> {"SIGNIFICATIF" if p_del < 0.05 else "NON significatif"} au seuil 5%')

json.dump({'observed': {'tta': obs_tta, 'plain': obs_pl},
           'bootstrap_diff': {k: {'delta': bs[k][0], 'ci_low': bs[k][1],
                                  'ci_high': bs[k][2], 'p': bs[k][3]} for k in KEYS},
           'delong_auc': {'auc_tta': a1, 'auc_plain': a2, 'z': z, 'p': p_del}},
          open(f'{ROOT}/results/tta_significance.json', 'w'), indent=2)
print('\n[OK] sauvegarde ->', f'{ROOT}/results/tta_significance.json')
