"""
Figures v2 calculables EN LOCAL a partir de test_predictions.npz SEUL.
Ni GPU, ni images, ni torch : numpy + matplotlib + scikit-learn.

Le .npz contient les predictions du TEST VERROUILLE (n = 33 004) :
    y        verite terrain
    p_tta    probabilites avec TTA x5   (c'est le chiffre du memoire)
    p_plain  probabilites sans TTA

Comble trois manques du jeu figures_v2 :
  12_auc_bootstrap_ci.png    intervalle de confiance sur l'AUC elle-meme
                             (tta_significance.json ne donne un IC que sur le GAIN)
  13_threshold_analysis.png  sensibilite / specificite / VPP / VPN selon le seuil
  14_error_analysis.png      ou se situent les erreurs du modele

Produit aussi results/test_metrics_v2.json : tous les chiffres citables du memoire.

Usage :  python evaluation_pro/make_figures_v2_npz.py [chemin/vers/test_predictions.npz]
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, 'figures_v2')
RES = os.path.join(HERE, 'results')
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

CANDIDATES = [
    os.path.join(ROOT, 'kaggle_v2', 'evaluation_pro', 'results', 'test_predictions.npz'),
    os.path.join(RES, 'test_predictions.npz'),
]
NPZ = sys.argv[1] if len(sys.argv) > 1 else next((p for p in CANDIDATES if os.path.exists(p)), None)
if not NPZ or not os.path.exists(NPZ):
    sys.exit('Introuvable : test_predictions.npz\nCherche dans :\n  ' + '\n  '.join(CANDIDATES))

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'font.size': 11, 'axes.titlesize': 13,
    'axes.titleweight': 'bold', 'axes.grid': True, 'grid.alpha': 0.3,
    'axes.facecolor': 'white', 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})
BLUE, RED, GREEN, ORANGE = '#4C72B0', '#C44E52', '#55A868', '#DD8452'

z = np.load(NPZ)
y = z['y'].astype(int); p = z['p_tta'].astype(float); pp = z['p_plain'].astype(float)
N = len(y)
print(f'[charge] {NPZ}\n  n={N:,} | cancer={y.sum():,} ({y.mean() * 100:.2f} %)')

out = {'source': os.path.basename(NPZ), 'n': int(N), 'n_cancer': int(y.sum())}


def at_threshold(thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'threshold': float(thr),
        'sensitivity': tp / (tp + fn) if tp + fn else 0.0,
        'specificity': tn / (tn + fp) if tn + fp else 0.0,
        'ppv': tp / (tp + fp) if tp + fp else 0.0,
        'npv': tn / (tn + fn) if tn + fn else 0.0,
        'accuracy': float(accuracy_score(y, pred)),
        'f1': float(f1_score(y, pred)),
        'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
    }


# ------------------------------------------------- 12 : IC bootstrap sur l'AUC
RNG = np.random.default_rng(42)
B = 2000
boot = np.empty(B)
idx = np.arange(N)
for b in range(B):
    s = RNG.choice(idx, size=N, replace=True)
    if y[s].min() == y[s].max():
        boot[b] = np.nan; continue
    boot[b] = roc_auc_score(y[s], p[s])
boot = boot[~np.isnan(boot)]
auc = float(roc_auc_score(y, p))
lo, hi = np.percentile(boot, [2.5, 97.5])
auc_plain = float(roc_auc_score(y, pp))
out['auc_tta'] = auc
out['auc_plain'] = auc_plain
out['auc_ci95'] = [float(lo), float(hi)]
out['bootstrap_B'] = int(len(boot))
print(f'[AUC] TTA {auc:.6f}  IC95 [{lo:.6f}, {hi:.6f}]  (B={len(boot)})')

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
a1.hist(boot, bins=55, color=BLUE, edgecolor='white', lw=0.4)
a1.axvline(auc, color=RED, lw=2.4, label=f'AUC observée = {auc:.4f}')
a1.axvline(lo, color='black', ls='--', lw=1.5)
a1.axvline(hi, color='black', ls='--', lw=1.5,
           label=f'IC 95 % = [{lo:.4f}, {hi:.4f}]')
a1.set_xlabel('AUC rééchantillonnée'); a1.set_ylabel('Effectif')
a1.set_title(f'Bootstrap de l\'AUC sur le test verrouillé (B = {len(boot)})')
a1.legend(fontsize=9.5)

fpr, tpr, _ = roc_curve(y, p)
fpr0, tpr0, _ = roc_curve(y, pp)
a2.plot(fpr, tpr, color=RED, lw=2.2, label=f'TTA ×5 — AUC {auc:.4f}')
a2.plot(fpr0, tpr0, color=BLUE, lw=1.7, ls='--', label=f'sans TTA — AUC {auc_plain:.4f}')
a2.plot([0, 1], [0, 1], color='grey', lw=1, ls=':')
a2.set_xlim(0, 0.12); a2.set_ylim(0.88, 1.001)
a2.set_xlabel('Taux de faux positifs'); a2.set_ylabel('Sensibilité')
a2.set_title('Courbe ROC, zoom sur le coin haut-gauche'); a2.legend(loc='lower right', fontsize=9.5)

fig.suptitle(f'Performance sur le test verrouillé (n = {N:,})'.replace(',', ' '),
             fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(FIG, '12_auc_bootstrap_ci.png'), bbox_inches='tight'); plt.close()
print('[OK] 12_auc_bootstrap_ci.png')

# ------------------------------------------- 13 : choix du seuil d'exploitation
ths = np.linspace(0.01, 0.99, 197)
rows = [at_threshold(t) for t in ths]
sens = np.array([r['sensitivity'] for r in rows])
spec = np.array([r['specificity'] for r in rows])
ppv = np.array([r['ppv'] for r in rows])
npv = np.array([r['npv'] for r in rows])
f1s = np.array([r['f1'] for r in rows])

# points d'exploitation utiles en contexte medical
i_f1 = int(np.argmax(f1s))
i_99 = int(np.argmax(sens < 0.99)) - 1          # dernier seuil ou sensibilite >= 99 %
i_99 = max(i_99, 0)
i_995 = max(int(np.argmax(sens < 0.995)) - 1, 0)
op = {'seuil_0.50': at_threshold(0.5),
      'F1_maximal': rows[i_f1],
      'sensibilite_99pct': rows[i_99],
      'sensibilite_99.5pct': rows[i_995]}
out['operating_points'] = op

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.4))
a1.plot(ths, sens, color=RED, lw=2.2, label='Sensibilité (rappel cancer)')
a1.plot(ths, spec, color=BLUE, lw=2.2, label='Spécificité')
a1.plot(ths, f1s, color=GREEN, lw=1.8, ls='--', label='F1')
a1.axvline(0.5, color='grey', lw=1.3, ls=':')
a1.scatter([rows[i_99]['threshold']], [rows[i_99]['sensitivity']], s=90, color=ORANGE, zorder=5)
a1.annotate(f"sensibilité 99 %\nseuil {rows[i_99]['threshold']:.2f}\n"
            f"spécificité {rows[i_99]['specificity'] * 100:.1f} %",
            xy=(rows[i_99]['threshold'], rows[i_99]['sensitivity']),
            xytext=(0.42, 0.22), textcoords='axes fraction', fontsize=10,
            arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.6),
            bbox=dict(boxstyle='round,pad=0.45', fc='white', ec=ORANGE))
a1.set_xlabel('Seuil de décision'); a1.set_ylabel('Valeur')
a1.set_title('Sensibilité et spécificité selon le seuil')
a1.set_ylim(0.90, 1.002); a1.legend(loc='lower left', fontsize=9.5)

a2.plot(ths, ppv, color=RED, lw=2.2, label='Valeur prédictive positive')
a2.plot(ths, npv, color=BLUE, lw=2.2, label='Valeur prédictive négative')
a2.axvline(0.5, color='grey', lw=1.3, ls=':')
a2.set_xlabel('Seuil de décision'); a2.set_ylabel('Valeur')
a2.set_title(f'Valeurs prédictives (prévalence {y.mean() * 100:.1f} % dans ce jeu)')
a2.set_ylim(0.90, 1.002); a2.legend(loc='lower center', fontsize=9.5)
fig.suptitle('Choix du seuil d\'exploitation — test verrouillé, TTA ×5',
             fontweight='bold', fontsize=14)
fig.text(0.5, -0.02,
         "La prévalence du test (40,5 %) est celle du jeu PatchCamelyon, pas celle du dépistage réel : "
         "les valeurs prédictives se dégraderaient en prévalence faible.",
         ha='center', va='top', fontsize=9.5, color='#333333')
plt.tight_layout()
plt.savefig(os.path.join(FIG, '13_threshold_analysis.png'), bbox_inches='tight'); plt.close()
print(f"[OK] 13_threshold_analysis.png  (sensibilité 99 % au seuil "
      f"{rows[i_99]['threshold']:.2f})")

# ------------------------------------------------------- 14 : analyse d'erreurs
pred = (p >= 0.5).astype(int)
err = pred != y
fp_m = (pred == 1) & (y == 0)
fn_m = (pred == 0) & (y == 1)
out['at_0.5'] = at_threshold(0.5)
out['brier_tta'] = float(brier_score_loss(y, p))
out['brier_plain'] = float(brier_score_loss(y, pp))

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 5))

bins = np.linspace(0, 1, 51)
a1.hist(p[y == 0], bins=bins, color=GREEN, alpha=0.65, label='Sain (vérité)')
a1.hist(p[y == 1], bins=bins, color=RED, alpha=0.65, label='Cancer (vérité)')
a1.axvline(0.5, color='black', ls='--', lw=1.6)
a1.set_yscale('log'); a1.set_xlabel('P(cancer) prédite'); a1.set_ylabel('Effectif (échelle log)')
a1.set_title('Séparation des deux classes'); a1.legend(fontsize=9.5)

a2.hist(p[fp_m], bins=np.linspace(0.5, 1, 26), color=ORANGE, edgecolor='white', lw=0.4)
a2.set_xlabel('P(cancer) des faux positifs'); a2.set_ylabel('Effectif')
a2.set_title(f'Faux positifs (n = {int(fp_m.sum())})')
a2.text(0.97, 0.93, f'{(p[fp_m] > 0.9).sum()} au-dessus de 0,9\n'
                    f'soit {(p[fp_m] > 0.9).mean() * 100:.0f} % des FP',
        transform=a2.transAxes, ha='right', va='top', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='grey'))

a3.hist(p[fn_m], bins=np.linspace(0, 0.5, 26), color=BLUE, edgecolor='white', lw=0.4)
a3.set_xlabel('P(cancer) des faux négatifs'); a3.set_ylabel('Effectif')
a3.set_title(f'Faux négatifs (n = {int(fn_m.sum())})')
a3.text(0.03, 0.93, f'{(p[fn_m] < 0.1).sum()} en dessous de 0,1\n'
                    f'soit {(p[fn_m] < 0.1).mean() * 100:.0f} % des FN',
        transform=a3.transAxes, ha='left', va='top', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='grey'))

n_fmt = f'{N:,}'.replace(',', ' ')
fig.suptitle(f'Analyse des erreurs au seuil 0,5 — {int(err.sum())} erreurs sur '
             f'{n_fmt} images ({err.mean() * 100:.2f} %)',
             fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(FIG, '14_error_analysis.png'), bbox_inches='tight'); plt.close()
print(f'[OK] 14_error_analysis.png  ({int(err.sum())} erreurs)')

# ------------------------------------------------------------------- recap
json.dump(out, open(os.path.join(RES, 'test_metrics_v2.json'), 'w'), indent=2)
print(f'\n[recap] results/test_metrics_v2.json')
c = out['at_0.5']
print(f"  AUC (TTA)     {auc:.4f}   IC95 [{lo:.4f}, {hi:.4f}]")
print(f"  Brier         {out['brier_tta']:.4f}")
print(f"  au seuil 0,5  sensibilite {c['sensitivity'] * 100:.2f} % | "
      f"specificite {c['specificity'] * 100:.2f} %")
print(f"                VPP {c['ppv'] * 100:.2f} % | VPN {c['npv'] * 100:.2f} %")
print(f"                {c['fp']} FP | {c['fn']} FN")
print(f"\nTermine -> {FIG}")
