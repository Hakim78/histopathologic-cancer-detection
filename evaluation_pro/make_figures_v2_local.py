"""
Figures v2 regenerables EN LOCAL (numpy + matplotlib seulement, ni GPU ni donnees).

Source de verite : les cellules de sortie de cancer-eval-pro.ipynb, qui contiennent
les logs par epoque du run v2 (5 plis de CV + modele final 20 epoques). Ces logs sont
la seule trace survivante de l'historique d'entrainement : final_hist.pkl et
folds/*.pkl sont restes sur Kaggle et n'ont jamais ete commites.

Produit dans figures_v2/ (300 dpi) :
  09_learning_curves_final.png   courbes du MODELE FINAL (20 epoques, test verrouille)
  10_generalization_gap_final.png  ecart AUC validation - entrainement
  11_data_split_70_15_15.png     decoupage stratifie du run v2

Et archive l'historique extrait dans results/ pour qu'il ne soit plus jamais perdu :
  results/final_hist_v2.json
  results/cv_hist_v2.json

Usage :  python evaluation_pro/make_figures_v2_local.py
"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NB = os.path.join(HERE, 'cancer-eval-pro.ipynb')
FIG = os.path.join(ROOT, 'figures_v2')
RES = os.path.join(HERE, 'results')
os.makedirs(FIG, exist_ok=True)

# style identique a make_figures_pro.py
plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'font.size': 11, 'axes.titlesize': 13,
    'axes.titleweight': 'bold', 'axes.grid': True, 'grid.alpha': 0.3,
    'axes.facecolor': 'white', 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})
BLUE, RED, TEAL = '#4C72B0', '#C44E52', '#55A868'

# ---------------------------------------------------------------- extraction
EP = re.compile(r'ep(\d+)\s+train_auc=([\d.]+)\s+val_auc=([\d.]+)\s+val_loss=([\d.]+)')


def cell_text(cell):
    t = ''
    for o in (cell.get('outputs') or []):
        if 'text' in o:
            t += ''.join(o['text'])
        elif 'data' in o and 'text/plain' in o['data']:
            t += ''.join(o['data']['text/plain'])
    return t


def parse_runs(text):
    """Decoupe un flux de logs en runs successifs : un nouveau run commence des que
    le numero d'epoque repart a 1."""
    runs, cur = [], []
    for m in EP.finditer(text):
        ep = int(m.group(1))
        if ep == 1 and cur:
            runs.append(cur); cur = []
        cur.append({'epoch': ep,
                    'train_auc': float(m.group(2)),
                    'val_auc': float(m.group(3)),
                    'val_loss': float(m.group(4))})
    if cur:
        runs.append(cur)
    return runs


if not os.path.exists(NB):
    sys.exit(f'Introuvable : {NB}')

nb = json.load(open(NB, encoding='utf-8'))
all_runs = []
for c in nb['cells']:
    all_runs.extend(parse_runs(cell_text(c)))

cv_runs = [r for r in all_runs if len(r) == 15]
final_runs = [r for r in all_runs if len(r) == 20]

print(f'[parse] {len(all_runs)} runs detectes -> {len(cv_runs)} plis (15 ep) '
      f'| {len(final_runs)} modele final (20 ep)')
if not final_runs:
    sys.exit('ERREUR : aucun run de 20 epoques trouve (modele final absent des sorties).')
if len(final_runs) > 1:
    print(f'  ATTENTION : {len(final_runs)} runs de 20 epoques, le dernier est retenu.')

final = final_runs[-1]
os.makedirs(RES, exist_ok=True)
json.dump(final, open(os.path.join(RES, 'final_hist_v2.json'), 'w'), indent=2)
json.dump(cv_runs, open(os.path.join(RES, 'cv_hist_v2.json'), 'w'), indent=2)
print(f'[archive] results/final_hist_v2.json ({len(final)} epoques)')
print(f'[archive] results/cv_hist_v2.json ({len(cv_runs)} plis)')

ep = np.array([d['epoch'] for d in final])
tr_auc = np.array([d['train_auc'] for d in final])
va_auc = np.array([d['val_auc'] for d in final])
va_loss = np.array([d['val_loss'] for d in final])
tr_loss = None

# Source preferee : le final_hist.pkl de la sortie Kaggle, qui contient train_loss
# (les logs du notebook ne journalisaient que train_auc / val_auc / val_loss).
PKL = os.path.join(ROOT, 'kaggle_v2', 'evaluation_pro', 'results', 'final_hist.pkl')
if os.path.exists(PKL):
    import pickle
    h = pickle.load(open(PKL, 'rb'))
    n = len(h['val_auc'])
    d_auc = float(np.max(np.abs(np.array(h['val_auc']) - va_auc[:n])))
    if d_auc < 1e-3 and n == len(ep):
        tr_loss = np.array(h['train_loss'])
        va_loss = np.array(h['val_loss'])
        tr_auc = np.array(h['train_auc'])
        va_auc = np.array(h['val_auc'])
        print(f'[source] final_hist.pkl retenu ({n} epoques, train_loss disponible) '
              f'| ecart max val_auc vs logs = {d_auc:.5f}')
    else:
        print(f'  ATTENTION : final_hist.pkl incoherent avec les logs '
              f'(ecart={d_auc:.5f}, n={n}) -> logs conserves.')
else:
    print('[source] logs du notebook (train_loss indisponible)')

best_i = int(np.argmax(va_auc))

# --- controle de coherence avec test_results.json ---
tr_path = os.path.join(RES, 'test_results.json')
if os.path.exists(tr_path):
    ref = json.load(open(tr_path))['best_val_auc']
    got = float(va_auc.max())
    ok = abs(ref - got) < 5e-4
    print(f'[verif] best_val_auc  notebook={got:.4f}  test_results.json={ref:.4f}  '
          f'-> {"COHERENT" if ok else "DIVERGENT"}')
    if not ok:
        print('  ATTENTION : les deux sources divergent, ne pas publier sans verifier.')

# ------------------------------------------- 09 : courbes du modele final
fig, axs = plt.subplots(1, 2, figsize=(13, 5))

ax = axs[0]
ax.plot(ep, tr_auc, color=BLUE, lw=2, marker='o', ms=3.5, label='Entraînement (données augmentées)')
ax.plot(ep, va_auc, color=RED, lw=2, marker='o', ms=3.5, label='Validation (données propres)')
ax.axvline(ep[best_i], color='grey', ls='--', lw=1.2, alpha=0.8)
ax.annotate(f'meilleure époque : {ep[best_i]}\nAUC val = {va_auc[best_i]:.4f}',
            xy=(ep[best_i], va_auc[best_i]), xytext=(12, -14),
            textcoords='offset points', ha='left', fontsize=9.5,
            bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='grey', alpha=0.9))
ax.set_xlabel('Époque'); ax.set_ylabel('AUC'); ax.set_title('AUC par époque')
ax.set_xticks(np.arange(2, 21, 2)); ax.legend(loc='lower right', fontsize=9.5)

ax = axs[1]
if tr_loss is not None:
    ax.plot(ep, tr_loss, color=BLUE, lw=2, marker='o', ms=3.5,
            label='Entraînement (données augmentées)')
ax.plot(ep, va_loss, color=RED, lw=2, marker='o', ms=3.5,
        label='Validation (données propres)')
ax.set_xlabel('Époque'); ax.set_ylabel('Perte (focal loss)')
ax.set_title('Perte par époque')
ax.set_xticks(np.arange(2, 21, 2)); ax.legend(loc='upper right', fontsize=9.5)

fig.suptitle('Modèle final v2 (test verrouillé) : 20 époques, arrêt sur AUC de validation',
             fontweight='bold', fontsize=13.5)
plt.tight_layout()
plt.savefig(os.path.join(FIG, '09_learning_curves_final.png'), bbox_inches='tight')
plt.close()
print('[OK] 09_learning_curves_final.png')

# ------------------------------------------- 10 : ecart de generalisation
gap = va_auc - tr_auc
fig, ax = plt.subplots(figsize=(8.5, 5.2))
ax.axhline(0, color='black', lw=1.1)
ax.plot(ep, gap, color=TEAL, lw=2.2, marker='o', ms=4.5)
ax.fill_between(ep, 0, gap, color=TEAL, alpha=0.18)
ax.set_xlabel('Époque'); ax.set_ylabel('AUC validation − AUC entraînement')
ax.set_xticks(np.arange(2, 21, 2))
ax.set_title('Écart de généralisation : modèle final v2')
ax.annotate(f'époque 1 : +{gap[0]:.4f}', xy=(ep[0], gap[0]), xytext=(14, 4),
            textcoords='offset points', fontsize=9.5)
ax.annotate(f'époque 20 : +{gap[-1]:.4f}', xy=(ep[-1], gap[-1]), xytext=(-8, 14),
            textcoords='offset points', ha='right', fontsize=9.5)
ax.text(0.5, -0.235,
        "L'écart reste positif : la validation dépasse l'entraînement à chaque époque.\n"
        "Les métriques d'entraînement sont mesurées sur données augmentées (distorsions,\n"
        "CLAHE, CoarseDropout), plus difficiles que les images propres de validation.\n"
        "Aucun surapprentissage : l'écart se résorbe de %+.4f à %+.4f." % (gap[0], gap[-1]),
        transform=ax.transAxes, ha='center', va='top', fontsize=9.5, color='#333333')
plt.tight_layout()
plt.savefig(os.path.join(FIG, '10_generalization_gap_final.png'), bbox_inches='tight')
plt.close()
print('[OK] 10_generalization_gap_final.png')

# ------------------------------------------- 11 : decoupage 70/15/15
# chiffres releves dans la sortie de la cellule 4 du notebook v2
SPLIT = [
    ('Entraînement\n70 %', 154017, 62381, 91636),
    ('Validation\n15 %', 33004, 13368, 19636),
    ('Test VERROUILLÉ\n15 %', 33004, 13368, 19636),
]
TOTAL = 220025

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5),
                               gridspec_kw={'width_ratios': [1.25, 1]})

names = [s[0] for s in SPLIT]
tot = np.array([s[1] for s in SPLIT])
canc = np.array([s[2] for s in SPLIT])
sain = np.array([s[3] for s in SPLIT])
x = np.arange(len(SPLIT))

ax1.bar(x, sain, color=BLUE, label='Sain', edgecolor='black', lw=0.7)
ax1.bar(x, canc, bottom=sain, color=RED, label='Cancer', edgecolor='black', lw=0.7)
for i in range(len(SPLIT)):
    ax1.text(i, tot[i] + 4200, f'{tot[i]:,}'.replace(',', ' '),
             ha='center', fontweight='bold', fontsize=11)
    ax1.text(i, sain[i] / 2, f'{sain[i]:,}'.replace(',', ' '),
             ha='center', va='center', color='white', fontsize=9.5)
    ax1.text(i, sain[i] + canc[i] / 2, f'{canc[i]:,}'.replace(',', ' '),
             ha='center', va='center', color='white', fontsize=9.5)
ax1.set_xticks(x); ax1.set_xticklabels(names)
ax1.set_ylabel("Nombre d'images"); ax1.set_ylim(0, 175000)
ax1.set_title(f'Découpage stratifié 70/15/15  (n = {TOTAL:,})'.replace(',', ' '))
ax1.legend(loc='upper right')
ax1.grid(axis='x', alpha=0)

frac = canc / tot * 100
ax2.bar(x, frac, color=RED, edgecolor='black', lw=0.7, width=0.55)
ax2.axhline(89117 / TOTAL * 100, color='black', ls='--', lw=1.4,
            label=f'jeu complet : {89117 / TOTAL * 100:.2f} %')
for i, f in enumerate(frac):
    ax2.text(i, f + 0.9, f'{f:.2f} %', ha='center', fontweight='bold', fontsize=11)
ax2.set_xticks(x); ax2.set_xticklabels(names)
ax2.set_ylabel('Part de la classe cancer (%)'); ax2.set_ylim(0, 52)
ax2.set_title('Stratification préservée dans les trois sous-ensembles')
ax2.legend(loc='lower right')
ax2.grid(axis='x', alpha=0)

fig.suptitle('Protocole v2 : le test est verrouillé et ouvert une seule fois',
             fontweight='bold', fontsize=13.5)
plt.tight_layout()
plt.savefig(os.path.join(FIG, '11_data_split_70_15_15.png'), bbox_inches='tight')
plt.close()
print('[OK] 11_data_split_70_15_15.png')

print(f'\nTermine -> {FIG}')
