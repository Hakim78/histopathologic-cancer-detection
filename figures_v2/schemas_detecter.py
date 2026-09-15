"""Trois schemas pour les slides Detecter : modele compact, Focal Loss, gain TTA.

Regles : donnees et chiffres du depot uniquement, palette des figures existantes,
fond transparent, 4:3, lisible a quatre metres, aucun titre dans l'image.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figures_v2/schemas'; os.makedirs(OUT, exist_ok=True)
INK = '#31404d'; MUTED = '#8a97a2'; GRID = '#dfe3e6'; VIOLET = '#6f42f5'
ROUGE = '#c0504d'; VERT = '#3f8f5a'; BARRE_GRIS = '#c6ccd4'
plt.rcParams.update({'font.family': 'Segoe UI', 'font.size': 24, 'text.color': INK,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED})

def chip(ax, x, y, texte, couleur):
    ax.text(x, y, texte, ha='left', va='center', fontsize=21, fontweight='bold',
            color=couleur,
            bbox=dict(boxstyle='round,pad=0.55', facecolor='none',
                      edgecolor=couleur, linewidth=2.5))

# ================= 1. Pourquoi un modele compact =================
fig, ax = plt.subplots(figsize=(13.33, 10), dpi=150)
noms = ['Virchow2', 'UNI\n(ViT-L/16)', 'ConvNeXt-Tiny\n(le mien)']
vals = [632, 304, 28.3]
labels = ['632 M', '≈ 304 M', '28,3 M']
couls = [BARRE_GRIS, BARRE_GRIS, VIOLET]
ys = [0, 1, 2.15]
for yi, v, c in zip(ys, vals, couls):
    ax.barh(yi, v, height=0.62, color=c, zorder=3)
for yi, v, l, c in zip(ys, vals, labels, [MUTED, MUTED, VIOLET]):
    ax.text(v + 12, yi, l, va='center', ha='left', fontsize=30, fontweight='bold', color=c)
for yi, n, c in zip(ys, noms, [INK, INK, VIOLET]):
    ax.text(-16, yi, n, va='center', ha='right', fontsize=27, fontweight='bold', color=c)
chip(ax, 800, 0, 'licence non commerciale', ROUGE)
chip(ax, 800, 1, 'licence non commerciale', ROUGE)
chip(ax, 235, 2.15, 'poids entraînés par moi', VERT)
ax.text(0, 2.78, 'paramètres du modèle', fontsize=21, color=MUTED)
ax.text(0, -0.98, '●', color=VIOLET, fontsize=26, va='center')
ax.text(38, -0.98, 'tient sur une machine de laboratoire : 0,8 s par fragment, '
        'TTA ×5, mesuré sur 2 processeurs', fontsize=24.5, va='center',
        fontweight='bold', color=INK)
ax.text(0, -1.38, "mémoire GPU à l'inférence des modèles de fondation : "
        "non documentée publiquement · Virchow2 : Vorontsov et al., 2024",
        fontsize=17.5, color=MUTED)
ax.set_xlim(0, 1000); ax.set_ylim(-1.7, 3.0)
ax.axis('off')
fig.savefig(f'{OUT}/1_pourquoi_compact.png', transparent=True, bbox_inches='tight')
plt.close(fig)

# ================= 2. Focal Loss contre entropie croisee =================
z = np.load('kaggle_v2/evaluation_pro/results/test_predictions.npz')
p_vrai = np.where(z['y'] > 0.5, z['p_tta'], 1 - z['p_tta'])
fig, ax = plt.subplots(figsize=(13.33, 10), dpi=150)
comptes, bords = np.histogram(p_vrai, bins=36, range=(0, 1))
h = comptes / comptes.max() * 2.55
ax.bar((bords[:-1] + bords[1:]) / 2, h, width=(bords[1] - bords[0]) * 0.92,
       color=GRID, zorder=1)
p = np.linspace(0.05, 0.995, 400)
w_ce = -np.log(p)
w_fo = -0.25 * (1 - p) ** 2 * np.log(p)
ax.plot(p, w_ce, color=ROUGE, lw=4, ls=(0, (7, 4)), zorder=3)
ax.plot(p, w_fo, color=VIOLET, lw=5, zorder=4)
ax.text(0.22, 1.85, 'entropie croisée', color=ROUGE, fontsize=27, fontweight='bold')
ax.text(0.10, 0.66, 'Focal  (γ = 2, α = 0,25)', color=VIOLET, fontsize=27,
        fontweight='bold')
ax.annotate('les 33 004 fragments du test :\nla plupart déjà faciles',
            xy=(0.965, 2.35), xytext=(0.58, 2.62), fontsize=21, color=MUTED,
            arrowprops=dict(arrowstyle='-', color=MUTED, lw=1.5))
ax.annotate('déjà résolus : la Focal\nne dépense presque rien',
            xy=(0.93, 0.05), xytext=(0.60, 0.95), fontsize=22, color=VIOLET,
            arrowprops=dict(arrowstyle='->', color=VIOLET, lw=2))
ax.set_xlim(0, 1.0); ax.set_ylim(0, 3.05)
ax.set_yticks([])
ax.set_xticks([0.1, 0.9])
ax.set_xticklabels(['difficile', 'facile'], fontsize=25, color=INK, fontweight='bold')
ax.set_xlabel('confiance du modèle envers la bonne classe', fontsize=22, color=MUTED)
ax.text(0.0, -0.16, "poids donné à chaque fragment pendant l'apprentissage · "
        "jeu d'entraînement : 40,5 % de fragments tumoraux",
        fontsize=17.5, color=MUTED, transform=ax.transAxes)
for cote in ('top', 'right', 'left'):
    ax.spines[cote].set_visible(False)
fig.savefig(f'{OUT}/2_focal_vs_entropie.png', transparent=True, bbox_inches='tight')
plt.close(fig)

# ================= 3. Gain TTA : faible mais etabli (reserve) =================
t = json.load(open('evaluation_pro/results/tta_significance.json'))
auc_s = t['observed']['plain']['AUC']; auc_t = t['observed']['tta']['AUC']
d = t['bootstrap_diff']['AUC']
fig, (g, dr) = plt.subplots(1, 2, figsize=(13.33, 10), dpi=150,
                            gridspec_kw={'width_ratios': [1, 1.25], 'wspace': 0.38})
g.scatter([auc_s], [0], s=420, color=MUTED, zorder=3)
g.scatter([auc_t], [0], s=420, color=VIOLET, zorder=3)
g.annotate('', xy=(auc_t - 0.00004, 0), xytext=(auc_s + 0.00004, 0),
           arrowprops=dict(arrowstyle='->', color=INK, lw=2.5))
g.text(auc_s, -0.16, 'sans TTA\n0,9974', ha='center', fontsize=23, color=MUTED,
       fontweight='bold')
g.text(auc_t, 0.13, 'TTA ×5\n0,9979', ha='center', fontsize=23, color=VIOLET,
       fontweight='bold')
g.set_xlim(0.9970, 0.9984); g.set_ylim(-0.45, 0.45)
g.set_yticks([]); g.set_xticks([0.997, 0.998])
g.set_xticklabels(['0,997', '0,998']); g.tick_params(labelsize=19)
g.set_xlabel('AUC · échelle resserrée', fontsize=21, color=MUTED)
for cote in ('top', 'right', 'left'):
    g.spines[cote].set_visible(False)
dr.axvline(0, color=MUTED, lw=2, ls=(0, (5, 5)))
dr.errorbar([d['delta'] * 1e4], [0],
            xerr=[[(d['delta'] - d['ci_low']) * 1e4], [(d['ci_high'] - d['delta']) * 1e4]],
            fmt='o', color=VIOLET, ecolor=VIOLET, elinewidth=5, capsize=12,
            capthick=5, markersize=20)
dr.text(0, 0.30, '0 = aucun gain', ha='center', fontsize=21, color=MUTED)
etiquette = ('+' + f"{d['delta'] * 1e4:.1f}" + '  [' + f"{d['ci_low'] * 1e4:.1f}"
             + ' ; ' + f"{d['ci_high'] * 1e4:.1f}" + ']').replace('.', ',')
dr.text(d['delta'] * 1e4, -0.20, etiquette, ha='center', fontsize=26,
        fontweight='bold', color=VIOLET)
dr.text(d['delta'] * 1e4, -0.34, 'bootstrap B = 2 000 · DeLong z = 6,62 · p = 3,5 × 10⁻¹¹',
        ha='center', fontsize=21, color=INK)
dr.set_xlim(-1.5, 7.5); dr.set_ylim(-0.5, 0.5)
dr.set_yticks([]); dr.set_xticks([0, 2, 4, 6]); dr.tick_params(labelsize=19)
dr.set_xlabel('différence appariée d’AUC × 10⁻⁴', fontsize=21, color=MUTED)
for cote in ('top', 'right', 'left'):
    dr.spines[cote].set_visible(False)
fig.savefig(f'{OUT}/3_gain_tta.png', transparent=True, bbox_inches='tight')
plt.close(fig)
print('ecrit :', sorted(os.listdir(OUT)))
