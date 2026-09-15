"""Les trois schemas Detecter, direction visuelle produit.

Memes donnees, memes sources, memes reserves que schemas_detecter.py. Seule la forme
change : palette stricte a quatre valeurs, une famille, deux graisses, une ligne de
base par figure, marges d'au moins 12 %, ratio 16:10, fond transparent concu pour un
fond de slide clair et uni.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figures_v2/schemas'; os.makedirs(OUT, exist_ok=True)
VIOLET = '#5B3FB8'          # ce qui est a moi
GRIS = '#B9B4C7'            # tout le reste
ENCRE = '#121417'           # texte
SECOND = '#6B6676'          # texte secondaire, et l'entropie croisee en tirets
plt.rcParams.update({'font.family': 'Segoe UI', 'font.size': 22, 'text.color': ENCRE,
                     'xtick.color': SECOND, 'ytick.color': SECOND})

def nouvelle(position):
    fig = plt.figure(figsize=(14, 8.75), dpi=160)
    ax = fig.add_axes(position)
    for cote in ('top', 'right', 'left', 'bottom'):
        ax.spines[cote].set_visible(False)
    return fig, ax

# ================= 1. Pourquoi un modele compact =================
fig, ax = nouvelle([0.13, 0.13, 0.74, 0.78])
lignes = [
    ('ConvNeXt-Tiny', 'poids entraînés par moi', 28.3, '28,3 M', VIOLET, VIOLET, 2.65),
    ('UNI · ViT-L/16', 'licence non commerciale', 304, '≈ 304 M', GRIS, ENCRE, 1.32),
    ('Virchow2', 'licence non commerciale', 632, '632 M', GRIS, ENCRE, 0.0),
]
for nom, note, valeur, etiquette, barre, encre_nom, y in lignes:
    ax.text(0, y + 0.58, nom, fontsize=26, fontweight='bold', color=encre_nom)
    ax.text(0, y + 0.30, note, fontsize=20,
            color=VIOLET if barre == VIOLET else SECOND)
    ax.barh(y, valeur, height=0.22, color=barre, zorder=3)
    ax.text(valeur + 11, y, etiquette, va='center', fontsize=24, color=ENCRE)
ax.text(0, 3.55, 'paramètres du modèle', fontsize=20, color=SECOND)
ax.set_xlim(0, 810); ax.set_ylim(-0.55, 3.75)
ax.set_xticks([]); ax.set_yticks([])
fig.text(0.132, 0.100, '●', color=VIOLET, fontsize=15, va='center')
fig.text(0.150, 0.100, 'tient sur une machine de laboratoire : 0,8 s par fragment, '
         'TTA ×5, sur 2 processeurs', fontsize=21, va='center', color=ENCRE)
fig.text(0.132, 0.060, "mémoire GPU à l'inférence des modèles de fondation : non "
         "documentée publiquement", fontsize=20, va='center', color=SECOND)
fig.text(0.132, 0.024, 'Virchow2 : Vorontsov et al., 2024', fontsize=20,
         va='center', color=SECOND)
fig.savefig(f'{OUT}/1_pourquoi_compact.png', transparent=True)
plt.close(fig)

# ================= 2. Focal Loss contre entropie croisee =================
z = np.load('kaggle_v2/evaluation_pro/results/test_predictions.npz')
p_vrai = np.where(z['y'] > 0.5, z['p_tta'], 1 - z['p_tta'])
fig, ax = nouvelle([0.13, 0.17, 0.74, 0.74])
comptes, bords = np.histogram(p_vrai, bins=36, range=(0, 1))
h = comptes / comptes.max() * 2.55
ax.bar((bords[:-1] + bords[1:]) / 2, h, width=(bords[1] - bords[0]) * 0.92,
       color=GRIS, alpha=0.32, zorder=1)
p = np.linspace(0.05, 0.995, 400)
ax.plot(p, -np.log(p), color=SECOND, lw=5.5, ls=(0, (6, 3)), zorder=3)
ax.plot(p, -0.25 * (1 - p) ** 2 * np.log(p), color=VIOLET, lw=6.5, zorder=4)
ax.text(0.235, 1.85, 'entropie croisée', color=SECOND, fontsize=27, fontweight='bold')
ax.text(0.115, 0.80, 'Focal', color=VIOLET, fontsize=27, fontweight='bold')
ax.text(0.115, 0.62, 'γ = 2 · α = 0,25', color=SECOND, fontsize=20)
ax.annotate('déjà résolus : la Focal ne dépense presque rien',
            xy=(0.90, 0.06), xytext=(0.42, 1.15), fontsize=22, color=VIOLET,
            arrowprops=dict(arrowstyle='->', color=VIOLET, lw=2.2))
ax.axhline(0, color=SECOND, lw=1.2)
ax.set_xlim(0, 1.0); ax.set_ylim(0, 3.05)
ax.set_xticks([]); ax.set_yticks([])
ax.text(0.055, -0.09, 'difficile', fontsize=24, fontweight='bold', color=ENCRE,
        transform=ax.transAxes, ha='center')
ax.text(0.885, -0.09, 'facile', fontsize=24, fontweight='bold', color=ENCRE,
        transform=ax.transAxes, ha='center')
ax.text(0.5, -0.095, 'confiance du modèle envers la bonne classe', fontsize=21,
        color=SECOND, transform=ax.transAxes, ha='center')
ax.text(0.0, -0.185, "histogramme : les 33 004 fragments du test, la plupart déjà "
        "faciles · jeu d'entraînement : 40,5 % de fragments tumoraux",
        fontsize=20, color=SECOND, transform=ax.transAxes)
fig.savefig(f'{OUT}/2_focal_vs_entropie.png', transparent=True)
plt.close(fig)

# ================= 3. Gain du TTA =================
t = json.load(open('evaluation_pro/results/tta_significance.json'))
auc_s = t['observed']['plain']['AUC']; auc_t = t['observed']['tta']['AUC']
d = t['bootstrap_diff']['AUC']
fig = plt.figure(figsize=(14, 8.75), dpi=160)
g = fig.add_axes([0.13, 0.20, 0.30, 0.66])
dr = fig.add_axes([0.52, 0.20, 0.35, 0.66])
for a in (g, dr):
    for cote in ('top', 'right', 'left', 'bottom'):
        a.spines[cote].set_visible(False)
    a.set_yticks([])
g.axhline(-0.42, color=SECOND, lw=1.2)
g.scatter([auc_s], [0], s=430, color=SECOND, zorder=3)
g.scatter([auc_t], [0], s=430, color=VIOLET, zorder=3)
g.annotate('', xy=(auc_t - 0.00004, 0), xytext=(auc_s + 0.00004, 0),
           arrowprops=dict(arrowstyle='->', color=ENCRE, lw=2.4))
g.text(auc_s, -0.19, 'sans TTA\n0,9974', ha='center', fontsize=23, color=SECOND,
       fontweight='bold')
g.text(auc_t, 0.11, 'TTA ×5\n0,9979', ha='center', fontsize=23, color=VIOLET,
       fontweight='bold')
g.set_xlim(0.9970, 0.9984); g.set_ylim(-0.45, 0.45)
g.set_xticks([])
g.text(0.5, -0.10, 'AUC · échelle resserrée', fontsize=21, color=SECOND,
       transform=g.transAxes, ha='center')
dr.axhline(-0.42, color=SECOND, lw=1.2)
dr.axvline(0, color=SECOND, lw=1.6, ls=(0, (5, 5)))
dr.errorbar([d['delta'] * 1e4], [0],
            xerr=[[(d['delta'] - d['ci_low']) * 1e4], [(d['ci_high'] - d['delta']) * 1e4]],
            fmt='o', color=VIOLET, ecolor=VIOLET, elinewidth=6, capsize=13,
            capthick=6, markersize=21)
dr.text(0, 0.30, '0 = aucun gain', ha='center', fontsize=21, color=SECOND)
etiquette = ('+' + f"{d['delta'] * 1e4:.1f}" + '  [' + f"{d['ci_low'] * 1e4:.1f}"
             + ' ; ' + f"{d['ci_high'] * 1e4:.1f}" + ']').replace('.', ',')
dr.text(d['delta'] * 1e4, -0.22, etiquette, ha='center', fontsize=27,
        fontweight='bold', color=VIOLET)
dr.set_xlim(-1.6, 7.6); dr.set_ylim(-0.45, 0.45)
dr.set_xticks([])
dr.text(0.5, -0.10, "différence appariée d'AUC × 10⁻⁴", fontsize=21, color=SECOND,
        transform=dr.transAxes, ha='center')
fig.text(0.13, 0.055, 'bootstrap B = 2 000 · DeLong z = 6,62 · p = 3,5 × 10⁻¹¹',
         fontsize=20, color=SECOND)
fig.savefig(f'{OUT}/3_gain_tta.png', transparent=True)
plt.close(fig)
print('ecrit : versions produit des trois schemas')
