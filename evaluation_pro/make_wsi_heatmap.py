"""
Figure 2 (WSI-Lite Camelyon16) : carte spatiale d'attention ABMIL + UNI sur une lame.
Lit le .npz produit par wsi_step2_cv.py (coords + attention du pli 0) et reprojette les
poids d'attention sur les coordonnees des tuiles. Rendu matplotlib (publication).

Panneau gauche : empreinte tissulaire, tuiles colorees par leur poids d'attention (jet) + colorbar.
Panneau droit  : memes tuiles en gris, top-1% surlignees (les tuiles qui portent la decision).

Sortie : figures_v2/wsi/heatmap_<slide>.png (+ .pdf)
"""
import os, glob, json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.collections import PatchCollection

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, 'evaluation_pro', 'wsi_step2_cv')
OUTDIR = os.path.join(ROOT, 'figures_v2', 'wsi')
os.makedirs(OUTDIR, exist_ok=True)

NPZ = sorted(glob.glob(os.path.join(RUN, 'heatmap_input_*.npz')))
assert NPZ, "heatmap_input_*.npz introuvable dans evaluation_pro/wsi_step2_cv/"
z = np.load(NPZ[0], allow_pickle=True)
slide = str(z['slide_id']); coords = z['coords'].astype(float); att = z['attention'].astype(float)
prob = float(z['prob']); patch_size = int(z['patch_size']); N = len(att)

# chiffre CV (si dispo)
cv_txt = ''
mj = os.path.join(RUN, 'metrics_cv.json')
if os.path.exists(mj):
    m = json.load(open(mj))
    cv_txt = f"  |  CV AUC {m['test_auc_mean']:.4f} ± {m['test_auc_std']:.4f}"

TOPK = max(10, int(math.ceil(0.01 * N)))
top_idx = set(np.argsort(att)[::-1][:TOPK].tolist())
top_mass = att[sorted(top_idx)].sum()

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                     'mathtext.fontset': 'dejavusans'})
INK, MUTED, GREY = '#212121', '#6E6E6E', '#CBD0D6'

fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 8))


def setup(ax):
    ax.set_aspect('equal')
    ax.set_xlim(coords[:, 0].min() - patch_size, coords[:, 0].max() + 2 * patch_size)
    ax.set_ylim(coords[:, 1].min() - patch_size, coords[:, 1].max() + 2 * patch_size)
    ax.invert_yaxis()                       # orientation image (y vers le bas)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor('#D8DCE0')


# --- Panneau gauche : carte d'attention --- #
rects = [Rectangle((x, y), patch_size, patch_size) for x, y in coords]
pc = PatchCollection(rects, cmap='jet', edgecolor='none')
pc.set_array(att); pc.set_clim(0, att.max())
axL.add_collection(pc); setup(axL)
axL.set_title("Carte d'attention (poids ABMIL)", fontsize=14, fontweight='bold', color=INK)
cb = fig.colorbar(pc, ax=axL, fraction=0.046, pad=0.02)
cb.set_label("poids d'attention  $a_i$", fontsize=11)
cb.ax.tick_params(labelsize=9)
# anneau autour du foyer (barycentre des 5 plus fortes tuiles, pondere)
t5 = np.argsort(att)[::-1][:5]; w5 = att[t5]
fc = (coords[t5] * w5[:, None]).sum(0) / w5.sum()
rad = max(7 * patch_size, 2500)
axL.add_patch(Circle((fc[0] + patch_size / 2, fc[1] + patch_size / 2), rad,
                     fill=False, edgecolor='black', lw=2.2, zorder=5))
axL.annotate("foyer d'attention", (fc[0], fc[1] - rad), ha='center', va='bottom',
             fontsize=11, fontweight='bold', color='black',
             xytext=(fc[0], fc[1] - rad - 3500),
             arrowprops=dict(arrowstyle='-', color='black', lw=1))

# --- Panneau droit : empreinte + top-1% --- #
cols = [(0.84, 0.18, 0.18) if i in top_idx else GREY for i in range(N)]
rects2 = [Rectangle((x, y), patch_size, patch_size) for x, y in coords]
pc2 = PatchCollection(rects2, facecolors=cols, edgecolor='none')
axR.add_collection(pc2); setup(axR)
axR.set_title(f"Tuiles top-1% ({TOPK} sur {N})", fontsize=14, fontweight='bold', color=INK)

# --- titres + legende --- #
fig.suptitle(f"Attention ABMIL + UNI  -  lame {slide} (Camelyon16)", fontsize=16,
             fontweight='bold', y=0.975, color=INK)
fig.text(0.5, 0.925,
         rf"$P(\mathrm{{tumeur}})={prob:.3f}$   |   {N} tuiles 527 px   |   "
         rf"top-1% ({TOPK} tuiles) = {top_mass*100:.1f}% de l'attention{cv_txt}",
         ha='center', fontsize=12, color=MUTED)
fig.text(0.5, 0.045,
         "Poids d'attention reprojetes sur les coordonnees des tuiles : le modele concentre sa decision "
         "sur un foyer restreint, coherent avec une localisation de metastase.",
         ha='center', fontsize=10.5, color=MUTED)
fig.text(0.5, 0.018,
         "Carte illustrative (attention du modele), non validee contre les annotations lesionnelles (pas de FROC/IoU).",
         ha='center', fontsize=9.5, color='#9AA0A6', style='italic')

plt.subplots_adjust(left=0.03, right=0.97, top=0.84, bottom=0.08, wspace=0.12)
fig.savefig(os.path.join(OUTDIR, f'heatmap_{slide}.png'), dpi=220, facecolor='white', bbox_inches='tight')
fig.savefig(os.path.join(OUTDIR, f'heatmap_{slide}.pdf'), facecolor='white', bbox_inches='tight')
print('saved', os.path.join(OUTDIR, f'heatmap_{slide}.png'),
      f'| N={N} top{TOPK}_mass={top_mass:.4f} prob={prob:.4f}')
