"""
Schema d'architecture du pipeline MIL faiblement supervise : ABMIL + UNI sur Camelyon16.
Style cale sur CLAM2 (Lu et al.) mais honnete a NOTRE methode : ABMIL attention gated,
SANS la branche de clustering propre a CLAM, et sans segmentation de tissu qu'on n'a pas.

Rendu matplotlib (publication) : boites arrondies anti-aliasees, notation mathematique,
vraies vignettes H&E, et panneau "pooling d'attention" avec tuiles teintees bleu->rouge
selon leur poids d'attention (signature visuelle de CLAM2).

Sortie : figures_v2/wsi/schema_pipeline.png (+ .pdf)
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib import cm
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'figures', 'eda', '02_sample_images.png')
OUTDIR = os.path.join(ROOT, 'figures_v2', 'wsi')
os.makedirs(OUTDIR, exist_ok=True)

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                     'mathtext.fontset': 'dejavusans'})

INK, MUTED = '#212121', '#6E6E6E'
BLUE, ORANGE, GREEN, RED = '#1565C0', '#E64A19', '#2E7D32', '#C62828'
TINT = {'blue': '#E8F1FB', 'orange': '#FDEDE6', 'green': '#E9F4EA'}


def real_patches(n=9, size=140):
    im = Image.open(SRC).convert('RGB')
    a = np.asarray(im).mean(2)

    def segs(prof, thr, minlen=80):
        on = prof > thr; out = []; s = None
        for i, v in enumerate(on):
            if v and s is None:
                s = i
            elif not v and s is not None:
                if i - s >= minlen:
                    out.append((s, i))
                s = None
        if s is not None and len(on) - s >= minlen:
            out.append((s, len(on)))
        return out

    cols = segs((a < 245).mean(0), 0.15)
    rows = segs((a < 245).mean(1), 0.40)
    picks = [(0, 1), (0, 3), (0, 5), (1, 1), (1, 2), (1, 3), (1, 4), (0, 2), (0, 4)][:n]
    out = []
    for r, c in picks:
        y0, y1 = rows[r]; x0, x1 = cols[c]
        dy, dx = int((y1 - y0) * 0.1), int((x1 - x0) * 0.1)
        crop = im.crop((x0 + dx, y0 + dy, x1 - dx, y1 - dy)).resize((size, size), Image.LANCZOS)
        out.append(np.asarray(crop).astype(float))
    return out


def tint(patch, a, alpha=0.55):
    """Teinte une tuile H&E par son poids d'attention (jet : bleu faible -> rouge fort)."""
    col = np.array(cm.jet(float(a))[:3]) * 255
    return np.clip((1 - alpha) * patch + alpha * col, 0, 255).astype(np.uint8)


PATCHES = real_patches(9, 140)

fig, ax = plt.subplots(figsize=(16.5, 9.4))
ax.set_xlim(0, 170); ax.set_ylim(0, 100); ax.axis('off')


def card(x, y, w, h, title, color, tintc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.4',
                                linewidth=2, edgecolor=color, facecolor=tintc))
    ax.text(x + w / 2, y + h - 2.6, title, ha='center', va='center',
            fontsize=12.5, fontweight='bold', color=color)
    ax.plot([x + 2.5, x + w - 2.5], [y + h - 4.8, y + h - 4.8], color=color, lw=1, alpha=0.45)


def arrow(x0, y0, x1, y1, lw=2.6, scale=22, color='#8A949E'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=scale,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0))


def thumb(arr, cx, cy, zoom=0.10, edge='white', lw=0.8):
    ax.add_artist(AnnotationBbox(OffsetImage(arr.astype(np.uint8), zoom=zoom), (cx, cy),
                                 frameon=True, pad=0.02, bboxprops=dict(edgecolor=edge, lw=lw)))


# ======================= BANDE HAUTE : flux principal ======================= #
TY, TH = 74, 22

# Stage A : tuiles
ax_x, ax_w = 3, 30
card(ax_x, TY, ax_w, TH, 'Lame WSI  ->  tuiles', BLUE, TINT['blue'])
for i in range(3):
    thumb(PATCHES[i], ax_x + 8 + i * 7.5, TY + 11, zoom=0.115)
ax.text(ax_x + ax_w / 2, TY + 3.2, r'$N$ tuiles  (coords .h5)', ha='center', fontsize=10, color=MUTED)
arrow(ax_x + ax_w, TY + TH / 2, 39, TY + TH / 2)

# Stage B : UNI
b_x, b_w = 39, 27
card(b_x, TY, b_w, TH, 'Extracteur UNI', BLUE, TINT['blue'])
ax.text(b_x + b_w / 2, TY + 14.5, 'ViT-L/16', ha='center', fontsize=13, fontweight='bold', color=INK)
ax.text(b_x + b_w / 2, TY + 11, 'gelé (figé)', ha='center', fontsize=10, color=MUTED)
rng = np.random.RandomState(0)
ax.imshow(rng.rand(6, 22) ** 1.4, cmap='Blues', extent=(b_x + 5, b_x + b_w - 5, TY + 4, TY + 8),
          aspect='auto', vmin=-0.2, vmax=1.1, zorder=3)
ax.text(b_x + b_w / 2, TY + 2.4, r'features  $N \times 1024$', ha='center', fontsize=10, color=MUTED)
arrow(b_x + b_w, TY + TH / 2, 72, TY + TH / 2)

# Stage C : attention gated
c_x, c_w = 72, 95
card(c_x, TY, c_w, TH, 'ABMIL  -  attention gated  (Ilse, 2018)', ORANGE, TINT['orange'])
ax.text(c_x + 3, TY + 15.5, r'projection  $\mathbf{h}=\mathrm{ReLU}(W\mathbf{x})$', ha='left',
        fontsize=10.5, color=INK)
vy, uy = TY + 9.5, TY + 4.8
for (by, txt) in [(vy, r'$V=\tanh(W_v\mathbf{h})$'), (uy, r'$U=\sigma(W_u\mathbf{h})$')]:
    ax.add_patch(FancyBboxPatch((c_x + 3, by), 17, 3.6, boxstyle='round,pad=0,rounding_size=0.6',
                                linewidth=1.4, edgecolor=ORANGE, facecolor='white'))
    ax.text(c_x + 11.5, by + 1.8, txt, ha='center', va='center', fontsize=10, color=INK)
mcx, mcy = c_x + 25.5, TY + 9.0
ax.add_patch(Circle((mcx, mcy), 1.7, edgecolor=ORANGE, facecolor='white', lw=2, zorder=4))
ax.text(mcx, mcy, r'$\odot$', ha='center', va='center', fontsize=13, color=ORANGE, zorder=5)
arrow(c_x + 20, vy + 1.8, mcx - 1.6, mcy + 0.7, lw=1.5, scale=11)
arrow(c_x + 20, uy + 1.8, mcx - 1.6, mcy - 0.7, lw=1.5, scale=11)
arrow(mcx + 1.7, mcy, mcx + 7.5, mcy, lw=1.7, scale=13)
ax.text(mcx + 12, mcy + 1.2, r'$a_i=\mathrm{softmax}\,(w^\top(V\odot U))$', ha='left', fontsize=10.5,
        color=INK, va='center')
# barres de poids d'attention (jet)
hs = [.16, .42, .1, .72, .26, .58, .09, .34, .95, .2, .5, .14, .3]
bx0 = mcx + 34
for i, hh in enumerate(hs):
    ax.add_patch(Rectangle((bx0 + i * 1.15, TY + 4.5), 0.85, hh * 8.5, facecolor=cm.jet(hh), edgecolor='none'))
ax.text(bx0 + len(hs) * 1.15 / 2, TY + 2.0, r'poids $a_i$  ($\sum_i a_i=1$)', ha='center',
        fontsize=9.5, color=MUTED)

# fleche descendante vers le panneau pooling
arrow(c_x + c_w / 2, TY, c_x + c_w / 2, 60, lw=2.6, scale=22)
ax.text(c_x + c_w / 2 + 1.5, 66, 'attention', ha='left', fontsize=9.5, color=MUTED, style='italic')

# ===================== PANNEAU "POOLING D'ATTENTION" ======================== #
PY, PHt = 6, 52
ax.add_patch(FancyBboxPatch((3, PY), 164, PHt, boxstyle='round,pad=0,rounding_size=1.6',
                            linewidth=2.2, edgecolor=RED, facecolor='#FCF3F2'))
ax.text(8, PY + PHt - 4, 'Pooling d\'attention', ha='left', fontsize=13, fontweight='bold', color=RED)
ax.text(8, PY + PHt - 8.5, 'chaque tuile pondérée par son attention, puis sommée', ha='left',
        fontsize=10, color=MUTED)

# tuiles reelles teintees par attention (illustratif)
avals = [0.95, 0.62, 0.30, 0.12, 0.03]
tx0, step, ty0 = 9, 13, PY + 22
for i, a in enumerate(avals):
    cx = tx0 + i * step
    thumb(tint(PATCHES[i], a), cx, ty0, zoom=0.15, edge=cm.jet(a), lw=2.2)
    ax.text(cx, ty0 - 10.5, rf'$a_{{{i+1}}}={a:.2f}$', ha='center', fontsize=10, color=INK)
ax.text(tx0 + 2 * step, ty0 + 12.5, 'tuiles teintées par l\'attention (bleu faible  ->  rouge fort)',
        ha='center', fontsize=9.5, color=MUTED, style='italic')

# legende couleur
cbx, cby, cbw, cbh = tx0 - 4, PY + 3.5, 58, 2.4
grad = np.linspace(0, 1, 256).reshape(1, -1)
ax.imshow(grad, cmap='jet', extent=(cbx, cbx + cbw, cby, cby + cbh), aspect='auto', zorder=3)
ax.text(cbx, cby - 1.8, 'faible', ha='left', fontsize=9, color=MUTED)
ax.text(cbx + cbw, cby - 1.8, 'forte attention', ha='right', fontsize=9, color=MUTED)

# -> z -> classifieur -> P  (chaine compacte, tient dans le cadre)
last = tx0 + 4 * step          # centre derniere tuile
arrow(last + 7, ty0, last + 13, ty0, lw=2.2, scale=18)
ax.text(last + 22, ty0 + 0.3, r'$\mathbf{z}=\sum_i a_i\,\mathbf{h}_i$', ha='center', va='center',
        fontsize=15, color=ORANGE)
arrow(last + 31, ty0, last + 37, ty0, lw=2.2, scale=18)
ax.add_patch(FancyBboxPatch((last + 37, ty0 - 3.2), 26, 6.4, boxstyle='round,pad=0,rounding_size=1',
                            linewidth=1.6, edgecolor=GREEN, facecolor='white'))
ax.text(last + 50, ty0, r'classifieur $\to$ logit $\to$ $\sigma$', ha='center', va='center',
        fontsize=10, color=INK)
arrow(last + 63, ty0, last + 69, ty0, lw=2.2, scale=18)
ax.add_patch(FancyBboxPatch((last + 69, ty0 - 3.4), 24, 6.8, boxstyle='round,pad=0,rounding_size=1.2',
                            linewidth=0, facecolor=RED))
ax.text(last + 81, ty0, r'$P(\mathrm{tumeur})$', ha='center', va='center', fontsize=12,
        fontweight='bold', color='white')

# ============================== titres ===================================== #
fig.suptitle('Pipeline MIL faiblement supervisé  -  ABMIL + UNI sur Camelyon16 (WSI-Lite)',
             fontsize=16, fontweight='bold', y=0.985, color=INK)

plt.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.01)
fig.savefig(os.path.join(OUTDIR, 'schema_pipeline.png'), dpi=220, facecolor='white', bbox_inches='tight')
fig.savefig(os.path.join(OUTDIR, 'schema_pipeline.pdf'), facecolor='white', bbox_inches='tight')
print('saved', os.path.join(OUTDIR, 'schema_pipeline.png'))
