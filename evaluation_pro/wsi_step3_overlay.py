"""
ETAPE 3 / Figure 3 (WSI-Lite Camelyon16) : overlay de l'attention sur le VRAI tissu H&E.
Style fig-git-hm.jpg de CLAM : la lame test_064 + carte d'attention superposee.

Pipeline (a lancer sur KAGGLE, Internet ON) :
  1. Telecharge la WSI brute test_064.tif (~1.4 Go) depuis le bucket public AWS Open Data
     s3://camelyon-dataset (sans credentials).
  2. openslide -> vignette basse resolution du tissu.
  3. Reprojette les poids d'attention (coords + attention du .npz produit a l'Etape 2) sur
     la vignette : superposition jet, lissee, melangee au tissu proportionnellement a l'attention.
  4. Figure 2 panneaux : tissu seul | tissu + attention. Sauvegarde dans /kaggle/working.

PREREQUIS : deposer le fichier heatmap_input_test_064.npz (38 Ko, produit a l'Etape 2,
present en local dans evaluation_pro/wsi_step2_cv/) sur Kaggle, via "Add Input > Upload"
(il sera dans /kaggle/input/...), OU le laisser dans /kaggle/working/wsi_step2_cv/ si la
session de l'Etape 2 est encore vivante. Le script le cherche automatiquement.
"""
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'openslide-bin', 'openslide-python'], check=True)

import os, glob, time, urllib.request
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Circle
from scipy.ndimage import gaussian_filter
import openslide

SLIDE = 'test_064'
S3_URL = f'https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON16/images/{SLIDE}.tif'
OUT = '/kaggle/working'
WSI_PATH = f'{OUT}/{SLIDE}.tif'
OUTDIR = f'{OUT}/wsi_step3'
os.makedirs(OUTDIR, exist_ok=True)
MAXDIM = 2200          # taille max de la vignette (px)
ALPHA_MAX = 0.75       # opacite max de l'overlay (sur le foyer)

# ---- 1. localiser le .npz (coords + attention) ---- #
cands = (glob.glob(f'{OUT}/wsi_step2_cv/heatmap_input_{SLIDE}.npz') +
         glob.glob(f'/kaggle/input/**/heatmap_input_{SLIDE}.npz', recursive=True) +
         glob.glob(f'./heatmap_input_{SLIDE}.npz'))
assert cands, (f"heatmap_input_{SLIDE}.npz introuvable. Depose-le sur Kaggle (Add Input > Upload) "
               f"depuis ton local evaluation_pro/wsi_step2_cv/, ou relance l'Etape 2 dans cette session.")
z = np.load(cands[0], allow_pickle=True)
coords = z['coords'].astype(float); att = z['attention'].astype(float)
prob = float(z['prob']); patch_size = int(z['patch_size'])
print(f'[npz] {cands[0]} | {len(att)} tuiles | prob={prob:.4f} | patch_size={patch_size}')

# ---- 2. telecharger la WSI (idempotent + verifie la completude) ---- #
def remote_size():
    try:
        req = urllib.request.Request(S3_URL, method='HEAD')
        with urllib.request.urlopen(req, timeout=30) as h:
            return int(h.headers.get('Content-Length', 0))
    except Exception:
        return 0

EXPECTED = remote_size()
print(f'[wsi] taille distante = {EXPECTED/1e9:.2f} Go' if EXPECTED else '[wsi] taille distante inconnue')


def is_complete(path):
    if not os.path.exists(path):
        return False
    sz = os.path.getsize(path)
    return abs(sz - EXPECTED) < (1 << 20) if EXPECTED else sz > 1.35e9


if is_complete(WSI_PATH):
    print(f'[wsi] deja telechargee (complete) : {WSI_PATH} ({os.path.getsize(WSI_PATH)/1e9:.2f} Go)')
else:
    print(f'[wsi] telechargement {S3_URL} (~1.4 Go)...')
    tmp = WSI_PATH + '.part'
    for attempt in range(3):
        try:
            with urllib.request.urlopen(S3_URL, timeout=60) as r, open(tmp, 'wb') as f:
                total = int(r.headers.get('Content-Length', 0)) or EXPECTED
                done = 0; t0 = time.time()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk); done += len(chunk)
                    if done % (200 << 20) < (1 << 20):
                        print(f'   {done/1e9:.2f}/{total/1e9:.2f} Go ({done/max(time.time()-t0,1)/1e6:.0f} Mo/s)')
            # controle de completude : un flux S3 peut se fermer tot SANS exception
            if total and done < total:
                raise IOError(f'telechargement tronque {done}/{total} octets')
            if not total and done < 1.35e9:
                raise IOError(f'telechargement suspect ({done} octets < 1.35 Go)')
            os.replace(tmp, WSI_PATH)        # atomique : on ne garde qu'un fichier complet
            break
        except Exception as e:
            print(f'  tentative {attempt+1}/3 echouee : {e}')
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass
            if attempt == 2:
                raise
            time.sleep(5)
    print(f'[wsi] OK ({os.path.getsize(WSI_PATH)/1e9:.2f} Go)')

# ---- 3. vignette tissu + carte d'attention ---- #
try:
    slide = openslide.OpenSlide(WSI_PATH)
except Exception as e:
    if os.path.exists(WSI_PATH):
        os.remove(WSI_PATH)
    raise RuntimeError(f'WSI illisible (probablement tronquee) : {e}. Relance la cellule pour re-telecharger.')
W0, H0 = slide.dimensions
print(f'[openslide] niveau 0 = {W0} x {H0} | niveaux = {slide.level_count}')
if coords[:, 0].max() > W0 or coords[:, 1].max() > H0:
    print(f'[warn] coords hors cadre niveau 0 (max {coords[:,0].max():.0f},{coords[:,1].max():.0f} '
          f'vs {W0},{H0}) : reference de magnification a verifier.')

# cadrage sur l'empreinte tissulaire (bbox des coords + marge) -> lecture zoomee.
# La lame est immense et surtout du fond blanc : sans ce zoom, le tissu et le foyer
# d'attention seraient minuscules dans la vignette.
ps = patch_size
amax = att.max()
margin = 6 * ps
bx0 = max(0, int(coords[:, 0].min() - margin)); by0 = max(0, int(coords[:, 1].min() - margin))
bx1 = min(W0, int(coords[:, 0].max() + ps + margin)); by1 = min(H0, int(coords[:, 1].max() + ps + margin))
bw, bh = bx1 - bx0, by1 - by0
level = slide.get_best_level_for_downsample(max(bw, bh) / 1800.0)
ds = slide.level_downsamples[level]
rw, rh = int(bw / ds), int(bh / ds)
print(f'[vignette] zoom empreinte {rw} x {rh}  (niveau {level}, downsample {ds:.1f})')
base = np.asarray(slide.read_region((bx0, by0), level, (rw, rh)).convert('RGB')).astype(float) / 255.0

heat = np.zeros((rh, rw), float)
for (x, y), a in zip(coords, att):
    cx, cy = (x - bx0) / ds, (y - by0) / ds
    x0, y0 = int(cx), int(cy)
    x1, y1 = int(cx + ps / ds) + 1, int(cy + ps / ds) + 1
    heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1], a / amax)
heat_s = gaussian_filter(heat, sigma=4)
heat_s /= max(heat_s.max(), 1e-9)
alpha = np.clip(ALPHA_MAX * np.sqrt(heat_s), 0, ALPHA_MAX)     # transparent hors attention
rgba = cm.jet(heat_s)[..., :3]
overlay = base * (1 - alpha[..., None]) + rgba * alpha[..., None]
# foyer (barycentre pondere des 5 plus fortes tuiles), en coords vignette
t5 = np.argsort(att)[::-1][:5]; w5 = att[t5]
fc = (coords[t5] * w5[:, None]).sum(0) / w5.sum()
fc_r = ((fc[0] - bx0) / ds, (fc[1] - by0) / ds)
ring_r = max(9 * ps / ds, 28)

# ---- 4. figure 2 panneaux ---- #
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                     'mathtext.fontset': 'dejavusans'})
INK, MUTED = '#212121', '#6E6E6E'
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 8))
a1.imshow(base); a1.set_title('Tissu H&E (empreinte tissulaire)', fontsize=14, fontweight='bold', color=INK)
a2.imshow(overlay)
a2.add_patch(Circle(fc_r, ring_r, fill=False, edgecolor='black', lw=2, zorder=5))
a2.annotate("foyer d'attention", fc_r, xytext=(fc_r[0], fc_r[1] - ring_r - rh * 0.05),
            ha='center', va='bottom', fontsize=11, fontweight='bold', color='black',
            arrowprops=dict(arrowstyle='-', color='black', lw=1))
a2.set_title("Attention ABMIL + UNI superposee", fontsize=14, fontweight='bold', color=INK)
for ax in (a1, a2):
    ax.set_xticks([]); ax.set_yticks([])
sm = cm.ScalarMappable(cmap='jet'); sm.set_array([0, 1])
cb = fig.colorbar(sm, ax=a2, fraction=0.046, pad=0.02)
cb.set_label("attention (normalisee)", fontsize=11); cb.ax.tick_params(labelsize=9)

fig.suptitle(f"Overlay d'attention sur le tissu  -  lame {SLIDE} (Camelyon16)",
             fontsize=16, fontweight='bold', y=0.97, color=INK)
fig.text(0.5, 0.92, rf"$P(\mathrm{{tumeur}})={prob:.3f}$   |   {len(att)} tuiles   |   "
         "WSI brute depuis AWS Open Data (s3://camelyon-dataset)", ha='center', fontsize=12, color=MUTED)
fig.text(0.5, 0.045, "Attention reprojetee sur la vignette de la lame : le foyer chaud localise la "
         "region jugee tumorale par le modele.", ha='center', fontsize=10.5, color=MUTED)
fig.text(0.5, 0.02, "Carte illustrative (attention du modele), non validee contre les annotations "
         "lesionnelles (pas de FROC/IoU).", ha='center', fontsize=9.5, color='#9AA0A6', style='italic')

plt.subplots_adjust(left=0.02, right=0.97, top=0.88, bottom=0.08, wspace=0.06)
out = f'{OUTDIR}/overlay_{SLIDE}.png'
fig.savefig(out, dpi=200, facecolor='white', bbox_inches='tight')
fig.savefig(out.replace('.png', '.pdf'), facecolor='white', bbox_inches='tight')
# vignette tissu seule (utile pour le rapport)
plt.imsave(f'{OUTDIR}/thumb_{SLIDE}.png', np.clip(base, 0, 1))
print(f'[OK] Figure 3 sauvegardee : {out}')
print(f'     + thumb_{SLIDE}.png. Telecharge overlay_{SLIDE}.png depuis l\'Output Kaggle.')
