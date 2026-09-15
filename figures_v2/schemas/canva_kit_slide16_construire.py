# -*- coding: utf-8 -*-
"""Kit Canva de la slide 16 (protocole des resultats) : chaque element en fichier.

Contenu :
  01_tuile_1..5        les cinq vraies tuiles du panneau fragment
  02_cadenas           le cadenas du test verrouille, transparent
  03_lame_c16          la vraie lame test_064 (a dupliquer pour l'empilement)
  04_plis_croises      la validation croisee amelioree : cinq decoupages, une
                       sortie par pli, convergence vers le noeud moyenne
  05_roc_test_verrouille        la courbe ROC officielle du test verrouille
  06_bootstrap_test_verrouille  la distribution bootstrap officielle (B = 2000)
Les deux dernieres sont decoupees de figures_v2/12_auc_bootstrap_ci.png sans
aucune retouche des donnees.
"""
import os
import shutil
from PIL import Image, ImageDraw

DST = 'figures_v2/schemas/canva_kit_slide16/'
os.makedirs(DST, exist_ok=True)
A = 'figures_v2/assets_archi/'
VIOLET = (91, 63, 184, 255)
VIOLET_MOYEN = (141, 119, 206, 255)
VIOLET_DOUX = (237, 232, 248, 255)
ENCRE = (18, 20, 23, 255)
BLANC = (255, 255, 255, 255)

# ---------- tuiles et lame ----------
for i, nom in enumerate(['tuile_768_576', 'voisin_480_1248', 'tuile_864_960',
                         'tuile_0_0', 'voisin_864_1344'], 1):
    shutil.copy(A + nom + '.png', DST + f'01_tuile_{i}.png')
shutil.copy('figures_v2/schemas/_tissu_test064.png', DST + '03_lame_c16.png')

# ---------- cadenas ----------
im = Image.new('RGBA', (220, 240), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
d.arc([56, 16, 164, 128], 180, 360, fill=ENCRE, width=18)
d.rounded_rectangle([30, 104, 190, 220], radius=22, fill=ENCRE)
d.ellipse([98, 132, 122, 156], fill=BLANC)
d.line([110, 150, 110, 186], fill=BLANC, width=12)
im.save(DST + '02_cadenas.png')

# ---------- validation croisee amelioree ----------
im = Image.new('RGBA', (2040, 480), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
h_ligne, ecart = 72, 20
for pli in range(5):
    cy = 20 + pli * (h_ligne + ecart) + h_ligne // 2
    for seg in range(5):
        x0 = 20 + seg * 306
        if seg == pli:
            d.rounded_rectangle([x0, cy - h_ligne // 2, x0 + 292, cy + h_ligne // 2],
                                radius=12, fill=VIOLET_DOUX, outline=VIOLET, width=4)
        else:
            d.rounded_rectangle([x0, cy - h_ligne // 2, x0 + 292, cy + h_ligne // 2],
                                radius=12, fill=VIOLET_MOYEN)
    # la sortie du pli : un point, puis la convergence vers la moyenne
    d.line([1552, cy, 1600, cy], fill=VIOLET_MOYEN, width=5)
    d.ellipse([1600, cy - 13, 1626, cy + 13], fill=VIOLET)
    d.line([1626, cy, 1874, 240], fill=(141, 119, 206, 170), width=5)
d.ellipse([1874, 214, 1926, 266], fill=VIOLET)
d.ellipse([1888, 228, 1912, 252], fill=BLANC)
im.save(DST + '04_plis_croises.png')

# ---------- courbes officielles, decoupees sans retouche ----------
officielle = Image.open('figures_v2/12_auc_bootstrap_ci.png').convert('RGB')
L, H = officielle.size
officielle.crop((int(L * 0.505), int(H * 0.075), L, H)).save(
    DST + '05_roc_test_verrouille.png')
officielle.crop((0, int(H * 0.075), int(L * 0.50), H)).save(
    DST + '06_bootstrap_test_verrouille.png')

for f in sorted(os.listdir(DST)):
    print(' ', f)
