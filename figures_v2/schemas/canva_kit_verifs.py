# -*- coding: utf-8 -*-
"""Pieces v2 des contre-verifications : le MECANISME rendu visible.

  12b_reseaux_dropout.png  trois mini-reseaux, neurones eteints differents a
                           chaque passe (le dropout, dessine)
  12c_distribution_tirages.png  les 30 tirages reels empiles en distribution
  14_faiss_espace.png      la requete vectorisee, le champ de vecteurs indexes,
                           les trois plus proches allumes
"""
import json
from PIL import Image, ImageDraw

DST = 'figures_v2/schemas/canva_kit/'
VIOLET = (91, 63, 184, 255)
VIOLET_CLAIR = (155, 135, 215, 255)
GRIS = (176, 171, 190, 255)
GRIS_CLAIR = (206, 202, 216, 255)
BLANC = (255, 255, 255, 255)

# ---------- trois passes du meme reseau, neurones eteints differents ----------
im = Image.new('RGBA', (620, 300), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
colonnes = [3, 4, 2]
eteints_par_passe = [{(0, 1), (1, 2)}, {(1, 0), (2, 1)}, {(0, 2), (1, 3)}]

def reseau(x0, y0, eteints):
    positions = {}
    for c, n in enumerate(colonnes):
        for i in range(n):
            positions[(c, i)] = (x0 + c * 78, y0 + 24 + i * 36 + (4 - n) * 18)
    for c in range(len(colonnes) - 1):
        for i in range(colonnes[c]):
            for j in range(colonnes[c + 1]):
                a, b = positions[(c, i)], positions[(c + 1, j)]
                mort = (c, i) in eteints or (c + 1, j) in eteints
                d.line([a, b], fill=(GRIS_CLAIR if mort else VIOLET_CLAIR), width=3)
    for cle, (px, py) in positions.items():
        if cle in eteints:
            d.ellipse([px - 11, py - 11, px + 11, py + 11], fill=BLANC,
                      outline=GRIS, width=4)
            d.line([px - 8, py + 8, px + 8, py - 8], fill=GRIS, width=4)
        else:
            d.ellipse([px - 11, py - 11, px + 11, py + 11], fill=VIOLET)

for k, eteints in enumerate(eteints_par_passe):
    reseau(24 + k * 205, 30 + k * 24, eteints)
im.save(DST + '12b_reseaux_dropout.png')

# ---------- distribution des 30 tirages reels ----------
tirages = json.load(open('figures_v2/vignettes/animation_data.json',
                         encoding='utf-8'))['douter']['tirages']
im = Image.new('RGBA', (520, 220), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
ax0, ax1, ay = 16, 504, 196
# Axe zoome sur [0,45 ; 0,55] : les tirages reels tiennent dans trois centiemes,
# un axe complet les ecraserait en aiguille. La frontiere 0,50 est marquee.
B0, B1 = 0.45, 0.55
projeter = lambda t: ax0 + (t - B0) / (B1 - B0) * (ax1 - ax0)
mini, maxi = min(tirages), max(tirages)
d.rounded_rectangle([projeter(mini), 20, projeter(maxi), ay],
                    radius=12, fill=(91, 63, 184, 26))
d.line([ax0, ay, ax1, ay], fill=GRIS, width=5)
xm = projeter(0.5)
yy = 16
while yy < ay - 6:
    d.line([xm, yy, xm, min(yy + 14, ay - 6)], fill=GRIS, width=4)
    yy += 24
pas_px = 15
piles = {}
for t in sorted(tirages):
    case = round(projeter(t) / pas_px)
    piles[case] = piles.get(case, 0) + 1
    x = case * pas_px
    y = ay - 12 - (piles[case] - 1) * 14
    d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=VIOLET)
im.save(DST + '12c_distribution_tirages.png')

# ---------- l'espace des vecteurs indexes ----------
im = Image.new('RGBA', (420, 260), (0, 0, 0, 0))
d = ImageDraw.Draw(im)

def vecteur(x, y, l, h, plein, alphas=(230, 120, 180)):
    d.rounded_rectangle([x, y, x + l, y + h], radius=7,
                        fill=VIOLET if plein else BLANC,
                        outline=VIOLET if plein else GRIS, width=3)
    for i, a in enumerate(alphas):
        cy = y + h * (i + 1) / 4
        d.rounded_rectangle([x + 5, cy - 3, x + l - 5, cy + 3], radius=3,
                            fill=(255, 255, 255, a) if plein
                            else (91, 63, 184, a - 60))

# la requete, un peu plus grande
vecteur(10, 100, 40, 62, True)
# le champ indexe : douze vecteurs, les trois plus proches en violet
grille = [(150, 26), (215, 18), (285, 40), (350, 30),
          (140, 96), (210, 88), (280, 104), (352, 98),
          (152, 176), (218, 190), (286, 178), (350, 186)]
proches = {1, 6, 9}
for i, (x, y) in enumerate(grille):
    vecteur(x, y, 30, 48, i in proches)
for i in proches:
    x, y = grille[i]
    d.line([52, 131, x, y + 24], fill=(91, 63, 184, 150), width=4)
im.save(DST + '14_faiss_espace.png')
print('pieces des contre-verifications generees')
