# -*- coding: utf-8 -*-
"""Pictogrammes v2 du kit Canva : chaque brique dessinee comme ce qu'elle est.

Memes tailles de toile que les v1, pour un echange un pour un dans Canva :
  convnext 300x340, uni 300x340, representation 116x160, prediction 120x120.
"""
import math
from PIL import Image, ImageDraw

DST = 'figures_v2/schemas/canva_kit/'
VIOLET = (91, 63, 184, 255)
VIOLETS = [(139, 117, 208, 255), (109, 82, 196, 255),
           (91, 63, 184, 255), (62, 40, 138, 255)]
GRIS = (166, 161, 180, 255)
BLANC = (255, 255, 255, 255)
ENCRE = (18, 20, 23, 255)

# ---------- ConvNeXt-Tiny + tete residuelle : pyramide d'etages + saut ----------
im = Image.new('RGBA', (300, 340), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
hauteurs = [300, 232, 168, 112]           # la resolution decroit 24 -> 12 -> 6 -> 3
largeur, x = 38, 2
for h, c in zip(hauteurs, VIOLETS):       # la teinte fonce comme les canaux
    d.rounded_rectangle([x, 20 + (300 - h) / 2, x + largeur, 20 + (300 + h) / 2],
                        radius=13, fill=c)
    x += largeur + 8
# tete residuelle : bloc separe, arc de saut par-dessus, somme a l'arrivee
d.rounded_rectangle([210, 120, 248, 224], radius=10, fill=VIOLET)
d.arc([184, 88, 274, 212], 180, 360, fill=VIOLET, width=7)
d.ellipse([260, 136, 288, 164], fill=BLANC, outline=VIOLET, width=6)
d.line([274, 142, 274, 158], fill=VIOLET, width=5)
d.line([266, 150, 282, 150], fill=VIOLET, width=5)
im.save(DST + '05b_picto_convnext_v2.png')

# ---------- Encodeur UNI : patchs, pile transformer, flocon (gele) ----------
im = Image.new('RGBA', (300, 340), (0, 0, 0, 0))
d = ImageDraw.Draw(im)

def tirets_rect(boite, rayon, couleur, largeur=6, tiret=16, trou=10):
    x0, y0, x1, y1 = boite
    d.rounded_rectangle(boite, radius=rayon, outline=None)
    # cotes horizontaux
    for yy in (y0, y1):
        xx = x0 + rayon
        while xx < x1 - rayon:
            d.line([xx, yy, min(xx + tiret, x1 - rayon), yy], fill=couleur,
                   width=largeur)
            xx += tiret + trou
    for xx in (x0, x1):
        yy = y0 + rayon
        while yy < y1 - rayon:
            d.line([xx, yy, xx, min(yy + tiret, y1 - rayon)], fill=couleur,
                   width=largeur)
            yy += tiret + trou
    for cx, cy, a0, a1 in [(x0, y0, 180, 270), (x1 - 2 * rayon, y0, 270, 360),
                           (x1 - 2 * rayon, y1 - 2 * rayon, 0, 90),
                           (x0, y1 - 2 * rayon, 90, 180)]:
        d.arc([cx, cy, cx + 2 * rayon, cy + 2 * rayon], a0, a1, fill=couleur,
              width=largeur)

# pile de couches transformer (trois plaques)
for i, yy in enumerate([60, 128, 196]):
    boite = [30, yy, 240, yy + 48]
    d.rounded_rectangle(boite, radius=14, fill=BLANC)
    tirets_rect(boite, 14, GRIS)
# rangee de patchs en entree
for i in range(4):
    d.rounded_rectangle([30 + i * 56, 276, 30 + i * 56 + 44, 320], radius=8,
                        fill=(228, 225, 236, 255), outline=GRIS, width=4)
d.line([135, 272, 135, 250], fill=GRIS, width=6)
# flocon : six branches et leurs barbules
cx, cy, r = 262, 56, 30
for k in range(6):
    a = math.pi / 3 * k
    ex, ey = cx + r * math.cos(a), cy + r * math.sin(a)
    d.line([cx, cy, ex, ey], fill=GRIS, width=5)
    for f in (0.55,):
        px, py = cx + r * f * math.cos(a), cy + r * f * math.sin(a)
        for da in (math.pi / 5, -math.pi / 5):
            d.line([px, py, px + 10 * math.cos(a + da), py + 10 * math.sin(a + da)],
                   fill=GRIS, width=4)
im.save(DST + '08b_picto_uni_v2.png')

# ---------- Representation : vecteur-colonne d'intensites ----------
im = Image.new('RGBA', (116, 160), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
d.rounded_rectangle([14, 2, 102, 158], radius=18, fill=BLANC, outline=VIOLET,
                    width=5)
alphas = [235, 90, 170, 45, 210, 120]
for i, a in enumerate(alphas):
    y = 12 + i * 23
    d.rounded_rectangle([26, y, 90, y + 17], radius=5,
                        fill=(91, 63, 184, a))
im.save(DST + '06b_picto_representation_v2.png')

# ---------- Prediction : carre a sigmoide ----------
im = Image.new('RGBA', (120, 120), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
d.rounded_rectangle([4, 4, 115, 115], radius=24, fill=(237, 232, 248, 255),
                    outline=VIOLET, width=8)
points = []
for i in range(41):
    t = -5 + 10 * i / 40
    points.append((24 + 72 * i / 40, 92 - 64 / (1 + math.exp(-t))))
d.line(points, fill=VIOLET, width=7, joint='curve')
im.save(DST + '07b_picto_prediction_v2.png')

# ---------- planche de controle ----------
planche = Image.new('RGB', (1000, 420), (242, 242, 242))
for chemin, x in [('05b_picto_convnext_v2.png', 30), ('08b_picto_uni_v2.png', 370),
                  ('06b_picto_representation_v2.png', 710),
                  ('07b_picto_prediction_v2.png', 850)]:
    p = Image.open(DST + chemin)
    planche.paste(p, (x, (420 - p.size[1]) // 2), p)
planche.save(DST + '_planche_pictos_v2.png')
print('pictos v2 generes')
