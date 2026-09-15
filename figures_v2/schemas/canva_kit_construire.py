# -*- coding: utf-8 -*-
"""Kit Canva du schema d'architecture visuelle : chaque image en fichier separe,
numerote dans l'ordre de pose, pictogrammes en PNG transparent a taille double.
Le texte, lui, sera pose en natif dans Canva (police Inter)."""
import json
import shutil
from PIL import Image, ImageDraw, ImageOps

SRC = 'figures_v2/assets_archi/'
DST = 'figures_v2/schemas/canva_kit/'
VIOLET = (91, 63, 184, 255)
GRIS = (185, 180, 199, 255)
BLANC = (255, 255, 255, 255)
ENCRE = (18, 20, 23, 255)

import os
os.makedirs(DST, exist_ok=True)

# ---------- panneau (a) ----------
shutil.copy(SRC + 'macro_native.png', DST + '01_lame_numerisee.png')

macro = Image.open(SRC + 'macro_native.png').convert('RGBA')
dg = ImageDraw.Draw(macro)
for gx in range(0, macro.size[0] + 1, 66):
    dg.line([gx, 0, gx, macro.size[1]], fill=(91, 63, 184, 165), width=3)
for gy in range(0, macro.size[1] + 1, 66):
    dg.line([0, gy, macro.size[0], gy], fill=(91, 63, 184, 165), width=3)
macro.save(DST + '02_lame_grille.png')

for i, nom in enumerate(['tuile_768_576', 'voisin_480_1248', 'tuile_864_960'], 1):
    shutil.copy(SRC + nom + '.png', DST + f'03_tuile_{i}.png')

# ---------- panneau (b) : les cinq vues TTA reelles ----------
tuile = Image.open(SRC + 'tuile_requete.png').convert('RGB')
vues = [('originale', tuile), ('miroir_horizontal', ImageOps.mirror(tuile)),
        ('miroir_vertical', ImageOps.flip(tuile)),
        ('rotation_90', tuile.rotate(90)), ('rotation_270', tuile.rotate(270))]
for i, (nom, vue) in enumerate(vues, 1):
    vue.save(DST + f'04_vue_tta_{i}_{nom}.png')

# ---------- pictogrammes transparents, taille double ----------
def picto_extracteur(entraine, chemin):
    im = Image.new('RGBA', (300, 340), (0, 0, 0, 0))
    p = ImageDraw.Draw(im)
    couleur = VIOLET if entraine else GRIS
    cx, h = 10, 300
    for la, ha in [(80, 300), (64, 222), (52, 150)]:
        boite = [cx, 20 + (h - ha) / 2, cx + la, 20 + (h + ha) / 2]
        if entraine:
            p.rounded_rectangle(boite, radius=26, fill=couleur)
        else:
            p.rounded_rectangle(boite, radius=26, fill=BLANC, outline=couleur, width=8)
            yy = boite[1] + 24
            while yy < boite[3] - 16:
                p.line([boite[0] + 16, yy, boite[2] - 16, yy], fill=couleur, width=6)
                yy += 32
        cx += la + 24
    im.save(chemin)

picto_extracteur(True, DST + '05_picto_extracteur_entraine.png')
picto_extracteur(False, DST + '08_picto_encodeur_gele.png')

carte = Image.new('RGBA', (116, 160), (0, 0, 0, 0))
p = ImageDraw.Draw(carte)
p.rounded_rectangle([0, 0, 115, 159], radius=24, fill=VIOLET)
for i in range(3):
    cy = 160 * (i + 1) / 4
    p.ellipse([58 - 16, cy - 16, 58 + 16, cy + 16], fill=BLANC, outline=VIOLET, width=6)
    p.ellipse([58 - 6, cy - 6, 58 + 6, cy + 6], fill=ENCRE)
carte.save(DST + '06_picto_representation.png')

carre = Image.new('RGBA', (120, 120), (0, 0, 0, 0))
p = ImageDraw.Draw(carre)
p.rounded_rectangle([4, 4, 115, 115], radius=24, fill=(237, 232, 248, 255),
                    outline=VIOLET, width=8)
carre.save(DST + '07_picto_prediction.png')

# ---------- panneau (c) : les six tuiles d'entree ----------
noms_c = ['tuile_0_0', 'tuile_768_576', 'tuile_864_960',
          'voisin_960_1344', 'tuile_1152_768', 'voisin_864_1344']
for i, nom in enumerate(noms_c, 1):
    shutil.copy(SRC + nom + '.png', DST + f'09_grille_tuile_{i}.png')

# ---------- panneau (d) ----------
shutil.copy(SRC + 'tuile_requete.png', DST + '10_gradcam_tuile_origine.png')
gc = Image.open(SRC + 'gradcam.png').convert('RGB').resize((384, 384), Image.NEAREST)
gc.save(DST + '11_gradcam_carte.png')

# Bande Monte Carlo : axe, bande, 30 tirages reels ; le texte se posera dans Canva.
tirages = json.load(open('figures_v2/vignettes/animation_data.json',
                         encoding='utf-8'))['douter']['tirages']
bande = Image.new('RGBA', (1200, 180), (0, 0, 0, 0))
p = ImageDraw.Draw(bande)
ax0, ax1, ay = 30, 1170, 90
p.line([ax0, ay, ax1, ay], fill=GRIS, width=6)
mini, maxi = min(tirages), max(tirages)
p.rounded_rectangle([ax0 + mini * (ax1 - ax0), ay - 40,
                     ax0 + maxi * (ax1 - ax0), ay + 40], radius=16,
                    fill=(91, 63, 184, 40))
for t in tirages:
    x = ax0 + t * (ax1 - ax0)
    p.line([x, ay - 34, x, ay + 34], fill=VIOLET, width=6)
bande.save(DST + '12_bande_montecarlo.png')

for i, nom in enumerate(['voisin_960_1344', 'voisin_864_1344', 'voisin_480_1248'], 1):
    shutil.copy(SRC + nom + '.png', DST + f'13_faiss_voisin_{i}.png')

for f in sorted(os.listdir(DST)):
    print(' ', f)
