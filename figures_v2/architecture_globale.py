# -*- coding: utf-8 -*-
"""Schéma d'architecture globale de Pathos Pro, pour la soutenance.

Vue d'ensemble, de la lame au verdict. Deux branches parallèles au centre : c'est
LE point de la slide. Le gelé se distingue de l'entraîné (tirets gris contre violet
plein). Aucun chiffre de performance. 16:9, fond transparent, onze blocs.
"""
from PIL import Image, ImageDraw, ImageFont

L, H = 3840, 2160
ENCRE = (18, 20, 23, 255)
SECOND = (107, 102, 118, 255)
GRIS = (185, 180, 199, 255)
VIOLET = (91, 63, 184, 255)
AMBRE = (185, 114, 15, 255)
BLANC = (255, 255, 255, 255)
BORD = (226, 223, 234, 255)
AMBRE_FOND = (247, 236, 221, 255)

F = 'C:/Windows/Fonts/'
police = {
    'titre': ImageFont.truetype(F + 'seguisb.ttf', 46),
    'titre_p': ImageFont.truetype(F + 'seguisb.ttf', 40),
    'sous': ImageFont.truetype(F + 'segoeui.ttf', 32),
    'sous_p': ImageFont.truetype(F + 'segoeui.ttf', 30),
    'module': ImageFont.truetype(F + 'seguisb.ttf', 36),
    'module_q': ImageFont.truetype(F + 'segoeui.ttf', 31),
    'etiquette': ImageFont.truetype(F + 'seguisb.ttf', 29),
    'chip': ImageFont.truetype(F + 'seguisb.ttf', 25),
    'legende': ImageFont.truetype(F + 'segoeui.ttf', 30),
    'caption': ImageFont.truetype(F + 'segoeuii.ttf', 34),
    'ambre': ImageFont.truetype(F + 'seguisb.ttf', 34),
}

image = Image.new('RGBA', (L, H), (0, 0, 0, 0))
d = ImageDraw.Draw(image)


def centre_texte(x, y, texte, fonte, couleur, ancre='mm'):
    d.text((x, y), texte, font=fonte, fill=couleur, anchor=ancre)


def rect_pointille(boite, rayon, couleur, largeur=4, tiret=24, trou=16):
    """Bordure en tirets d'un rectangle arrondi : côtés en tirets, coins pleins."""
    x0, y0, x1, y1 = boite
    r = rayon
    # Coins : arcs pleins.
    for (bx, by, angle0, angle1) in [
            (x0, y0, 180, 270), (x1 - 2 * r, y0, 270, 360),
            (x1 - 2 * r, y1 - 2 * r, 0, 90), (x0, y1 - 2 * r, 90, 180)]:
        d.arc([bx, by, bx + 2 * r, by + 2 * r], angle0, angle1,
              fill=couleur, width=largeur)
    # Côtés : tirets.
    def tirets(a, b, vertical):
        debut, fin = a, b
        pos = debut
        while pos < fin:
            bout = min(pos + tiret, fin)
            if vertical is None:
                pass
            elif vertical is False:
                d.line([pos, vertical_y, bout, vertical_y], fill=couleur, width=largeur)
            else:
                d.line([vertical_x, pos, vertical_x, bout], fill=couleur, width=largeur)
            pos = bout + trou
    vertical_y = y0 + largeur // 2 - 1
    tirets(x0 + r, x1 - r, False)
    vertical_y = y1 - largeur // 2
    tirets(x0 + r, x1 - r, False)
    vertical_x = x0 + largeur // 2 - 1
    tirets(y0 + r, y1 - r, True)
    vertical_x = x1 - largeur // 2
    tirets(y0 + r, y1 - r, True)


def chip(cx, cy, texte, fond, texte_couleur):
    l = d.textlength(texte, font=police['chip']) + 40
    d.rounded_rectangle([cx - l, cy - 24, cx, cy + 24], radius=24, fill=fond)
    centre_texte(cx - l / 2, cy, texte, police['chip'], texte_couleur)


def bloc(boite, titre, sous, style='blanc', chip_texte=None, titre_fonte='titre'):
    x0, y0, x1, y1 = boite
    if style == 'entraine':
        d.rounded_rectangle(boite, radius=28, fill=BLANC, outline=VIOLET, width=5)
        d.rounded_rectangle([x0, y0, x0 + 14, y1], radius=7, fill=VIOLET)
        if chip_texte:
            chip(x1 - 22, y0 + 44, chip_texte, VIOLET, BLANC)
    elif style == 'gele':
        d.rounded_rectangle(boite, radius=28, fill=BLANC)
        rect_pointille(boite, 28, GRIS, largeur=5)
        if chip_texte:
            chip(x1 - 22, y0 + 44, chip_texte, GRIS, ENCRE)
    else:
        d.rounded_rectangle(boite, radius=28, fill=BLANC, outline=BORD, width=3)
    cx = (x0 + x1) / 2 + (7 if style == 'entraine' else 0)
    total = 58 + len(sous) * 44
    y = (y0 + y1) / 2 - total / 2 + 28
    centre_texte(cx, y, titre, police[titre_fonte], ENCRE)
    y += 58
    for ligne in sous:
        centre_texte(cx, y, ligne, police['sous'], SECOND)
        y += 44


def fleche(points, couleur=GRIS, largeur=6, pointe=True):
    for a, b in zip(points, points[1:]):
        d.line([a, b], fill=couleur, width=largeur)
    for p in points[1:-1]:
        d.ellipse([p[0] - largeur / 2, p[1] - largeur / 2,
                   p[0] + largeur / 2, p[1] + largeur / 2], fill=couleur)
    if pointe:
        (x0, y0), (x1, y1) = points[-2], points[-1]
        import math
        angle = math.atan2(y1 - y0, x1 - x0)
        for signe in (1, -1):
            d.line([x1, y1,
                    x1 - 26 * math.cos(angle - signe * 0.44),
                    y1 - 26 * math.sin(angle - signe * 0.44)],
                   fill=couleur, width=largeur)


YC = 1080

# --- flux amont -----------------------------------------------------------------
bloc([240, YC - 130, 760, YC + 130], 'Lame numérisée',
     ['.svs · .ndpi · .mrxs', 'ouverte via OpenSlide'])
fleche([(760, YC), (848, YC)])
bloc([850, YC - 150, 1392, YC + 150], 'Échelle physique vérifiée',
     ['µm par pixel lu et contrôlé', 'sans échelle :', 'aucune taille affirmée'],
     titre_fonte='titre_p')
fleche([(1392, YC), (1478, YC)])
bloc([1480, YC - 130, 1992, YC + 130], 'Tuilage',
     ["au grossissement", "d'entraînement, 10×"])

# --- fourche et branches parallèles ----------------------------------------------
# Symetrie stricte autour de l'axe : c'est elle qui fait lire « parallele ».
YA, YB = YC - 420, YC + 420
fleche([(1992, YC), (2058, YC), (2058, YA), (2122, YA)])
fleche([(1992, YC), (2058, YC), (2058, YB), (2122, YB)])

d.text((2130, YA - 172), 'BRANCHE FRAGMENT', font=police['etiquette'], fill=SECOND)
bloc([2130, YA - 135, 2960, YA + 135], 'ConvNeXt-Tiny + tête résiduelle',
     ['TTA ×5 à l\u2019inférence'], style='entraine', chip_texte='ENTRAÎNÉ',
     titre_fonte='titre_p')

d.text((2130, YB - 172), 'BRANCHE LAME ENTIÈRE', font=police['etiquette'], fill=SECOND)
bloc([2130, YB - 135, 2508, YB + 135], 'Encodeur UNI',
     ['représentations', 'de fondation'], style='gele', chip_texte='GELÉ',
     titre_fonte='titre_p')
fleche([(2508, YB), (2576, YB)])
bloc([2580, YB - 135, 2960, YB + 135], 'Agrégation ABMIL',
     ['attention par tuile'], style='entraine', chip_texte='ENTRAÎNÉ',
     titre_fonte='titre_p')

centre_texte(2545, YC, 'la même lame, lue deux fois, indépendamment',
             police['caption'], SECOND)

# --- convergence ------------------------------------------------------------------
fleche([(2960, YA), (3040, YA), (3040, YC - 6)], pointe=False)
fleche([(2960, YB), (3040, YB), (3040, YC + 6)], pointe=False)
fleche([(3040, YC), (3106, YC)])

# --- restitution ------------------------------------------------------------------
SX0, SX1 = 3110, 3660
d.rounded_rectangle([SX0, YC - 215, SX1, YC + 215], radius=28, fill=BLANC,
                    outline=BORD, width=3)
centre_texte((SX0 + SX1) / 2, YC - 215 + 64, 'Restitution', police['titre'], ENCRE)
y = YC - 215 + 138
for ligne in ['régions détectées sur la lame', 'catégorie de taille par lésion']:
    d.ellipse([SX0 + 44, y - 7, SX0 + 58, y + 7], fill=VIOLET)
    d.text((SX0 + 80, y), ligne, font=police['sous'], fill=ENCRE, anchor='lm')
    y += 62
d.rounded_rectangle([SX0 + 30, y - 4, SX1 - 30, y + 116], radius=18, fill=AMBRE_FOND)
d.rounded_rectangle([SX0 + 30, y - 4, SX0 + 42, y + 116], radius=6, fill=AMBRE)
d.text((SX0 + 66, y + 30), 'pN non attribué', font=police['ambre'], fill=AMBRE,
       anchor='lm')
d.text((SX0 + 66, y + 78), 'réservé au pathologiste', font=police['sous_p'],
       fill=SECOND, anchor='lm')

# --- contre-vérifications, greffées sur la sortie ---------------------------------
d.text((SX0, 268), 'CONTRE-VÉRIFICATIONS', font=police['etiquette'], fill=SECOND)
modules = [('Grad-CAM', 'où il a regardé'),
           ('Monte Carlo Dropout', 'quand il hésite'),
           ('Recherche FAISS', 'à quoi le cas ressemble')]
ym = 330
for nom, question in modules:
    d.rounded_rectangle([SX0, ym, SX1, ym + 118], radius=22, fill=BLANC,
                        outline=BORD, width=3)
    d.ellipse([SX0 + 40, ym + 51, SX0 + 56, ym + 67], fill=VIOLET)
    d.text((SX0 + 84, ym + 40), nom, font=police['module'], fill=ENCRE, anchor='lm')
    d.text((SX0 + 84, ym + 84), question, font=police['module_q'], fill=SECOND,
           anchor='lm')
    ym += 140
# Greffe en tirets : ce n'est pas le flux principal, c'est un regard sur lui.
xg = (SX0 + SX1) / 2
yy = ym - 16
while yy < YC - 222:
    d.line([xg, yy, xg, min(yy + 20, YC - 222)], fill=GRIS, width=5)
    yy += 34

# --- journal, en aval -------------------------------------------------------------
fleche([(xg, YC + 215), (xg, 1462)])
bloc([SX0, 1465, SX1, 1685], 'Journal d\u2019audit',
     ['trois registres : proposition,', 'décision, annotations'],
     titre_fonte='titre_p')

# --- légende ----------------------------------------------------------------------
lx, ly = 244, 1980
d.rounded_rectangle([lx, ly, lx + 52, ly + 52], radius=12, fill=BLANC,
                    outline=VIOLET, width=4)
d.text((lx + 74, ly + 26), 'entraîné dans ce projet', font=police['legende'],
       fill=SECOND, anchor='lm')
lx2 = lx + 74 + d.textlength('entraîné dans ce projet', font=police['legende']) + 70
d.rounded_rectangle([lx2, ly, lx2 + 52, ly + 52], radius=12, fill=BLANC)
rect_pointille([lx2, ly, lx2 + 52, ly + 52], 12, GRIS, largeur=4, tiret=10, trou=8)
d.text((lx2 + 74, ly + 26), 'gelé, jamais modifié', font=police['legende'],
       fill=SECOND, anchor='lm')

image.save('figures_v2/architecture_globale.png')
apercu = Image.new('RGB', (L, H), (242, 242, 242))
apercu.paste(image, (0, 0), image)
apercu.save('figures_v2/architecture_globale_apercu.png')
print('architecture_globale.png :', image.size)
