# -*- coding: utf-8 -*-
"""Schema de protocole pour la slide de resultats : d'ou sortent les deux AUC.

Panneau gauche, le fragment : PatchCamelyon 220 025, decoupage 70/15/15, test
verrouille (cadenas), AUC 0,9979 avec IC bootstrap B = 2 000.
Panneau droit, la lame entiere : CAMELYON16 270/129, validation croisee a cinq
plis, AUC 0,9954 +/- 0,0039. Aucune autre valeur. Vraies tuiles, vraie lame.
Meme palette et meme style que le schema d'architecture. 16:9, transparent.
"""
import math
from PIL import Image, ImageDraw, ImageFont

L, H = 3840, 2160
ENCRE = (18, 20, 23, 255)
SECOND = (107, 102, 118, 255)
GRIS = (185, 180, 199, 255)
VIOLET = (91, 63, 184, 255)
VIOLET_MOYEN = (141, 119, 206, 255)
VIOLET_DOUX = (237, 232, 248, 255)
BLANC = (255, 255, 255, 255)
BORD = (226, 223, 234, 255)

F = 'C:/Windows/Fonts/'
police = {
    'panneau': ImageFont.truetype(F + 'seguisb.ttf', 52),
    'sous_panneau': ImageFont.truetype(F + 'segoeui.ttf', 34),
    'bloc': ImageFont.truetype(F + 'seguisb.ttf', 36),
    'texte': ImageFont.truetype(F + 'segoeui.ttf', 32),
    'petit': ImageFont.truetype(F + 'segoeui.ttf', 29),
    'effectif': ImageFont.truetype(F + 'seguisb.ttf', 30),
    'auc': ImageFont.truetype(F + 'seguisb.ttf', 84),
}

A = 'figures_v2/assets_archi/'
image = Image.new('RGBA', (L, H), (0, 0, 0, 0))
d = ImageDraw.Draw(image)


def coller_arrondi(chemin, x, y, taille, rayon=16):
    img = Image.open(chemin).convert('RGBA').resize(taille, Image.LANCZOS)
    masque = Image.new('L', taille, 0)
    ImageDraw.Draw(masque).rounded_rectangle([0, 0, taille[0] - 1, taille[1] - 1],
                                             radius=rayon, fill=255)
    image.paste(img, (x, y), masque)
    d.rounded_rectangle([x, y, x + taille[0], y + taille[1]], radius=rayon,
                        outline=BORD, width=3)


def fleche(x0, y0, x1, y1, libelle=None, decale=(0, 0)):
    d.line([x0, y0, x1, y1], fill=GRIS, width=6)
    angle = math.atan2(y1 - y0, x1 - x0)
    for signe in (1, -1):
        d.line([x1, y1, x1 - 26 * math.cos(angle - signe * 0.45),
                y1 - 26 * math.sin(angle - signe * 0.45)], fill=GRIS, width=6)
    if libelle:
        d.text(((x0 + x1) / 2 + decale[0], (y0 + y1) / 2 + decale[1]), libelle,
               font=police['effectif'], fill=VIOLET, anchor='mm')


def cadenas(cx, cy, taille=58):
    t = taille
    d.arc([cx - t * 0.26, cy - t * 0.62, cx + t * 0.26, cy + t * 0.10],
          180, 360, fill=ENCRE, width=8)
    d.rounded_rectangle([cx - t * 0.40, cy - t * 0.06, cx + t * 0.40, cy + t * 0.52],
                        radius=10, fill=ENCRE)
    d.ellipse([cx - 6, cy + t * 0.08, cx + 6, cy + t * 0.20], fill=BLANC)
    d.line([cx, cy + t * 0.18, cx, cy + t * 0.34], fill=BLANC, width=5)


# =============================== panneau gauche ===================================
d.rounded_rectangle([140, 140, 1840, 2020], radius=28, fill=BLANC,
                    outline=BORD, width=3)
d.text((220, 250), 'Le fragment', font=police['panneau'], fill=ENCRE, anchor='lm')
d.text((220, 322), 'PatchCamelyon', font=police['sous_panneau'], fill=SECOND,
       anchor='lm')

tuiles = ['tuile_768_576.png', 'voisin_480_1248.png', 'tuile_864_960.png',
          'tuile_0_0.png', 'voisin_864_1344.png']
for i, nom in enumerate(tuiles):
    coller_arrondi(A + nom, 470 + i * 172, 400, (150, 150))
d.text((990, 620), '220 025 fragments · 40,5 % tumoraux', font=police['texte'],
       fill=ENCRE, anchor='mm')
d.text((990, 668), 'découpage 70 / 15 / 15', font=police['petit'], fill=SECOND,
       anchor='mm')

# eventail vers les trois sous-ensembles, effectifs portes par les fleches
boites = [('Entraînement', '154 017', 220, VIOLET_DOUX, VIOLET),
          ('Validation', '33 004', 710, BLANC, BORD),
          ('Test', '33 004', 1200, BLANC, ENCRE)]
for nom, effectif, bx, fond, bord in boites:
    fleche(990, 706, bx + 230, 886, effectif,
           decale=(-74 if bx < 990 else (74 if bx > 990 else 44), -14))
    d.rounded_rectangle([bx, 890, bx + 460, 1006], radius=20, fill=fond,
                        outline=bord, width=5 if bord == ENCRE else 3)
    d.text((bx + 230, 948), nom, font=police['bloc'], fill=ENCRE, anchor='mm')
cadenas(1590, 942)
d.text((1430, 1062), 'verrouillé, ouvert une seule fois', font=police['petit'],
       fill=SECOND, anchor='mm')

fleche(1430, 1108, 1400, 1436)
# La courbe officielle du test verrouille, decoupee de 12_auc_bootstrap_ci sans
# retouche, posee a cote de la plaque : le chiffre et la preuve, ensemble.
coller_arrondi('figures_v2/schemas/canva_kit_slide16/05_roc_test_verrouille.png',
               230, 1330, (760, 545))
d.text((610, 1916), 'courbe ROC officielle du test verrouillé',
       font=police['petit'], fill=SECOND, anchor='mm')
d.rounded_rectangle([1030, 1450, 1760, 1740], radius=24, fill=VIOLET_DOUX,
                    outline=VIOLET, width=5)
d.text((1395, 1560), 'AUC 0,9979', font=police['auc'], fill=ENCRE, anchor='mm')
d.text((1395, 1672), 'intervalle de confiance bootstrap, B = 2 000',
       font=police['petit'], fill=SECOND, anchor='mm')

# =============================== panneau droit ====================================
d.rounded_rectangle([2000, 140, 3700, 2020], radius=28, fill=BLANC,
                    outline=BORD, width=3)
d.text((2080, 250), 'La lame entière', font=police['panneau'], fill=ENCRE,
       anchor='lm')
d.text((2080, 322), 'CAMELYON16', font=police['sous_panneau'], fill=SECOND,
       anchor='lm')

# une vraie lame du corpus, empilee pour dire la pluralite
for i in range(2, -1, -1):
    coller_arrondi('figures_v2/schemas/_tissu_test064.png',
                   2620 + i * 44, 386 + i * 30, (300, 300))
d.text((2850, 762), "lames d'entraînement", font=police['texte'], fill=ENCRE,
       anchor='mm')

fleche(2850, 806, 2850, 892, '270 lames', decale=(150, 0))

# validation croisee : cinq decoupages, une sortie par pli, un noeud moyenne.
element = Image.open(
    'figures_v2/schemas/canva_kit_slide16/04_plis_croises.png').convert('RGBA')
larg = 1020
haut = int(element.size[1] * larg / element.size[0])
element = element.resize((larg, haut), Image.LANCZOS)
image.paste(element, (2340, 920), element)
d.text((2540, 920 + haut + 42), 'validation croisée à cinq plis',
       font=police['petit'], fill=SECOND, anchor='mm')

# du noeud moyenne vers le test, en coude
nx = 2340 + int(1900 / 2040 * larg)
ny = 920 + int(240 / 480 * haut)
d.line([nx, ny + 16, nx, 1210], fill=GRIS, width=6)
d.line([nx, 1210, 2850, 1210], fill=GRIS, width=6)
d.text((3070, 1176), 'cinq modèles', font=police['effectif'], fill=VIOLET,
       anchor='mm')
fleche(2850, 1210, 2850, 1416)
d.rounded_rectangle([2560, 1420, 3140, 1546], radius=20, fill=BLANC,
                    outline=ENCRE, width=5)
d.text((2850, 1464), 'Test', font=police['bloc'], fill=ENCRE, anchor='mm')
d.text((2850, 1512), '129 lames', font=police['petit'], fill=SECOND, anchor='mm')

fleche(2850, 1546, 3080, 1652, 'cinq évaluations', decale=(200, -20))
# La courbe officielle du run ABMIL + UNI : les cinq plis traces sur le test,
# copiee d'evaluation_pro/wsi_step2_cv sans retouche. En symetrie du panneau
# gauche : la preuve a cote du chiffre.
coller_arrondi('evaluation_pro/wsi_step2_cv/cv_roc.png', 2040, 1400, (500, 510))
d.text((2290, 1952), 'courbe ROC officielle, cinq plis sur le test',
       font=police['petit'], fill=SECOND, anchor='mm')
d.rounded_rectangle([2620, 1660, 3620, 1950], radius=24, fill=VIOLET_DOUX,
                    outline=VIOLET, width=5)
d.text((3120, 1770), 'AUC 0,9954 ± 0,0039', font=police['auc'], fill=ENCRE,
       anchor='mm')
d.text((3120, 1882), 'moyenne et écart-type des cinq plis', font=police['petit'],
       fill=SECOND, anchor='mm')

image.save('figures_v2/protocole_resultats.png')
apercu = Image.new('RGB', (L, H), (242, 242, 242))
apercu.paste(image, (0, 0), image)
apercu.save('figures_v2/protocole_resultats_apercu.png')
print('protocole_resultats.png :', image.size)
