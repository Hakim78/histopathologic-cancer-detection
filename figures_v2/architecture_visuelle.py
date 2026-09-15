# -*- coding: utf-8 -*-
"""Architecture de Pathos Pro, dans le langage visuel des revues de pathologie
computationnelle : vraies tuiles a chaque etape, vocabulaire pictographique
(extracteur, representation, agregateur, prediction), etapes numerotees.

Toutes les images sont des sorties reelles du logiciel (assets_archi/, rapatriees
du serveur local) ; les tirages Monte Carlo sont les 30 tirages mesures de la
vignette Douter. Aucun chiffre de performance.
"""
import json
from PIL import Image, ImageDraw, ImageFont, ImageOps

L, H = 3840, 2160
ENCRE = (18, 20, 23, 255)
SECOND = (107, 102, 118, 255)
GRIS = (185, 180, 199, 255)
VIOLET = (91, 63, 184, 255)
VIOLET_DOUX = (237, 232, 248, 255)
AMBRE = (185, 114, 15, 255)
AMBRE_FOND = (247, 236, 221, 255)
BLANC = (255, 255, 255, 255)
BORD = (226, 223, 234, 255)

F = 'C:/Windows/Fonts/'
police = {
    'panneau': ImageFont.truetype(F + 'seguisb.ttf', 44),
    'titre': ImageFont.truetype(F + 'seguisb.ttf', 36),
    'texte': ImageFont.truetype(F + 'segoeui.ttf', 30),
    'petit': ImageFont.truetype(F + 'segoeui.ttf', 27),
    'chip': ImageFont.truetype(F + 'seguisb.ttf', 24),
    'badge': ImageFont.truetype(F + 'seguisb.ttf', 34),
    'valeur': ImageFont.truetype(F + 'seguisb.ttf', 27),
    'ambre': ImageFont.truetype(F + 'seguisb.ttf', 32),
}

A = 'figures_v2/assets_archi/'


def nombre_fr(valeur):
    return f'{valeur:.3f}'.replace('.', ',')
image = Image.new('RGBA', (L, H), (0, 0, 0, 0))
d = ImageDraw.Draw(image)


def coller_arrondi(img, x, y, taille=None, rayon=18, bord=BORD):
    if taille:
        img = img.resize(taille, Image.LANCZOS)
    masque = Image.new('L', img.size, 0)
    ImageDraw.Draw(masque).rounded_rectangle([0, 0, img.size[0] - 1, img.size[1] - 1],
                                             radius=rayon, fill=255)
    image.paste(img.convert('RGBA'), (x, y), masque)
    d.rounded_rectangle([x, y, x + img.size[0], y + img.size[1]], radius=rayon,
                        outline=bord, width=3)
    return img.size


def coller_picto(nom, x, y, h):
    """Pose un pictogramme v2 du kit Canva, hauteur imposee, largeur au ratio."""
    p = Image.open('figures_v2/schemas/canva_kit/' + nom).convert('RGBA')
    l = int(p.size[0] * h / p.size[1])
    p = p.resize((l, h), Image.LANCZOS)
    image.paste(p, (int(x), int(y)), p)
    return l


def badge(x, y, n):
    d.ellipse([x - 30, y - 30, x + 30, y + 30], fill=ENCRE)
    d.text((x, y), str(n), font=police['badge'], fill=BLANC, anchor='mm')


def chip(x, y, texte, fond=VIOLET, encre=BLANC):
    l = d.textlength(texte, font=police['chip']) + 36
    d.rounded_rectangle([x, y - 23, x + l, y + 23], radius=23, fill=fond)
    d.text((x + l / 2, y), texte, font=police['chip'], fill=encre, anchor='mm')
    return l


def fleche(x0, y0, x1, y1, couleur=GRIS, largeur=6):
    import math
    d.line([x0, y0, x1, y1], fill=couleur, width=largeur)
    angle = math.atan2(y1 - y0, x1 - x0)
    for signe in (1, -1):
        d.line([x1, y1, x1 - 24 * math.cos(angle - signe * 0.45),
                y1 - 24 * math.sin(angle - signe * 0.45)], fill=couleur, width=largeur)


def extracteur(x, y, h=150, entraine=True):
    """Pictogramme d'extracteur : trois barres verticales arrondies."""
    couleur = VIOLET if entraine else GRIS
    largeurs = [40, 32, 26]
    hauteurs = [h, int(h * 0.74), int(h * 0.5)]
    cx = x
    for la, ha in zip(largeurs, hauteurs):
        boite = [cx, y + (h - ha) / 2, cx + la, y + (h + ha) / 2]
        if entraine:
            d.rounded_rectangle(boite, radius=13, fill=couleur)
        else:
            d.rounded_rectangle(boite, radius=13, fill=BLANC, outline=couleur, width=4)
            yy = boite[1] + 12
            while yy < boite[3] - 8:
                d.line([boite[0] + 8, yy, boite[2] - 8, yy], fill=couleur, width=3)
                yy += 16
        cx += la + 12
    return cx - x - 12


def carte(x, y, l=58, h=80, points=3):
    """Pictogramme de representation : carte violette a points."""
    d.rounded_rectangle([x, y, x + l, y + h], radius=12, fill=VIOLET)
    for i in range(points):
        cy = y + h * (i + 1) / (points + 1)
        d.ellipse([x + l / 2 - 8, cy - 8, x + l / 2 + 8, cy + 8],
                  fill=BLANC, outline=VIOLET, width=3)
        d.ellipse([x + l / 2 - 3, cy - 3, x + l / 2 + 3, cy + 3], fill=ENCRE)


def carre_prediction(x, y, cote=56, libelle=None):
    d.rounded_rectangle([x, y, x + cote, y + cote], radius=12, fill=VIOLET_DOUX,
                        outline=VIOLET, width=4)
    if libelle:
        d.text((x + cote / 2, y + cote + 26), libelle, font=police['petit'],
               fill=SECOND, anchor='mm')


# ============================== (a) de la lame aux tuiles =========================
d.text((140, 96), '(a)  De la lame aux tuiles', font=police['panneau'], fill=ENCRE)

macro = Image.open(A + 'macro_native.png').convert('RGB')
tm = coller_arrondi(macro, 140, 180, taille=(460, 345))
badge(174, 214, 1)
d.text((370, 560), 'lame numérisée', font=police['titre'], fill=ENCRE, anchor='mm')
d.text((370, 602), '.svs · .ndpi · .mrxs, via OpenSlide', font=police['petit'],
       fill=SECOND, anchor='mm')

fleche(624, 352, 700, 352)

# La meme lame, grille de tuilage par-dessus.
grille = macro.resize((460, 345), Image.LANCZOS).convert('RGBA')
dg = ImageDraw.Draw(grille)
for gx in range(0, 461, 66):
    dg.line([gx, 0, gx, 345], fill=(91, 63, 184, 165), width=3)
for gy in range(0, 346, 66):
    dg.line([0, gy, 460, gy], fill=(91, 63, 184, 165), width=3)
coller_arrondi(grille, 710, 180)
badge(744, 214, 2)
d.text((940, 560), 'échelle physique vérifiée, puis tuilage',
       font=police['titre'], fill=ENCRE, anchor='mm')
d.text((940, 602), 'au grossissement d\u2019entraînement, 10×',
       font=police['petit'], fill=SECOND, anchor='mm')
d.ellipse([712, 638, 726, 652], fill=AMBRE)
d.text((738, 645), 'sans échelle : aucune taille affirmée', font=police['petit'],
       fill=SECOND, anchor='lm')

fleche(1194, 352, 1264, 352)

# Trois vraies tuiles sorties du tuilage.
for i, nom in enumerate(['tuile_768_576.png', 'voisin_480_1248.png',
                         'tuile_864_960.png']):
    t = Image.open(A + nom).convert('RGB')
    coller_arrondi(t, 1286 + i * 54, 208 + i * 44, taille=(190, 190), rayon=14)
d.text((1470, 560), 'tuiles', font=police['titre'], fill=ENCRE, anchor='mm')
d.text((1470, 602), 'jugées une à une', font=police['petit'], fill=SECOND,
       anchor='mm')

# ============================== (b) branche fragment ==============================
d.text((140, 742), '(b)  Branche fragment', font=police['panneau'], fill=ENCRE)
chip(700, 764, 'ENTRAÎNÉ', VIOLET, BLANC)
YB = 850

tuile = Image.open(A + 'tuile_requete.png').convert('RGB')
# Les cinq vues exactes du protocole : originale, deux miroirs, deux rotations.
vues = [tuile, ImageOps.mirror(tuile), ImageOps.flip(tuile),
        tuile.rotate(90), tuile.rotate(270)]
for i, vue in enumerate(vues):
    coller_arrondi(vue, 140 + i * 44, YB + 26 + i * 26, taille=(150, 150), rayon=14)
badge(174, YB + 60, 3)
d.text((360, YB + 348), 'TTA : 5 vues de la même tuile', font=police['petit'],
       fill=SECOND, anchor='mm')
d.text((360, YB + 384), 'originale, miroirs, rotations', font=police['petit'],
       fill=SECOND, anchor='mm')

fleche(640, YB + 130, 716, YB + 130)
lex = coller_picto('05b_picto_convnext_v2.png', 740, YB + 35, 190)
d.text((740 + lex / 2, YB + 262), 'ConvNeXt-Tiny', font=police['texte'], fill=ENCRE,
       anchor='mm')
d.text((740 + lex / 2, YB + 300), '+ tête résiduelle', font=police['texte'],
       fill=ENCRE, anchor='mm')
fleche(740 + lex + 24, YB + 130, 1096, YB + 130)
coller_picto('06b_picto_representation_v2.png', 1114, YB + 76, 108)
d.text((1153, YB + 250), 'représentation', font=police['petit'],
       fill=SECOND, anchor='mm')
fleche(1210, YB + 130, 1496, YB + 130)
coller_picto('07b_picto_prediction_v2.png', 1512, YB + 90, 80)
d.text((1548, YB + 250), 'probabilité par tuile,', font=police['petit'],
       fill=SECOND, anchor='mm')
d.text((1548, YB + 284), 'moyenne des 5 vues', font=police['petit'],
       fill=SECOND, anchor='mm')

# ============================== (c) branche lame entiere ==========================
d.text((140, 1332), '(c)  Branche lame entière', font=police['panneau'], fill=ENCRE)
chip(640, 1354, 'UNI GELÉ', GRIS, ENCRE)
chip(640 + 190, 1354, 'ABMIL ENTRAÎNÉ', VIOLET, BLANC)
YC = 1440

noms = ['tuile_0_0.png', 'tuile_768_576.png', 'tuile_864_960.png',
        'voisin_960_1344.png', 'tuile_1152_768.png', 'voisin_864_1344.png']
for i, nom in enumerate(noms):
    t = Image.open(A + nom).convert('RGB')
    coller_arrondi(t, 140 + (i % 3) * 118, YC + 30 + (i // 3) * 118,
                   taille=(104, 104), rayon=12)
badge(174, YC + 64, 4)
d.text((310, YC + 320), 'toutes les tuiles', font=police['petit'], fill=SECOND,
       anchor='mm')

fleche(510, YC + 148, 586, YC + 148)
lex2 = coller_picto('08b_picto_uni_v2.png', 604, YC + 44, 200)
d.text((604 + lex2 / 2, YC + 278), 'encodeur UNI', font=police['texte'], fill=ENCRE,
       anchor='mm')
d.text((604 + lex2 / 2, YC + 315), 'jamais modifié', font=police['petit'],
       fill=SECOND, anchor='mm')
fleche(604 + lex2 + 22, YC + 148, 604 + lex2 + 88, YC + 148)

# Nuage de representations : un vecteur par tuile.
bx = 604 + lex2 + 104
for i in range(6):
    coller_picto('06b_picto_representation_v2.png',
                 bx + (i % 3) * 54, YC + 50 + (i // 3) * 92, 76)
d.text((bx + 76, YC + 268), 'une représentation', font=police['petit'], fill=SECOND,
       anchor='mm')
d.text((bx + 76, YC + 302), 'par tuile', font=police['petit'], fill=SECOND,
       anchor='mm')
fleche(bx + 172, YC + 148, bx + 238, YC + 148)

lchip = chip(bx + 254, YC + 148, 'ABMIL · ATTENTION', VIOLET, BLANC)
d.text((bx + 254 + lchip / 2, YC + 210), 'pondère chaque tuile', font=police['petit'],
       fill=SECOND, anchor='mm')
fleche(bx + 254 + lchip + 16, YC + 148, bx + 254 + lchip + 82, YC + 148)
coller_picto('06b_picto_representation_v2.png', bx + 254 + lchip + 98, YC + 104, 88)
d.text((bx + 254 + lchip + 130, YC + 240), 'lame', font=police['petit'], fill=SECOND,
       anchor='mm')
fleche(bx + 254 + lchip + 176, YC + 148, bx + 254 + lchip + 238, YC + 148)
coller_picto('07b_picto_prediction_v2.png', bx + 254 + lchip + 254, YC + 108, 80)
d.text((bx + 254 + lchip + 294, YC + 240), 'prédiction lame', font=police['petit'],
       fill=SECOND, anchor='mm')

# ============================== (d) contre-verifications ==========================
DX0, DX1 = 1960, 3700
d.text((DX0, 96), '(d)  Contre-vérifications, greffées sur la sortie',
       font=police['panneau'], fill=ENCRE)

def carte_verif(y0, y1):
    d.rounded_rectangle([DX0, y0, DX1, y1], radius=24, fill=BLANC, outline=BORD,
                        width=3)

# Grad-CAM : la tuile puis la carte, vraies sorties.
carte_verif(180, 500)
badge(DX0 + 34, 214, 5)
coller_arrondi(Image.open(A + 'tuile_requete.png').convert('RGB'),
               DX0 + 40, 220, taille=(240, 240), rayon=14)
fleche(DX0 + 300, 340, DX0 + 356, 340)
gc = Image.open(A + 'gradcam.png').convert('RGB').resize((240, 240), Image.NEAREST)
coller_arrondi(gc, DX0 + 372, 220, rayon=14)
d.text((DX0 + 680, 262), 'Grad-CAM', font=police['titre'], fill=ENCRE, anchor='lm')
d.text((DX0 + 680, 316), 'où le modèle a regardé, tuile par tuile',
       font=police['texte'], fill=SECOND, anchor='lm')
d.text((DX0 + 680, 366), 'vraie sortie du logiciel ; cette carte',
       font=police['petit'], fill=SECOND, anchor='lm')
d.text((DX0 + 680, 402), 'n\u2019est pas un contour de lésion',
       font=police['petit'], fill=SECOND, anchor='lm')

# Monte Carlo : la meme tuile, trois reseaux perturbes, la distribution reelle.
carte_verif(540, 860)
coller_arrondi(Image.open(A + 'tuile_requete.png').convert('RGB'),
               2000, 596, taille=(148, 148), rayon=14)
fleche(2166, 670, 2226, 670)
coller_picto('12b_reseaux_dropout.png', 2240, 548, 250)
d.text((2500, 830), '30 passes, neurones éteints au hasard à chaque passe',
       font=police['petit'], fill=SECOND, anchor='mm')
fleche(2790, 670, 2848, 670)
coller_picto('12c_distribution_tirages.png', 2862, 576, 184)
d.text((2875, 792), '0,45', font=police['petit'], fill=SECOND, anchor='lm')
d.text((3079, 792), '0,50', font=police['petit'], fill=SECOND, anchor='mm')
d.text((3283, 792), '0,55', font=police['petit'], fill=SECOND, anchor='rm')
d.text((3350, 640), 'Monte Carlo Dropout', font=police['titre'], fill=ENCRE,
       anchor='lm')
d.text((3350, 694), 'quand le modèle hésite', font=police['texte'],
       fill=SECOND, anchor='lm')
d.text((3350, 744), 'la dispersion des réponses',
       font=police['petit'], fill=SECOND, anchor='lm')
d.text((3350, 780), 'mesure le doute ; ici, à cheval', font=police['petit'],
       fill=SECOND, anchor='lm')
d.text((3350, 816), 'sur la frontière sain-tumeur', font=police['petit'],
       fill=SECOND, anchor='lm')

# FAISS : la requete vectorisee, l'espace indexe, puis les vrais voisins.
carte_verif(900, 1220)
coller_arrondi(Image.open(A + 'tuile_requete.png').convert('RGB'),
               2000, 936, taille=(148, 148), rayon=14)
fleche(2166, 1010, 2222, 1010)
coller_picto('14_faiss_espace.png', 2236, 926, 226)
d.text((2418, 1190), '73 vecteurs indexés, les 3 plus proches',
       font=police['petit'], fill=SECOND, anchor='mm')
fleche(2624, 1010, 2682, 1010)
voisins = json.load(open(A + 'similaires.json', encoding='utf-8'))['voisins'][:3]
for i, v in enumerate(voisins):
    nom = f"voisin_{v['x']}_{v['y']}.png"
    coller_arrondi(Image.open(A + nom).convert('RGB'),
                   2700 + i * 172, 936, taille=(150, 150), rayon=14)
    d.text((2775 + i * 172, 1122), nombre_fr(v['similarite']),
           font=police['valeur'], fill=VIOLET, anchor='mm')
d.text((3240, 982), 'Recherche FAISS', font=police['titre'], fill=ENCRE,
       anchor='lm')
d.text((3240, 1036), 'à quoi le cas ressemble', font=police['texte'],
       fill=SECOND, anchor='lm')
d.text((3240, 1086), 'recherche dans les représentations,',
       font=police['petit'], fill=SECOND, anchor='lm')
d.text((3240, 1122), 'pas dans les pixels ; étiquettes =',
       font=police['petit'], fill=SECOND, anchor='lm')
d.text((3240, 1158), 'prédictions, pas verdicts',
       font=police['petit'], fill=SECOND, anchor='lm')

# ============================== (e) restitution et journal ========================
# Greffe en tirets depuis les verifications.
yy = 1226
while yy < 1298:
    d.line([DX0 + 870, yy, DX0 + 870, min(yy + 18, 1298)], fill=GRIS, width=5)
    yy += 30

d.rounded_rectangle([DX0, 1300, DX1, 1740], radius=24, fill=BLANC, outline=BORD,
                    width=3)
badge(DX0 + 34, 1334, 6)
d.text(((DX0 + DX1) / 2, 1366), 'Restitution', font=police['panneau'], fill=ENCRE,
       anchor='mm')
y = 1446
for ligne in ['régions détectées sur la lame',
              'catégorie de taille par lésion']:
    d.ellipse([DX0 + 60, y - 8, DX0 + 76, y + 8], fill=VIOLET)
    d.text((DX0 + 100, y), ligne, font=police['texte'], fill=ENCRE, anchor='lm')
    y += 64
d.rounded_rectangle([DX0 + 44, y - 6, DX1 - 44, y + 118], radius=18, fill=AMBRE_FOND)
d.rounded_rectangle([DX0 + 44, y - 6, DX0 + 58, y + 118], radius=7, fill=AMBRE)
d.text((DX0 + 84, y + 28), 'pN non attribué', font=police['ambre'], fill=AMBRE,
       anchor='lm')
d.text((DX0 + 84, y + 78), 'réservé au pathologiste', font=police['petit'],
       fill=SECOND, anchor='lm')

fleche((DX0 + DX1) / 2, 1740, (DX0 + DX1) / 2, 1806)
d.rounded_rectangle([DX0, 1810, DX1, 1990], radius=24, fill=BLANC, outline=BORD,
                    width=3)
d.text(((DX0 + DX1) / 2, 1866), 'Journal d\u2019audit', font=police['titre'],
       fill=ENCRE, anchor='mm')
d.text(((DX0 + DX1) / 2, 1926),
       'trois registres : proposition du modèle, décision du praticien, annotations',
       font=police['petit'], fill=SECOND, anchor='mm')

# Convergence des deux branches vers la restitution.
d.line([1790, YB + 130, 1880, YB + 130], fill=GRIS, width=6)
d.line([1790, YC + 148, 1880, YC + 148], fill=GRIS, width=6)
d.line([1880, YB + 130, 1880, 1515], fill=GRIS, width=6)
d.line([1880, YC + 148, 1880, 1515], fill=GRIS, width=6)
fleche(1880, 1515, 1952, 1515)

# ============================== legende ==========================================
ly = 2050
d.text((140, ly + 34), 'Légende', font=police['titre'], fill=ENCRE, anchor='lm')
x = 360
l = coller_picto('05b_picto_convnext_v2.png', x, ly, 68)
d.text((x + l + 24, ly + 34), 'extracteur entraîné', font=police['petit'],
       fill=SECOND, anchor='lm')
x += 420
l = coller_picto('08b_picto_uni_v2.png', x, ly, 68)
d.text((x + l + 24, ly + 34), 'encodeur gelé', font=police['petit'], fill=SECOND,
       anchor='lm')
x += 380
l = coller_picto('06b_picto_representation_v2.png', x, ly + 4, 60)
d.text((x + l + 24, ly + 34), 'représentation', font=police['petit'], fill=SECOND,
       anchor='lm')
x += 300
chip(x, ly + 34, 'AGRÉGATEUR', VIOLET, BLANC)
x += 250
l = coller_picto('07b_picto_prediction_v2.png', x, ly + 8, 52)
d.text((x + l + 24, ly + 34), 'prédiction', font=police['petit'], fill=SECOND,
       anchor='lm')
x += 240
d.rounded_rectangle([x, ly + 14, x + 14, ly + 54], radius=7, fill=AMBRE)
d.text((x + 38, ly + 34), 'limite déclarée', font=police['petit'], fill=SECOND,
       anchor='lm')

image.save('figures_v2/architecture_visuelle.png')
apercu = Image.new('RGB', (L, H), (242, 242, 242))
apercu.paste(image, (0, 0), image)
apercu.save('figures_v2/architecture_visuelle_apercu.png')
print('architecture_visuelle.png :', image.size)
