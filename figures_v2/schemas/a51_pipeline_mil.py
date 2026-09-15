# -*- coding: utf-8 -*-
"""Reconstruction du schema A5.1 (pipeline MIL) avec les chiffres corriges.

L'original portait deux erreurs : « 460 801 parametres » (c'est le compte de la
TETE RESIDUELLE ConvNeXt, detaille en A6.2, copie ici par erreur ; l'agregateur
ABMIL en compte 361 346) et « appris sur 129 lames » (129 est l'effectif du test
verrouille ; l'apprentissage se fait sur 270 lames). La sortie « P = 1,000 »
devient « > 0,999 », seule lecture honnete d'un arrondi a trois decimales.
Style et disposition inchanges ; miniatures reelles de la lame test_064.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
import numpy as np

BLEU, BLEU_B = '#8fa8d4', '#41598c'
ORANGE, ORANGE_B = '#f6cbaa', '#d9772e'
VERT, VERT_B = '#a9d4ae', '#3f9e4d'
ENCRE, GRISTX = '#1a1a1a', '#666666'
ORANGE_TXT = '#b35c14'

fig = plt.figure(figsize=(16.05, 10.95), dpi=200)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1605); ax.set_ylim(0, 1095)
ax.invert_yaxis(); ax.axis('off'); fig.patch.set_facecolor('white')


def bloc(x, y, l, h, titre, sous, couleur, bordure, gras=17, petit=13):
    ax.add_patch(FancyBboxPatch((x, y), l, h, boxstyle='round,pad=0,rounding_size=10',
                                facecolor=couleur, edgecolor=bordure, linewidth=2.4))
    lignes = [titre] + sous
    y0 = y + h / 2 - (len(lignes) - 1) * 13
    ax.text(x + l / 2, y0, titre, ha='center', va='center', fontsize=gras,
            fontweight='bold', color=ENCRE)
    for i, s in enumerate(sous):
        ax.text(x + l / 2, y0 + 26 * (i + 1), s, ha='center', va='center',
                fontsize=petit, color='#444444')


def fleche(x0, y0, x1, y1, texte=None, dy=-10):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>',
                                 mutation_scale=22, linewidth=2.2, color=ENCRE))
    if texte:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, texte, ha='center', va='bottom',
                fontsize=14, color=ENCRE,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.5))


# ---------------------------------------------------------------- titre et legende
ax.text(802, 42, 'Pipeline MIL faiblement supervisé  ·  ABMIL sur représentations '
        'UNI (Camelyon16)', ha='center', va='center', fontsize=22,
        fontweight='bold', color=ENCRE)
ax.text(802, 80, 'Un seul label par lame ; le modèle apprend seul quelles tuiles '
        'portent la décision', ha='center', va='center', fontsize=16, color=GRISTX)

for x, couleur, bordure, texte in [
        (125, VERT, VERT_B, 'donnée (tissu, décision)'),
        (615, BLEU, BLEU_B, 'gelé : aucun paramètre appris'),
        (1105, ORANGE, ORANGE_B, 'entraîné : 361 k paramètres')]:
    ax.add_patch(FancyBboxPatch((x, 112), 38, 22, boxstyle='round,pad=0,rounding_size=4',
                                facecolor=couleur, edgecolor='none'))
    ax.text(x + 50, 123, texte, ha='left', va='center', fontsize=15.5, color=ENCRE)

# ---------------------------------------------------------------- etape 1
ax.add_patch(FancyBboxPatch((45, 170), 1515, 350, boxstyle='round,pad=0,rounding_size=6',
                            facecolor='#f5f5f5', edgecolor='#cccccc', linewidth=1.4))
ax.text(75, 205, 'Étape 1 · Prétraitement et encodage', fontsize=20,
        fontweight='bold', color=ENCRE, va='center')
ax.text(660, 205, 'aucun paramètre appris', fontsize=16, fontweight='bold',
        color=BLEU_B, va='center')

tissu = np.asarray(Image.open('figures_v2/schemas/_tissu_test064.png').convert('RGB'))
ax.imshow(tissu, extent=[75, 260, 460, 275], zorder=3)
ax.add_patch(plt.Rectangle((75, 275), 185, 185, fill=False, edgecolor=ENCRE,
                           linewidth=1.6, zorder=4))
ax.text(167, 482, 'lame test_064', ha='center', fontsize=13, style='italic',
        color=GRISTX)

grille = tissu.copy()
pas = grille.shape[0] // 9
grille[::pas, :, :] = 60
grille[:, ::pas, :] = 60
ax.imshow(grille, extent=[355, 540, 460, 275], zorder=3)
ax.add_patch(plt.Rectangle((355, 275), 185, 185, fill=False, edgecolor=ENCRE,
                           linewidth=1.6, zorder=4))
ax.text(447, 482, 'tuilage 527 px', ha='center', fontsize=13, style='italic',
        color=GRISTX)

fleche(262, 367, 353, 367)
fleche(542, 367, 668, 367, '1 808 tuiles')
bloc(670, 305, 360, 124, 'Encodeur UNI', ['ViT-L/16  ·  gelé', 'aucun gradient'],
     BLEU, BLEU_B, gras=18, petit=14)
fleche(1032, 367, 1188, 367, 'N × 1024')
bloc(1190, 305, 360, 124, 'Représentations', ['une par tuile'], VERT, VERT_B,
     gras=18, petit=14)

# liaison vers l etape 2
ax.plot([1370, 1370, 105, 105], [431, 560, 560, 592], color=ENCRE, linewidth=2.2)
ax.add_patch(FancyArrowPatch((105, 585), (105, 596), arrowstyle='-|>',
                             mutation_scale=22, linewidth=2.2, color=ENCRE))
ax.text(760, 552, 'N × 1024', ha='center', va='bottom', fontsize=14, color=ENCRE,
        bbox=dict(facecolor='white', edgecolor='none', pad=1.5))

# ---------------------------------------------------------------- etape 2
ax.add_patch(FancyBboxPatch((45, 598), 1515, 462, boxstyle='round,pad=0,rounding_size=6',
                            facecolor='#fdf2ea', edgecolor='#e8c4a4', linewidth=1.4))
ax.text(75, 635, 'Étape 2 · Agrégation ABMIL et décision', fontsize=20,
        fontweight='bold', color=ENCRE, va='center')
ax.text(745, 635, '361 346 paramètres appris sur 270 lames · évalués sur 129',
        fontsize=16, fontweight='bold', color=ORANGE_TXT, va='center')

bloc(75, 680, 270, 118, 'Projection', ['linéaire 1024 → 256', 'ReLU · dropout 0,25'],
     ORANGE, ORANGE_B, gras=17, petit=13.5)
fleche(347, 739, 452, 739, 'N × 256')
bloc(455, 680, 315, 118, 'Attention gated', ['Ilse et al., 2018', 'détail ci-dessous'],
     ORANGE, ORANGE_B, gras=17, petit=13.5)
fleche(772, 739, 862, 739, 'aᵢ')
bloc(865, 680, 300, 118, 'Somme pondérée', ['z = Σ aᵢ hᵢ'], VERT, VERT_B,
     gras=17, petit=14)
fleche(1167, 739, 1257, 739, '256')
bloc(1260, 680, 240, 118, 'Classifieur', ['256 → 128 → 1'], ORANGE, ORANGE_B,
     gras=17, petit=13.5)
fleche(1380, 800, 1380, 830, None)
ax.text(1398, 812, 'logit → σ', fontsize=13.5, color=ENCRE, va='center')

attention = np.asarray(
    Image.open('figures_v2/schemas/_attention_test064.png').convert('RGB'))
ax.imshow(attention, extent=[1268, 1490, 1010, 833], zorder=3)
ax.add_patch(plt.Rectangle((1268, 833), 222, 177, fill=False, edgecolor=ENCRE,
                           linewidth=1.6, zorder=4))
ax.text(1379, 1032, 'P(tumeur) > 0,999', ha='center', fontsize=15.5,
        fontweight='bold', color=ENCRE)
ax.text(1379, 1056, "carte d'attention obtenue", ha='center', fontsize=13,
        style='italic', color=GRISTX)

# detail de l attention gated
ax.add_patch(FancyBboxPatch((75, 830), 1090, 200,
                            boxstyle='round,pad=0,rounding_size=6',
                            facecolor='white', edgecolor=ORANGE_B, linewidth=2))
ax.text(100, 862, "Détail de l'attention gated", fontsize=17, fontweight='bold',
        color=ENCRE, va='center')
ax.text(530, 862, '· une valeur aᵢ par tuile, normalisée sur la lame',
        fontsize=14.5, color=GRISTX, va='center')

bloc(100, 888, 210, 62, 'tanh(Wᵥ h)', ['256 → 128'], ORANGE, ORANGE_B,
     gras=15, petit=12.5)
bloc(100, 958, 210, 62, 'σ(Wᵤ h)', ['256 → 128'], ORANGE, ORANGE_B,
     gras=15, petit=12.5)
ax.add_patch(FancyArrowPatch((312, 919), (378, 944), arrowstyle='-|>',
                             mutation_scale=18, linewidth=2, color=ENCRE))
ax.add_patch(FancyArrowPatch((312, 989), (378, 964), arrowstyle='-|>',
                             mutation_scale=18, linewidth=2, color=ENCRE))
bloc(380, 928, 56, 52, '⊙', [], VERT, VERT_B, gras=18)
fleche(438, 954, 528, 954, '128')
bloc(530, 923, 190, 62, 'Linéaire', ['128 → 1'], ORANGE, ORANGE_B,
     gras=15, petit=12.5)
fleche(722, 954, 800, 954)
bloc(802, 923, 190, 62, 'softmax', ['sur les N tuiles'], ORANGE, ORANGE_B,
     gras=15, petit=12.5)
fleche(994, 954, 1070, 954, 'aᵢ')

fig.savefig('figures_v2/schemas/A5.1_schema_pipeline.png', dpi=200,
            facecolor='white')
fig.savefig('figures_v2/schemas/A5.1_schema_pipeline.pdf', facecolor='white')
print('A5.1 reconstruit')
