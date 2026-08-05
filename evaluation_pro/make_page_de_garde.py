"""
Page de garde du memoire, en matplotlib pur.

Reprend la composition de la maquette : bandeau de tissu H&E a droite, fond bleu
nuit a gauche, deux emplacements de logo en haut, titre, problematique, bloc
d'identite, mentions de bas de page.

Difference assumee avec la maquette : le tissu n'est pas une image decorative mais
de VRAIES tuiles H&E de PatchCamelyon, le jeu de donnees du memoire, et les cadres
cyan marquent la region diagnostique 32x32 que le modele apprend a regarder.

Sortie : memoire_annexes/page_de_garde.pdf + .png (300 dpi, A4 portrait).

Usage :  python evaluation_pro/make_page_de_garde.py
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(ROOT, 'blender_scenes', 'tex')
DEST = os.path.join(ROOT, 'memoire_annexes')

A4 = (8.27, 11.69)          # A4 portrait, en pouces
NUIT = '#16233A'            # bleu nuit du fond
NUIT_CLAIR = '#22334E'
CYAN = '#7FD4E8'
BLANC = '#FFFFFF'
GRIS = '#C3C9D4'

X_TISSU = 0.60              # bord gauche du bandeau de tissu
X_NET = 0.88                # a droite de cette abscisse, le tissu est net

TITRE = ("L'intégration de l'intelligence artificielle\n"
         "en imagerie histopathologique pour la\n"
         "détection du cancer du sein dans les\n"
         "hôpitaux français")
PROBLEMATIQUE = ("« Comment l'intelligence artificielle peut-elle\n"
                 "révolutionner la détection histopathologique du\n"
                 "cancer du sein tout en s'adaptant aux réalités\n"
                 "des hôpitaux français ? »")
IDENTITE = ("Par Hakim Djaalal\n"
            "École IPSSI – SQY\n"
            "EISI – Mastère Dev, Data & I.A\n"
            "2024 – 2026")


def bandeau_tissu(ax):
    """Mosaique verticale de tuiles H&E reelles, fondue dans le fond a gauche.

    Les tuiles sont RECADREES au format de la case, jamais etirees : un
    etirement rendrait le tissu flou et trahirait la nature de la donnee.
    """
    # tuiles tonalement homogenes (toutes cancer) : les raccords se voient moins
    tuiles = sorted(glob.glob(os.path.join(TEX, 'nn_can*.png')))
    tuiles += sorted(glob.glob(os.path.join(TEX, 'q_can.png')))
    if not tuiles:
        return
    n = min(5, len(tuiles))
    choix = tuiles[:n]
    h = 1.0 / n
    # rapport largeur/hauteur d'une case, en pouces
    ratio = ((1 - X_TISSU) * A4[0]) / (h * A4[1])
    for k, chemin in enumerate(choix):
        im = plt.imread(chemin)
        H, W = im.shape[:2]
        cible_h = int(min(H, W / ratio))          # recadrage central
        y0 = (H - cible_h) // 2
        ax.imshow(im[y0:y0 + cible_h], extent=(X_TISSU, 1.0,
                                               1 - (k + 1) * h, 1 - k * h),
                  aspect='auto', zorder=1, interpolation='bilinear')

    # voile general : le tissu doit rester un fond, pas un sujet
    ax.add_patch(Rectangle((X_TISSU, 0), 1 - X_TISSU, 1, facecolor=NUIT,
                           alpha=0.40, edgecolor='none', zorder=2))
    # fondu horizontal : opaque a gauche, transparent a X_NET
    grad = np.linspace(1, 0, 512).reshape(1, -1)
    ax.imshow(grad, extent=(X_TISSU, X_NET, 0, 1), aspect='auto',
              cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
                  'f', [(0, 0, 0, 0), NUIT]), zorder=3, vmin=0, vmax=1)

    # cadres de detection : rappel de la region diagnostique 32 x 32
    ry = A4[0] / A4[1]
    for (x, y, c) in [(0.905, 0.700, 0.036), (0.960, 0.612, 0.030),
                      (0.885, 0.545, 0.028), (0.945, 0.452, 0.032),
                      (0.895, 0.372, 0.026), (0.955, 0.300, 0.030)]:
        ax.add_patch(Rectangle((x - c / 2, y - c * ry / 2), c, c * ry,
                               facecolor='none', edgecolor=CYAN, linewidth=1.6,
                               alpha=0.85, zorder=5))


def main():
    fig = plt.figure(figsize=A4)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

    # fond : degrade vertical discret
    fond = np.linspace(0, 1, 256).reshape(-1, 1)
    ax.imshow(fond, extent=(0, 1, 0, 1), aspect='auto', zorder=0,
              cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
                  'n', [NUIT, NUIT_CLAIR]))

    bandeau_tissu(ax)

    # emplacements de logo (a remplacer par les images dans Word)
    for x0, x1 in ((0.070, 0.320), (0.400, 0.700)):
        ax.add_patch(Rectangle((x0, 0.898), x1 - x0, 0.070, facecolor='none',
                               edgecolor='#4A5D7A', linewidth=1.0, zorder=6))

    ax.text(0.455, 0.755, TITRE, ha='center', va='center', color=BLANC,
            fontsize=18.5, fontweight='bold', linespacing=1.45, zorder=7)
    ax.text(0.455, 0.598, PROBLEMATIQUE, ha='center', va='center', color=GRIS,
            fontsize=13, style='italic', linespacing=1.55, zorder=7)

    for y in (0.492, 0.245):
        ax.plot([0.150, 0.760], [y, y], color='#5A6B85', linewidth=1.0, zorder=7)

    ax.text(0.455, 0.383, IDENTITE, ha='center', va='center', color=BLANC,
            fontsize=14.5, fontweight='bold', linespacing=1.6, zorder=7)

    ax.text(0.455, 0.128, 'Mémoire de recherche – Mastère 2', ha='center',
            va='center', color=GRIS, fontsize=12.5, zorder=7)
    ax.text(0.455, 0.078, 'Supervisé par le Référent : M. Sayf Bejaoui', ha='center',
            va='center', color=GRIS, fontsize=12.5, zorder=7)

    os.makedirs(DEST, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(DEST, f'page_de_garde.{ext}'), dpi=300,
                    facecolor=NUIT)
    plt.close(fig)
    print('[OK] memoire_annexes/page_de_garde.png + .pdf')


if __name__ == '__main__':
    main()
