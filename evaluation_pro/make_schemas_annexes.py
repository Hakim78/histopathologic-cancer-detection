"""
Schemas d'annexes (A5.1, A6.1, A6.2) en matplotlib pur.

Aucun calcul, aucune donnee : ce sont des schemas d'architecture. Le contenu est
tire DU CODE, pas d'une description :
  A6.1 backbone   -> timm convnext_tiny : depths (3,3,9,3), dims (96,192,384,768),
                     stem conv 4x4 pas 4, bloc = dwconv 7x7 -> LayerNorm -> MLP x4
                     -> LayerScale (gamma, init 1e-6) -> addition residuelle.
                     drop_path_rate = 0.0 par defaut : profondeur stochastique inactive.
  A6.2 tete       -> model.py, classe ResidualHead (ordre exact du forward).
  A5.1 pipeline   -> evaluation_pro/wsi_step2_cv.py, classes ABMIL et GatedAttention.

Contraintes de forme : paysage A4, boites rectangulaires, fleches simples, pas de 3D,
pas de degrade, trois couleurs, texte francais accentue, rien sous 10 pt a la taille
finale (les figures sont dimensionnees a leur taille d'impression : 10,5 x 7,1 pouces,
soit un A4 paysage avec 1,5 cm de marge).

Sortie : memoire_annexes/annexe_0X_*/  en PNG 300 dpi + PDF vectoriel.

Usage :  python evaluation_pro/make_schemas_annexes.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Les schemas sont ecrits dans figures_v2/schemas/ ; c'est build_memoire_annexes.py
# qui les recopie ensuite dans memoire_annexes/. Sans cela, la reconstruction du
# dossier d'annexes (qui l'efface d'abord) supprimerait les schemas.
DEST = os.path.join(ROOT, 'figures_v2', 'schemas')

# --- trois couleurs, une par categorie de composant -------------------------
BLEU = '#4C72B0'    # couches parametrees : convolution, lineaire
ORANGE = '#DD8452'  # normalisation, activation, regularisation
VERT = '#55A868'    # entree, sortie, agregation (addition, moyenne, pooling)
INK = '#1A1A1A'
GRIS = '#5F5F5F'

plt.rcParams.update({
    'savefig.dpi': 300, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'font.family': 'DejaVu Sans',
})

A4_L = (10.5, 7.1)          # A4 paysage, marges 1,5 cm


def canvas(figsize=A4_L):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.axis('off')
    return fig, ax


# Alpha par couleur : a l'impression en niveaux de gris, les trois remplissages
# doivent rester distinguables. Luminances effectives sur fond blanc :
# bleu 0,69 | vert 0,80 | orange 0,88 -- ecarts de 0,08 a 0,12.
ALPHA = {BLEU: 0.55, VERT: 0.42, ORANGE: 0.30}


def boite(ax, x, y, w, h, titre, sous=None, couleur=BLEU, fs=10.5, fs_sous=10.5):
    for kw in (dict(facecolor=couleur, edgecolor='none',
                    alpha=ALPHA.get(couleur, 0.35), zorder=2),
               dict(facecolor='none', edgecolor=couleur, linewidth=1.7, zorder=3)):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle='round,pad=0,rounding_size=0.7', **kw))
    if sous:
        ax.text(x + w / 2, y + h * 0.63, titre, ha='center', va='center', fontsize=fs,
                fontweight='bold', color=INK, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, sous, ha='center', va='center',
                fontsize=fs_sous, color=GRIS, zorder=4, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, titre, ha='center', va='center', fontsize=fs,
                fontweight='bold', color=INK, zorder=4)


def seg(ax, x1, y1, x2, y2, couleur=INK, tete=False, lw=1.3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle='-|>' if tete else '-',
                                 mutation_scale=13, linewidth=lw, color=couleur,
                                 shrinkA=0, shrinkB=0, zorder=1))


def fh(ax, x1, x2, y, label=None, fs=10.5, couleur=INK):
    """Fleche horizontale, label centre au-dessus."""
    seg(ax, x1, y, x2, y, couleur, tete=True)
    if label:
        ax.text((x1 + x2) / 2, y + 1.1, label, ha='center', va='bottom', fontsize=fs,
                color=INK, zorder=5,
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor='none', alpha=0.95))


def fv(ax, x, y1, y2, label=None, fs=10.5, couleur=INK, cote='right'):
    """Fleche verticale, label a cote."""
    seg(ax, x, y1, x, y2, couleur, tete=True)
    if label:
        dx = 1.4 if cote == 'right' else -1.4
        ax.text(x + dx, (y1 + y2) / 2, label,
                ha='left' if cote == 'right' else 'right', va='center', fontsize=fs,
                color=INK, zorder=5,
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor='none', alpha=0.95))


def legende_h(ax, x, y, entrees, fs=10.5, pas=27):
    """Legende sur une seule ligne horizontale."""
    for i, (coul, txt) in enumerate(entrees):
        xx = x + i * pas
        ax.add_patch(Rectangle((xx, y), 2.3, 1.7, facecolor=coul, edgecolor=coul,
                               linewidth=1.2, alpha=ALPHA.get(coul, 0.40), zorder=3))
        ax.text(xx + 3.2, y + 0.85, txt, ha='left', va='center', fontsize=fs, color=INK)


LEG = [(BLEU, 'couche paramétrée'),
       (ORANGE, 'normalisation / activation'),
       (VERT, 'entrée, sortie, agrégation')]


def sauver(fig, _sousdossier, nom):
    os.makedirs(DEST, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(DEST, f'{nom}.{ext}'), bbox_inches='tight',
                    facecolor='white')
    plt.close(fig)
    print(f'[OK] figures_v2/schemas/{nom}.png + .pdf')


# =============================================================================
# A6.1 : backbone ConvNeXt-Tiny  (deux rangees + encart bloc)
# =============================================================================
def a61_backbone():
    fig, ax = canvas()
    ax.text(50, 97, 'Backbone ConvNeXt-Tiny', ha='center', va='center',
            fontsize=16, fontweight='bold', color=INK)
    ax.text(50, 93.3, "Chaque étage divise la surface spatiale par deux et double "
                      "le nombre de canaux",
            ha='center', va='center', fontsize=10.5, color=GRIS)
    legende_h(ax, 13, 87.5, LEG)

    H = 12
    # ---------------- rangee 1 ----------------
    Y1 = 74; y1 = Y1 - H / 2
    boite(ax, 3, y1, 13, H, 'Tuile H&E', 'entrée', VERT)
    fh(ax, 16, 25, Y1, '96 × 96 × 3')
    boite(ax, 25, y1, 16, H, 'Patchification', 'convolution 4 × 4\npas 4', BLEU,
          fs_sous=10.0)
    fh(ax, 41, 51, Y1, '24 × 24 × 96')
    boite(ax, 51, y1, 15, H, 'Étage 1', '3 blocs', BLEU)
    fh(ax, 66, 76, Y1, '24 × 24 × 96')
    boite(ax, 76, y1, 15, H, 'Étage 2', 'sous-éch. 2 × 2\npuis 3 blocs', BLEU,
          fs_sous=10.0)

    # connecteur rangee 1 -> rangee 2
    seg(ax, 91, Y1, 95.5, Y1)
    seg(ax, 95.5, Y1, 95.5, 63)
    seg(ax, 95.5, 63, 4, 63)
    seg(ax, 4, 63, 4, 57.5, tete=True)
    ax.text(50, 63.8, '12 × 12 × 192', ha='center', va='bottom', fontsize=10.5,
            color=INK, bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                                 edgecolor='none', alpha=0.95))

    # ---------------- rangee 2 ----------------
    Y2 = 51.5; y2 = Y2 - H / 2
    boite(ax, 3, y2, 15, H, 'Étage 3', 'sous-éch. 2 × 2\npuis 9 blocs', BLEU,
          fs_sous=10.0)
    fh(ax, 18, 28, Y2, '6 × 6 × 384')
    boite(ax, 28, y2, 15, H, 'Étage 4', 'sous-éch. 2 × 2\npuis 3 blocs', BLEU,
          fs_sous=10.0)
    fh(ax, 43, 53, Y2, '3 × 3 × 768')
    boite(ax, 53, y2, 17, H, 'Moyenne', 'spatiale globale', VERT, fs_sous=10.0)
    fh(ax, 70, 79, Y2, '768')
    boite(ax, 79, y2, 15, H, 'Vecteur', '768 composantes', VERT, fs_sous=10.0)

    # ---------------- encart : detail d'un bloc ----------------
    ax.add_patch(Rectangle((2.5, 9.0), 95, 31.5, facecolor='#F6F6F6',
                           edgecolor='#BFBFBF', linewidth=1.0, zorder=0))
    ax.text(5, 37.8, "Détail d'un bloc ConvNeXt", ha='left', va='center',
            fontsize=12, fontweight='bold', color=INK)
    ax.text(30, 37.8, "— les 3 + 3 + 9 + 3 = 18 blocs suivent ce schéma ; "
                      "C = nombre de canaux de l'étage",
            ha='left', va='center', fontsize=10, color=GRIS)

    HB = 9.5; YB = 25.0; yb = YB - HB / 2
    specs = [('Conv. depthwise', '7 × 7, marge 3', BLEU, 14),
             ('LayerNorm', None, ORANGE, 10.5),
             ('Linéaire', 'C → 4C', BLEU, 9.5),
             ('GELU', None, ORANGE, 7.5),
             ('Linéaire', '4C → C', BLEU, 9.5),
             ('γ  LayerScale', 'init 1e-6', ORANGE, 12)]
    x = 4.5
    for i, (nom, sous, coul, w) in enumerate(specs):
        if i:
            fh(ax, x, x + 3.0, YB)
            x += 3.0
        boite(ax, x, yb, w, HB, nom, sous, coul, fs=10, fs_sous=10)
        x += w
    fh(ax, x, x + 3.5, YB)
    x += 3.5
    x_add = x + 3.25
    boite(ax, x, yb, 6.5, HB, '⊕', None, VERT, fs=15)
    x += 6.5
    fh(ax, x, x + 4, YB, 'C canaux')

    # Raccourci identite : geometrie mesuree sur les sources LaTeX de ResNet
    # (eps/block.pdf) et ConvNeXt (figs/block_v4.pdf) -- ligne LATERALE, depart
    # au-dessus de la premiere boite au niveau du tenseur d'entree, descente
    # parallele en dehors du bord, arrivee par une fleche dans le cercle place
    # sur l'axe principal sous la derniere boite. Jamais un arc au-dessus.
    # Le flux etant horizontal ici (et non vertical comme dans les papiers), le
    # couloir « lateral » devient un couloir SOUS la chaine : meme principe, il
    # ne croise aucune boite et arrive par une fleche dans le cercle.
    x_dep = 3.0                       # avant la premiere boite, au niveau de l'entree
    y_bas = yb - 4.2                  # couloir sous la chaine
    seg(ax, x_dep, YB, x_dep, y_bas, VERT)             # descente, au niveau de l'entree
    seg(ax, x_dep, y_bas, x_add, y_bas, VERT)          # couloir sous les boites
    seg(ax, x_add, y_bas, x_add, yb - 0.3, VERT, tete=True)   # remontee dans le ⊕
    ax.text((x_dep + x_add) / 2, y_bas - 0.8, 'identité (raccourci)', ha='center',
            va='top', fontsize=10.5, color=VERT, fontweight='bold')

    ax.text(5, 4.6,
            "La profondeur stochastique n'est pas représentée : drop_path_rate vaut 0 "
            "dans cette instanciation.\n"
            "Le dropout 0,3 transmis à timm porte sur le classifieur, absent ici "
            "puisque le backbone est créé avec num_classes = 0.",
            ha='left', va='center', fontsize=10.5, color=GRIS, linespacing=1.5)

    sauver(fig, 'annexe_06_architecture', 'A6.1_convnext_backbone')


# --- A6.1 bis : tableau de specification ------------------------------------
def a61_table():
    """La litterature decrit un backbone par un TABLEAU, pas par un dessin.
    ConvNeXt ne publie aucun schema d'architecture complete : sa Table 9
    (« Detailed architecture specifications ») joue ce role, comme la Table 1
    de ResNet. Ce tableau accompagne le schema et rend l'architecture
    reproductible, critere explicite d'evaluation d'un memoire."""
    fig, ax = canvas((10.5, 5.6))
    ax.text(50, 95, 'ConvNeXt-Tiny — spécification détaillée', ha='center',
            va='center', fontsize=15, fontweight='bold', color=INK)
    ax.text(50, 89, "Entrée 96 × 96 × 3 ; même convention que la table 9 de "
                    "Liu et al. (2022)",
            ha='center', va='center', fontsize=10.5, color=GRIS)

    cols = ['Étage', 'Opération', 'Sortie  H × L × C', 'Blocs', 'Pas']
    rows = [
        ['Entrée', '—', '96 × 96 × 3', '—', '—'],
        ['Patchification', 'convolution 4 × 4', '24 × 24 × 96', '—', '4'],
        ['Étage 1', '3 × bloc ConvNeXt', '24 × 24 × 96', '3', '1'],
        ['Étage 2', 'sous-éch. + 3 × bloc', '12 × 12 × 192', '3', '2'],
        ['Étage 3', 'sous-éch. + 9 × bloc', '6 × 6 × 384', '9', '2'],
        ['Étage 4', 'sous-éch. + 3 × bloc', '3 × 3 × 768', '3', '2'],
        ['Agrégation', 'moyenne spatiale', '768', '—', '—'],
    ]
    xs = [4, 24, 49, 74, 86]
    lg = [20, 25, 25, 12, 10]
    y_head = 79.0
    hl = 8.4

    ax.add_patch(Rectangle((3, y_head - 2.8), 93, 6.2, facecolor=BLEU,
                           edgecolor='none', alpha=ALPHA[BLEU], zorder=1))
    for x, w, c in zip(xs, lg, cols):
        ax.text(x + w / 2, y_head, c, ha='center', va='center', fontsize=11,
                fontweight='bold', color=INK, zorder=3)
    seg(ax, 3, y_head - 2.8, 96, y_head - 2.8, INK, lw=1.4)

    for i, r in enumerate(rows):
        yy = y_head - 3.0 - (i + 0.5) * hl
        if i % 2 == 0:
            ax.add_patch(Rectangle((3, yy - hl / 2), 93, hl, facecolor='#F2F2F2',
                                   edgecolor='none', zorder=0))
        for x, w, val in zip(xs, lg, r):
            ax.text(x + w / 2, yy, val, ha='center', va='center', fontsize=10.5,
                    fontweight=('bold' if x == xs[0] else 'normal'),
                    color=INK, zorder=3)
    y_fin = y_head - 3.0 - len(rows) * hl
    seg(ax, 3, y_fin, 96, y_fin, INK, lw=1.4)

    ax.text(50, y_fin - 6,
            "18 blocs au total (3 + 3 + 9 + 3). Chaque sous-échantillonnage est une "
            "LayerNorm suivie d'une convolution 2 × 2 de pas 2, placée à l'entrée de "
            "l'étage.\n27,82 M de paramètres pour le backbone seul (num_classes = 0), "
            "auxquels s'ajoutent 460 801 pour la tête résiduelle : 28,28 M au total.",
            ha='center', va='center', fontsize=10.5, color=GRIS, linespacing=1.5)

    sauver(fig, 'annexe_06_architecture', 'A6.1b_convnext_specification')


# =============================================================================
# A6.2 : tete residuelle  (flux vertical, raccourci en derivation)
# =============================================================================
def a62_head():
    fig, ax = canvas()
    ax.text(50, 97, 'Tête de classification résiduelle', ha='center', va='center',
            fontsize=16, fontweight='bold', color=INK)
    ax.text(50, 93.3, "L'addition intervient après la seconde BatchNorm et avant "
                      "la seconde GELU",
            ha='center', va='center', fontsize=10.5, color=GRIS)

    XC = 41          # axe de la branche principale
    W = 27
    XS = 76          # axe de la branche raccourci
    WS = 25
    HB = 3.9
    GAP = 1.9

    chaine = [
        ('Vecteur d\'entrée', VERT, '768'),
        ('Linéaire  768 → 256', BLEU, '256'),
        ('BatchNorm', ORANGE, '256'),
        ('GELU', ORANGE, '256'),
        ('Dropout  0,3', ORANGE, '256'),
        ('Linéaire  256 → 256', BLEU, '256'),
        ('BatchNorm', ORANGE, '256'),
        ('⊕   addition résiduelle', VERT, '256'),
        ('GELU', ORANGE, '256'),
        ('Dropout  0,3', ORANGE, '256'),
        ('Linéaire  256 → 1', BLEU, '1'),
        ('Logit  (scalaire)', VERT, None),
    ]

    y = 87
    pos = {}
    for i, (nom, coul, dim) in enumerate(chaine):
        boite(ax, XC - W / 2, y - HB, W, HB, nom, None, coul, fs=10.5)
        pos[i] = (y - HB, y)                       # (bas, haut)
        if i < len(chaine) - 1:
            fv(ax, XC, y - HB, y - HB - GAP, dim)
        y = y - HB - GAP

    i_split = 0        # sortie du vecteur d'entree
    i_add = 7          # boite d'addition
    y_split = pos[i_split][0] - GAP / 2
    y_add = (pos[i_add][0] + pos[i_add][1]) / 2

    # --- derivation : du point de separation vers la branche raccourci ---
    # La boite du raccourci porte son propre libelle : aucun texte flottant ne
    # peut ainsi croiser le trait vertical de la derivation.
    y_sc_haut = 68.0                       # haut de la boite du raccourci
    ax.plot([XC], [y_split], marker='o', ms=5.5, color=VERT, zorder=6)
    seg(ax, XC, y_split, XS, y_split, VERT)
    seg(ax, XS, y_split, XS, y_sc_haut, VERT, tete=True)
    ax.text(XS + 1.6, (y_split + y_sc_haut) / 2, '768', ha='left', va='center',
            fontsize=10.5, color=VERT, zorder=5,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none',
                      alpha=0.95))

    # hauteur genereuse : le sous-titre tient sur deux lignes sous le titre
    H_SC = 10.0
    boite(ax, XS - WS / 2, y_sc_haut - H_SC, WS, H_SC, 'Linéaire  768 → 256',
          'branche raccourci\naucune activation', BLEU, fs=10.5, fs_sous=10.5)

    seg(ax, XS, y_sc_haut - H_SC, XS, y_add, VERT)
    seg(ax, XS, y_add, XC + W / 2, y_add, VERT, tete=True)
    ax.text(XS + 1.6, (y_sc_haut - H_SC + y_add) / 2, '256', ha='left', va='center',
            fontsize=10.5, color=VERT, zorder=5,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none',
                      alpha=0.95))

    # --- reperes lateraux ---
    ax.annotate('', xy=(XC - W / 2 - 2.5, pos[1][1]), xytext=(XC - W / 2 - 2.5, pos[6][0]),
                arrowprops=dict(arrowstyle='-', color=GRIS, lw=1.1))
    ax.text(XC - W / 2 - 3.5, (pos[1][1] + pos[6][0]) / 2, 'branche principale',
            ha='right', va='center', fontsize=10.5, color=GRIS, rotation=90)

    ax.text(XC - W / 2 - 3.5, y_add, "point d'addition", ha='right', va='center',
            fontsize=10.5, color=VERT, fontweight='bold')

    ax.text(50, 13.5,
            "La sigmoïde n'appartient pas à la tête : elle est appliquée en dehors, "
            "sur le logit,\nau moment du calcul de la perte ou de la prédiction.",
            ha='center', va='center', fontsize=10.5, color=INK, linespacing=1.5)
    ax.text(50, 7.2,
            "460 801 paramètres   —   raccourci 196 864 · linéaire 1 196 864 · "
            "BatchNorm 1 512 · linéaire 2 65 792 · BatchNorm 2 512 · sortie 257",
            ha='center', va='center', fontsize=10.5, color=GRIS)

    legende_h(ax, 13, 1.5, LEG)
    sauver(fig, 'annexe_06_architecture', 'A6.2_residual_head')


# =============================================================================
# A5.1 : pipeline MIL  (refonte : tissu reel, deux bandes titrees, gele/entraine)
# =============================================================================
# Conventions reprises de la litterature verifiee (CLAM, TransMIL, DSMIL, UNI) :
#   - la lame est une VIGNETTE DE TISSU REELLE, jamais une boite de texte ;
#   - le pipeline est coupe en deux etapes titrees, jamais un flux continu ;
#   - ce qui est gele et ce qui est appris se distinguent par la couleur ;
#   - le detail de l'attention est deporte dans un encart borde.
# Ecart assume : les dimensions sont annotees sur les fleches, ce qu'aucune
# figure publiee ne fait, parce que le jury vise n'est pas un jury d'informaticiens.
# Aucune tuile n'est inventee : le tuilage est figure par une grille posee sur
# la lame reelle, faute de disposer des tuiles Camelyon16 de 527 px.
BLEU_GEL = BLEU        # froid : gele, aucun gradient
ORANGE_APP = ORANGE    # chaud : entraine
VERT_DATA = VERT       # donnees : tissu en entree, decision en sortie

LEG_MIL = [(VERT_DATA, 'donnée (tissu, décision)'),
           (BLEU_GEL, 'gelé — aucun paramètre appris'),
           (ORANGE_APP, 'entraîné — 460 k paramètres')]


def _image(ax, chemin, x, y, w, grille=None):
    """Place une image carree sans la deformer.

    Le canevas fait 100 x 100 unites sur 10,5 x 7,1 pouces : un carre de w
    unites en x mesure donc w * 10,5/7,1 unites en y.
    """
    im = plt.imread(os.path.join(ROOT, chemin))
    h = w * (A4_L[0] / A4_L[1])
    ax.imshow(im, extent=(x, x + w, y, y + h), zorder=2, aspect='auto',
              interpolation='bilinear')
    ax.add_patch(Rectangle((x, y), w, h, facecolor='none', edgecolor=INK,
                           linewidth=1.2, zorder=4))
    if grille:
        for k in range(1, grille):
            xx = x + w * k / grille
            yy = y + h * k / grille
            ax.plot([xx, xx], [y, y + h], color=INK, lw=0.45, alpha=0.5, zorder=3)
            ax.plot([x, x + w], [yy, yy], color=INK, lw=0.45, alpha=0.5, zorder=3)
    return h


def a51_mil():
    fig, ax = canvas()
    ax.text(50, 97.2, "Pipeline MIL faiblement supervisé  —  ABMIL sur "
                      "représentations UNI (Camelyon16)",
            ha='center', va='center', fontsize=14.5, fontweight='bold', color=INK)
    ax.text(50, 93.6, "Un seul label par lame ; le modèle apprend seul quelles tuiles "
                      "portent la décision",
            ha='center', va='center', fontsize=10.5, color=GRIS)
    legende_h(ax, 7, 88.5, LEG_MIL, pas=31)

    # ---------------- BANDE 1 : pretraitement et encodage ----------------
    ax.add_patch(Rectangle((2, 52.5), 96, 32, facecolor='#F7F7F7',
                           edgecolor='#C9C9C9', linewidth=1.1, zorder=0))
    ax.text(4, 81.6, "Étape 1 — Prétraitement et encodage", ha='left', va='center',
            fontsize=12, fontweight='bold', color=INK)
    ax.text(41, 81.6, "aucun paramètre appris", ha='left', va='center',
            fontsize=10.5, color=BLEU_GEL, fontweight='bold')

    h_img = _image(ax, 'figures_v2/schemas/_tissu_test064.png', 4, 57.5, 12)
    Y1 = 57.5 + h_img / 2
    ax.text(10, 56.3, "lame test_064", ha='center', va='top', fontsize=10.5,
            color=GRIS, style='italic')

    fh(ax, 16, 22, Y1)
    _image(ax, 'figures_v2/schemas/_tissu_test064.png', 22, 57.5, 12, grille=8)
    ax.text(28, 56.3, "tuilage 527 px", ha='center', va='top', fontsize=10.5,
            color=GRIS, style='italic')

    fh(ax, 34, 42, Y1, '1 808 tuiles')
    boite(ax, 42, Y1 - 6, 23, 12, 'Encodeur UNI',
          'ViT-L/16  ·  gelé\naucun gradient', BLEU_GEL, fs=11.5, fs_sous=10.5)
    fh(ax, 65, 73, Y1, 'N × 1024')
    boite(ax, 73, Y1 - 6, 21, 12, 'Représentations', 'une par tuile', VERT_DATA,
          fs=11.5, fs_sous=10.5)

    # descente vers la bande 2
    seg(ax, 83.5, Y1 - 6, 83.5, 50.2)
    seg(ax, 83.5, 50.2, 6, 50.2)
    seg(ax, 6, 50.2, 6, 45.5, tete=True)
    ax.text(45, 50.9, 'N × 1024', ha='center', va='bottom', fontsize=10.5, color=INK,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none'))

    # ---------------- BANDE 2 : agregation et decision ----------------
    ax.add_patch(Rectangle((2, 2.5), 96, 45, facecolor='#FBF6F2',
                           edgecolor='#C9C9C9', linewidth=1.1, zorder=0))
    ax.text(4, 44.5, "Étape 2 — Agrégation ABMIL et décision", ha='left', va='center',
            fontsize=12, fontweight='bold', color=INK)
    ax.text(45, 44.5, "460 801 paramètres appris sur 129 lames", ha='left',
            va='center', fontsize=10.5, color='#A8551F', fontweight='bold')

    Y2 = 34
    boite(ax, 4, Y2 - 5.5, 17, 11, 'Projection',
          'linéaire 1024 → 256\nReLU · dropout 0,25', ORANGE_APP, fs=11, fs_sous=10.5)
    fh(ax, 21, 28, Y2, 'N × 256')
    boite(ax, 28, Y2 - 5.5, 20, 11, 'Attention gated',
          'Ilse et al., 2018\ndétail ci-dessous', ORANGE_APP, fs=11, fs_sous=10.5)
    fh(ax, 48, 54, Y2, 'aᵢ')
    boite(ax, 54, Y2 - 5.5, 16, 11, 'Somme pondérée', 'z = Σ aᵢ hᵢ', VERT_DATA,
          fs=11, fs_sous=10.5)
    fh(ax, 70, 75, Y2, '256')
    boite(ax, 75, Y2 - 5.5, 14, 11, 'Classifieur', '256 → 128 → 1', ORANGE_APP,
          fs=11, fs_sous=10.5)

    # sortie : carte d'attention REELLE de la lame
    h2 = _image(ax, 'figures_v2/schemas/_attention_test064.png', 76, 8.5, 12)
    seg(ax, 82, Y2 - 5.5, 82, 8.5 + h2 + 0.3, tete=True)
    ax.text(83.6, (Y2 - 5.5 + 8.5 + h2) / 2, 'logit → σ', ha='left', va='center',
            fontsize=10.5, color=INK,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none'))
    ax.text(82, 7.4, "P(tumeur) = 1,000", ha='center', va='top', fontsize=11,
            fontweight='bold', color=INK)
    ax.text(82, 4.6, "carte d'attention obtenue", ha='center', va='top',
            fontsize=10.5, color=GRIS, style='italic')

    # ---------------- encart : detail de l'attention gated ----------------
    ax.add_patch(Rectangle((4, 3.5), 68, 22, facecolor='white',
                           edgecolor=ORANGE_APP, linewidth=1.5, zorder=1))
    ax.text(5.5, 23.2, "Détail de l'attention gated", ha='left', va='center',
            fontsize=11, fontweight='bold', color=INK, zorder=5)
    ax.text(29.5, 23.2, "— une valeur aᵢ par tuile, normalisée sur la lame",
            ha='left', va='center', fontsize=10.5, color=GRIS, zorder=5)

    # Les deux branches portent leur dimension en sous-titre : aucune etiquette
    # ne flotte hors du cadre de l'encart.
    YE = 12.5
    boite(ax, 6, YE + 1.5, 13, 7.0, 'tanh(Wᵥ h)', '256 → 128', ORANGE_APP,
          fs=10.5, fs_sous=10.5)
    boite(ax, 6, YE - 8.5, 13, 7.0, 'σ(Wᵤ h)', '256 → 128', ORANGE_APP,
          fs=10.5, fs_sous=10.5)
    seg(ax, 19, YE + 5.0, 22.5, YE + 2.0, tete=True)
    seg(ax, 19, YE - 5.0, 22.5, YE - 2.0, tete=True)
    boite(ax, 22.5, YE - 3.1, 6, 6.2, '⊙', None, VERT_DATA, fs=14)
    fh(ax, 28.5, 34, YE, '128')
    boite(ax, 34, YE - 3.1, 13, 6.2, 'Linéaire', '128 → 1', ORANGE_APP, fs=10.5,
          fs_sous=10.5)
    fh(ax, 47, 52, YE)
    boite(ax, 52, YE - 3.1, 10, 6.2, 'softmax', None, ORANGE_APP, fs=10.5)
    ax.text(57, YE - 4.2, 'sur les N tuiles', ha='center', va='top', fontsize=10.5,
            color=GRIS, zorder=5)
    fh(ax, 62, 68, YE, 'aᵢ')

    sauver(fig, 'annexe_05_mil', 'A5.1_schema_pipeline')


if __name__ == '__main__':
    a61_backbone()
    a61_table()
    a62_head()
    a51_mil()
    print('\nTermine.')
