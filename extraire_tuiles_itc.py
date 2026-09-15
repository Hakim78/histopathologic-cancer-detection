"""Extraction des tuiles centrees sur les cellules tumorales isolees de CAMELYON17.

Pourquoi ce script existe : PatchCamelyon, sur lequel le classifieur de tuiles a ete
entraine, ne contient pas la classe des cellules tumorales isolees. Ses patches portent
une etiquette binaire et sa resolution ne permet pas de distinguer une lesion de moins
de 0,2 mm. Le modele n'a donc jamais ete mesure sur la classe que tous les algorithmes
publies ratent, et que le memoire declare comme sa limite principale.

CAMELYON17 fournit ce qui manque : une etiquette de lame parmi negative, itc, micro et
macro, et pour 50 lames un contour au pixel de chaque lesion. Seize lames reunissent les
deux, c'est le seul materiau identifie pour mesurer cette classe.

Contrainte de la machine : 17 Go libres au 26 aout 2026, pour des lames de 2 a 4 Go.
Le script traite donc UNE lame a la fois et n'en conserve que les tuiles, qui pesent
quelques megaoctets. La lame peut etre effacee entre deux passages.

Point de methode, decisif : une tuile doit couvrir le meme champ de vision physique
qu'a l'entrainement, sinon le modele voit un tissu a un grossissement inconnu de lui.
Le facteur de sous-echantillonnage n'est donc pas un reglage de confort, il est impose
par la resolution native des patches d'entrainement. Il est expose en parametre parce
qu'il doit etre choisi sciemment, jamais herite par defaut.
"""
import argparse
import csv
import glob
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

from pathos import lame as module_lame
from pathos import tuilage

# Resolution annoncee par les organisateurs de CAMELYON17 au niveau 0.
MPP_CAMELYON17 = 0.25

# Seuils de stadification. Une lesion sous 0,2 mm classe pN0(i+).
SEUIL_ITC_MM = 0.2

# Distance minimale, en tuiles, entre une tuile negative et toute lesion annotee.
# Les annotations ne sont pas exhaustives sur les lames ITC : les organisateurs le
# declarent. Une marge large reduit le risque d'etiqueter negatif un amas non annote.
MARGE_NEGATIVE = 8


def polygones_tumeur(chemin_xml):
    """Contours du groupe Tumor, en listes de (x, y) au niveau 0.

    Le groupe Exclusion decoupe des zones non tumorales a l'interieur d'un contour
    Tumor. Les ignorer surestimerait la lesion ; ici on ne les retient pas comme
    lesions, et la mesure de taille s'en trouve majoree, jamais minoree.
    """
    racine = ET.parse(chemin_xml).getroot()
    sortie = []
    for annotation in racine.iter('Annotation'):
        groupe = (annotation.get('PartOfGroup') or '').lower()
        if 'exclusion' in groupe:
            continue
        points = [(float(c.get('X')), float(c.get('Y')))
                  for c in annotation.iter('Coordinate')]
        if len(points) >= 3:
            sortie.append(points)
    return sortie


def diametre_max_px(points):
    """Plus grande distance entre deux sommets. Majore la lesion, ne la minore pas."""
    if len(points) > 400:
        points = points[::len(points) // 400 + 1]
    return max(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1:])


def centre(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def tuiles_sur_lesion(points, cote_niveau0, largeur, hauteur):
    """Positions couvrant une lesion, au niveau 0.

    Une lesion plus petite qu'une tuile donne une seule tuile centree sur elle. Une
    lesion plus grande en donne plusieurs, en grille, pour qu'aucune part ne sorte du
    champ. On ne cherche pas a maximiser le nombre de tuiles positives : on cherche a
    ce que la lesion soit vue.
    """
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    cx, cy = centre(points)

    if (x1 - x0) <= cote_niveau0 and (y1 - y0) <= cote_niveau0:
        positions = [(cx - cote_niveau0 / 2, cy - cote_niveau0 / 2)]
    else:
        positions = []
        y = y0 - cote_niveau0 / 4
        while y < y1:
            x = x0 - cote_niveau0 / 4
            while x < x1:
                positions.append((x, y))
                x += cote_niveau0 / 2
            y += cote_niveau0 / 2

    # Le recadrage sur les bords de la lame peut deplacer une tuile loin de la lesion
    # qu'elle est censee couvrir. Emettre cette tuile quand meme fabriquerait un faux
    # negatif qui ne serait pas imputable au modele : on la rejette. Le cas se produit
    # si l'annotation ne correspond pas a la lame, ou si la lesion touche le bord.
    valides, rejetees = [], 0
    for x, y in positions:
        xi = int(max(0, min(x, largeur - cote_niveau0)))
        yi = int(max(0, min(y, hauteur - cote_niveau0)))
        chevauche = (xi <= x1 and xi + cote_niveau0 >= x0
                     and yi <= y1 and yi + cote_niveau0 >= y0)
        if chevauche:
            valides.append((xi, yi))
        else:
            rejetees += 1
    return sorted(set(valides)), rejetees


def tuiles_negatives(source, lesions, cote_niveau0, nombre, marge_px):
    """Tuiles de tissu eloignees de toute lesion annotee.

    Elles servent de comparateur sur la MEME lame : meme laboratoire, meme scanner,
    meme coloration. Comparer les positives d'une lame aux negatives d'une autre
    melangerait l'effet de la lesion et l'effet du centre.
    """
    grille, _ = tuilage.tuiler(source, cote=cote_niveau0, pas=cote_niveau0, facteur=1,
                              controler_flou=False)
    if not grille:
        return []
    centres_lesions = [centre(p) for p in lesions]
    loin = []
    for tuile in grille:
        tx = tuile.x + cote_niveau0 / 2
        ty = tuile.y + cote_niveau0 / 2
        if all(math.dist((tx, ty), c) > marge_px for c in centres_lesions):
            loin.append((tuile.x, tuile.y))
    if len(loin) <= nombre:
        return loin
    # Echantillonnage regulier plutot qu'aleatoire : reproductible sans graine.
    pas = len(loin) / nombre
    return [loin[int(i * pas)] for i in range(nombre)]


def extraire(chemin_lame, chemin_xml, sortie, cote_modele, facteur,
             negatives_par_lame, mpp_declare):
    nom = os.path.basename(chemin_lame).replace('.tif', '')
    cote_niveau0 = cote_modele * facteur
    champ_um = cote_niveau0 * mpp_declare

    print(f"\n{'=' * 68}\n{nom}\n{'=' * 68}")
    print(f"  Tuile modele        : {cote_modele} px")
    print(f"  Facteur             : x{facteur}")
    print(f"  Lue au niveau 0 sur : {cote_niveau0} px")
    print(f"  Champ de vision     : {champ_um:.1f} microns "
          f"({champ_um / 1000:.4f} mm)")

    lesions = polygones_tumeur(chemin_xml)
    if not lesions:
        print("  Aucun polygone Tumor : lame ignoree.")
        return []

    tailles = [diametre_max_px(p) * mpp_declare / 1000.0 for p in lesions]
    sous_seuil = sum(1 for t in tailles if t <= SEUIL_ITC_MM)
    print(f"  Lesions annotees    : {len(lesions)} "
          f"({sous_seuil} sous {SEUIL_ITC_MM} mm)")
    print(f"  Taille mediane      : {sorted(tailles)[len(tailles) // 2]:.4f} mm")

    source = module_lame.ouvrir(chemin_lame)
    with source:
        # L'echelle du FICHIER prime sur la valeur annoncee pour le jeu de donnees.
        # GigaScience 2018 donne 0,23 a 0,25 micron/pixel selon le centre pour les cinq
        # sites de CAMELYON17 : appliquer 0,25 partout introduirait jusqu'a 8 % d'erreur
        # sur les tailles de lesion, au voisinage immediat du seuil de 0,2 mm qui definit
        # la classe. Quand le fichier ne dit rien, on retombe sur la valeur declaree, et
        # on le signale.
        mpp = source.microns_par_pixel
        if mpp is None:
            mpp = mpp_declare
            print(f"  ATTENTION : le fichier ne porte pas d'echelle exploitable. "
                  f"Tailles calculees sur la valeur declaree par les organisateurs "
                  f"({mpp_declare} micron/pixel), pas sur le fichier.")
        else:
            print(f"  Echelle du fichier  : {mpp} micron/pixel")
            if abs(mpp - mpp_declare) > 0.02:
                print(f"  Ecart avec la valeur annoncee ({mpp_declare}) : "
                      f"{100 * abs(mpp - mpp_declare) / mpp_declare:.1f} %. "
                      f"C'est l'echelle du fichier qui est retenue.")
        # Les tailles annoncees plus haut reposaient sur mpp_declare : on les refait.
        tailles = [diametre_max_px(p) * mpp / 1000.0 for p in lesions]

        os.makedirs(sortie, exist_ok=True)
        lignes = []

        hors_lame = 0
        for indice, (points, taille) in enumerate(zip(lesions, tailles)):
            positions, rejetees = tuiles_sur_lesion(points, cote_niveau0,
                                                    source.largeur, source.hauteur)
            hors_lame += rejetees
            if not positions:
                print(f"  LESION {indice} IGNOREE : ses coordonnees tombent hors de "
                      f"la lame ({source.largeur}x{source.hauteur}). Annotation et "
                      f"lame ne correspondent probablement pas.")
                continue
            for x, y in positions:
                image = source.region(x, y, cote_niveau0, cote_niveau0)
                if facteur > 1:
                    image = _reduire(image, facteur)
                fichier = f"{nom}_lesion{indice:02d}_{x}_{y}.npy"
                np.save(os.path.join(sortie, fichier), image)
                lignes.append({
                    'lame': nom, 'fichier': fichier, 'classe': 'itc',
                    'x': x, 'y': y, 'cote_niveau0': cote_niveau0,
                    'facteur': facteur, 'lesion': indice,
                    'taille_lesion_mm': round(taille, 5),
                })

        marge_px = MARGE_NEGATIVE * cote_niveau0
        negatives = tuiles_negatives(source, lesions, cote_niveau0,
                                     negatives_par_lame, marge_px)
        for x, y in negatives:
            image = source.region(x, y, cote_niveau0, cote_niveau0)
            if facteur > 1:
                image = _reduire(image, facteur)
            fichier = f"{nom}_negative_{x}_{y}.npy"
            np.save(os.path.join(sortie, fichier), image)
            lignes.append({
                'lame': nom, 'fichier': fichier, 'classe': 'negative',
                'x': x, 'y': y, 'cote_niveau0': cote_niveau0,
                'facteur': facteur, 'lesion': -1, 'taille_lesion_mm': 0.0,
            })

    positives = sum(1 for l in lignes if l['classe'] == 'itc')
    print(f"  Tuiles sur lesion   : {positives}")
    print(f"  Tuiles negatives    : {len(lignes) - positives}")
    if hors_lame:
        print(f"  Tuiles rejetees     : {hors_lame} (recadrage les aurait eloignees "
              f"de leur lesion)")
    return lignes


def _reduire(image, facteur):
    """Sous-echantillonne par moyenne de blocs, sans dependance externe.

    La moyenne de bloc reproduit ce que fait un scanner en construisant sa pyramide,
    et evite le crenelage qu'un simple prelevement d'un pixel sur N produirait.
    """
    h, w = image.shape[0] // facteur * facteur, image.shape[1] // facteur * facteur
    rogne = image[:h, :w].astype(np.float32)
    bloc = rogne.reshape(h // facteur, facteur, w // facteur, facteur, -1)
    return bloc.mean(axis=(1, 3)).astype(np.uint8)


if __name__ == '__main__':
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument('--lames', default='donnees/camelyon17/lames',
                         help='dossier contenant les .tif deja telecharges')
    parseur.add_argument('--annotations',
                         default='donnees/camelyon17/annotations_itc')
    parseur.add_argument('--sortie', default='donnees/camelyon17/tuiles_itc')
    parseur.add_argument('--cote', type=int, default=96,
                         help='cote de la tuile donnee au modele')
    parseur.add_argument('--facteur', type=int, required=True,
                         help='sous-echantillonnage depuis le niveau 0. OBLIGATOIRE : '
                              'il fixe le grossissement vu par le modele.')
    parseur.add_argument('--negatives', type=int, default=40,
                         help='tuiles negatives prelevees par lame')
    parseur.add_argument('--mpp', type=float, default=MPP_CAMELYON17)
    args = parseur.parse_args()

    lames = sorted(glob.glob(os.path.join(args.lames, '*.tif')))
    if not lames:
        raise SystemExit(f"Aucune lame dans {args.lames}. Telecharger d'abord.")

    toutes = []
    for chemin in lames:
        nom = os.path.basename(chemin).replace('.tif', '')
        xml = os.path.join(args.annotations, f"{nom}.xml")
        if not os.path.exists(xml):
            print(f"\n{nom} : pas d'annotation, ignoree.")
            continue
        toutes.extend(extraire(chemin, xml, args.sortie, args.cote, args.facteur,
                               args.negatives, args.mpp))

    if toutes:
        manifeste = os.path.join(args.sortie, 'manifeste.csv')
        nouveau = not os.path.exists(manifeste)
        with open(manifeste, 'a', newline='', encoding='utf-8') as f:
            ecrivain = csv.DictWriter(f, fieldnames=list(toutes[0].keys()))
            if nouveau:
                ecrivain.writeheader()
            ecrivain.writerows(toutes)
        positives = sum(1 for l in toutes if l['classe'] == 'itc')
        print(f"\n{len(toutes)} tuiles ecrites ({positives} sur lesion). "
              f"Manifeste : {manifeste}")
