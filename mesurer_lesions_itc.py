"""Mesure des lesions annotees sur les lames CAMELYON17 etiquetees ITC.

Les annotations sont des polygones en coordonnees pixel au niveau 0. CAMELYON17 est
numerise a 0,25 micron par pixel (x40), valeur declaree par les organisateurs. Mesurer
le plus grand diametre de chaque polygone permet de verifier empiriquement que les
lesions de ces lames tombent bien sous le seuil de 0,2 mm qui definit la classe.

Aucune lame n'est necessaire : seuls les fichiers XML le sont.
"""
import glob
import math
import os
import xml.etree.ElementTree as ET

MPP_CAMELYON17 = 0.25          # micron/pixel, x40, valeur declaree par les organisateurs
SEUIL_ITC_MM = 0.2
SEUIL_MACRO_MM = 2.0


def polygones(chemin):
    """Retourne les polygones du groupe Tumor, en listes de (x, y)."""
    racine = ET.parse(chemin).getroot()
    sortie = []
    for annotation in racine.iter('Annotation'):
        groupe = (annotation.get('PartOfGroup') or '').lower()
        if 'exclusion' in groupe:
            continue
        points = [(float(c.get('X')), float(c.get('Y')))
                  for c in annotation.iter('Coordinate')]
        if len(points) >= 3:
            sortie.append((annotation.get('PartOfGroup'), points))
    return sortie


def diametre_max_px(points):
    """Plus grande distance entre deux sommets du polygone."""
    n = len(points)
    if n > 400:                                   # sous-echantillonnage des tres gros
        pas = n // 400 + 1
        points = points[::pas]
    return max(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1:])


def categorie(taille_mm):
    if taille_mm <= SEUIL_ITC_MM:
        return 'cellules isolees'
    if taille_mm <= SEUIL_MACRO_MM:
        return 'micrometastase'
    return 'macrometastase'


if __name__ == '__main__':
    fichiers = sorted(glob.glob('donnees/camelyon17/annotations_itc/*.xml'))
    print(f"{len(fichiers)} lames etiquetees ITC, annotees au pixel")
    print(f"Echelle supposee : {MPP_CAMELYON17} micron/pixel (x40, declaree)\n")
    print(f"{'lame':26s} {'lesions':>8s} {'+grande mm':>11s} {'categorie mesuree':>20s}")
    print('-' * 70)

    toutes, hors_classe = [], []
    for chemin in fichiers:
        nom = os.path.basename(chemin).replace('.xml', '')
        polys = polygones(chemin)
        if not polys:
            print(f"{nom:26s} {'0':>8s} {'-':>11s} {'aucun polygone Tumor':>20s}")
            continue
        tailles = [diametre_max_px(p) * MPP_CAMELYON17 / 1000.0 for _, p in polys]
        plus_grande = max(tailles)
        cat = categorie(plus_grande)
        toutes.extend(tailles)
        if cat != 'cellules isolees':
            hors_classe.append((nom, plus_grande, cat))
        print(f"{nom:26s} {len(polys):8d} {plus_grande:11.4f} {cat:>20s}")

    print('-' * 70)
    if toutes:
        toutes.sort()
        print(f"\n{len(toutes)} lesions mesurees au total")
        print(f"  mediane          : {toutes[len(toutes)//2]:.4f} mm")
        print(f"  minimum          : {toutes[0]:.4f} mm")
        print(f"  maximum          : {toutes[-1]:.4f} mm")
        sous = sum(1 for t in toutes if t <= SEUIL_ITC_MM)
        print(f"  sous 0,2 mm      : {sous}/{len(toutes)} ({100*sous/len(toutes):.1f} %)")
    if hors_classe:
        print(f"\nATTENTION : {len(hors_classe)} lame(s) etiquetee(s) ITC portent une "
              f"lesion mesuree AU-DESSUS de 0,2 mm.")
        for nom, taille, cat in hors_classe:
            print(f"    {nom:26s} {taille:8.4f} mm -> {cat}")
        print("  Le diametre d'un polygone majore la lesion : un contour irregulier "
              "mesure plus long que l'amas qu'il entoure.")
