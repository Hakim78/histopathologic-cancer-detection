"""Departage : le modele s'affole-t-il a cause du grossissement, ou du tissu ?

Le 26 aout 2026, le classifieur de tuiles a produit sur deux lames de scanner reelles
une probabilite mediane de 0,708 et 0,809, en signalant la majorite des tuiles. Deux
explications se superposent et il faut les separer.

Explication 1, le grossissement. PatchCamelyon annonce ses patches a 10x, soit
0,972 micron par pixel (Veeling et al., arXiv 1806.03962, section 3.1). Le tuilage de
Pathos Pro lit toujours au niveau 0. Sur une lame a 0,499 micron par pixel, une tuile de
96 px couvre 47,9 microns la ou l'entrainement en montrait 87 a 93. Le modele voit donc
un tissu deux fois trop grossi.

Explication 2, le tissu. PatchCamelyon ne contient que du ganglion sentinelle. La lame
CMU-1 n'en est pas un.

Ce script fait varier le SEUL grossissement, a tissu constant. Si la mediane se deplace
vers le bas quand on se rapproche de l'echelle d'entrainement, le grossissement porte une
part de l'explication. Si elle ne bouge pas, le tissu domine.

Ce n'est pas une mesure de performance : il n'y a aucune verite terrain sur ces lames.
On compare des distributions de sortie, rien de plus.
"""
import argparse
import os

import numpy as np
import torch

from pathos import inference, lame as module_lame, modele, tuilage
from extraire_tuiles_itc import _reduire

# Resolution visee, celle des patches d'entrainement.
MPP_ENTRAINEMENT = 0.972


def facteur_pour(mpp_lame, mpp_cible=MPP_ENTRAINEMENT):
    """Facteur entier qui rapproche le plus l'echelle de la lame de celle visee."""
    if not mpp_lame:
        return None
    return max(1, round(mpp_cible / mpp_lame))


def distribution(source, moteur, cote, facteur, maximum, seuil=0.5):
    """Probabilites sur un echantillon de tuiles, a un grossissement donne."""
    cote_niveau0 = cote * facteur
    tuiles, _ = tuilage.tuiler(source, cote=cote_niveau0, pas=cote_niveau0, facteur=1,
                               controler_flou=False, maximum=None)
    if not tuiles:
        return None
    # Echantillonnage regulier : reproductible, et couvre toute la lame plutot que son
    # coin superieur gauche.
    if len(tuiles) > maximum:
        pas = len(tuiles) / maximum
        tuiles = [tuiles[int(i * pas)] for i in range(maximum)]

    probas = []
    lot = 32
    for depart in range(0, len(tuiles), lot):
        paquet = tuiles[depart:depart + lot]
        images = []
        for t in paquet:
            image = source.region(t.x, t.y, cote_niveau0, cote_niveau0)
            images.append(_reduire(image, facteur) if facteur > 1 else image)
        predictions = moteur.predire(images, tta=False, incertitude=False)
        probas.extend(p.probabilite for p in predictions)
        print(f"    facteur x{facteur} : {len(probas)}/{len(tuiles)}", end='\r')
    print(' ' * 40, end='\r')

    probas.sort()
    n = len(probas)
    return {
        'facteur': facteur,
        'mpp_effectif': None,
        'tuiles': n,
        'mediane': probas[n // 2],
        'q1': probas[n // 4],
        'q3': probas[3 * n // 4],
        'part_au_dessus': sum(1 for p in probas if p >= seuil) / n,
    }


def departager(chemin, cote, maximum, facteurs=None):
    source = module_lame.ouvrir(chemin)
    with source:
        mpp = source.microns_par_pixel
        print(f"\n{'=' * 70}\n{os.path.basename(chemin)}\n{'=' * 70}")
        print(f"  Echelle du fichier : {mpp} micron/pixel")
        if mpp is None:
            print("  Sans echelle, aucun facteur ne peut etre rattache a une "
                  "resolution. Comparaison impossible.")
            return []
        attendu = facteur_pour(mpp)
        print(f"  Facteur rapprochant de {MPP_ENTRAINEMENT} micron/pixel : x{attendu}")

        reseau, _ = modele.charger(appareil='cpu')
        moteur = inference.MoteurLocal(reseau, appareil='cpu', lot=32)

        lignes = []
        for facteur in (facteurs or sorted({1, attendu, attendu * 2})):
            resultat = distribution(source, moteur, cote, facteur, maximum)
            if not resultat:
                continue
            resultat['mpp_effectif'] = mpp * facteur
            resultat['champ_um'] = cote * mpp * facteur
            lignes.append(resultat)

    print(f"\n  {'facteur':>8s}{'mpp eff.':>11s}{'champ um':>10s}"
          f"{'tuiles':>8s}{'Q1':>8s}{'mediane':>9s}{'Q3':>8s}{'>= 0,50':>9s}")
    print('  ' + '-' * 71)
    for l in lignes:
        marque = '  <- proche entrainement' if abs(l['mpp_effectif']
                                                   - MPP_ENTRAINEMENT) < 0.15 else ''
        print(f"  {'x' + str(l['facteur']):>8s}{l['mpp_effectif']:11.3f}"
              f"{l['champ_um']:10.1f}{l['tuiles']:8d}{l['q1']:8.3f}"
              f"{l['mediane']:9.3f}{l['q3']:8.3f}{l['part_au_dessus']:9.1%}{marque}")
    return lignes


if __name__ == '__main__':
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument('lames', nargs='+')
    parseur.add_argument('--cote', type=int, default=96)
    parseur.add_argument('--maximum', type=int, default=600,
                         help='tuiles echantillonnees par grossissement')
    parseur.add_argument('--facteurs', type=int, nargs='*', default=None)
    args = parseur.parse_args()

    with torch.no_grad():
        for chemin in args.lames:
            departager(chemin, args.cote, args.maximum, args.facteurs)

    print("\nLecture : si la mediane baisse nettement en se rapprochant de "
          f"{MPP_ENTRAINEMENT} micron/pixel, l'ecart de grossissement porte une part de "
          "l'explication. Si elle tient, c'est le tissu qui domine. Aucune verite "
          "terrain n'existe sur ces lames : ce sont des distributions, pas des erreurs.")
