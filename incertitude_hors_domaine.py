"""L'incertitude Monte Carlo signale-t-elle un tissu hors domaine ?

La question posee : le modele n'a vu que du ganglion sentinelle. Devant un autre tissu,
il repond quand meme, et avec assurance. Son module d'incertitude, deja present, sait-il
que ce tissu lui est etranger, ou mesure-t-il autre chose ?

Si l'incertitude monte nettement hors domaine, Pathos Pro possede deja un detecteur de
tissu inconnu, sans reentrainement ni donnee supplementaire. Si elle ne monte pas, c'est
une information tout aussi utile : elle mesure la difficulte de la decision, pas
l'etrangete du tissu, et il ne faut pas lui faire dire le contraire.

Reference dans le domaine, mesuree sur 20 000 patches PatchCamelyon en 30 passes
(evaluation_pro/results/mc_dropout.json, protocole du memoire) :
  ecart-type des predictions correctes  0,0086
  ecart-type des predictions erronees   0,0142
  seuil du 90e percentile               0,0169

Aucune verite terrain n'existe sur les lames CMU-1. On ne compare donc pas des taux
d'erreur, on compare des distributions d'ecart-type.
"""
import argparse
import json
import os

import numpy as np
import torch

from pathos import inference, lame as module_lame, modele, tuilage
from extraire_tuiles_itc import _reduire

MPP_ENTRAINEMENT = 0.972
REFERENCE = 'evaluation_pro/results/mc_dropout.json'


def reference_domaine(chemin=REFERENCE):
    if not os.path.exists(chemin):
        return None
    d = json.load(open(chemin))
    return {
        'std_correct': d['B1']['std_correct'],
        'std_error': d['B1']['std_error'],
        'seuil_p90': d['B3']['threshold_std_p90'],
        'passes': d['n_passes'],
        'n': d['n_samples'],
    }


def mesurer(chemin_lame, cote, maximum):
    source = module_lame.ouvrir(chemin_lame)
    with source:
        mpp = source.microns_par_pixel
        if mpp is None:
            print(f"  {os.path.basename(chemin_lame)} : sans echelle, on ne peut pas "
                  f"se placer au grossissement d'entrainement. Lame ecartee.")
            return None
        facteur = max(1, round(MPP_ENTRAINEMENT / mpp))
        cote_niveau0 = cote * facteur

        print(f"\n{'=' * 70}\n{os.path.basename(chemin_lame)}\n{'=' * 70}")
        print(f"  Echelle {mpp} micron/pixel, facteur x{facteur} "
              f"-> {mpp * facteur:.3f} micron/pixel effectif")

        tuiles, _ = tuilage.tuiler(source, cote=cote_niveau0, pas=cote_niveau0, facteur=1,
                                   controler_flou=False)
        if not tuiles:
            return None
        if len(tuiles) > maximum:
            pas = len(tuiles) / maximum
            tuiles = [tuiles[int(i * pas)] for i in range(maximum)]

        reseau, _ = modele.charger(appareil='cpu')
        moteur = inference.MoteurLocal(reseau, appareil='cpu', lot=32)

        ecarts, probas, mesurees = [], [], 0
        lot = 32
        for depart in range(0, len(tuiles), lot):
            paquet = tuiles[depart:depart + lot]
            images = []
            for t in paquet:
                image = source.region(t.x, t.y, cote_niveau0, cote_niveau0)
                images.append(_reduire(image, facteur) if facteur > 1 else image)
            predictions = moteur.predire(images, tta=False, incertitude=True)
            for p in predictions:
                probas.append(p.probabilite)
                if p.incertitude_mesuree:
                    ecarts.append(p.incertitude)
                    mesurees += 1
            print(f"    {len(probas)}/{len(tuiles)}", end='\r')
        print(' ' * 30, end='\r')

    if not ecarts:
        print("  Aucune tuile dans la bande [0,05 ; 0,95] : incertitude non calculee "
              "sur cette lame. Le modele est confiant partout, ce qui est en soi le "
              "resultat.")
        return {'lame': os.path.basename(chemin_lame), 'mesurees': 0,
                'total': len(probas)}

    ecarts.sort()
    n = len(ecarts)
    return {
        'lame': os.path.basename(chemin_lame),
        'facteur': facteur,
        'mpp_effectif': round(mpp * facteur, 3),
        'total': len(probas),
        'mesurees': mesurees,
        'part_mesuree': mesurees / len(probas),
        'std_median': ecarts[n // 2],
        'std_q1': ecarts[n // 4],
        'std_q3': ecarts[3 * n // 4],
        'std_moyen': float(np.mean(ecarts)),
    }


if __name__ == '__main__':
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument('lames', nargs='+')
    parseur.add_argument('--cote', type=int, default=96)
    parseur.add_argument('--maximum', type=int, default=300)
    args = parseur.parse_args()

    ref = reference_domaine()
    if ref:
        print(f"REFERENCE DANS LE DOMAINE ({ref['n']} patches PatchCamelyon, "
              f"{ref['passes']} passes)")
        print(f"  ecart-type median attendu, predictions correctes : "
              f"{ref['std_correct']:.4f}")
        print(f"  ecart-type sur predictions erronees              : "
              f"{ref['std_error']:.4f}")
        print(f"  seuil de signalement, 90e percentile             : "
              f"{ref['seuil_p90']:.4f}")

    lignes = []
    with torch.no_grad():
        for chemin in args.lames:
            r = mesurer(chemin, args.cote, args.maximum)
            if r:
                lignes.append(r)

    if lignes and ref:
        print(f"\n{'=' * 78}")
        print(f"{'lame':30s}{'mesuree':>9s}{'Q1':>9s}{'mediane':>9s}"
              f"{'Q3':>9s}{'vs correct':>12s}")
        print('-' * 78)
        for l in lignes:
            if not l.get('mesurees'):
                print(f"{l['lame'][:29]:30s}{'0 %':>9s}"
                      f"{'incertitude non calculee (hors bande)':>48s}")
                continue
            rapport = l['std_median'] / ref['std_correct']
            print(f"{l['lame'][:29]:30s}{l['part_mesuree']:8.0%}"
                  f"{l['std_q1']:9.4f}{l['std_median']:9.4f}{l['std_q3']:9.4f}"
                  f"{rapport:11.2f}x")
        print('-' * 78)
        print("\nLecture : un rapport nettement superieur a 1 signifie que "
              "l'incertitude monte hors domaine,\net qu'elle constitue deja un signal "
              "de tissu inconnu. Un rapport proche de 1 signifie qu'elle\nmesure la "
              "difficulte de la decision, pas l'etrangete du tissu.")
