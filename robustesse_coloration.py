"""La normalisation de coloration reduit-elle l'ecart entre centres hospitaliers ?

La question est posee dans le bon sens. On ne demande pas si la normalisation ameliore
la performance : sans verite terrain sur les tuiles negatives, il n'y a pas de
performance a ameliorer. On demande si elle rend le modele MOINS SENSIBLE au laboratoire
d'origine, ce qui se mesure par la dispersion entre centres.

Un modele robuste au laboratoire produit la meme distribution de sorties sur du tissu
ganglionnaire normal, quel que soit le centre qui l'a colore. L'ecart entre le centre le
plus signale et le moins signale est donc la grandeur a suivre, avant et apres.

Trois conditions comparees :
  brut         les tuiles telles qu'elles sortent du scanner
  vers_ref     toutes normalisees vers la reference interne du logiciel (HE_REF)
  vers_centre  chaque centre normalise vers la coloration d'un centre choisi

La troisieme condition repond a une question que la deuxieme laisse ouverte : la
reference universelle de Macenko est-elle un bon choix, ou vaut-il mieux transporter
vers une coloration reellement observee ?
"""
import argparse
import collections
import csv
import json
import math
import os

import numpy as np
import torch

from pathos import coloration, inference, modele
from coloration_centres import centres_par_lame


def wilson(succes, total, z=1.96):
    if total == 0:
        return (0.0, 0.0, 0.0)
    p = succes / total
    d = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / d
    demi = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return (p, max(0.0, centre - demi), min(1.0, centre + demi))


def charger(dossier, classe='negative'):
    """Tuiles du manifeste, groupees par centre, avec leur image."""
    centres = centres_par_lame()
    with open(os.path.join(dossier, 'manifeste.csv'), encoding='utf-8') as fichier:
        lignes = [l for l in csv.DictReader(fichier) if l['classe'] == classe]
    par_centre = collections.defaultdict(list)
    for ligne in lignes:
        centre = centres.get(ligne['lame'])
        if centre is None:
            continue
        chemin = os.path.join(dossier, ligne['fichier'])
        par_centre[centre].append((ligne['lame'], np.load(chemin)))
    return par_centre


def mesurer(moteur, images, seuil, tta):
    """Part des tuiles au-dessus du seuil, et probabilite mediane."""
    probas = []
    lot = 32
    for depart in range(0, len(images), lot):
        predictions = moteur.predire(images[depart:depart + lot],
                                     tta=tta, incertitude=False)
        probas.extend(p.probabilite for p in predictions)
    probas.sort()
    return probas


def transporter(images, he_source, maxc_source, he_cible, maxc_cible):
    """Normalise un lot vers une coloration cible. Compte les tuiles non transformees."""
    sorties, ignorees = [], 0
    for image in images:
        sortie, faite = coloration.normaliser(
            image, he_source, maxc_source, he_ref=he_cible, maxc_ref=maxc_cible)
        sorties.append(sortie)
        ignorees += 0 if faite else 1
    return sorties, ignorees


def conduire(dossier, references, seuil, tta, centre_cible):
    par_centre = charger(dossier)
    reseau, _ = modele.charger(appareil='cpu')
    moteur = inference.MoteurLocal(reseau, appareil='cpu', lot=32)

    disponibles = [c for c in sorted(par_centre) if 'he' in references.get(c, {})]
    print(f"{len(disponibles)} centres exploitables : {', '.join(disponibles)}")
    print(f"Seuil {seuil} | TTA {'oui' if tta else 'non'}\n")

    cible = references.get(centre_cible)
    if cible is None or 'he' not in cible:
        raise SystemExit(f"Centre cible {centre_cible} sans reference exploitable.")
    he_cible = np.array(cible['he'])
    maxc_cible = np.array(cible['max_c'])

    resultats = {}
    for centre in disponibles:
        lames = sorted({nom for nom, _ in par_centre[centre]})
        images = [image for _, image in par_centre[centre]]
        he_source = np.array(references[centre]['he'])
        maxc_source = np.array(references[centre]['max_c'])

        conditions = {'brut': images}
        conditions['vers_ref'], ignorees_ref = transporter(
            images, he_source, maxc_source, coloration.HE_REF, coloration.MAXC_REF)
        conditions[f'vers_centre_{centre_cible}'], ignorees_c = transporter(
            images, he_source, maxc_source, he_cible, maxc_cible)

        resultats[centre] = {'lames': lames, 'n': len(images),
                             'non_transformees_ref': ignorees_ref,
                             'non_transformees_centre': ignorees_c}
        for nom, lot in conditions.items():
            probas = mesurer(moteur, lot, seuil, tta)
            au_dessus = sum(1 for p in probas if p >= seuil)
            part, bas, haut = wilson(au_dessus, len(probas))
            resultats[centre][nom] = {
                'part_signalee': round(part, 4), 'ic95': [round(bas, 4), round(haut, 4)],
                'mediane': round(probas[len(probas) // 2], 4),
                'signalees': au_dessus, 'n': len(probas)}
            print(f"  centre {centre} | {nom:18s} "
                  f"signalees {part:6.1%} [{bas:.1%} ; {haut:.1%}]  "
                  f"mediane {probas[len(probas) // 2]:.3f}")
        print()
    return resultats


def dispersion(resultats, condition):
    """Ecart entre le centre le plus signale et le moins signale."""
    parts = [r[condition]['part_signalee'] for r in resultats.values()
             if condition in r]
    if len(parts) < 2:
        return None
    return {'min': min(parts), 'max': max(parts),
            'etendue': round(max(parts) - min(parts), 4),
            'ecart_type': round(float(np.std(parts)), 4)}


if __name__ == '__main__':
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument('--tuiles', default='donnees/camelyon17/tuiles_f4')
    parseur.add_argument('--references',
                         default='evaluation_pro/results/coloration_centres.json')
    parseur.add_argument('--cible', default='0',
                         help='centre dont la coloration sert de cible commune')
    parseur.add_argument('--seuil', type=float, default=0.5)
    parseur.add_argument('--tta', action='store_true', default=True)
    parseur.add_argument('--sans-tta', dest='tta', action='store_false')
    parseur.add_argument('--sortie',
                         default='evaluation_pro/results/robustesse_coloration.json')
    args = parseur.parse_args()

    references = json.load(open(args.references, encoding='utf-8'))['references']

    with torch.no_grad():
        resultats = conduire(args.tuiles, references, args.seuil, args.tta, args.cible)

    conditions = ['brut', 'vers_ref', f'vers_centre_{args.cible}']
    print('=' * 68)
    print("DISPERSION ENTRE CENTRES — c'est la grandeur qui compte")
    print('=' * 68)
    print(f"{'condition':22s}{'min':>9s}{'max':>9s}{'etendue':>11s}{'ecart-type':>13s}")
    print('-' * 68)
    resume = {}
    for condition in conditions:
        d = dispersion(resultats, condition)
        if d:
            resume[condition] = d
            print(f"{condition:22s}{d['min']:8.1%}{d['max']:9.1%}"
                  f"{d['etendue']:10.1%}{d['ecart_type']:12.1%}")
    print('-' * 68)
    if 'brut' in resume:
        for condition in conditions[1:]:
            if condition in resume:
                gain = resume['brut']['etendue'] - resume[condition]['etendue']
                sens = 'REDUIT' if gain > 0 else 'AUGMENTE'
                print(f"  {condition} {sens} l'etendue de "
                      f"{abs(gain):.1%} par rapport au brut")

    print("\nA lire avec prudence : plusieurs centres ne reposent que sur UNE lame. "
          "La variation entre lames d'un meme centre n'est donc pas separee de la "
          "variation entre centres.")

    json.dump({'par_centre': resultats, 'dispersion': resume,
               'cible': args.cible, 'seuil': args.seuil, 'tta': args.tta},
              open(args.sortie, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"Enregistre dans {args.sortie}")
