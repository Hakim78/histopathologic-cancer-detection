"""Mesure du classifieur de tuiles sur les cellules tumorales isolees de CAMELYON17.

Ce que ce script mesure, et ce qu'il ne mesure pas.

Il mesure : la proportion de lesions de moins de 0,2 mm sur lesquelles le modele
produit au moins une tuile au-dessus du seuil, et la proportion de tuiles positives
prises isolement. Ce sont deux grandeurs differentes et la premiere est la seule qui
interesse un pathologiste : ce qui compte est que la lesion soit signalee, pas que
chaque tuile qui la recouvre le soit.

Il ne mesure pas une performance de lame. Les tuiles negatives viennent des memes
lames que les positives, ce qui elimine l'effet de centre mais fabrique un equilibre
artificiel entre classes. Le taux de fausses alertes rapporte ici n'est donc PAS
transposable a une lame entiere, ou les tuiles saines se comptent par dizaines de
milliers. Jarkman et al. 2022 ont mesure 9 088 fausses alertes sur 259 lames de curage.

Il ne mesure pas non plus une performance clinique : l'accord entre pathologistes
experts sur cette meme classe n'est que de kappa 0,39 a 0,62 (Cserni, EWGBSP). Il n'y a
pas de verite terrain reproductible sur les cellules tumorales isolees, et une
annotation CAMELYON17 reste l'avis d'une equipe, pas un fait.
"""
import argparse
import collections
import csv
import math
import os

import numpy as np
import torch

from pathos import inference, modele

SEUIL_ITC_MM = 0.2


def wilson(succes, total, z=1.96):
    """Intervalle de confiance de Wilson pour une proportion.

    Prefere a l'intervalle normal : sur de petits effectifs et des proportions proches
    de 0 ou 1, l'intervalle normal sort de [0, 1] et donne une precision illusoire.
    Avec les effectifs attendus ici, quelques dizaines de lesions, c'est decisif.
    """
    if total == 0:
        return (0.0, 0.0, 0.0)
    p = succes / total
    d = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / d
    demi = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return (p, max(0.0, centre - demi), min(1.0, centre + demi))


def charger_manifeste(dossier):
    chemin = os.path.join(dossier, 'manifeste.csv')
    if not os.path.exists(chemin):
        raise SystemExit(f"Manifeste absent : {chemin}. Lancer extraire_tuiles_itc.py.")
    with open(chemin, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def evaluer(dossier, seuil, tta, incertitude, lot):
    lignes = charger_manifeste(dossier)
    reseau, infos = modele.charger(appareil='cpu')
    moteur = inference.MoteurLocal(reseau, appareil='cpu', lot=lot)

    print(f"{len(lignes)} tuiles au manifeste")
    print(f"Modele : {infos['parametres_total']:,} parametres".replace(',', ' '))
    print(f"Seuil {seuil} | TTA {'oui' if tta else 'non'} | "
          f"Monte Carlo {'oui' if incertitude else 'non'}\n")

    resultats = []
    for depart in range(0, len(lignes), lot):
        paquet = lignes[depart:depart + lot]
        images = [np.load(os.path.join(dossier, l['fichier'])) for l in paquet]
        predictions = moteur.predire(images, tta=tta, incertitude=incertitude)
        for ligne, prediction in zip(paquet, predictions):
            resultats.append((ligne, prediction))
        print(f"  {min(depart + lot, len(lignes))}/{len(lignes)}", end='\r')
    print(' ' * 30, end='\r')

    positives = [(l, p) for l, p in resultats if l['classe'] == 'itc']
    negatives = [(l, p) for l, p in resultats if l['classe'] == 'negative']

    # --- Sensibilite par LESION : au moins une tuile au-dessus du seuil.
    par_lesion = collections.defaultdict(list)
    for ligne, prediction in positives:
        if float(ligne['taille_lesion_mm']) <= SEUIL_ITC_MM:
            par_lesion[(ligne['lame'], ligne['lesion'])].append(prediction.probabilite)

    detectees = sum(1 for probas in par_lesion.values() if max(probas) >= seuil)
    total_lesions = len(par_lesion)
    p, bas, haut = wilson(detectees, total_lesions)

    print('=' * 70)
    print("SENSIBILITE PAR LESION, cellules tumorales isolees (<= 0,2 mm)")
    print('=' * 70)
    print(f"  Lesions evaluees : {total_lesions}")
    print(f"  Detectees        : {detectees}")
    print(f"  Sensibilite      : {p:.1%}  IC 95 % Wilson [{bas:.1%} ; {haut:.1%}]")
    if total_lesions < 30:
        print(f"  EFFECTIF FAIBLE : {total_lesions} lesions. L'intervalle est large et "
              f"le chiffre ponctuel ne doit pas etre cite seul.")

    # --- Sensibilite par TUILE.
    tuiles_itc = [p for l, p in positives
                  if float(l['taille_lesion_mm']) <= SEUIL_ITC_MM]
    vp = sum(1 for pr in tuiles_itc if pr.probabilite >= seuil)
    pt, bt, ht = wilson(vp, len(tuiles_itc))
    print(f"\n  Par tuile        : {pt:.1%}  IC 95 % [{bt:.1%} ; {ht:.1%}] "
          f"sur {len(tuiles_itc)} tuiles")

    # --- Fausses alertes sur les tuiles negatives des memes lames.
    fp = sum(1 for _, pr in negatives if pr.probabilite >= seuil)
    pf, bf, hf = wilson(fp, len(negatives))
    print(f"\n  Fausses alertes  : {pf:.1%}  IC 95 % [{bf:.1%} ; {hf:.1%}] "
          f"sur {len(negatives)} tuiles negatives des memes lames")
    print("  Ce taux n'est PAS transposable a une lame entiere : les negatives sont "
          "ici en nombre comparable aux positives.")

    # --- Detail par taille de lesion, pour montrer ou la detection cede.
    print(f"\n{'-' * 70}\nDETAIL PAR TAILLE DE LESION\n{'-' * 70}")
    tranches = [(0.0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20)]
    tailles = {}
    for ligne, prediction in positives:
        cle = (ligne['lame'], ligne['lesion'])
        tailles.setdefault(cle, float(ligne['taille_lesion_mm']))
    for bas_mm, haut_mm in tranches:
        cles = [c for c, t in tailles.items() if bas_mm < t <= haut_mm]
        if not cles:
            continue
        vus = sum(1 for c in cles if max(par_lesion.get(c, [0])) >= seuil)
        pr, _, _ = wilson(vus, len(cles))
        print(f"  {bas_mm:.2f} a {haut_mm:.2f} mm : {vus:3d}/{len(cles):3d}  {pr:6.1%}")

    return resultats


if __name__ == '__main__':
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument('--tuiles', default='donnees/camelyon17/tuiles_itc')
    parseur.add_argument('--seuil', type=float, default=0.5,
                         help='seuil de decision. 0,50 est le seuil verrouille.')
    parseur.add_argument('--tta', action='store_true', default=True)
    parseur.add_argument('--sans-tta', dest='tta', action='store_false')
    parseur.add_argument('--incertitude', action='store_true', default=False)
    parseur.add_argument('--lot', type=int, default=32)
    args = parseur.parse_args()

    with torch.no_grad():
        evaluer(args.tuiles, args.seuil, args.tta, args.incertitude, args.lot)
