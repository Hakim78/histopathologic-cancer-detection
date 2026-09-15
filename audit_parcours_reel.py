"""Parcours complet de Pathos Pro sur une lame de scanner reelle.

ATTENTION : la lame CMU-1 du depot de test OpenSlide n'est pas un ganglion
lymphatique. Les probabilites produites ici n'ont AUCUNE valeur diagnostique.
Ce script verifie la plomberie, pas la performance : lecture du fichier,
derivation du pas de balayage depuis le MPP reel, inference, regroupement en
regions, categorisation par taille, journalisation.
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from pathos import lame, modele, inference, balayage, journal


def parcours(chemin, cote=96, limite_secondes=600):
    print(f"\n{'='*70}\n{os.path.basename(chemin)}\n{'='*70}")
    depart = time.time()

    source = lame.ouvrir(chemin)
    with source:
        r = source.resume()
        print(f"  {r['largeur']}x{r['hauteur']} px | {r['niveaux']} niveaux | "
              f"MPP {r['microns_par_pixel']} | x{r['grossissement']}")

        net, infos = modele.charger(appareil='cpu')
        moteur = inference.MoteurLocal(net, appareil='cpu', lot=32)
        print(f"  Modele charge en {time.time()-depart:.1f} s | "
              f"{infos['parametres_total']:,} parametres".replace(',', ' '))

        t0 = time.time()
        tuiles, predictions, rapport = balayage.balayer(
            source, moteur, cote=cote, tta=False, incertitude=False)
        duree = time.time() - t0

        d = rapport.resume() if hasattr(rapport, 'resume') else vars(rapport)
        print(f"\n  --- BALAYAGE DEUX PASSES ---")
        print(f"  Facteur derive du seuil 0,2 mm : {d.get('facteur')}")
        print(f"  Pas de reperage                : {d.get('pas_reperage')} px")
        print(f"  Tuiles si exhaustif            : {d.get('tuiles_exhaustif')}")
        print(f"  Tuiles passe 1 (reperage)      : {d.get('tuiles_reperage')}")
        print(f"  Tuiles passe 2 (examen)        : {d.get('tuiles_examen', '-')}")
        print(f"  Tuiles reellement inferees     : {len(tuiles)}")
        # L'economie se mesure en INFERENCES faites, pas en tuiles retournees : une
        # tuile de reperage reprise par la passe dense est inferee deux fois, et la
        # liste retournee la dedoublonne. Compter la liste sous-estimait le travail.
        print(f"  Tuiles signalees passe 1        : {d.get('tuiles_signalees')}")
        print(f"  ECONOMIE (rapport)             : {100*d.get('economie',0):.1f} %")
        print(f"  Duree balayage                 : {duree:.1f} s")
        for a in (d.get('alertes') or []):
            print(f"  ALERTE : {a}")

        if predictions:
            probas = sorted(p.probabilite for p in predictions)
            print(f"\n  Probabilites : min {probas[0]:.3f} | "
                  f"med {probas[len(probas)//2]:.3f} | max {probas[-1]:.3f}")
            positives = [p for p in predictions if p.probabilite >= 0.5]
            print(f"  Tuiles >= 0,50 : {len(positives)} / {len(predictions)}")

        print(f"\n  DUREE TOTALE : {time.time()-depart:.1f} s")
    return True


if __name__ == '__main__':
    for c in sys.argv[1:]:
        try:
            parcours(c)
        except Exception as erreur:
            import traceback
            print(f"  ECHEC : {type(erreur).__name__}: {erreur}")
            traceback.print_exc(limit=4)
