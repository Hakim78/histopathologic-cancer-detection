"""Audit du lecteur WSI de Pathos Pro sur des lames de scanner reelles.

Les fichiers viennent du depot de test public du projet OpenSlide. Ce sont de
vraies sorties de scanner Aperio, Hamamatsu et TIFF pyramidal, avec leurs
metadonnees d'origine. Aucune donnee patient.
"""
import sys, os, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathos import lame, tuilage
from pathos.balayage import facteur_admissible, DIAMETRE_GARANTI_MM


def auditer(chemin):
    nom = os.path.basename(chemin)
    print(f"\n{'='*66}\n{nom}\n{'='*66}")
    try:
        source = lame.ouvrir(chemin)
    except Exception as erreur:
        print(f"  ECHEC OUVERTURE : {type(erreur).__name__}: {erreur}")
        return {'fichier': nom, 'ouverture': False}

    with source:
        r = source.resume()
        print(f"  Type source       : {r['type']}")
        print(f"  Dimensions        : {r['largeur']} x {r['hauteur']} px")
        print(f"  Niveaux pyramide  : {r['niveaux']}")
        print(f"  Microns par pixel : {r['microns_par_pixel']}")
        print(f"  Grossissement     : {r['grossissement']}")

        # Le point qui decide de tout : sans MPP, le logiciel doit refuser de conclure.
        mpp = r['microns_par_pixel']
        for cote in (96, 224):
            facteur, diametre_px, phrase = facteur_admissible(
                mpp, cote, DIAMETRE_GARANTI_MM)
            pas = facteur * cote
            couv = 100.0 * (cote / pas) ** 2
            print(f"  Balayage cote={cote:3d}  facteur={facteur:2d}  "
                  f"pas={pas:4d} px  lesion 0,2 mm = {diametre_px:6.1f} px  "
                  f"tuiles prelevees={couv:5.1f} %")
            print(f"                      {phrase}")

        # Lecture d'une region reelle au centre.
        try:
            cx, cy = r['largeur'] // 2, r['hauteur'] // 2
            img = source.region(max(0, cx - 112), max(0, cy - 112), 224, 224)
            import numpy as np
            a = np.asarray(img)
            print(f"  Region 224x224    : {a.shape} dtype={a.dtype} "
                  f"moyenne={a.mean():.1f}")
        except Exception as erreur:
            print(f"  ECHEC REGION      : {type(erreur).__name__}: {erreur}")

        # Vignette.
        try:
            v = source.vignette(cote_max=512)
            print(f"  Vignette          : {v.size}")
        except Exception as erreur:
            print(f"  ECHEC VIGNETTE    : {type(erreur).__name__}: {erreur}")

        # Tuilage reel, sur la grille fine.
        try:
            tuiles, rejets = tuilage.tuiler(source, cote=224, pas=224, facteur=1)
            print(f"  Tuilage 224 px    : {len(tuiles)} tuiles retenues, "
                  f"{rejets if not hasattr(rejets,'__len__') else len(rejets)} rejets")
        except Exception as erreur:
            print(f"  ECHEC TUILAGE     : {type(erreur).__name__}: {erreur}")
            traceback.print_exc(limit=2)

        # Metadonnees identifiantes : ce qu'un laboratoire doit savoir avant partage.
        try:
            sensibles = source.metadonnees_sensibles()
            print(f"  Champs sensibles  : {list(sensibles.keys()) or 'aucun'}")
        except Exception as erreur:
            print(f"  ECHEC METADONNEES : {type(erreur).__name__}: {erreur}")

        try:
            assoc = source.images_associees()
            print(f"  Images associees  : {assoc or 'aucune'}")
        except Exception as erreur:
            print(f"  ECHEC ASSOCIEES   : {type(erreur).__name__}: {erreur}")

    return {'fichier': nom, 'ouverture': True, 'mpp': mpp}


if __name__ == '__main__':
    cibles = sys.argv[1:] or []
    if not cibles:
        d = 'lames_reelles'
        cibles = [os.path.join(d, f) for f in sorted(os.listdir(d))
                  if f.lower().endswith(('.svs', '.ndpi', '.tiff', '.tif', '.scn'))]
    for c in cibles:
        auditer(c)
