"""
Fabrique une lame de demonstration au format TIFF pyramidal tuile.

Pourquoi ce script existe
-------------------------
Aucune lame de scanner n'est disponible sur ce poste, et le corpus Camelyon16 pese
2,95 To. Sans lame native, le chemin `LameNative` du module `lame` n'est jamais
exerce : OpenSlide est installe mais n'a jamais rien ouvert, et l'engagement 1 de la
section 3.3.1 du memoire — « lire directement les formats natifs produits par les
scanners » — reste une intention.

Ce que cette lame est, et ce qu'elle n'est pas
---------------------------------------------
C'est une VRAIE structure de lame : TIFF tuile, pyramide multiresolution, resolution
physique declaree. OpenSlide l'ouvre par le meme chemin qu'un fichier de scanner.

Ce n'est PAS une lame clinique : le tissu vient de tuiles H&E assemblees, sa
topographie n'a aucun sens biologique. Elle sert a exercer le code et a demontrer
l'interface, jamais a evaluer une performance.

Usage :  py -3.12 -m pathos.fabriquer_lame [--sortie lames_demo/lame_native.tif]
"""
import argparse
import glob
import os

import numpy as np
import tifffile
from PIL import Image

# Resolution de CAMELYON16 au grossissement 40x. On la declare pour que la lame porte
# une echelle physique credible : sans elle, aucune categorie de stadification ne peut
# etre etablie, et la liste des regions reste bloquee sur « echelle inconnue ».
MICRONS_PAR_PIXEL = 0.243
COTE_TUILE = 256
NIVEAUX = 4


def _mosaique(sources, colonnes, lignes, cote):
    """Assemble les tuiles en une mosaique, en repetant la source si besoin."""
    lame = np.full((lignes * cote, colonnes * cote, 3), 240, np.uint8)
    for indice in range(colonnes * lignes):
        chemin = sources[indice % len(sources)]
        with Image.open(chemin) as image:
            tuile = np.array(image.convert('RGB').resize((cote, cote), Image.LANCZOS))
        ligne, colonne = divmod(indice, colonnes)
        lame[ligne * cote:(ligne + 1) * cote,
             colonne * cote:(colonne + 1) * cote] = tuile
    return lame


def fabriquer(sortie, dossier_tuiles, colonnes=8, lignes=6, cote=512):
    sources = sorted(glob.glob(os.path.join(dossier_tuiles, '*.png')))
    if not sources:
        raise SystemExit(f"Aucune tuile PNG dans {dossier_tuiles}")

    lame = _mosaique(sources, colonnes, lignes, cote)
    os.makedirs(os.path.dirname(os.path.abspath(sortie)) or '.', exist_ok=True)

    # Le format « generic tiled TIFF » que lit OpenSlide exige un decoupage en tuiles
    # et des niveaux reduits en SubIFD. La resolution est declaree en pixels par
    # centimetre, seule unite que le format TIFF sait exprimer.
    pixels_par_cm = 10_000.0 / MICRONS_PAR_PIXEL

    with tifffile.TiffWriter(sortie, bigtiff=True) as flux:
        options = dict(tile=(COTE_TUILE, COTE_TUILE), photometric='rgb',
                       compression='jpeg', resolutionunit='CENTIMETER')
        flux.write(lame, subifds=NIVEAUX - 1,
                   resolution=(pixels_par_cm, pixels_par_cm), **options)
        reduite = lame
        for _ in range(NIVEAUX - 1):
            reduite = np.array(Image.fromarray(reduite).resize(
                (max(1, reduite.shape[1] // 2), max(1, reduite.shape[0] // 2)),
                Image.LANCZOS))
            flux.write(reduite, subfiletype=1,
                       resolution=(pixels_par_cm / 2, pixels_par_cm / 2), **options)

    return sortie, lame.shape


def main():
    racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument('--sortie',
                           default=os.path.join(racine, 'lames_demo', 'lame_native.tif'))
    analyseur.add_argument('--tuiles',
                           default=os.path.join(racine, 'blender_scenes', 'tex'))
    arguments = analyseur.parse_args()

    chemin, forme = fabriquer(arguments.sortie, arguments.tuiles)
    poids = os.path.getsize(chemin) / 1048576
    print(f"  {chemin}")
    print(f"  {forme[1]} x {forme[0]} px | {NIVEAUX} niveaux | tuiles {COTE_TUILE} px "
          f"| {poids:.1f} Mo")
    print(f"  resolution declaree : {MICRONS_PAR_PIXEL} um/px")

    import openslide
    with openslide.OpenSlide(chemin) as lame_ouverte:
        print(f"  OpenSlide : {lame_ouverte.dimensions}, "
              f"{lame_ouverte.level_count} niveaux")
        mpp = lame_ouverte.properties.get(openslide.PROPERTY_NAME_MPP_X)
        print(f"  mpp-x expose : {mpp if mpp else 'ABSENT'}")
        if not mpp:
            print("  -> OpenSlide n'expose pas la resolution pour un TIFF generique : "
                  "l'operateur devra la saisir (calibration manuelle).")


if __name__ == '__main__':
    main()
