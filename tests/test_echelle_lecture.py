"""Lecture des tuiles au grossissement d'entrainement.

Le modele a ete entraine sur PatchCamelyon, extrait a 10x, soit 0,972 micron par pixel.
Jusqu'au 29 aout 2026, le tuilage lisait toujours au niveau 0 de la lame : sur
CAMELYON17, a 0,25 micron par pixel, une tuile de 96 px couvrait 24 microns la ou
l'entrainement en montrait 87 a 93. Mesure sur 1 280 tuiles de ganglion sain : 65,9 % de
fausses alertes au niveau 0, 1,4 % au grossissement d'entrainement.

Ces tests verifient que le tuilage derive le facteur de l'echelle du fichier, que les
tuiles portent leur cote en pixels de lame, et que la lecture ramene bien l'image au cote
du modele.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from pathos import tuilage
from pathos.tuilage import MPP_ENTRAINEMENT, facteur_lecture, lire, reduire


class SourceFactice:
    """Une lame carree de tissu rose bruite, avec l'echelle qu'on lui donne."""

    def __init__(self, mpp, cote=1536, echelle_fixe=False):
        self.microns_par_pixel = mpp
        self.largeur = self.hauteur = cote
        self.echelle_fixe = echelle_fixe
        alea = np.random.default_rng(7)
        base = np.array([196, 120, 168], dtype=np.int16)
        bruit = alea.integers(-30, 30, size=(cote, cote, 3), dtype=np.int16)
        self.image = np.clip(base + bruit, 0, 255).astype(np.uint8)

    def region(self, x, y, largeur, hauteur, niveau=0):
        return self.image[y:y + hauteur, x:x + largeur].copy()

    def vignette(self, cote_max=2048):
        ratio = min(cote_max / self.largeur, 1.0)
        taille = max(1, int(self.largeur * ratio))
        return np.array(Image.fromarray(self.image).resize((taille, taille)))


def test_facteur_selon_echelle():
    """Les echelles reelles de scanner donnent le facteur attendu, sans motif."""
    for mpp, attendu in [(0.243, 4), (0.25, 4), (0.499, 2), (0.456, 2),
                         (0.972, 1), (1.0, 1)]:
        facteur, motif = facteur_lecture(SourceFactice(mpp))
        assert facteur == attendu, f"{mpp} micron/pixel : facteur {facteur}"
        assert motif is None, f"{mpp} micron/pixel : motif inattendu {motif}"


def test_sans_echelle_reste_au_niveau_0_et_le_dit():
    facteur, motif = facteur_lecture(SourceFactice(None))
    assert facteur == 1
    assert motif and 'niveau 0' in motif


def test_dossier_de_tuiles_non_reechantillonne():
    facteur, motif = facteur_lecture(SourceFactice(0.25, echelle_fixe=True))
    assert facteur == 1 and motif is None


def test_ecart_residuel_signale():
    """A 1,8 micron par pixel, aucun facteur entier ne rattrape l'ecart : on le dit."""
    facteur, motif = facteur_lecture(SourceFactice(1.8))
    assert facteur == 1
    assert motif and 'pas appris' in motif


def test_reduire_par_moyenne_de_blocs():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[:4, :4] = 200
    reduite = reduire(image, 4)
    assert reduite.shape == (2, 2, 3)
    assert reduite[0, 0, 0] == 200 and reduite[1, 1, 0] == 0
    assert reduire(image, 1) is image


def test_tuiler_lit_au_grossissement_d_entrainement():
    source = SourceFactice(0.25)
    tuiles, rapport = tuilage.tuiler(source, cote=96, part_tissu_min=0.0,
                                     controler_flou=False)
    assert tuiles, "aucune tuile retenue"
    tuile = tuiles[0]
    assert tuile.cote == 384 and tuile.facteur == 4 and tuile.cote_modele == 96
    assert lire(source, tuile).shape == (96, 96, 3)
    assert rapport.facteur_lecture == 4
    assert rapport.cote_niveau0 == 384
    assert abs(rapport.mpp_lecture - 1.0) < 1e-9
    assert abs(rapport.mpp_lecture - MPP_ENTRAINEMENT) / MPP_ENTRAINEMENT < 0.05


def test_pas_exprime_en_unite_du_modele():
    """pas=192 signifie deux tuiles, quel que soit le facteur : 768 px de lame ici."""
    source = SourceFactice(0.25)
    tuiles, _ = tuilage.tuiler(source, cote=96, pas=192, part_tissu_min=0.0,
                               controler_flou=False)
    xs = sorted({t.x for t in tuiles})
    assert xs[1] - xs[0] == 768


def test_tuiler_sans_echelle():
    source = SourceFactice(None, cote=480)
    tuiles, rapport = tuilage.tuiler(source, cote=96, part_tissu_min=0.0,
                                     controler_flou=False)
    assert tuiles[0].cote == 96 and tuiles[0].facteur == 1
    assert any('niveau 0' in alerte for alerte in rapport.alertes)


def test_facteur_impose_par_un_audit():
    source = SourceFactice(0.25)
    tuiles, rapport = tuilage.tuiler(source, cote=96, facteur=1, part_tissu_min=0.0,
                                     controler_flou=False)
    assert tuiles[0].cote == 96 and tuiles[0].facteur == 1
    assert not rapport.alertes or all('niveau 0' not in a for a in rapport.alertes)


def test_garantie_du_balayage_en_pixels_de_lame():
    """A 0,25 micron/pixel, 0,2 mm font 800 px ; avec des tuiles de 384 px de lame,
    le pas admissible est 3 tuiles, soit 1 152 px, et non 9 tuiles de 96."""
    from pathos.balayage import facteur_admissible
    facteur, diametre_px, _ = facteur_admissible(0.25, 384, 0.2)
    assert diametre_px == 800
    assert facteur == 3


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    echecs = 0
    for test in tests:
        try:
            test()
            print(f"  OK     {test.__name__}")
        except AssertionError as erreur:
            echecs += 1
            print(f"  ECHEC  {test.__name__}: {erreur}")
    print(f"\n{len(tests) - echecs}/{len(tests)} tests passes")
    sys.exit(1 if echecs else 0)
