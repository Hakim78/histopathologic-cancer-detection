"""Validation de l'echelle physique declaree par un fichier de lame.

Ce test existe a cause d'un defaut trouve le 26 aout 2026 en ouvrant de vraies lames
de scanner. Le fichier Generic-TIFF/CMU-1.tiff du depot de test public d'OpenSlide
declare 1000 microns par pixel, soit un millimetre. Le logiciel acceptait cette valeur,
calculait qu'une micrometastase de 0,2 mm mesurait 0,2 pixel, puis enoncait la garantie
de balayage correspondante.

Promettre de ne pas manquer une lesion sur la foi d'une echelle fausse est plus grave
que de ne rien promettre. Le refus de conclure sans echelle existe precisement pour
cela, et il etait contourne par une metadonnee absurde prise pour argent comptant.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathos.lame import MPP_MAX, MPP_MIN, echelle_plausible


# Echelles reellement lues sur des fichiers de scanner, le 26 aout 2026.
ECHELLES_REELLES = [
    ('0.499', 'Aperio CMU-1, objectif x20'),
    ('0.45641259698767683', 'Hamamatsu CMU-1 NDPI, objectif x20'),
    ('0.2437', 'Camelyon16, objectif x40'),
]

# Valeurs qui doivent etre refusees, avec la raison de leur presence dans ce test.
ECHELLES_REFUSEES = [
    ('1000.0', 'Generic-TIFF CMU-1 : resolution par defaut du TIFF, non renseignee'),
    ('0.0', 'champ present mais vide de sens'),
    ('-1', 'valeur negative'),
    ('abc', 'champ non numerique'),
    ('0.01', 'sous la limite de diffraction optique'),
    ('2.5', 'trop grossiere pour qu un noyau couvre un pixel'),
]


def test_echelles_reelles_retenues():
    """Les echelles de vrais scanners passent, sinon le correctif casse l'usage normal."""
    for valeur, origine in ECHELLES_REELLES:
        retenue, motif = echelle_plausible(valeur)
        assert retenue == float(valeur), f"{origine} refusee a tort : {motif}"
        assert motif is None


def test_echelles_absurdes_refusees():
    """Une echelle hors bornes ne doit jamais servir de base a une garantie de taille."""
    for valeur, origine in ECHELLES_REFUSEES:
        retenue, motif = echelle_plausible(valeur)
        assert retenue is None, f"{origine} acceptee a tort : {retenue}"
        assert motif, f"{origine} refusee sans motif explicite"


def test_echelle_absente_reste_silencieuse():
    """Absence d'echelle et echelle refusee sont deux etats distincts.

    Un fichier sans resolution n'a rien declare : il n'y a pas de motif a rapporter.
    Un fichier qui declare une valeur non fiable doit, lui, produire un motif que
    l'operateur puisse lire.
    """
    retenue, motif = echelle_plausible(None)
    assert retenue is None
    assert motif is None


def test_bornes_coherentes():
    """Les bornes encadrent l'ensemble des objectifs utilises en pathologie."""
    assert MPP_MIN < 0.11, "un scanner x40 haute resolution doit passer"
    assert MPP_MAX > 1.0, "un objectif x10 doit passer"
    assert MPP_MIN < MPP_MAX


def test_refus_propage_jusqu_au_balayage():
    """Le balayage doit retomber au facteur minimal, sans annoncer de garantie."""
    from pathos.balayage import DIAMETRE_GARANTI_MM, FACTEUR_MIN, facteur_admissible

    facteur, diametre_px, phrase = facteur_admissible(None, 96, DIAMETRE_GARANTI_MM)
    assert facteur == FACTEUR_MIN
    assert diametre_px == 0.0
    assert 'inconnue' in phrase.lower()
    assert 'croise au moins une tuile' not in phrase, (
        "une garantie de couverture ne doit pas etre enoncee sans echelle")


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
