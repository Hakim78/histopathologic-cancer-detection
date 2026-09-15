"""Robustesse du cycle de vie d'une lame : memoire bornee, sources evincees, registres
ecrits en entier ou pas du tout, lames absentes conservees, parcours refuse hors poste.

Lancer :  py -3.12 tests/test_robustesse.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from fastapi import HTTPException

from pathos import lame
from pathos import serveur

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SourceMotif(lame.SourceLame):
    """Grande lame virtuelle jamais materialisee : chaque region est calculee."""

    def __init__(self, cote):
        self.chemin = self.nom = 'motif'
        self.largeur = self.hauteur = cote
        self.niveaux = 1
        self.microns_par_pixel = None
        self.grossissement = None

    def region(self, x, y, largeur, hauteur, niveau=0):
        xs = np.arange(int(x), int(x) + int(largeur))
        ys = np.arange(int(y), int(y) + int(hauteur))
        rouge = np.clip(xs * 255 // max(1, self.largeur - 1), 0, 255).astype(np.uint8)
        vert = np.clip(ys * 255 // max(1, self.hauteur - 1), 0, 255).astype(np.uint8)
        tableau = np.empty((len(ys), len(xs), 3), np.uint8)
        tableau[:, :, 0] = rouge[None, :]
        tableau[:, :, 1] = vert[:, None]
        tableau[:, :, 2] = 128
        return tableau


def test_lecture_par_bandes_borne_la_memoire_et_garde_le_motif():
    source = SourceMotif(6000)
    source.budget_pixels = 1_500_000            # 250 lignes par bande sur 6 000
    reduite = source.region_reduite(0, 0, 6000, 6000, 600)
    assert reduite.shape == (600, 600, 3), reduite.shape
    # Le gradient rouge suit x, le vert suit y : les coins ne mentent pas.
    assert reduite[0, 0, 0] < 10 and reduite[0, -1, 0] > 245, reduite[0, [0, -1], 0]
    assert reduite[0, 0, 1] < 10 and reduite[-1, 0, 1] > 245, reduite[[0, -1], 0, 1]
    # Meme resultat, a l'arrondi pres, que la lecture d'un bloc.
    source.budget_pixels = None
    directe = source.region_reduite(0, 0, 6000, 6000, 600)
    ecart = np.abs(reduite.astype(int) - directe.astype(int)).mean()
    assert ecart < 1.5, ecart


def test_lame_native_lue_par_bandes_donne_la_meme_image():
    chemin = os.path.join(RACINE, 'lames_fabricants', 'CMU-1.ndpi')
    if not os.path.exists(chemin) or os.path.getsize(chemin) != 198_030_965:
        print('    (saute : CMU-1.ndpi absente)')
        return
    source = lame.ouvrir(chemin)
    try:
        normale = source.region_reduite(0, 0, source.largeur, source.hauteur, 1024)
        source.budget_pixels = 400_000          # force une dizaine de bandes
        par_bandes = source.region_reduite(0, 0, source.largeur, source.hauteur, 1024)
    finally:
        source.fermer()
    assert normale.shape == par_bandes.shape, (normale.shape, par_bandes.shape)
    ecart = np.abs(normale.astype(int) - par_bandes.astype(int)).mean()
    assert ecart < 3, ecart


def test_region_au_1_1_trop_grande_est_refusee():
    serveur.etat['dossier_lames'] = os.path.join(RACINE, 'lames_demo')
    serveur.etat['sources'].clear()
    serveur.etat['acces'].clear()
    source = SourceMotif(20000)
    serveur.etat['sources']['motif'] = source
    serveur.etat['acces']['motif'] = 0
    try:
        serveur.servir_region('motif', 0, 0, 20000, 20000, sortie=0)
        raise AssertionError('une lecture de 400 Mpx au 1:1 devrait etre refusee')
    except HTTPException as erreur:
        assert erreur.status_code == 400, erreur.status_code
    reponse = serveur.servir_region('motif', 0, 0, 20000, 20000, sortie=100000)
    assert reponse.media_type == 'image/png'   # sortie plafonnee a 4 096
    serveur.etat['sources'].clear()


def test_sources_evincees_au_dela_du_plafond_sauf_la_lame_analysee():
    ancien = serveur.MAX_SOURCES_OUVERTES
    serveur.MAX_SOURCES_OUVERTES = 2
    serveur.etat['dossier_lames'] = os.path.join(RACINE, 'lames_demo')
    serveur.etat['sources'].clear()
    serveur.etat['acces'].clear()
    serveur.etat['progression'] = {'lame': 'lame_A_ganglion'}
    try:
        serveur._source('lame_A_ganglion')
        serveur._source('lame_B_ganglion')
        serveur.etat['acces']['lame_A_ganglion'] = 0    # vieille, mais protegee
        serveur.etat['acces']['lame_B_ganglion'] = 0
        with serveur.etat['verrou']:                     # une analyse tient le verrou
            serveur._source('lame_native.tif')
        ouvertes = set(serveur.etat['sources'])
        assert len(ouvertes) == 2, ouvertes
        assert 'lame_A_ganglion' in ouvertes, "la lame analysee ne doit pas etre fermee"
        assert 'lame_B_ganglion' not in ouvertes, "la moins recente non protegee part"
    finally:
        serveur.MAX_SOURCES_OUVERTES = ancien
        serveur.etat['progression'] = None
        for nom in list(serveur.etat['sources']):
            serveur._fermer_source(nom)


def test_registre_ecrit_en_entier_ou_pas_du_tout():
    with tempfile.TemporaryDirectory() as temporaire:
        chemin = os.path.join(temporaire, 'registre.json')
        serveur._ecrire_json_atomique(chemin, [{'nom': 'a', 'chemin': 'x'}])
        assert json.load(open(chemin, encoding='utf-8')) == [{'nom': 'a', 'chemin': 'x'}]
        assert not [f for f in os.listdir(temporaire) if f.endswith('.tmp')]


def test_lame_ouverte_absente_reste_en_liste_marquee():
    ancien = serveur.CHEMIN_OUVERTES
    with tempfile.TemporaryDirectory() as temporaire:
        serveur.CHEMIN_OUVERTES = os.path.join(temporaire, 'lames_ouvertes.json')
        try:
            serveur._ecrire_json_atomique(serveur.CHEMIN_OUVERTES, [
                {'nom': 'cle.svs', 'chemin': r'E:\cle\cle.svs', 'ouverte_le': '2026-09-15'},
                {'nom': 'cassee'},                           # entree corrompue : ignoree
            ])
            ouvertes = serveur._charger_ouvertes()
            assert list(ouvertes) == ['cle.svs'], list(ouvertes)
            cas = serveur._cas_ouverte('cle.svs', ouvertes['cle.svs'])
            assert cas['disponible'] is False and cas['identifiant'] == 'ouvertes/cle.svs'
            serveur.etat['ouvertes'] = ouvertes
            try:
                serveur._source('ouvertes/cle.svs')
                raise AssertionError('un fichier absent doit donner 404')
            except HTTPException as erreur:
                assert erreur.status_code == 404 and 'branch' in erreur.detail, erreur.detail
        finally:
            serveur.CHEMIN_OUVERTES = ancien
            serveur.etat['ouvertes'] = {}


def test_parcours_des_disques_refuse_hors_poste_local():
    serveur.etat['hote'] = '0.0.0.0'
    try:
        serveur.parcourir('')
        raise AssertionError('le parcours devrait etre refuse sur le reseau')
    except HTTPException as erreur:
        assert erreur.status_code == 403
    finally:
        serveur.etat['hote'] = '127.0.0.1'
    assert serveur.parcourir('')['entrees'], "sur le poste, les disques sont listes"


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
