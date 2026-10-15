"""Verdict de lame H-optimus-0 + ABMIL : le produit rend ce que l'entrainement a mesure.

La valeur de reference vient de `test_probabilities.csv` du depot
hakim78/pathos-abmil-hoptimus0-112um, ecrit par le script d'entrainement sur Kaggle (GPU) :
test_070 (lame negative), pli 0, probabilite 2,030971e-05. Le produit, sur processeur, doit
la retrouver a 1e-4 pres en relatif ; un ecart plus grand voudrait dire que le reseau charge
n'est pas celui qui a ete evalue.

La configuration d'extraction du produit doit aussi avoir l'empreinte des representations
d'entrainement : sinon l'ABMIL recevrait des tuiles qu'il n'a jamais vues.

Ces tests lisent le checkpoint et les representations de test_070 dans le cache Hugging
Face ; absents, ils sont annonces comme sautes, jamais comptes comme reussis.
"""
import glob
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from pathos import configuration, lame_entiere

CACHE = os.path.expanduser('~/.cache/huggingface/hub')
REFERENCE_TEST_070 = 2.030971518252045e-05
# Moyenne des 5 plis du meme fichier : c'est le verdict par defaut du produit depuis le 14 oct. 2026.
REFERENCE_ENSEMBLE_TEST_070 = 2.8474493363705164e-05
ECHECS, SAUTES, CONSTATS = [], [], []


def constat(condition, libelle, detail=''):
    print(f"[{'OK' if condition else 'ECHEC'}] {libelle}" + (f" : {detail}" if detail else ''))
    CONSTATS.append(libelle)
    if not condition:
        ECHECS.append(libelle)


def representations_test_070():
    trouves = glob.glob(os.path.join(CACHE, 'datasets--hakim78--camelyon16-hoptimus0-112um',
                                     'snapshots', '*', 'features', 'test_070.pt'))
    return trouves[0] if trouves else None


def test_empreinte_configuration():
    constat(lame_entiere.EMPREINTE_CONFIG == lame_entiere.EMPREINTE_REFERENCE,
            "La configuration d'extraction du produit est celle de l'entraînement",
            lame_entiere.EMPREINTE_CONFIG)


def test_valeur_de_reference():
    chemin = representations_test_070()
    try:
        modele = lame_entiere.VerdictLame(lame_entiere.trouver_poids(telecharger=False), ensemble=False)
    except FileNotFoundError:
        modele = None
    if chemin is None or modele is None:
        SAUTES.append('valeur de référence test_070 (cache Hugging Face absent)')
        print('[SAUTE] valeur de référence test_070 : checkpoint ou représentations absents du cache')
        return
    features, coords, cote, empreinte = lame_entiere.charger_representations(chemin)
    resultat = modele.predire(features, empreinte=empreinte)
    ecart = abs(resultat['probabilite'] - REFERENCE_TEST_070) / REFERENCE_TEST_070
    constat(ecart < 1e-4, 'test_070 : probabilité identique à celle de Kaggle',
            f"{resultat['probabilite']:.6e} contre {REFERENCE_TEST_070:.6e}")
    constat(not resultat['positive'], 'test_070 est déclarée négative')
    decisives = modele.tuiles_decisives(resultat, 3, coords, cote)
    constat(all('x' in d and d['cote'] == cote for d in decisives),
            'Les tuiles décisives portent leurs coordonnées sur la lame')
    try:
        ensemble = lame_entiere.VerdictLame()
        p = ensemble.predire(features, empreinte=empreinte)['probabilite']
        constat(len(ensemble.reseaux) == 5 and abs(p - REFERENCE_ENSEMBLE_TEST_070) / REFERENCE_ENSEMBLE_TEST_070 < 1e-4,
                'test_070 : moyenne des 5 plis identique à celle de Kaggle', f"{p:.6e} contre {REFERENCE_ENSEMBLE_TEST_070:.6e}")
    except FileNotFoundError:
        SAUTES.append('ensemble des 5 plis (absent du cache)')
    try:
        modele.predire(features, empreinte='000000000000')
        constat(False, "Une empreinte d'extraction étrangère fait refuser le verdict")
    except ValueError:
        constat(True, "Une empreinte d'extraction étrangère fait refuser le verdict")


class LameFactice:
    """Interface OpenSlide minimale : un rectangle de tissu au centre d'un fond blanc."""

    def __init__(self, largeur=4000, hauteur=3000):
        self.dimensions = (largeur, hauteur)
        image = np.full((hauteur, largeur, 3), 245, dtype=np.uint8)
        image[1000:2000, 1000:3000] = (190, 110, 170)
        self.image = Image.fromarray(image)

    def get_thumbnail(self, taille):
        vignette = self.image.copy()
        vignette.thumbnail(taille)
        return vignette


def test_grille_tissu():
    coords, cote, _ = lame_entiere.grille_tissu(LameFactice(), mpp=0.25)
    constat(cote == 448, 'Un patch de 112 µm fait 448 px à 0,25 µm/px', str(cote))
    dedans = ((coords[:, 0] >= 1000 - cote) & (coords[:, 0] <= 3000)
              & (coords[:, 1] >= 1000 - cote) & (coords[:, 1] <= 2000)).all()
    constat(len(coords) > 0 and bool(dedans), 'La grille ne retient que le tissu', f'{len(coords)} patches')


def test_profil_sans_licence_uni():
    with tempfile.TemporaryDirectory() as dossier:
        profil = configuration.ProfilLaboratoire(os.path.join(dossier, 'profil.json'))
        profil.enregistrer({'moteurs': {'mode_lame_entiere': 'representations'}})
        constat(profil.donnees['moteurs']['mode_lame_entiere'] == 'representations',
                "La branche lame entière s'active sans licence à accepter")
        constat('licence_uni_acceptee' not in profil.donnees['moteurs'],
                'Le profil ne porte plus de licence UNI')


class ExtracteurFactice:
    """Remplace H-optimus-0 : ecrit un fichier de representations et annonce sa progression."""

    def extraire(self, chemin, progression=None):
        import time
        import torch
        for faites in (10, 20):
            if progression:
                progression(faites, 20)
            time.sleep(0.05)
        sortie = os.path.splitext(chemin)[0] + lame_entiere.SUFFIXES[0]
        resultat = {'features': torch.zeros(20, 1536), 'coords': torch.zeros(20, 2), 'config_hash': lame_entiere.EMPREINTE_CONFIG}
        torch.save(resultat, sortie)
        return sortie, resultat


def test_file_de_calcul():
    import time
    from pathos import file_calcul
    with tempfile.TemporaryDirectory() as dossier:
        lame = os.path.join(dossier, 'arrivee.svs')
        open(lame, 'wb').close()
        ancien = os.environ.get('PATHOS_CALCUL_CPU')
        os.environ['PATHOS_CALCUL_CPU'] = '1'
        try:
            file = file_calcul.FileCalcul(ExtracteurFactice())
            premier = file.demander(lame)
            constat(premier['etat'] in ('en_attente', 'en_cours'), 'Une lame sans représentations entre dans la file')
            for _ in range(100):
                if (file.etat(os.path.abspath(lame)) or {}).get('etat') == 'terminee':
                    break
                time.sleep(0.05)
            fin = file.etat(os.path.abspath(lame))
            constat(fin['etat'] == 'terminee' and fin['faites'] == 20, 'Le calcul se termine et compte ses tuiles', str(fin))
            constat(lame_entiere.chemin_representations(lame) is not None, 'Les représentations sont déposées à côté de la lame')
            constat(file.demander(lame) is None, 'Une lame déjà calculée ne repart pas en file')
            os.environ['PATHOS_CALCUL_CPU'] = '0'
            if not file_calcul.gpu_disponible():
                autre = os.path.join(dossier, 'autre.svs')
                open(autre, 'wb').close()
                constat(file.demander(autre)['etat'] == 'refuse', 'Sans GPU ni autorisation, le calcul est refusé et le dit')
        finally:
            if ancien is None:
                os.environ.pop('PATHOS_CALCUL_CPU', None)
            else:
                os.environ['PATHOS_CALCUL_CPU'] = ancien


if __name__ == '__main__':
    test_empreinte_configuration()
    test_valeur_de_reference()
    test_grille_tissu()
    test_profil_sans_licence_uni()
    test_file_de_calcul()
    print(f"\n{len(CONSTATS) - len(ECHECS)}/{len(CONSTATS)} tests passes"
          + (f", {len(SAUTES)} saute(s)" if SAUTES else ''))
    sys.exit(1 if ECHECS else 0)
