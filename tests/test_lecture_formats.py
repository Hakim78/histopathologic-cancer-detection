"""Lecture des formats de scanner : une lame publique par fabricant, et le DICOM.

Les lecteurs d'OpenSlide sont issus de retro-ingenierie et ne sont garantis par aucun
fabricant. Ces tests ne prouvent pas qu'une lame d'un laboratoire sera bien lue : ils
prouvent que les lames PUBLIQUES de reference de chaque format s'ouvrent, portent une
echelle plausible, se lisent au grossissement d'entrainement et produisent une vignette.

Les fichiers viennent d'openslide-testdata (openslide.cs.cmu.edu), sous licence CC0 ou
« distributable ». Ils sont telecharges dans `lames_fabricants/` (hors depot) ; un
fichier absent est signale et saute, jamais compte comme un succes.

Lancer :  py -3.12 tests/test_lecture_formats.py
"""
import os
import shutil
import sys
import tempfile
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathos import cas, lame, surveillance
from pathos.tuilage import facteur_lecture

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOSSIER = os.path.join(RACINE, 'lames_fabricants')

# (fabricant, format attendu par OpenSlide, chemin relatif dans lames_fabricants)
LAMES = [
    ('Aperio (Leica)', 'aperio', 'CMU-1-Small-Region.svs'),
    ('Hamamatsu NanoZoomer', 'hamamatsu', 'CMU-1.ndpi'),
    ('Roche Ventana DP 200, jonction LEFT', 'ventana', 'Ventana-1.bif'),
    ('Roche Ventana, jonction RIGHT', 'ventana', 'OS-2.bif'),
    ('Philips (export TIFF)', 'philips', 'Philips-4.tiff'),
    ('3DHISTECH MIRAX, sauvegarde au 1/16', 'mirax', 'CMU-1-Saved-1_16.mrxs'),
    ('3DHISTECH MIRAX, pleine résolution', 'mirax', 'CMU-1.mrxs'),
    ('DICOM WSI (JPEG 2000)', 'dicom', 'JP2K-33003-1'),
    ('DICOM WSI (converti par wsidicomizer)', 'dicom', 'lame_native_dicom'),
]

# Refus d'echelle attendus : le fichier s'ouvre, mais son echelle declaree est hors des
# bornes de plausibilite du logiciel, et ce refus est le comportement voulu.
ECHELLES_REFUSEES_ATTENDUES = {
    # Sauvegarde rapide au 1/16 de CMU-1.mrxs (description du depot) : 3,717 µm/px
    # declares, au-dessus de la borne de 2 µm/px. Le lecteur MIRAX est bien exerce
    # (index .mrxs, dossier compagnon, Slidedat.ini, Data*.dat) ; seule l'echelle est
    # refusee, et la lecture retombe au niveau 0 en le disant.
    'CMU-1-Saved-1_16.mrxs': 'sauvegarde au 1/16, échelle déclarée 3,717 µm/px',
}

# Echecs de lecture connus et documentes : ils sont attendus, affiches, et ne font pas
# echouer le test. Ils disparaissent de cette liste le jour ou le lecteur les corrige.
ECHECS_CONNUS = {
    'Ventana-1.bif': ("OpenSlide 4.0.1 ne lit que les jonctions RIGHT et UP des BIF "
                      "(openslide-vendor-ventana.c) ; les directions LEFT et DOWN sont "
                      "refusees : issues openslide/openslide #234 (2018, ouverte) et "
                      "#759, PR #760 (juin 2026, ouverte). Lame DP 200 vérifiée par "
                      "sha256, donc intacte."),
}


# Tailles publiees par le serveur (en-tete Content-Length, relevees le 15 septembre
# 2026). Un fichier d'une autre taille est un telechargement en cours ou tronque : il
# est saute, jamais ouvert, car OpenSlide sur un fichier tronque echoue ou ment.
TAILLES = {
    'CMU-1-Small-Region.svs': 1_938_955,
    'CMU-1.ndpi': 198_030_965,
    'Ventana-1.bif': 227_377_284,
    'Philips-4.tiff': 290_991_342,
    'CMU-1-Saved-1_16.zip': 3_754_715,
    'JP2K-33003-1.zip': 65_454_010,
    'OS-2.bif': 2_717_833_684,
    'CMU-1.zip': 565_106_593,
}


def _complet(relatif):
    chemin = os.path.join(DOSSIER, relatif)
    if not os.path.exists(chemin):
        return False
    attendu = TAILLES.get(relatif)
    return attendu is None or os.path.getsize(chemin) == attendu


def _decompresser_si_besoin():
    """Les archives MIRAX et DICOM se decompressent une fois, a cote d'elles."""
    for archive in ('CMU-1-Saved-1_16.zip', 'JP2K-33003-1.zip', 'CMU-1.zip'):
        chemin = os.path.join(DOSSIER, archive)
        if not _complet(archive):
            continue
        base = os.path.splitext(archive)[0]
        deja = (os.path.exists(os.path.join(DOSSIER, base + '.mrxs'))
                or os.path.isdir(os.path.join(DOSSIER, base)))
        if deja:
            continue
        with zipfile.ZipFile(chemin) as zf:
            noms = zf.namelist()
            # Une archive DICOM sans dossier racine se decompresse dans un dossier
            # a son nom : une serie est un dossier.
            racine = os.path.join(DOSSIER, base) if all('/' not in n for n in noms) else DOSSIER
            zf.extractall(racine)


def test_dicom_serie_est_une_lame_nommee_par_son_dossier():
    chemin = os.path.join(DOSSIER, 'lame_native_dicom')
    if not os.path.isdir(chemin):
        print('    (saute : lame_native_dicom absente)')
        return
    assert lame.fichiers_dicom(chemin), "le dossier doit contenir des .dcm"
    assert lame.est_lame(chemin)
    assert not cas._est_cas(chemin), "une serie DICOM n'est pas un cas"
    source = lame.ouvrir(chemin)
    assert type(source).__name__ == 'LameNative'
    assert source.nom == 'lame_native_dicom', source.nom
    assert source.format_detecte == 'dicom', source.format_detecte
    assert source.microns_par_pixel is not None and source.echelle_refusee is None
    region = source.region(0, 0, 96, 96)
    assert region.shape == (96, 96, 3)
    source.fermer()


def test_decouverte_distingue_serie_dicom_tuiles_et_compagnon_mirax():
    with tempfile.TemporaryDirectory() as temporaire:
        # Une serie DICOM factice (fichiers vides suffisent a la decouverte).
        os.makedirs(os.path.join(temporaire, 'serie_dicom'))
        for i in range(3):
            open(os.path.join(temporaire, 'serie_dicom', f'{i}.dcm'), 'wb').close()
        # Un fichier MIRAX et son dossier compagnon.
        open(os.path.join(temporaire, 'lame.mrxs'), 'wb').close()
        os.makedirs(os.path.join(temporaire, 'lame'))
        open(os.path.join(temporaire, 'lame', 'Slidedat.ini'), 'wb').close()
        # Un cas structure avec une serie DICOM dedans.
        os.makedirs(os.path.join(temporaire, 'BR26-0001', 'P1_HE'))
        open(os.path.join(temporaire, 'BR26-0001', 'P1_HE', 'a.dcm'), 'wb').close()

        identifiants = {c.identifiant: c for c in cas.recenser(temporaire)}
        assert 'serie_dicom' in identifiants, identifiants.keys()
        assert identifiants['serie_dicom'].nombre_lames == 1
        assert 'lame.mrxs' in identifiants
        assert 'lame' not in identifiants, "le dossier compagnon MIRAX n'est pas une lame"
        assert 'BR26-0001' in identifiants
        fichiers = [l['fichier'] for p in identifiants['BR26-0001'].prelevements
                    for l in p['lames']]
        assert fichiers == ['P1_HE'], fichiers


def test_lecteur_isyntax_declare():
    """Le lecteur Philips iSyntax est optionnel : present ou absent, le logiciel le dit."""
    if lame.ISYNTAX_DISPONIBLE:
        print('    pyisyntax present : les .isyntax s\'ouvrent sans SDK Philips')
    else:
        print('    pyisyntax absent : les .isyntax passent par une conversion DICOM')
    assert '.isyntax' in lame.EXTENSIONS_ISYNTAX


def test_lames_publiques_par_fabricant():
    _decompresser_si_besoin()
    lignes = []
    manquantes = []
    echecs = []
    for fabricant, format_attendu, relatif in LAMES:
        chemin = os.path.join(DOSSIER, relatif)
        if not _complet(relatif):
            manquantes.append((fabricant, relatif))
            continue
        debut = time.perf_counter()
        try:
            source = lame.ouvrir(chemin)
        except lame.SourceIntrouvable as erreur:
            # Un lecteur qui refuse un fichier intact est un constat, pas un plantage.
            echecs.append((fabricant, relatif, str(erreur).split('. ')[0],
                           ECHECS_CONNUS.get(relatif)))
            continue
        ouverture_ms = (time.perf_counter() - debut) * 1000
        assert source.format_detecte == format_attendu, \
            f"{relatif} : format {source.format_detecte}, attendu {format_attendu}"
        assert source.largeur > 0 and source.hauteur > 0
        if relatif in ECHELLES_REFUSEES_ATTENDUES:
            assert source.echelle_refusee, \
                f"{relatif} : refus d'échelle attendu ({ECHELLES_REFUSEES_ATTENDUES[relatif]})"
            assert source.microns_par_pixel is None
        else:
            assert source.echelle_refusee is None, f"{relatif} : {source.echelle_refusee}"
        facteur, motif = facteur_lecture(source)
        assert facteur in (1, 2, 4), f"{relatif} : facteur {facteur}"
        if relatif in ECHELLES_REFUSEES_ATTENDUES:
            assert facteur == 1 and motif and 'niveau 0' in motif, (facteur, motif)
        x = max(0, source.largeur // 2 - 48 * facteur)
        y = max(0, source.hauteur // 2 - 48 * facteur)
        debut = time.perf_counter()
        region = source.region(x, y, 96 * facteur, 96 * facteur)
        lecture_ms = (time.perf_counter() - debut) * 1000
        assert region.shape == (96 * facteur, 96 * facteur, 3), region.shape
        vignette = source.vignette(256)
        assert max(vignette.shape[:2]) <= 256
        lignes.append((fabricant, source.format_detecte, source.largeur, source.hauteur,
                       source.niveaux, source.microns_par_pixel, facteur,
                       ouverture_ms, lecture_ms, bool(source.images_associees())))
        source.fermer()

    print('    fabricant · format · taille · niveaux · µm/px · facteur · ouverture · '
          'lecture 1 tuile · images associées')
    for l in lignes:
        mpp = f"{l[5]:.3f}".replace('.', ',') if l[5] else 'refusée ou absente'
        print(f"    {l[0]} · {l[1]} · {l[2]}x{l[3]} · {l[4]} · {mpp} · x{l[6]} · "
              f"{l[7]:.0f} ms · {l[8]:.0f} ms · {'oui' if l[9] else 'non'}")
    for fabricant, relatif in manquantes:
        print(f"    (saute : {fabricant}, {relatif} absent ou incomplet)")
    for fabricant, relatif, motif, connu in echecs:
        print(f"    {'ECHEC CONNU' if connu else 'ECHEC'} : {fabricant}, {relatif} : {motif}")
        if connu:
            print(f"      {connu}")
    assert lignes, "aucune lame de fabricant disponible : rien n'a ete verifie"
    inattendus = [e for e in echecs if not e[3]]
    assert not inattendus, "lecture refusee : " + ' ; '.join(
        f"{f} ({r}) : {m}" for f, r, m, _ in inattendus)


def test_surveillance_signale_une_lame_prete_apres_stabilite():
    petite = os.path.join(DOSSIER, 'CMU-1-Small-Region.svs')
    with tempfile.TemporaryDirectory() as temporaire:
        # Une lame deja presente au demarrage n'est pas une arrivee.
        open(os.path.join(temporaire, 'ancienne.svs'), 'wb').close()
        veille = surveillance.Surveillance(temporaire, delai_stabilite=1.0).demarrer()
        try:
            assert veille.active, veille.erreur
            assert veille.etat()['lames_connues_au_demarrage'] == 1
            assert veille.etat()['arrivees'] == []

            cible = os.path.join(temporaire, 'nouvelle.svs')
            if os.path.exists(petite):
                shutil.copy(petite, cible)
            else:
                with open(cible, 'wb') as flux:
                    flux.write(b'\0' * 4096)
            if veille.mecanisme == 'balayage':
                veille.balayer()
            time.sleep(0.3)
            etat = veille.etat()
            assert [a['lame'] for a in etat['arrivees']] == ['nouvelle.svs'], etat
            assert etat['en_cours_ecriture'] == 1 and etat['pretes'] == 0

            time.sleep(1.2)
            etat = veille.etat()
            assert etat['pretes'] == 1 and etat['arrivees'][0]['prete'], etat

            # Un fichier .dcm est rattache a sa serie, jamais compte seul.
            os.makedirs(os.path.join(temporaire, 'serie'))
            open(os.path.join(temporaire, 'serie', '1.dcm'), 'wb').close()
            open(os.path.join(temporaire, 'serie', '2.dcm'), 'wb').close()
            if veille.mecanisme == 'balayage':
                veille.balayer()
            time.sleep(0.3)
            noms = [a['lame'] for a in veille.etat()['arrivees']]
            assert noms == ['nouvelle.svs', 'serie'], noms
        finally:
            veille.arreter()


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
