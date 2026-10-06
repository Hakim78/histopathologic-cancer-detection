"""
Le CAS comme unite de travail, et non la lame.

Pourquoi ce module existe
-------------------------
Un pathologiste ne travaille pas lame par lame. Il travaille par patiente : une piece
operatoire donne plusieurs PRELEVEMENTS, chaque prelevement donne plusieurs LAMES, et
c'est l'ensemble qui produit un seul compte rendu et un seul stade pN.

Jusqu'ici Pathos Pro presentait une liste plate de lames. C'est une vue d'ingenieur,
pas de praticien : elle empeche de repondre a la seule question qui compte, « que
conclut-on pour cette patiente ».

Le cas observe chez Paige comptait 4 prelevements et 14 lames : un H&E par prelevement
et quatre immunomarquages (HER2, ER, PR, Ki67). Sans hierarchie, ces 14 lames sont
illisibles.

Organisation attendue sur disque
--------------------------------
Un dossier par cas. Chaque lame nommee `P<numero>_<coloration>.<extension>` :

    lames_demo/
      BR24-0001/
        P1_HE.tif
        P2_HE.tif
        P2_IHC_ER.tif
        P2_IHC_HER2.tif
      lame_isolee.tif          <- une lame seule reste un cas d'une lame

Un fichier `cas.json` facultatif dans le dossier complete les metadonnees. Il ne
contient JAMAIS de donnee identifiante : l'identifiant de cas est celui que le
laboratoire a deja anonymise en amont.
"""
import json
import os
import re

from pathos import lame

# `P2_IHC_ER.tif` -> prelevement 2, coloration IHC_ER.
# Le prefixe est optionnel : une lame sans numero est rattachee au prelevement 1.
MOTIF_LAME = re.compile(r'^P(\d+)[_-](.+)$', re.IGNORECASE)

# Colorations reconnues, pour affichage et tri. H&E d'abord : c'est la lame de
# reference, celle sur laquelle porte le diagnostic morphologique.
ORDRE_COLORATIONS = ['HE', 'H&E', 'HES', 'IHC_HER2', 'IHC_ER', 'IHC_PR', 'IHC_KI67']

LIBELLES = {
    'HE': 'H&E', 'H&E': 'H&E', 'HES': 'HES',
    'IHC_HER2': 'HER2', 'IHC_ER': 'ER', 'IHC_PR': 'PR', 'IHC_KI67': 'Ki67',
}

# Ce que chaque immunomarquage renseigne. Affiche en infobulle : un outil qui montre
# « IHC_KI67 » sans dire ce que c'est suppose que l'utilisateur le sait deja.
SIGNIFICATIONS = {
    'IHC_ER': "Recepteurs aux oestrogenes. Positif : hormonotherapie efficace.",
    'IHC_PR': "Recepteurs a la progesterone. Affine le pronostic hormonal.",
    'IHC_HER2': "Proteine HER2. Amplifiee : therapie ciblee indiquee.",
    'IHC_KI67': "Index de proliferation. Eleve : tumeur a division rapide.",
}


def _decomposer(nom_fichier):
    """Retourne (numero de prelevement, coloration) depuis un nom de fichier."""
    base = os.path.splitext(nom_fichier)[0]
    correspondance = MOTIF_LAME.match(base)
    if correspondance:
        return int(correspondance.group(1)), correspondance.group(2).upper()
    return 1, base.upper()


def _rang_coloration(coloration):
    """H&E en premier, puis les immunomarquages dans un ordre stable."""
    normalisee = coloration.upper()
    return (ORDRE_COLORATIONS.index(normalisee)
            if normalisee in ORDRE_COLORATIONS else len(ORDRE_COLORATIONS))


class Cas:
    """Un cas : des prelevements, chacun portant des lames."""

    def __init__(self, chemin):
        self.chemin = os.path.abspath(chemin)
        self.identifiant = os.path.basename(os.path.normpath(chemin))
        self.metadonnees = self._lire_metadonnees()
        self.prelevements = self._recenser()

    def _lire_metadonnees(self):
        fichier = os.path.join(self.chemin, 'cas.json')
        if not os.path.exists(fichier):
            return {}
        with open(fichier, encoding='utf-8') as flux:
            return json.load(flux)

    def _recenser(self):
        """Groupe les fichiers de lame par prelevement, colorations triees."""
        entrees = {}
        for nom in sorted(os.listdir(self.chemin)):
            chemin = os.path.join(self.chemin, nom)
            est_lame = ((os.path.isdir(chemin) and not lame.est_dossier_compagnon(chemin))
                        or lame.est_fichier_lame(nom))
            if not est_lame or nom == 'cas.json':
                continue
            numero, coloration = _decomposer(nom)
            entrees.setdefault(numero, []).append({
                'fichier': nom,
                'coloration': coloration,
                'libelle': LIBELLES.get(coloration, coloration),
                'signification': SIGNIFICATIONS.get(coloration),
                'analysee': False,
            })

        prelevements = []
        for numero in sorted(entrees):
            lames = sorted(entrees[numero],
                           key=lambda l: (_rang_coloration(l['coloration']),
                                          l['fichier']))
            prelevements.append({
                'numero': numero,
                'nature': self.metadonnees.get('prelevements', {})
                                          .get(str(numero), {}).get('nature', 'non renseigne'),
                'lames': lames,
            })
        return prelevements

    @property
    def nombre_lames(self):
        return sum(len(p['lames']) for p in self.prelevements)

    def resume(self):
        """Vue destinee a la liste de travail.

        `lames` s'affiche en fraction, comme chez Paige : numerisees sur attendues.
        Une lame manquante se voit alors immediatement, sans avoir a ouvrir le cas.
        """
        attendues = self.metadonnees.get('lames_attendues', self.nombre_lames)
        return {
            'identifiant': self.identifiant,
            'chemin': self.chemin,
            'accession': self.metadonnees.get('accession', self.identifiant),
            'tissu': self.metadonnees.get('tissu', 'non renseigne'),
            'prelevement': self.metadonnees.get('prelevement', 'non renseigne'),
            'prelevements': len(self.prelevements),
            'lames': self.nombre_lames,
            'lames_attendues': attendues,
            'complet': self.nombre_lames >= attendues,
            'colorations': sorted({l['libelle'] for p in self.prelevements
                                   for l in p['lames']}),
        }

    def detail(self):
        infos = self.resume()
        infos['arborescence'] = self.prelevements
        return infos

    def chemin_lame(self, fichier):
        return os.path.join(self.chemin, fichier)


def _est_cas(chemin):
    """Un dossier est un cas s'il contient au moins une lame ou un cas.json.

    Un dossier de TUILES n'est pas un cas : il ne contient que des images plates,
    sans extension de lame. La distinction evite de traiter chaque dossier de
    demonstration comme un cas a plusieurs prelevements.
    """
    if os.path.exists(os.path.join(chemin, 'cas.json')):
        return True
    # Une serie DICOM est UNE lame : ses fichiers .dcm ne sont pas des prelevements.
    if lame.fichiers_dicom(chemin):
        return False
    for nom in os.listdir(chemin):
        if lame.est_lame(os.path.join(chemin, nom)):
            return True
    return False


def recenser(dossier):
    """Recense les cas d'un dossier de travail.

    Trois formes cohabitent, volontairement : un dossier peut etre un cas structure,
    un dossier de tuiles, ou un fichier de lame isole. Imposer une seule forme
    exclurait les laboratoires qui n'ont pas encore de nommage discipline.
    """
    if not dossier or not os.path.isdir(dossier):
        return []

    cas = []
    for nom in sorted(os.listdir(dossier)):
        chemin = os.path.join(dossier, nom)

        if os.path.isdir(chemin) and _est_cas(chemin):
            cas.append(Cas(chemin))
            continue

        # Une lame isolee, une serie DICOM ou un dossier de tuiles : un cas d'un
        # prelevement, une lame.
        if lame.est_dossier_compagnon(chemin):
            continue
        if os.path.isdir(chemin) or lame.est_fichier_lame(nom):
            numero, coloration = _decomposer(nom)
            factice = Cas.__new__(Cas)
            factice.chemin = os.path.abspath(dossier)
            factice.identifiant = nom
            factice.metadonnees = {}
            factice.prelevements = [{
                'numero': 1, 'nature': 'non renseigne',
                'lames': [{'fichier': nom, 'coloration': coloration,
                           'libelle': LIBELLES.get(coloration, 'lame'),
                           'signification': None, 'analysee': False}],
            }]
            cas.append(factice)
    return cas
