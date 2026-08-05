"""
Lecture de lame : formats natifs de scanner, avec repli sur un dossier de tuiles.

Repond a l'engagement 1 de la section 3.3.1 du memoire : « lire directement les formats
natifs produits par les scanners [...] afin de s'integrer en amont du flux de travail du
laboratoire plutot que d'exiger une preparation prealable par un tiers ».

Le repli sur dossier de tuiles n'est pas une facilite de developpement : la section 3.2.1
etablit que 46 % des structures francaises possedent un scanner mais 5 % seulement un
systeme complet en routine numerique. Un outil qui exigerait une lame native exclurait
la majorite des laboratoires.

Les deux sources exposent la meme interface, de sorte que le reste du logiciel ignore
laquelle il manipule.
"""
import glob
import os

import numpy as np
from PIL import Image

try:
    import openslide
    OPENSLIDE_DISPONIBLE = True
except Exception:                                   # pragma: no cover
    OPENSLIDE_DISPONIBLE = False

EXTENSIONS_LAME = ('.svs', '.tif', '.tiff', '.ndpi', '.mrxs', '.scn', '.vms', '.bif')
EXTENSIONS_TUILE = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')

# Metadonnees potentiellement identifiantes. La section 3.1.1 du memoire distingue
# pseudonymisation et anonymisation : une lame porte le nom du patient, la date d'examen,
# parfois des annotations manuscrites. Ces champs sont releves pour que l'operateur sache
# ce qu'il manipule, jamais recopies dans un export.
CHAMPS_SENSIBLES = ('aperio.Filename', 'aperio.Title', 'aperio.Date', 'aperio.Time',
                    'aperio.User', 'openslide.comment', 'tiff.ImageDescription',
                    'hamamatsu.Created', 'philips.DICOM_ACQUISITION_DATETIME')


class SourceIntrouvable(FileNotFoundError):
    """Le chemin fourni n'est ni une lame lisible ni un dossier de tuiles."""


class SourceLame:
    """Interface commune aux deux sources.

    Attributs garantis : `chemin`, `nom`, `largeur`, `hauteur`, `niveaux`,
    `microns_par_pixel` (None si inconnu), `grossissement` (None si inconnu).
    """

    def region(self, x, y, largeur, hauteur, niveau=0):
        raise NotImplementedError

    def vignette(self, cote_max=2048):
        raise NotImplementedError

    def fermer(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.fermer()

    def metadonnees_sensibles(self):
        """Champs potentiellement identifiants presents dans le fichier."""
        return {}

    def images_associees(self):
        """Images secondaires du fichier : etiquette, vue macro. Vide par defaut."""
        return []

    def image_associee(self, nom):
        return None

    def resume(self):
        return {
            'nom': self.nom,
            'chemin': self.chemin,
            'largeur': self.largeur,
            'hauteur': self.hauteur,
            'niveaux': self.niveaux,
            'microns_par_pixel': self.microns_par_pixel,
            'grossissement': self.grossissement,
            'type': type(self).__name__,
        }


class LameNative(SourceLame):
    """Lame de scanner ouverte par OpenSlide."""

    def __init__(self, chemin):
        if not OPENSLIDE_DISPONIBLE:
            raise SourceIntrouvable(
                "OpenSlide absent : impossible d'ouvrir une lame native. "
                "Installer avec : pip install openslide-bin openslide-python"
            )
        self.chemin = os.path.abspath(chemin)
        self.nom = os.path.splitext(os.path.basename(chemin))[0]
        try:
            self._lame = openslide.OpenSlide(self.chemin)
        except openslide.OpenSlideError as erreur:
            # Un TIFF non tuile, un fichier tronque ou un format de scanner non
            # supporte doivent produire un message exploitable, pas une erreur 500.
            # C'est frequent : la litterature donne 20 % d'echec de numerisation en
            # debut de deploiement.
            raise SourceIntrouvable(
                f"OpenSlide ne sait pas ouvrir {os.path.basename(chemin)} : {erreur}. "
                "Le fichier n'est peut-etre pas une lame tuilee, ou il est incomplet. "
                "Un rescan est a demander."
            ) from erreur
        self.largeur, self.hauteur = self._lame.dimensions
        self.niveaux = self._lame.level_count

        proprietes = self._lame.properties
        mpp = proprietes.get(openslide.PROPERTY_NAME_MPP_X)
        self.microns_par_pixel = float(mpp) if mpp else None
        grossissement = proprietes.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
        self.grossissement = float(grossissement) if grossissement else None

    def region(self, x, y, largeur, hauteur, niveau=0):
        vue = self._lame.read_region((int(x), int(y)), int(niveau),
                                     (int(largeur), int(hauteur)))
        return np.array(vue.convert('RGB'))

    def vignette(self, cote_max=2048):
        ratio = min(cote_max / self.largeur, cote_max / self.hauteur, 1.0)
        taille = (max(1, int(self.largeur * ratio)), max(1, int(self.hauteur * ratio)))
        return np.array(self._lame.get_thumbnail(taille).convert('RGB'))

    def metadonnees_sensibles(self):
        proprietes = self._lame.properties
        return {c: proprietes[c] for c in CHAMPS_SENSIBLES if c in proprietes}

    def images_associees(self):
        """Noms des images secondaires portees par le fichier de scanner.

        Un fichier de lame ne contient pas que le tissu : il embarque aussi la photo
        de l'ETIQUETTE physique et une vue MACRO de la lame entiere. Les visionneuses
        professionnelles les affichent, et pour une bonne raison — l'etiquette est ce
        qui rattache l'image a la lame de verre restee au laboratoire, seule piece
        legalement primaire dans beaucoup de juridictions.

        C'est aussi la ou se cachent les mentions manuscrites identifiantes que la
        section 3.1.1 du memoire signale comme un risque de reidentification.
        """
        return sorted(self._lame.associated_images.keys())

    def image_associee(self, nom):
        """Retourne une image secondaire en tableau RGB, ou None si absente."""
        image = self._lame.associated_images.get(nom)
        return np.array(image.convert('RGB')) if image is not None else None

    def fermer(self):
        self._lame.close()


class DossierTuiles(SourceLame):
    """Dossier d'images pre-decoupees, presente comme une lame virtuelle.

    Les tuiles sont disposees sur une grille carree, dans l'ordre du tri de leurs noms.
    Cette grille est une COMMODITE de presentation : elle ne restitue pas la topographie
    reelle de la lame. Toute carte de chaleur produite sur cette base decrit l'ordre du
    dossier, pas la lame. Le logiciel doit le dire a l'ecran.
    """

    def __init__(self, chemin, cote_tuile=None):
        self.chemin = os.path.abspath(chemin)
        self.nom = os.path.basename(os.path.normpath(chemin))

        self.fichiers = sorted(
            f for f in glob.glob(os.path.join(chemin, '*'))
            if f.lower().endswith(EXTENSIONS_TUILE)
        )
        if not self.fichiers:
            raise SourceIntrouvable(f"Aucune image dans {chemin}")

        with Image.open(self.fichiers[0]) as premiere:
            self.cote_tuile = cote_tuile or premiere.size[0]

        self.colonnes = int(np.ceil(np.sqrt(len(self.fichiers))))
        self.lignes = int(np.ceil(len(self.fichiers) / self.colonnes))
        self.largeur = self.colonnes * self.cote_tuile
        self.hauteur = self.lignes * self.cote_tuile
        self.niveaux = 1
        self.microns_par_pixel = None       # inconnu : aucune echelle physique
        self.grossissement = None
        self.topographie_reelle = False     # a rappeler dans l'interface

    def _tuile(self, indice):
        if not 0 <= indice < len(self.fichiers):
            return np.full((self.cote_tuile, self.cote_tuile, 3), 255, np.uint8)
        with Image.open(self.fichiers[indice]) as image:
            tableau = np.array(image.convert('RGB'))
        if tableau.shape[0] != self.cote_tuile:
            tableau = np.array(Image.fromarray(tableau)
                               .resize((self.cote_tuile, self.cote_tuile)))
        return tableau

    def region(self, x, y, largeur, hauteur, niveau=0):
        sortie = np.full((int(hauteur), int(largeur), 3), 255, np.uint8)
        x, y = int(x), int(y)
        col_min, col_max = x // self.cote_tuile, (x + largeur - 1) // self.cote_tuile
        lig_min, lig_max = y // self.cote_tuile, (y + hauteur - 1) // self.cote_tuile

        for ligne in range(lig_min, lig_max + 1):
            for colonne in range(col_min, col_max + 1):
                if not (0 <= ligne < self.lignes and 0 <= colonne < self.colonnes):
                    continue
                tuile = self._tuile(ligne * self.colonnes + colonne)
                # Intersection entre la tuile et la region demandee, en absolu
                gx, gy = colonne * self.cote_tuile, ligne * self.cote_tuile
                dx0, dy0 = max(x, gx), max(y, gy)
                dx1 = min(x + largeur, gx + self.cote_tuile)
                dy1 = min(y + hauteur, gy + self.cote_tuile)
                if dx1 <= dx0 or dy1 <= dy0:
                    continue
                sortie[dy0 - y:dy1 - y, dx0 - x:dx1 - x] = \
                    tuile[dy0 - gy:dy1 - gy, dx0 - gx:dx1 - gx]
        return sortie

    def vignette(self, cote_max=2048):
        ratio = min(cote_max / max(self.largeur, self.hauteur), 1.0)
        cote = max(1, int(self.cote_tuile * ratio))
        vignette = np.full((self.lignes * cote, self.colonnes * cote, 3), 255, np.uint8)
        for indice in range(len(self.fichiers)):
            ligne, colonne = divmod(indice, self.colonnes)
            reduite = np.array(Image.fromarray(self._tuile(indice)).resize((cote, cote)))
            vignette[ligne * cote:(ligne + 1) * cote,
                     colonne * cote:(colonne + 1) * cote] = reduite
        return vignette


def ouvrir(chemin, cote_tuile=None):
    """Ouvre une lame native ou un dossier de tuiles, selon ce que designe le chemin."""
    chemin = os.path.abspath(chemin)
    if os.path.isdir(chemin):
        return DossierTuiles(chemin, cote_tuile)
    if not os.path.exists(chemin):
        raise SourceIntrouvable(f"{chemin} n'existe pas")
    if chemin.lower().endswith(EXTENSIONS_LAME):
        return LameNative(chemin)
    raise SourceIntrouvable(
        f"Extension non reconnue pour {chemin}. "
        f"Lames : {', '.join(EXTENSIONS_LAME)}. Ou fournir un dossier de tuiles."
    )
