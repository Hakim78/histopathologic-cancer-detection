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

# Formats de scanner lus par OpenSlide. Ce sont des lecteurs libres, ecrits par retro-
# ingenierie : aucun fabricant ne les garantit. Aperio (.svs), Hamamatsu (.ndpi, .vms),
# 3DHISTECH (.mrxs), Leica (.scn), Roche Ventana (.bif), TIFF pyramidal generique
# (Philips exporte en TIFF, Trestle, Huron) et DICOM WSI (.dcm, supplement 145).
# Philips iSyntax n'y figure pas : le format est proprietaire, voir `EXTENSIONS_ISYNTAX`.
EXTENSIONS_LAME = ('.svs', '.tif', '.tiff', '.ndpi', '.mrxs', '.scn', '.vms', '.bif',
                   '.dcm')
EXTENSIONS_TUILE = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
# Philips iSyntax, lu par libisyntax (retro-ingenierie, licence BSD) via pyisyntax quand
# le paquet est installe. Sans lui, la conversion en DICOM par le logiciel du fabricant
# reste la voie documentee.
EXTENSIONS_ISYNTAX = ('.isyntax', '.i2syntax')

# Fabricant probable d'apres l'extension, pour l'affichage. Une extension n'est pas
# une preuve : un .tif peut venir de n'importe ou.
FABRICANTS = {
    '.svs': 'Aperio', '.ndpi': 'Hamamatsu', '.vms': 'Hamamatsu', '.mrxs': '3DHISTECH',
    '.scn': 'Leica', '.bif': 'Ventana', '.isyntax': 'Philips iSyntax',
    '.i2syntax': 'Philips iSyntax', '.dcm': 'DICOM', '.tif': 'TIFF', '.tiff': 'TIFF',
}


def fabricant(nom):
    return FABRICANTS.get(os.path.splitext(nom)[1].lower())

try:
    import isyntax as _isyntax
    ISYNTAX_DISPONIBLE = True
except Exception:                                   # pragma: no cover
    _isyntax = None
    ISYNTAX_DISPONIBLE = False


def est_fichier_lame(nom):
    """Vrai si le nom porte une extension de lame que ce logiciel sait ouvrir."""
    return nom.lower().endswith(EXTENSIONS_LAME + EXTENSIONS_ISYNTAX)


def est_lame(chemin):
    """Vrai si le chemin designe une lame : fichier de scanner ou serie DICOM."""
    if os.path.isdir(chemin):
        return bool(fichiers_dicom(chemin))
    return est_fichier_lame(os.path.basename(chemin))


def est_dossier_compagnon(chemin):
    """Vrai si le dossier accompagne un fichier de lame et n'est pas une lame lui-meme.

    Un fichier MIRAX (.mrxs) n'est qu'un index : les pixels sont dans un dossier du
    meme nom, a cote, avec `Slidedat.ini` et des `Data*.dat`. Ce dossier ne doit etre
    ni ouvert comme dossier de tuiles, ni compte comme une lame supplementaire.
    """
    if not os.path.isdir(chemin):
        return False
    if os.path.exists(chemin + '.mrxs') or os.path.exists(chemin + '.MRXS'):
        return True
    return os.path.exists(os.path.join(chemin, 'Slidedat.ini'))


def fichiers_dicom(chemin):
    """Fichiers .dcm d'un dossier, tries. Vide si le chemin n'est pas une serie DICOM.

    En DICOM WSI, une lame n'est pas un fichier mais une SERIE : un fichier par niveau
    de la pyramide, plus l'etiquette et la vue macro. Le dossier est donc l'unite que
    l'operateur manipule, et c'est lui que le logiciel presente comme lame.
    """
    if not os.path.isdir(chemin):
        return []
    return sorted(f for f in os.listdir(chemin) if f.lower().endswith('.dcm'))

# Metadonnees potentiellement identifiantes. La section 3.1.1 du memoire distingue
# pseudonymisation et anonymisation : une lame porte le nom du patient, la date d'examen,
# parfois des annotations manuscrites. Ces champs sont releves pour que l'operateur sache
# ce qu'il manipule, jamais recopies dans un export.
CHAMPS_SENSIBLES = ('aperio.Filename', 'aperio.Title', 'aperio.Date', 'aperio.Time',
                    'aperio.User', 'openslide.comment', 'tiff.ImageDescription',
                    'hamamatsu.Created', 'philips.DICOM_ACQUISITION_DATETIME',
                    # DICOM WSI : l'identite du patient est dans l'en-tete meme du
                    # fichier, pas seulement sur l'etiquette. Un export « anonymise »
                    # laisse souvent le numero de dossier ou l'identifiant de lame.
                    'dicom.PatientName', 'dicom.PatientID', 'dicom.PatientBirthDate',
                    'dicom.PatientSex', 'dicom.AccessionNumber', 'dicom.StudyDate',
                    'dicom.StudyID', 'dicom.ReferringPhysicianName',
                    'dicom.ContainerIdentifier',
                    'dicom.SpecimenDescriptionSequence[0].SpecimenIdentifier')

# Bornes de plausibilite de l'echelle physique, en microns par pixel.
#
# Un TIFF pyramidal generique peut porter une resolution par defaut absurde : le fichier
# de test Generic-TIFF/CMU-1.tiff du depot OpenSlide declare 1000 microns par pixel, soit
# un millimetre. Sans controle, le logiciel calcule qu'une micrometastase de 0,2 mm
# mesure 0,2 pixel, puis ENONCE la garantie de balayage correspondante. Promettre de ne
# pas manquer une lesion sur la foi d'une echelle fausse est plus dangereux que ne rien
# promettre : c'est exactement ce que le refus de conclure sans echelle doit empecher.
#
# Borne basse : en dessous de 0,05 micron par pixel on est sous la limite de diffraction
# de la microscopie optique, aucun scanner ne produit cela.
# Borne haute : a 2 microns par pixel, un noyau de lymphocyte (environ 7 microns) couvre
# trois pixels. Au-dela, la detection cellulaire n'a plus de sens.
MPP_MIN = 0.05
MPP_MAX = 2.0


def echelle_plausible(mpp):
    """Valide une echelle physique. Retourne (valeur retenue ou None, motif ou None).

    On ne corrige pas une echelle douteuse, on la refuse : le logiciel sait deja se
    taire quand l'echelle est inconnue, et ce silence-la est honnete. Substituer une
    valeur par defaut le ferait mentir avec assurance.
    """
    if mpp is None:
        return None, None
    try:
        valeur = float(mpp)
    except (TypeError, ValueError):
        return None, f"Échelle illisible dans le fichier : {mpp!r}."
    if not valeur > 0:
        return None, f"Échelle nulle ou négative déclarée : {valeur}."
    if valeur < MPP_MIN:
        return None, (f"Échelle déclarée {valeur} micron/pixel, sous la limite de "
                      f"diffraction optique ({MPP_MIN}). Métadonnée jugee non fiable.")
    if valeur > MPP_MAX:
        return None, (f"Échelle déclarée {valeur} micron/pixel, soit plus de "
                      f"{MPP_MAX} : à cette résolution un noyau cellulaire ne couvre "
                      f"pas un pixel. Métadonnée jugee non fiable.")
    return valeur, None


def _reduire(tableau, largeur, hauteur, sortie):
    """Ramene une region au cote d'affichage demande, proportions conservees."""
    if not sortie or sortie == tableau.shape[1]:
        return tableau
    hauteur_sortie = max(1, int(round(sortie * hauteur / largeur)))
    return np.array(Image.fromarray(tableau).resize((int(sortie), hauteur_sortie),
                                                    Image.BILINEAR))


# Budget de pixels decodes d'un coup : 48 Mpx, soit 144 Mo en RGB. Au-dela, la region
# est lue par bandes horizontales reduites a la volee. Une lame sans pyramide (TIFF
# plat, dossier de tuiles) ou un niveau encore trop grand ne peut plus faire deborder
# la memoire : le pire cas est borne, quelle que soit la lame.
BUDGET_PIXELS = 48_000_000


def _lire_par_bandes(lire, x, y, largeur, hauteur, sortie, budget=None):
    """Lit une region par bandes horizontales, chacune reduite avant la suivante.

    `lire(x, y, largeur, hauteur)` rend un tableau RGB dans le repere de lecture. La
    sortie a `sortie` pixels de large, proportions conservees.
    """
    budget = budget or BUDGET_PIXELS
    largeur, hauteur, sortie = int(largeur), int(hauteur), int(sortie)
    hauteur_sortie = max(1, int(round(sortie * hauteur / largeur)))
    lignes_par_bande = max(1, budget // max(1, largeur))
    if lignes_par_bande >= hauteur:
        return _reduire(lire(x, y, largeur, hauteur), largeur, hauteur, sortie)
    image = Image.new('RGB', (sortie, hauteur_sortie))
    echelle = sortie / largeur
    y0 = 0
    while y0 < hauteur:
        h = min(lignes_par_bande, hauteur - y0)
        bande = lire(x, y + y0, largeur, h)
        dest_y0 = int(round(y0 * echelle))
        dest_y1 = int(round((y0 + h) * echelle))
        if dest_y1 > dest_y0:
            reduite = Image.fromarray(bande).resize((sortie, dest_y1 - dest_y0),
                                                    Image.BILINEAR)
            image.paste(reduite, (0, dest_y0))
        y0 += h
    return np.array(image)


class SourceIntrouvable(FileNotFoundError):
    """Le chemin fourni n'est ni une lame lisible ni un dossier de tuiles."""


class SourceLame:
    """Interface commune aux deux sources.

    Attributs garantis : `chemin`, `nom`, `largeur`, `hauteur`, `niveaux`,
    `microns_par_pixel` (None si inconnu), `grossissement` (None si inconnu).
    """

    def region(self, x, y, largeur, hauteur, niveau=0):
        raise NotImplementedError

    def region_reduite(self, x, y, largeur, hauteur, sortie):
        """Region lue au niveau de pyramide adapte a la taille d'affichage.

        Lire une lame entiere au niveau 0 pour l'afficher en 2 048 px, c'est decoder
        plusieurs gigapixels pour en jeter 99,9 % : une lame de 51 200 x 38 144 px
        fait 5,8 Go en RGB. Les formats de scanner sont pyramidaux precisement pour
        cela. Par defaut (sources sans pyramide) : niveau 0 puis reduction.
        """
        return _lire_par_bandes(self.region, x, y, largeur, hauteur, sortie,
                                self.budget_pixels)

    # Budget de lecture, surchargeable par les tests pour forcer la lecture par bandes.
    budget_pixels = None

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

    # Motif du refus d'echelle, quand le fichier en declarait une jugee non fiable.
    # None quand l'échelle est absente ou valide : c'est le cas courant.
    echelle_refusee = None
    microns_par_pixel_declare = None
    # Vrai quand les tuiles sont deja au format du modele et ne peuvent pas etre
    # reechantillonnees : le facteur de lecture reste alors a 1.
    echelle_fixe = False
    # Nom du format reconnu par le lecteur ('aperio', 'hamamatsu', 'dicom'...), None
    # quand la source n'est pas un fichier de scanner.
    format_detecte = None

    def resume(self):
        return {
            'nom': self.nom,
            'chemin': self.chemin,
            'format': self.format_detecte,
            'largeur': self.largeur,
            'hauteur': self.hauteur,
            'niveaux': self.niveaux,
            'microns_par_pixel': self.microns_par_pixel,
            'microns_par_pixel_declare': self.microns_par_pixel_declare,
            'echelle_refusee': self.echelle_refusee,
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
        serie = fichiers_dicom(self.chemin)
        if serie:
            # Serie DICOM : OpenSlide s'ouvre sur n'importe quel fichier de la serie
            # et retrouve les autres niveaux dans le meme dossier. Le nom de la lame
            # est celui du dossier, pas l'identifiant unique du premier fichier.
            fichier = os.path.join(self.chemin, serie[0])
            self.nom = os.path.basename(os.path.normpath(chemin))
        else:
            fichier = self.chemin
            self.nom = os.path.splitext(os.path.basename(chemin))[0]
        try:
            self.format_detecte = openslide.OpenSlide.detect_format(fichier)
            self._lame = openslide.OpenSlide(fichier)
        except openslide.OpenSlideError as erreur:
            # Un TIFF non tuile, un fichier tronque ou un format de scanner non
            # supporte doivent produire un message exploitable, pas une erreur 500.
            # C'est frequent : la littérature donne 20 % d'echec de numerisation en
            # debut de deploiement.
            raise SourceIntrouvable(
                f"OpenSlide ne sait pas ouvrir {os.path.basename(chemin)} : {erreur}. "
                "Le fichier n'est peut-être pas une lame tuilee, ou il est incomplet. "
                "Un rescan est a demander."
            ) from erreur
        self.largeur, self.hauteur = self._lame.dimensions
        self.niveaux = self._lame.level_count

        proprietes = self._lame.properties
        mpp = proprietes.get(openslide.PROPERTY_NAME_MPP_X)
        self.microns_par_pixel, self.echelle_refusee = echelle_plausible(mpp)
        # La valeur brute est conservee : l'operateur doit pouvoir voir ce que le
        # fichier declarait, meme quand le logiciel a refuse de s'en servir.
        self.microns_par_pixel_declare = mpp
        grossissement = proprietes.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
        self.grossissement = float(grossissement) if grossissement else None

    def region(self, x, y, largeur, hauteur, niveau=0):
        vue = self._lame.read_region((int(x), int(y)), int(niveau),
                                     (int(largeur), int(hauteur)))
        return np.array(vue.convert('RGB'))

    def region_reduite(self, x, y, largeur, hauteur, sortie):
        # Le niveau dont la reduction est la plus proche de celle demandee, sans
        # depasser : OpenSlide choisit, puis on finit la reduction en memoire.
        facteur = max(1.0, largeur / max(1, sortie))
        niveau = self._lame.get_best_level_for_downsample(facteur)
        reduction = self._lame.level_downsamples[niveau]
        largeur_niveau = max(1, int(round(largeur / reduction)))
        hauteur_niveau = max(1, int(round(hauteur / reduction)))

        # OpenSlide attend les coordonnees au niveau 0 quel que soit le niveau lu :
        # le lecteur de bandes travaille dans le repere du niveau, on convertit.
        def lire(xn, yn, l, h):
            vue = self._lame.read_region((int(round(xn * reduction)),
                                          int(round(yn * reduction))),
                                         niveau, (int(l), int(h)))
            return np.array(vue.convert('RGB'))

        return _lire_par_bandes(lire, x / reduction, y / reduction,
                                largeur_niveau, hauteur_niveau, sortie,
                                self.budget_pixels)

    def vignette(self, cote_max=2048):
        ratio = min(cote_max / self.largeur, cote_max / self.hauteur, 1.0)
        taille = (max(1, int(self.largeur * ratio)), max(1, int(self.hauteur * ratio)))
        return np.array(self._lame.get_thumbnail(taille).convert('RGB'))

    def metadonnees_sensibles(self):
        proprietes = self._lame.properties
        # Un champ DICOM present mais vide (export anonymise) n'identifie personne :
        # le signaler ferait crier au loup a chaque lame.
        return {c: proprietes[c] for c in CHAMPS_SENSIBLES
                if c in proprietes and str(proprietes[c]).strip() not in ('', 'Unknown')}

    def images_associees(self):
        """Noms des images secondaires portees par le fichier de scanner.

        Un fichier de lame ne contient pas que le tissu : il embarque aussi la photo
        de l'ETIQUETTE physique et une vue MACRO de la lame entiere. Les visionneuses
        professionnelles les affichent, et pour une bonne raison : l'etiquette est ce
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


class LameISyntax(SourceLame):
    """Lame Philips iSyntax, lue par libisyntax.

    OpenSlide ne lit pas ce format. libisyntax est une bibliotheque libre issue de
    retro-ingenierie ; Philips ne la fournit ni ne la valide. Sans elle, la voie
    documentee reste la conversion en DICOM par le logiciel du fabricant.
    """

    def __init__(self, chemin):
        if not ISYNTAX_DISPONIBLE:
            raise SourceIntrouvable(
                "Lecteur iSyntax absent : impossible d'ouvrir une lame Philips. "
                "Installer avec : pip install pyisyntax. Ou convertir la lame en DICOM "
                "avec le logiciel du fabricant."
            )
        self.chemin = os.path.abspath(chemin)
        self.nom = os.path.splitext(os.path.basename(chemin))[0]
        self.format_detecte = 'philips-isyntax'
        try:
            self._lame = _isyntax.ISyntax.open(self.chemin)
        except Exception as erreur:
            raise SourceIntrouvable(
                f"libisyntax ne sait pas ouvrir {os.path.basename(chemin)} : {erreur}. "
                "Le fichier est peut-être incomplet, ou d'une version du format non "
                "prise en charge. Un rescan ou une conversion en DICOM est a demander."
            ) from erreur
        self.largeur, self.hauteur = self._lame.dimensions
        self.niveaux = self._lame.level_count
        niveau0 = self._lame.wsi.get_level(0)
        mpp = niveau0.mpp_x
        self.microns_par_pixel, self.echelle_refusee = echelle_plausible(mpp)
        self.microns_par_pixel_declare = mpp
        self.grossissement = None       # non porte par le format, non invente

    def region(self, x, y, largeur, hauteur, niveau=0):
        # Les coordonnees sont attendues dans le repere du niveau demande, la ou
        # OpenSlide les prend au niveau 0 : on convertit pour garder une seule
        # convention dans le logiciel.
        facteur = 1 << self._lame.wsi.get_level(int(niveau)).scale
        rgba = self._lame.read_region(int(x) // facteur, int(y) // facteur,
                                      int(largeur), int(hauteur), int(niveau))
        return np.ascontiguousarray(rgba[:, :, :3])

    def region_reduite(self, x, y, largeur, hauteur, sortie):
        facteur = max(1.0, largeur / max(1, sortie))
        reductions = self._lame.level_downsamples
        niveau = max(i for i, r in enumerate(reductions) if r <= facteur)
        reduction = reductions[niveau]
        largeur_niveau = max(1, int(round(largeur / reduction)))
        hauteur_niveau = max(1, int(round(hauteur / reduction)))

        def lire(xn, yn, l, h):
            return self.region(xn * reduction, yn * reduction, l, h, niveau)

        return _lire_par_bandes(lire, x / reduction, y / reduction,
                                largeur_niveau, hauteur_niveau, sortie,
                                self.budget_pixels)

    def vignette(self, cote_max=2048):
        # Le niveau le plus reduit dont le grand cote depasse encore cote_max, puis
        # une reduction PIL : lire le niveau 0 entier serait prohibitif.
        dims = self._lame.level_dimensions
        niveau = 0
        for indice, (l, h) in enumerate(dims):
            if max(l, h) >= cote_max:
                niveau = indice
        l, h = dims[niveau]
        image = Image.fromarray(self.region(0, 0, l, h, niveau))
        ratio = min(cote_max / l, cote_max / h, 1.0)
        return np.array(image.resize((max(1, int(l * ratio)), max(1, int(h * ratio)))))

    def images_associees(self):
        return [n for n, lecteur in (('label', self._lame.read_label_image_jpeg),
                                     ('macro', self._lame.read_macro_image_jpeg))
                if lecteur() is not None]

    def image_associee(self, nom):
        lecteur = {'label': self._lame.read_label_image_jpeg,
                   'macro': self._lame.read_macro_image_jpeg}.get(nom)
        donnees = lecteur() if lecteur else None
        if donnees is None:
            return None
        from io import BytesIO
        return np.array(Image.open(BytesIO(bytes(donnees))).convert('RGB'))

    def metadonnees_sensibles(self):
        # Le code-barres de l'etiquette est la piece identifiante du format.
        try:
            code = self._lame.barcode
        except Exception:
            code = ''
        return {'philips.barcode': code} if code else {}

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
        # Des tuiles deja decoupees sont au format du modele par construction : on ne
        # peut ni les agrandir ni connaitre leur grossissement d'origine.
        self.echelle_fixe = True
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
        # Un dossier de fichiers .dcm est une lame DICOM, pas un dossier de tuiles.
        if fichiers_dicom(chemin):
            return LameNative(chemin)
        return DossierTuiles(chemin, cote_tuile)
    if not os.path.exists(chemin):
        raise SourceIntrouvable(f"{chemin} n'existe pas")
    if chemin.lower().endswith(EXTENSIONS_LAME):
        return LameNative(chemin)
    if chemin.lower().endswith(EXTENSIONS_ISYNTAX):
        return LameISyntax(chemin)
    raise SourceIntrouvable(
        f"Extension non reconnue pour {chemin}. "
        f"Lames : {', '.join(EXTENSIONS_LAME + EXTENSIONS_ISYNTAX)}. "
        "Ou fournir un dossier de tuiles."
    )
