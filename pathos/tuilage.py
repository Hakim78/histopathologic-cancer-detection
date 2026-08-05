"""
Tuilage d'une lame et filtrage du tissu.

Une lame numerisee pese 1 a 2 Go pour des dimensions de l'ordre de 100 000 x 100 000
pixels (section 3.2.1 du memoire). L'immense majorite de cette surface est du verre.
Inferer dessus serait du calcul jete, et surtout cela noierait les regions utiles.

Le filtrage retenu est la saturation en espace TSV, seuillee par Otsu. Il est prefere
a un simple seuil sur la luminosite parce que le verre et les zones claires du tissu
partagent des luminosites voisines, alors que le verre est quasi acromatique : sa
saturation est proche de zero quoi qu'il arrive.

Controle qualite
----------------
La litterature donne des taux d'echec de numerisation de 1,19 % en laboratoire mur,
mais 20 % en debut de deploiement, et des taux de flou de 0 a 30,1 % selon les scanners.
Un outil qui ne sait pas dire « cette image est inexploitable » renvoie des predictions
sur du bruit. Le module signale donc les tuiles floues et les lames dont la couverture
tissulaire est aberrante.
"""
from dataclasses import dataclass, field

import numpy as np

# Une tuile en dessous de cette proportion de tissu n'apporte rien : elle est ecartee
# avant toute inference.
PART_TISSU_MIN = 0.25

# Variance du laplacien en dessous de laquelle une tuile est jugee floue. Seuil usuel
# pour de l'histologie ; il doit etre reetalonne par scanner avant tout usage reel.
VARIANCE_FLOU_MIN = 100.0

# En dessous de cette couverture tissulaire, la lame est suspecte : mauvais cadrage,
# echec de numerisation, ou lame quasi vide.
COUVERTURE_LAME_MIN = 0.02


@dataclass
class Tuile:
    """Une tuile retenue, avec sa position absolue sur la lame."""
    x: int
    y: int
    cote: int
    part_tissu: float
    variance_laplacien: float = 0.0
    floue: bool = False

    @property
    def centre(self):
        return self.x + self.cote // 2, self.y + self.cote // 2


@dataclass
class RapportTuilage:
    """Ce qui s'est passe pendant le tuilage. Destine au journal d'audit."""
    tuiles_examinees: int = 0
    tuiles_retenues: int = 0
    tuiles_sans_tissu: int = 0
    tuiles_floues: int = 0
    couverture_tissulaire: float = 0.0
    seuil_saturation: float = 0.0
    alertes: list = field(default_factory=list)

    def resume(self):
        return {
            'tuiles_examinees': self.tuiles_examinees,
            'tuiles_retenues': self.tuiles_retenues,
            'tuiles_sans_tissu': self.tuiles_sans_tissu,
            'tuiles_floues': self.tuiles_floues,
            'couverture_tissulaire': round(self.couverture_tissulaire, 4),
            'seuil_saturation': round(self.seuil_saturation, 2),
            'alertes': list(self.alertes),
        }


def _saturation(image_rgb):
    """Saturation TSV, en 0-255, sans dependance a OpenCV."""
    image = image_rgb.astype(np.float32)
    maximum = image.max(axis=2)
    minimum = image.min(axis=2)
    saturation = np.zeros_like(maximum)
    non_noir = maximum > 0
    saturation[non_noir] = (maximum[non_noir] - minimum[non_noir]) / maximum[non_noir]
    return saturation * 255.0


def _seuil_otsu(valeurs):
    """Seuil d'Otsu sur un tableau de valeurs 0-255.

    Reimplemente en numpy pur : OpenCV n'est pas garanti present chez un laboratoire
    qui installerait l'outil sans chaine de compilation.
    """
    histogramme, _ = np.histogram(valeurs, bins=256, range=(0, 256))
    total = histogramme.sum()
    if total == 0:
        return 0.0

    niveaux = np.arange(256)
    poids_fond = np.cumsum(histogramme)
    poids_objet = total - poids_fond
    valides = (poids_fond > 0) & (poids_objet > 0)
    if not valides.any():
        return 0.0

    somme_cumulee = np.cumsum(histogramme * niveaux)
    somme_totale = somme_cumulee[-1]
    moyenne_fond = np.divide(somme_cumulee, poids_fond,
                             out=np.zeros(256), where=poids_fond > 0)
    moyenne_objet = np.divide(somme_totale - somme_cumulee, poids_objet,
                              out=np.zeros(256), where=poids_objet > 0)
    variance_inter = poids_fond * poids_objet * (moyenne_fond - moyenne_objet) ** 2
    variance_inter[~valides] = -1
    return float(np.argmax(variance_inter))


def _variance_laplacien(image_rgb):
    """Variance du laplacien : mesure de nettete, faible sur une image floue."""
    gris = image_rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114])
    laplacien = (-4 * gris[1:-1, 1:-1]
                 + gris[:-2, 1:-1] + gris[2:, 1:-1]
                 + gris[1:-1, :-2] + gris[1:-1, 2:])
    return float(laplacien.var())


def masque_tissu(image_rgb, seuil=None):
    """Masque booleen du tissu. Retourne (masque, seuil_utilise)."""
    saturation = _saturation(image_rgb)
    seuil = _seuil_otsu(saturation) if seuil is None else seuil
    return saturation > seuil, seuil


def tuiler(source, cote=96, pas=None, part_tissu_min=PART_TISSU_MIN,
           controler_flou=True, cote_vignette=2048, maximum=None):
    """Decoupe une lame en tuiles et ne retient que celles qui portent du tissu.

    Le masque de tissu est calcule UNE FOIS sur la vignette de la lame entiere, puis
    consulte par tuile. Calculer un seuil d'Otsu par tuile donnerait un seuil different
    a chaque endroit, ce qui reviendrait a changer la definition du tissu au fil du
    balayage — exactement le defaut que le seuillage global evite.

    Retourne (liste de Tuile, RapportTuilage).
    """
    pas = pas or cote
    rapport = RapportTuilage()

    vignette = source.vignette(cote_vignette)
    masque, seuil = masque_tissu(vignette)
    rapport.seuil_saturation = seuil
    rapport.couverture_tissulaire = float(masque.mean())

    if rapport.couverture_tissulaire < COUVERTURE_LAME_MIN:
        rapport.alertes.append(
            f"Couverture tissulaire de {rapport.couverture_tissulaire:.1%} seulement. "
            "Lame quasi vide, mal cadree, ou numerisation incomplete : a verifier avant "
            "toute interpretation."
        )

    facteur_x = masque.shape[1] / source.largeur
    facteur_y = masque.shape[0] / source.hauteur

    origines_y = np.arange(0, max(0, source.hauteur - cote + 1), pas)
    origines_x = np.arange(0, max(0, source.largeur - cote + 1), pas)
    rapport.tuiles_examinees = int(origines_y.size * origines_x.size)

    # Image integrale du masque. Elle donne la somme de n'importe quelle fenetre en
    # quatre lectures, donc la part de tissu de TOUTES les tuiles candidates en une
    # seule operation numpy. La version precedente parcourait la grille en Python :
    # sur une lame de 100 000 pixels de cote au pas de 96, cela faisait plus d'un
    # million d'iterations avant la moindre inference.
    integrale = np.zeros((masque.shape[0] + 1, masque.shape[1] + 1), np.int32)
    np.cumsum(np.cumsum(masque, axis=0, dtype=np.int32), axis=1, out=integrale[1:, 1:])

    hauteur_masque, largeur_masque = masque.shape
    mx0 = np.clip((origines_x * facteur_x).astype(int), 0, largeur_masque)
    mx1 = np.clip(np.maximum(mx0 + 1, ((origines_x + cote) * facteur_x).astype(int)),
                  0, largeur_masque)
    my0 = np.clip((origines_y * facteur_y).astype(int), 0, hauteur_masque)
    my1 = np.clip(np.maximum(my0 + 1, ((origines_y + cote) * facteur_y).astype(int)),
                  0, hauteur_masque)

    sommes = (integrale[np.ix_(my1, mx1)] - integrale[np.ix_(my0, mx1)]
              - integrale[np.ix_(my1, mx0)] + integrale[np.ix_(my0, mx0)])
    aires = np.outer(my1 - my0, mx1 - mx0)
    # Une fenetre vide vaut zero de tissu, comme le faisait `fenetre.size == 0`.
    parts = np.where(aires > 0, sommes / np.maximum(aires, 1), 0.0)

    retenues = np.argwhere(parts >= part_tissu_min)   # ordre ligne par ligne, comme avant
    rapport.tuiles_sans_tissu = rapport.tuiles_examinees - len(retenues)

    tronquee = maximum is not None and len(retenues) > maximum
    if tronquee:
        retenues = retenues[:maximum]

    tuiles = []
    for indice_y, indice_x in retenues:
        tuile = Tuile(x=int(origines_x[indice_x]), y=int(origines_y[indice_y]),
                      cote=cote, part_tissu=float(parts[indice_y, indice_x]))

        if controler_flou:
            image = source.region(tuile.x, tuile.y, cote, cote)
            tuile.variance_laplacien = _variance_laplacien(image)
            tuile.floue = tuile.variance_laplacien < VARIANCE_FLOU_MIN
            if tuile.floue:
                rapport.tuiles_floues += 1

        tuiles.append(tuile)

    rapport.tuiles_retenues = len(tuiles)

    if tronquee:
        # Un plafond silencieux se lit comme une couverture complete. Il doit se voir.
        rapport.alertes.append(
            f"Analyse limitee aux {maximum} premieres tuiles porteuses de tissu, "
            f"sur {rapport.tuiles_examinees - rapport.tuiles_sans_tissu} disponibles. "
            "La lame n'a pas ete couverte en entier."
        )

    if rapport.tuiles_retenues == 0:
        rapport.alertes.append(
            "Aucune tuile retenue. Image inexploitable en l'etat : rescan a demander."
        )
    elif rapport.tuiles_floues > 0.3 * rapport.tuiles_retenues:
        rapport.alertes.append(
            f"{rapport.tuiles_floues} tuiles floues sur {rapport.tuiles_retenues} "
            f"({rapport.tuiles_floues / rapport.tuiles_retenues:.0%}). Mise au point "
            "douteuse : les predictions sur cette lame sont a considerer avec reserve."
        )

    return tuiles, rapport


def mosaique_calibration(source, tuiles, nombre=300, graine=42):
    """Assemble un echantillon de tuiles pour estimer la matrice de coloration.

    La coloration est une propriete de la lame : on l'estime une fois, sur un echantillon
    representatif, jamais tuile par tuile. Voir `coloration.estimer_matrice`.
    """
    if not tuiles:
        raise ValueError("Aucune tuile disponible pour la calibration.")
    generateur = np.random.default_rng(graine)
    indices = generateur.choice(len(tuiles), size=min(nombre, len(tuiles)),
                                replace=False)
    pixels = [source.region(tuiles[i].x, tuiles[i].y, tuiles[i].cote, tuiles[i].cote)
              .reshape(-1, 3) for i in indices]
    return np.concatenate(pixels).reshape(-1, 1, 3)
