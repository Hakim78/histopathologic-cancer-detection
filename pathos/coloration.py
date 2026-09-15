"""
Normalisation de coloration par deconvolution en densite optique (Macenko).

Repond a l'engagement 2 de la section 3.3.1 du memoire : « une etape dediee de
normalisation de la coloration, en amont de l'extraction des representations ».

Formulation exacte de ce que fait ce module : il REDUIT LA DISPERSION des teintes.
Aucune methode ne les neutralise. La difference compte devant un jury.

PIEGE CENTRAL, a ne jamais contourner
-------------------------------------
La matrice de teintes ne doit JAMAIS etre estimee sur une tuile isolee de 96 px.
Sur 9216 pixels dont une partie est du fond, la decomposition en valeurs propres est
mal conditionnee : les vecteurs de teinte partent de travers et l'on obtient l'artefact
documente des erythrocytes virant au bleu.

La coloration est une propriete de LA LAME, pas de la tuile. Deux regimes :

  - lame entiere : estimer une fois par lame, sur une mosaique de 200 a 500 tuiles
    de tissu concatenees, puis appliquer a toutes les tuiles de cette lame ;
  - tuiles isolees (PatchCamelyon) : estimer une fois sur un echantillon du jeu,
    figer le resultat dans un JSON versionne, et l'appliquer partout.

Choix de la reference
---------------------
La reference n'est pas une image « qui a l'air jolie » : ce serait la premiere faille
attaquee. Elle est agregee sur un echantillon du jeu d'entrainement, selon le principe
de Zarella et al., PLoS ONE 2017, qui montre qu'une reference moyennee reduit la
variabilite inter-image d'un facteur 6 a 16 contre environ 2 pour une image unique.

Sources
-------
Macenko et al., ISBI 2009.
Ruifrok & Johnston, Anal Quant Cytol Histol 2001 (deconvolution en densite optique).
Zarella et al., PLoS ONE 2017;12(3):e0174489 (reference agregee).
Valeurs de repli HE_REF / MAXC_REF : celles de torchstain (MIT), largement reprises.
"""
import json
import os

import numpy as np

# Reference par defaut. Ces valeurs viennent de torchstain et servent de repli quand
# aucune reference propre au jeu n'a encore ete calculee. Colonne 0 = hematoxyline,
# colonne 1 = eosine.
HE_REF = np.array([[0.5626, 0.2159],
                   [0.7201, 0.8012],
                   [0.4062, 0.5581]])
MAXC_REF = np.array([1.9705, 1.0308])

IO = 240.0          # intensite de transmission supposee du fond
ALPHA = 1.0         # percentile angulaire, en pourcent
BETA = 0.15         # seuil de densite optique en dessous duquel le pixel est du fond

# En dessous de cette proportion de pixels de tissu, on ne normalise pas : l'estimation
# serait instable et abimerait la tuile plus qu'elle ne l'aiderait.
PART_TISSU_MIN = 0.10

# Nombre minimal de pixels de tissu pour estimer une matrice de teintes.
# Une tuile de 96 px n'en offre que 9216 au mieux : elle est donc refusee, ce qui est
# l'effet recherche. Une mosaique de 200 tuiles en fournit environ 1,8 million.
PIXELS_ESTIMATION_MIN = 50_000

# La deconvolution suppose que les deux colorants engendrent un plan bien determine.
# On le verifie sur les valeurs propres de la covariance : si la direction ecartee porte
# plus que cette fraction de la deuxieme retenue, le nuage est trop spherique pour qu'un
# plan s'en degage.
#
# Seuil MESURE, non devine. Sur 19 tuiles H&E reelles du depot, le rapport observe va de
# 0,078 a 0,388 (mediane 0,266) pour les tuiles isolees, et de 0,330 a 0,413 pour des
# mosaiques : melanger des tuiles d'origines differentes remplit la troisieme direction
# et fait naturellement monter la valeur. On se place au-dessus de tout ce corpus, de
# sorte que le critere ne se declenche que sur un nuage franchement degenere, ou le
# rapport tendrait vers 1. Le vrai garde-fou est le nombre de pixels ci-dessus.
CONDITIONNEMENT_MAX = 0.55


class ReferenceInstable(ValueError):
    """Trop peu de pixels de tissu pour estimer une matrice de teintes fiable."""


def _densite_optique(image_rgb, io=IO):
    """Convertit une image RGB uint8 en densite optique, de forme (N, 3).

    La densite optique est -log(I / I0). Le +1 evite le logarithme de zero sur les
    pixels noirs, et le plancher a 1e-6 evite les valeurs negatives qui feraient
    diverger la resolution par moindres carres.
    """
    intensite = image_rgb.reshape(-1, 3).astype(np.float64)
    return np.maximum(-np.log((intensite + 1.0) / io), 1e-6)


def estimer_matrice(image_rgb, io=IO, alpha=ALPHA, beta=BETA):
    """Estime la matrice de teintes et les concentrations maximales (Macenko).

    A appeler sur une MOSAIQUE de tuiles ou sur une vignette de lame entiere,
    jamais sur une tuile isolee de petite taille.

    Retourne (HE, maxC) : HE de forme (3, 2), colonne 0 hematoxyline, colonne 1 eosine.
    Leve ReferenceInstable si le tissu est trop peu represente.
    """
    od = _densite_optique(image_rgb, io)
    od_tissu = od[~np.any(od < beta, axis=1)]      # on ecarte le fond clair

    if od_tissu.shape[0] < PIXELS_ESTIMATION_MIN:
        raise ReferenceInstable(
            f"{od_tissu.shape[0]} pixels de tissu, il en faut au moins "
            f"{PIXELS_ESTIMATION_MIN}. La coloration est une propriete de la lame, pas "
            "de la tuile : estimer sur une mosaique de tuiles ou une vignette de lame."
        )

    # Les deux vecteurs propres dominants de la covariance des densites optiques
    # engendrent le plan ou vivent les deux colorants. La matrice est 3x3 : le cout
    # est negligeable quel que soit le nombre de pixels.
    valeurs_propres, vecteurs_propres = np.linalg.eigh(np.cov(od_tissu.T))

    # eigh renvoie les valeurs propres par ordre croissant. On garde les deux dernieres
    # et l'on ecarte la premiere : si celle-ci pese trop lourd, le nuage de points est
    # trop spherique pour qu'un plan s'en degage, et l'estimation serait du bruit.
    if valeurs_propres[1] <= 0:
        raise ReferenceInstable("Covariance dégénérée : pas de plan de colorants.")
    conditionnement = float(valeurs_propres[0] / valeurs_propres[1])
    if conditionnement > CONDITIONNEMENT_MAX:
        raise ReferenceInstable(
            f"Plan de colorants mal détermine (conditionnement {conditionnement:.2f} "
            f"au-delà de {CONDITIONNEMENT_MAX}). Echantillon trop homogène ou trop "
            "petit : élargir la mosaique."
        )

    plan = vecteurs_propres[:, 1:3]

    # Dans ce plan, chaque pixel a un angle. Les deux colorants purs sont aux extremes
    # de la distribution angulaire ; on prend des percentiles plutot que le minimum et
    # le maximum pour ne pas se caler sur un pixel aberrant.
    projection = od_tissu @ plan
    angles = np.arctan2(projection[:, 1], projection[:, 0])
    angle_min = np.percentile(angles, alpha)
    angle_max = np.percentile(angles, 100 - alpha)

    v_min = plan @ np.array([np.cos(angle_min), np.sin(angle_min)])
    v_max = plan @ np.array([np.cos(angle_max), np.sin(angle_max)])

    # L'hematoxyline est le colorant dont la composante rouge est la plus faible :
    # elle marque les noyaux en bleu-violet, l'eosine le cytoplasme en rose.
    he = (np.stack([v_min, v_max], axis=1) if v_min[0] > v_max[0]
          else np.stack([v_max, v_min], axis=1))

    concentrations = np.linalg.lstsq(he, od.T, rcond=None)[0]
    max_c = np.percentile(concentrations, 99, axis=1)
    return he, max_c


def normaliser(image_rgb, he_source, maxc_source,
               he_ref=HE_REF, maxc_ref=MAXC_REF, io=IO, beta=BETA):
    """Applique une matrice de teintes DEJA estimee a une image.

    Si l'image contient trop peu de tissu, elle est renvoyee telle quelle : mieux vaut
    une tuile non normalisee qu'une tuile aux couleurs aberrantes. Le second element du
    couple retourne dit si la normalisation a effectivement eu lieu, pour que l'appelant
    puisse le journaliser.

    Retourne (image_uint8, normalisee: bool).
    """
    hauteur, largeur = image_rgb.shape[:2]
    od = _densite_optique(image_rgb, io)

    part_tissu = float((~np.any(od < beta, axis=1)).mean())
    if part_tissu < PART_TISSU_MIN:
        return image_rgb, False

    concentrations = np.linalg.lstsq(he_source, od.T, rcond=None)[0]
    concentrations *= (maxc_ref / maxc_source)[:, None]     # remise a l'echelle
    reconstruite = io * np.exp(-he_ref @ concentrations)
    reconstruite = np.clip(reconstruite, 0, 255).T.reshape(hauteur, largeur, 3)
    return reconstruite.astype(np.uint8), True


def separer_canaux(image_rgb, he_source, io=IO):
    """Renvoie les canaux hematoxyline et eosine separes, en niveaux de gris uint8.

    Sert a produire la figure « canal H / canal E » du memoire, et permet le controle
    qualite du ratio H:E decrit dans `qualite_ratio_he`.
    """
    hauteur, largeur = image_rgb.shape[:2]
    od = _densite_optique(image_rgb, io)
    concentrations = np.linalg.lstsq(he_source, od.T, rcond=None)[0]
    canaux = []
    for indice in (0, 1):
        canal = io * np.exp(-concentrations[indice])
        canaux.append(np.clip(canal, 0, 255).reshape(hauteur, largeur).astype(np.uint8))
    return canaux[0], canaux[1]


def qualite_ratio_he(image_rgb, he_source, io=IO, beta=BETA):
    """Ratio hematoxyline / eosine moyen sur le tissu.

    Critere de selection de reference transpose de l'etude UK NEQAS sur 247 laboratoires
    (Cross et al., Ann Diagn Pathol 2025) : les lames les mieux notees par dix experts
    presentent un ratio H:E compris entre 0,94 et 0,99.

    Cette transposition est notre fait, pas une proposition des auteurs : ils etablissent
    la correlation, ils n'en font pas un critere de selection automatique. A presenter
    comme tel.
    """
    od = _densite_optique(image_rgb, io)
    masque_tissu = ~np.any(od < beta, axis=1)
    if masque_tissu.sum() < 100:
        return float('nan')
    concentrations = np.linalg.lstsq(he_source, od[masque_tissu].T, rcond=None)[0]
    moyenne_e = concentrations[1].mean()
    if moyenne_e <= 0:
        return float('nan')
    return float(concentrations[0].mean() / moyenne_e)


def enregistrer_reference(chemin, he, max_c, **provenance):
    """Serialise une reference dans un JSON versionne.

    La provenance est ce qui rend la chose defendable : sans elle, on ne peut pas
    expliquer d'ou vient la reference ni la reproduire.
    """
    os.makedirs(os.path.dirname(os.path.abspath(chemin)) or '.', exist_ok=True)
    contenu = {
        'methode': 'macenko',
        'he': he.tolist(),
        'max_c': max_c.tolist(),
        'io': IO, 'alpha': ALPHA, 'beta': BETA,
        'provenance': provenance,
    }
    with open(chemin, 'w', encoding='utf-8') as flux:
        json.dump(contenu, flux, indent=2, ensure_ascii=False)
    return chemin


def charger_reference(chemin):
    """Relit une reference serialisee. Retourne (he, max_c, provenance)."""
    with open(chemin, encoding='utf-8') as flux:
        contenu = json.load(flux)
    return (np.array(contenu['he']), np.array(contenu['max_c']),
            contenu.get('provenance', {}))


def calibrer_sur_echantillon(images, filtre_qualite=True):
    """Calcule une reference agregee a partir d'un echantillon d'images.

    Chaque image donne sa propre estimation ; on retient la MEDIANE composante par
    composante. La reference obtenue n'est l'image de personne et le compromis de tous,
    ce qui est exactement l'argument de Zarella et al. (2017).

    `filtre_qualite` restreint l'agregation aux images dont le ratio H:E tombe dans
    l'intervalle associe aux meilleures evaluations expertes (0,94 a 0,99). Si le filtre
    ne laisse pas assez d'images, il est abandonne et l'on agrege sur tout l'echantillon.

    Retourne (he, max_c, rapport) ou `rapport` documente ce qui s'est passe.
    """
    estimations, ratios, echecs = [], [], 0

    for image in images:
        try:
            he, max_c = estimer_matrice(image)
        except (ReferenceInstable, np.linalg.LinAlgError):
            echecs += 1
            continue
        estimations.append((he, max_c))
        ratios.append(qualite_ratio_he(image, he) if filtre_qualite else float('nan'))

    if not estimations:
        raise ReferenceInstable(
            f"Aucune des {len(images)} images n'a permis d'estimer une matrice."
        )

    retenues = list(range(len(estimations)))
    filtre_applique = False
    if filtre_qualite:
        dans_intervalle = [i for i, r in enumerate(ratios)
                           if not np.isnan(r) and 0.94 <= r <= 0.99]
        # En dessous de 20 images, la mediane devient trop sensible a l'echantillon.
        if len(dans_intervalle) >= 20:
            retenues = dans_intervalle
            filtre_applique = True

    he = np.median(np.stack([estimations[i][0] for i in retenues]), axis=0)
    max_c = np.median(np.stack([estimations[i][1] for i in retenues]), axis=0)

    # Chaque vecteur de teinte est renormalise : la mediane composante par composante
    # ne preserve pas la norme unitaire, et la deconvolution la suppose.
    he = he / np.linalg.norm(he, axis=0, keepdims=True)

    rapport = {
        'images_fournies': len(images),
        'estimations_reussies': len(estimations),
        'echecs_estimation': echecs,
        'filtre_qualite_applique': filtre_applique,
        'images_retenues': len(retenues),
        'ratio_he_median': (float(np.nanmedian([ratios[i] for i in retenues]))
                            if filtre_qualite else None),
    }
    return he, max_c, rapport
