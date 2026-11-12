"""Normalisation de coloration de Macenko, reprise de notre implémentation existante
(pathos/coloration.py du même projet, notre code). Valeurs de référence : celles de
torchstain (licence MIT), largement reprises dans la littérature.

La matrice de teintes est estimée une fois par lame sur une mosaïque de patches, jamais
sur un patch isolé, puis appliquée patch par patch. Un patch sans assez de tissu est
laissé tel quel, et le compte des patches non normalisés est écrit dans l'état.
"""
from __future__ import annotations

import numpy as np

HE_REF = np.array([[0.5626, 0.2159],
                   [0.7201, 0.8012],
                   [0.4062, 0.5581]])
MAXC_REF = np.array([1.9705, 1.0308])
IO = 240.0                  # transmission supposée du fond
ALPHA = 1.0                 # percentile angulaire, en pour cent
BETA = 0.15                 # densité optique sous laquelle un pixel est du fond
PART_TISSU_MIN = 0.10       # sous cette part de tissu, un patch n'est pas normalisé
PIXELS_ESTIMATION_MIN = 50_000
CONDITIONNEMENT_MAX = 0.55


class ReferenceInstable(ValueError):
    """Trop peu de tissu, ou un nuage trop sphérique, pour estimer un plan de colorants."""


def densite_optique(image_rgb: np.ndarray, io: float = IO) -> np.ndarray:
    intensite = image_rgb.reshape(-1, 3).astype(np.float64)
    return np.maximum(-np.log((intensite + 1.0) / io), 1e-6)


def estimer_matrice(image_rgb: np.ndarray, io: float = IO, alpha: float = ALPHA, beta: float = BETA):
    """(HE de forme (3, 2), concentrations maximales (2,)) à partir d'une mosaïque."""
    od = densite_optique(image_rgb, io)
    od_tissu = od[~np.any(od < beta, axis=1)]
    if od_tissu.shape[0] < PIXELS_ESTIMATION_MIN:
        raise ReferenceInstable(f"{od_tissu.shape[0]} pixels de tissu, il en faut {PIXELS_ESTIMATION_MIN}.")
    valeurs, vecteurs = np.linalg.eigh(np.cov(od_tissu.T))
    if valeurs[1] <= 0:
        raise ReferenceInstable("Covariance dégénérée : pas de plan de colorants.")
    conditionnement = float(valeurs[0] / valeurs[1])
    if conditionnement > CONDITIONNEMENT_MAX:
        raise ReferenceInstable(f"Plan de colorants mal déterminé (conditionnement {conditionnement:.2f}).")
    plan = vecteurs[:, 1:3]
    projection = od_tissu @ plan
    angles = np.arctan2(projection[:, 1], projection[:, 0])
    a_min, a_max = np.percentile(angles, alpha), np.percentile(angles, 100 - alpha)
    v_min = plan @ np.array([np.cos(a_min), np.sin(a_min)])
    v_max = plan @ np.array([np.cos(a_max), np.sin(a_max)])
    # L'hématoxyline a la composante rouge la plus faible.
    he = np.stack([v_min, v_max], axis=1) if v_min[0] > v_max[0] else np.stack([v_max, v_min], axis=1)
    concentrations = np.linalg.lstsq(he, od.T, rcond=None)[0]
    return he, np.percentile(concentrations, 99, axis=1)


def normaliser(image_rgb: np.ndarray, he_source: np.ndarray, maxc_source: np.ndarray,
               he_ref: np.ndarray = HE_REF, maxc_ref: np.ndarray = MAXC_REF, io: float = IO, beta: float = BETA):
    """Applique une matrice déjà estimée ; rend (image uint8, normalisée ou non)."""
    hauteur, largeur = image_rgb.shape[:2]
    od = densite_optique(image_rgb, io)
    if float((~np.any(od < beta, axis=1)).mean()) < PART_TISSU_MIN:
        return image_rgb, False
    concentrations = np.linalg.lstsq(he_source, od.T, rcond=None)[0]
    concentrations *= (maxc_ref / maxc_source)[:, None]
    reconstruite = io * np.exp(-he_ref @ concentrations)
    return np.clip(reconstruite, 0, 255).T.reshape(hauteur, largeur, 3).astype(np.uint8), True


def mosaique(patches: np.ndarray) -> np.ndarray:
    n = len(patches)
    colonnes = int(np.ceil(np.sqrt(n)))
    lignes = int(np.ceil(n / colonnes))
    cote = patches.shape[1]
    grille = np.full((lignes * cote, colonnes * cote, 3), 255, np.uint8)
    for i, p in enumerate(patches):
        y, x = divmod(i, colonnes)
        grille[y * cote:(y + 1) * cote, x * cote:(x + 1) * cote] = p
    return grille


class Normaliseur:
    """Calibré une fois par lame, appliqué à chaque lot ; compte ce qu'il a pu normaliser."""

    def __init__(self):
        self.he = None
        self.max_c = None
        self.motif = None
        self.normalises = 0
        self.total = 0

    @property
    def pret(self) -> bool:
        return self.he is not None

    def calibrer(self, patches: np.ndarray) -> None:
        try:
            self.he, self.max_c = estimer_matrice(mosaique(patches))
        except ReferenceInstable as erreur:
            self.he, self.max_c, self.motif = None, None, f"référence instable : {erreur}"

    def appliquer_lot(self, patches: np.ndarray) -> np.ndarray:
        sortie = np.empty_like(patches)
        for i, p in enumerate(patches):
            sortie[i], ok = normaliser(p, self.he, self.max_c)
            self.normalises += int(ok)
        self.total += len(patches)
        return sortie

    def resume(self) -> dict:
        return {"methode": "macenko", "calibree": self.pret, "motif": self.motif,
                "patches_normalises": self.normalises, "patches_total": self.total,
                "he": self.he.round(4).tolist() if self.pret else None,
                "max_c": self.max_c.round(4).tolist() if self.pret else None,
                "reference": "torchstain (MIT)"}
