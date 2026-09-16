"""Masque tissulaire sur la vignette : Otsu sur la luminance, morphologie, export.

Fond clair : le fond est blanc et le tissu est plus sombre. Le seuil est calculé une fois
sur la vignette entière, puis le masque est nettoyé (ouverture, fermeture, remplissage
des petits trous, composantes minimales). Sorties : tableau booléen, PNG, GeoJSON de
polygones au niveau 0, image de contrôle superposée.
"""
from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw

from .store import StoreLame, empreinte_config


def config_tissue(aire_min_um2: float = 20000.0, fermeture_um: float = 50.0,
                  ouverture_um: float = 20.0, trou_max_um2: float = 50000.0) -> dict:
    return {"etape": "tissue", "methode": "otsu_luminance", "aire_min_um2": aire_min_um2,
            "fermeture_um": fermeture_um, "ouverture_um": ouverture_um, "trou_max_um2": trou_max_um2}


def _luminance(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    return 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]


def masque_tissu(vignette: np.ndarray, mpp_vignette: float | None, config: dict) -> tuple[np.ndarray, dict]:
    """Masque booléen à l'échelle de la vignette et détails du calcul."""
    from skimage import filters, morphology, measure
    lum = _luminance(vignette)
    seuil = float(filters.threshold_otsu(lum))
    masque = lum < seuil
    # Les pixels quasi blancs restent hors tissu même si Otsu a placé le seuil haut.
    masque &= lum < 235
    # Tailles physiques vers pixels de vignette ; sans mpp, valeurs en pixels raisonnables.
    px = (lambda um: max(1, int(round(um / mpp_vignette)))) if mpp_vignette else (lambda um: max(1, int(um / 10)))
    px2 = (lambda um2: max(1, int(round(um2 / (mpp_vignette ** 2))))) if mpp_vignette else (lambda um2: max(1, int(um2 / 100)))
    r_ouv, r_ferm = px(config["ouverture_um"]) // 2, px(config["fermeture_um"]) // 2
    # Ouverture puis fermeture avec un noyau elliptique (OpenCV, Apache 2.0) : des rayons
    # de plusieurs dizaines de pixels sur une vignette de 2 048 px restent instantanés.
    import cv2
    masque_u8 = masque.astype(np.uint8)
    if r_ouv > 0:
        noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ouv + 1, 2 * r_ouv + 1))
        masque_u8 = cv2.morphologyEx(masque_u8, cv2.MORPH_OPEN, noyau)
    if r_ferm > 0:
        noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ferm + 1, 2 * r_ferm + 1))
        masque_u8 = cv2.morphologyEx(masque_u8, cv2.MORPH_CLOSE, noyau)
    masque = masque_u8.astype(bool)
    masque = morphology.remove_small_holes(masque, area_threshold=px2(config["trou_max_um2"]))
    masque = morphology.remove_small_objects(masque, min_size=px2(config["aire_min_um2"]))
    etiquettes = measure.label(masque, connectivity=2)
    details = {"seuil_otsu": seuil, "couverture": float(masque.mean()),
               "composantes": int(etiquettes.max()), "rayon_ouverture_px": r_ouv,
               "rayon_fermeture_px": r_ferm}
    return masque, details


def polygones_geojson(masque: np.ndarray, echelle: float, nom: str) -> dict:
    """Contours du masque en polygones GeoJSON, coordonnées en pixels du niveau 0."""
    from skimage import measure
    contours = measure.find_contours(masque.astype(np.uint8), 0.5)
    entites = []
    for i, contour in enumerate(contours):
        if len(contour) < 4:
            continue
        # find_contours rend (ligne, colonne) ; GeoJSON attend (x, y) au niveau 0.
        points = [[round(float(c) / echelle, 1), round(float(l) / echelle, 1)] for l, c in contour[::max(1, len(contour) // 2000)]]
        if points[0] != points[-1]:
            points.append(points[0])
        entites.append({"type": "Feature", "id": i,
                        "properties": {"objectType": "annotation", "classification": {"name": "Tissue"}, "source": "pathos tissue"},
                        "geometry": {"type": "Polygon", "coordinates": [points]}})
    return {"type": "FeatureCollection", "name": nom, "features": entites}


def superposition(vignette: np.ndarray, masque: np.ndarray) -> Image.Image:
    image = Image.fromarray(vignette).convert("RGBA")
    couche = np.zeros((*masque.shape, 4), np.uint8)
    couche[masque] = (46, 125, 79, 90)
    calque = Image.fromarray(couche)
    image.alpha_composite(calque)
    ImageDraw.Draw(image).text((8, 8), "masque tissu (vert)", fill=(0, 0, 0, 255))
    return image.convert("RGB")


def segmenter(store: StoreLame, config: dict) -> tuple[list[str], dict]:
    vignette = store.lire_tableau("thumbnails", "slide")
    echelle = float(store.attrs("thumbnails").get("echelle", 1.0))
    mpp = store.attrs().get("mpp")
    mpp_vignette = (mpp / echelle) if mpp else None
    masque, details = masque_tissu(vignette, mpp_vignette, config)
    store.ecrire_tableau("tissue", "mask", masque, dtype=bool)
    Image.fromarray((masque * 255).astype(np.uint8)).save(store.fichier("tissue", "mask.png"))
    geo = polygones_geojson(masque, echelle, store.nom)
    with open(store.fichier("tissue", "tissue.geojson"), "w", encoding="utf-8") as flux:
        json.dump(geo, flux)
    superposition(vignette, masque).save(store.fichier("tissue", "overlay.png"))
    resume = {**details, "polygones": len(geo["features"]), "echelle_vignette": echelle,
              "empreinte_geometrie": empreinte_config({"c": details["couverture"], "n": details["composantes"],
                                                        "s": round(details["seuil_otsu"], 3)})}
    store.ecrire_json("tissue/config.json", {**config, **resume})
    store.ecrire_attrs("tissue", resume)
    return (["tissue/mask", "tissue/mask.png", "tissue/tissue.geojson", "tissue/overlay.png", "tissue/config.json"], resume)
