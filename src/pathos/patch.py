"""Grille de patches à une résolution cible, avec la fraction de tissu de chaque patch.

Les coordonnées sont celles du niveau 0 de la lame (coins supérieurs gauches, en
pixels). Le côté d'un patch au niveau 0 vaut `cote × (mpp cible / mpp de la lame)` :
c'est ce champ physique que l'encodeur verra une fois le patch ramené à `cote` pixels.
Sans échelle fiable, la grille est calculée au niveau 0 et l'état le dit.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .store import StoreLame, slug_patches


def config_patch(mpp_cible: float = 0.5, cote: int = 224, pas: int | None = None, tissu_min: float = 0.5) -> dict:
    return {"etape": "patch", "mpp_cible": mpp_cible, "cote": cote, "pas": pas or cote, "tissu_min": tissu_min}


def grille(largeur: int, hauteur: int, masque: np.ndarray, echelle_masque: float,
           cote_niveau0: int, pas_niveau0: int, tissu_min: float) -> tuple[np.ndarray, np.ndarray]:
    """Coordonnées (N, 2) et fraction de tissu (N,) des patches retenus."""
    xs = np.arange(0, max(0, largeur - cote_niveau0 + 1), pas_niveau0)
    ys = np.arange(0, max(0, hauteur - cote_niveau0 + 1), pas_niveau0)
    if not len(xs) or not len(ys):
        return np.zeros((0, 2), np.int32), np.zeros((0,), np.float32)
    # Image intégrale du masque : la fraction de tissu de chaque patch en temps constant.
    integrale = np.zeros((masque.shape[0] + 1, masque.shape[1] + 1), np.int64)
    integrale[1:, 1:] = np.cumsum(np.cumsum(masque.astype(np.int64), axis=0), axis=1)
    h, w = masque.shape
    x0 = np.clip((xs * echelle_masque).astype(int), 0, w)
    x1 = np.clip(np.maximum(x0 + 1, ((xs + cote_niveau0) * echelle_masque).astype(int)), 0, w)
    y0 = np.clip((ys * echelle_masque).astype(int), 0, h)
    y1 = np.clip(np.maximum(y0 + 1, ((ys + cote_niveau0) * echelle_masque).astype(int)), 0, h)
    sommes = integrale[np.ix_(y1, x1)] - integrale[np.ix_(y0, x1)] - integrale[np.ix_(y1, x0)] + integrale[np.ix_(y0, x0)]
    aires = np.outer(y1 - y0, x1 - x0)
    fractions = np.where(aires > 0, sommes / np.maximum(aires, 1), 0.0)
    iy, ix = np.nonzero(fractions >= tissu_min)
    coords = np.stack([xs[ix], ys[iy]], axis=1).astype(np.int32)
    return coords, fractions[iy, ix].astype(np.float32)


def apercu(vignette: np.ndarray, coords: np.ndarray, cote_niveau0: int, echelle: float) -> Image.Image:
    image = Image.fromarray(vignette).convert("RGB")
    dessin = ImageDraw.Draw(image)
    c = max(1, int(cote_niveau0 * echelle))
    for x, y in coords[:20000]:
        dessin.rectangle([x * echelle, y * echelle, x * echelle + c, y * echelle + c], outline=(179, 64, 58))
    dessin.text((8, 8), f"{len(coords)} patches", fill=(0, 0, 0))
    return image


def decouper(store: StoreLame, config: dict) -> tuple[list[str], dict]:
    attrs = store.attrs()
    largeur, hauteur = int(attrs["largeur"]), int(attrs["hauteur"])
    mpp = attrs.get("mpp")
    if mpp:
        facteur = config["mpp_cible"] / float(mpp)
        motif = None
    else:
        facteur = 1.0
        motif = "échelle inconnue : grille au niveau 0, sans correspondance physique"
    cote0 = max(1, int(round(config["cote"] * facteur)))
    pas0 = max(1, int(round(config["pas"] * facteur)))
    masque = store.lire_tableau("tissue", "mask")
    echelle = float(store.attrs("tissue").get("echelle_vignette") or store.attrs("thumbnails").get("echelle", 1.0))
    coords, fractions = grille(largeur, hauteur, masque, echelle, cote0, pas0, config["tissu_min"])
    slug = slug_patches(config["mpp_cible"], config["cote"])
    sous = f"patches/{slug}"
    store.ecrire_tableau(sous, "coords", coords, dtype=np.int32)
    store.ecrire_tableau(sous, "tissue_prop", fractions, dtype=np.float32)
    resume = {"slug": slug, "n_patches": int(len(coords)), "cote_niveau0": cote0, "pas_niveau0": pas0,
              "facteur_lecture": facteur, "mpp_lame": mpp, "motif_echelle": motif,
              "empreinte_masque": store.attrs("tissue").get("empreinte_geometrie")}
    store.ecrire_json(f"{sous}/config.json", {**config, **resume})
    store.ecrire_attrs(sous, resume)
    vignette = store.lire_tableau("thumbnails", "slide")
    apercu(vignette, coords, cote0, echelle).save(store.fichier("patches", slug, "overlay.png"))
    return ([f"{sous}/coords", f"{sous}/tissue_prop", f"{sous}/config.json", f"{sous}/overlay.png"], resume)
