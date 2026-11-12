"""Ingestion : ouvrir la lame, lire son échelle, écrire la vignette dans le store.

Les pixels restent dans le fichier du scanner. Le store garde le chemin, une empreinte
du fichier, le mpp lu et sa plausibilité, la vignette. Formats : ceux qu'OpenSlide lit
(Aperio, Hamamatsu, 3DHISTECH, Leica, Ventana, TIFF pyramidal, DICOM WSI par dossier).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

from .store import StoreLame, empreinte_fichier, horodatage

EXTENSIONS_LAME = (".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".vms", ".bif", ".dcm")
MPP_MIN, MPP_MAX = 0.05, 2.0        # sous la diffraction optique ; au-delà, un noyau tient dans un pixel
COTE_VIGNETTE = 2048


def serie_dicom(chemin: Path) -> list[Path]:
    chemin = Path(chemin)
    if not chemin.is_dir():
        return []
    return sorted(p for p in chemin.iterdir() if p.suffix.lower() == ".dcm")


def est_lame(chemin: Path) -> bool:
    chemin = Path(chemin)
    if chemin.is_dir():
        return bool(serie_dicom(chemin))
    return chemin.suffix.lower() in EXTENSIONS_LAME


def dossier_compagnon_mirax(chemin: Path) -> bool:
    """Le dossier de données d'un fichier .mrxs n'est pas une lame."""
    chemin = Path(chemin)
    return chemin.is_dir() and (chemin.with_suffix(".mrxs").exists() or (chemin / "Slidedat.ini").exists())


def recenser_lames(dossier: Path) -> list[Path]:
    """Lames d'un dossier, un niveau de sous-dossiers compris, sans dossiers compagnons."""
    dossier = Path(dossier)
    lames = []
    for entree in sorted(dossier.iterdir()):
        if entree.name.startswith("."):
            continue
        if est_lame(entree):
            lames.append(entree)
        elif entree.is_dir() and not dossier_compagnon_mirax(entree):
            for sous in sorted(entree.iterdir()):
                if est_lame(sous):
                    lames.append(sous)
    return lames


class Lame:
    """Une lame ouverte par OpenSlide, avec échelle contrôlée."""

    def __init__(self, chemin: Path, mpp_impose: float | None = None):
        import openslide
        self.chemin = Path(chemin)
        fichier = self.chemin
        if self.chemin.is_dir():
            serie = serie_dicom(self.chemin)
            if not serie:
                raise FileNotFoundError(f"Aucun fichier .dcm dans {self.chemin}")
            fichier = serie[0]
        self.format = openslide.OpenSlide.detect_format(str(fichier))
        self._lame = openslide.OpenSlide(str(fichier))
        self.largeur, self.hauteur = self._lame.dimensions
        self.niveaux = self._lame.level_count
        self.reductions = [float(d) for d in self._lame.level_downsamples]
        declare = self._lame.properties.get(openslide.PROPERTY_NAME_MPP_X)
        self.mpp_declare = float(declare) if declare else None
        self.mpp, self.motif_echelle = self._echelle(mpp_impose)
        self.proprietes_sensibles = [c for c in self._lame.properties
                                     if any(m in c.lower() for m in ("patient", "filename", "title", "date", "user", "comment", "barcode", "accession"))]

    def _echelle(self, impose):
        if impose:
            return float(impose), "échelle imposée par l'opérateur"
        mpp = self.mpp_declare
        if mpp is None:
            return None, "aucune échelle dans le fichier"
        if not MPP_MIN <= mpp <= MPP_MAX:
            return None, f"échelle déclarée {mpp} hors des bornes plausibles [{MPP_MIN} ; {MPP_MAX}]"
        return mpp, None

    def region(self, x: int, y: int, largeur: int, hauteur: int, niveau: int = 0) -> np.ndarray:
        vue = self._lame.read_region((int(x), int(y)), int(niveau), (int(largeur), int(hauteur)))
        return np.asarray(vue.convert("RGB"))

    def region_reduite(self, x: int, y: int, cote_niveau0: int, cote_sortie: int) -> np.ndarray:
        """Carré de `cote_niveau0` px lu au niveau de pyramide le plus proche, ramené à `cote_sortie`."""
        facteur = max(1.0, cote_niveau0 / cote_sortie)
        niveau = self._lame.get_best_level_for_downsample(facteur)
        reduction = self.reductions[niveau]
        cote_niveau = max(1, int(round(cote_niveau0 / reduction)))
        image = self.region(x, y, cote_niveau, cote_niveau, niveau)
        if cote_niveau != cote_sortie:
            image = np.asarray(Image.fromarray(image).resize((cote_sortie, cote_sortie), Image.BILINEAR))
        return image

    def vignette(self, cote_max: int = COTE_VIGNETTE) -> tuple[np.ndarray, float]:
        ratio = min(cote_max / self.largeur, cote_max / self.hauteur, 1.0)
        taille = (max(1, int(self.largeur * ratio)), max(1, int(self.hauteur * ratio)))
        image = np.asarray(self._lame.get_thumbnail(taille).convert("RGB"))
        return image, image.shape[1] / self.largeur

    def fermer(self) -> None:
        self._lame.close()


def config_ingest(mpp_impose: float | None) -> dict:
    return {"etape": "ingest", "mpp_impose": mpp_impose, "cote_vignette": COTE_VIGNETTE}


def ingerer(store: StoreLame, config: dict, chemin_lame: Path) -> tuple[list[str], dict]:
    """Écrit source, échelle et vignette dans le store."""
    chemin_lame = Path(chemin_lame).resolve()
    lame = Lame(chemin_lame, config.get("mpp_impose"))
    try:
        vignette, echelle = lame.vignette(config.get("cote_vignette", COTE_VIGNETTE))
        stat = chemin_lame.stat() if chemin_lame.is_file() else None
        store.ecrire_attrs("", {
            "nom": store.nom,
            "source": {"chemin": str(chemin_lame), "octets": stat.st_size if stat else None,
                       "modifie_le": stat.st_mtime if stat else None,
                       "empreinte": empreinte_fichier(chemin_lame), "format": lame.format,
                       "serie_dicom": chemin_lame.is_dir()},
            "largeur": lame.largeur, "hauteur": lame.hauteur, "niveaux": lame.niveaux,
            "reductions": lame.reductions,
            "mpp_declare": lame.mpp_declare, "mpp": lame.mpp, "motif_echelle": lame.motif_echelle,
            "proprietes_sensibles": lame.proprietes_sensibles,
            "ingere_le": horodatage(),
        })
        store.ecrire_tableau("thumbnails", "slide", vignette, dtype=np.uint8)
        store.ecrire_attrs("thumbnails", {"echelle": echelle, "cote_max": config.get("cote_vignette", COTE_VIGNETTE)})
        Image.fromarray(vignette).save(store.fichier("thumbnails", "slide.png"))
    finally:
        lame.fermer()
    return (["thumbnails/slide.png", "thumbnails/slide"],
            {"mpp": lame.mpp, "motif_echelle": lame.motif_echelle, "largeur": lame.largeur,
             "hauteur": lame.hauteur, "format": lame.format})


def verifier_source(store: StoreLame) -> Path:
    """Chemin de la lame d'origine, après contrôle qu'elle n'a pas changé depuis l'ingestion."""
    source = store.attrs().get("source") or {}
    chemin = Path(source.get("chemin", ""))
    if not chemin.exists():
        raise FileNotFoundError(f"Lame d'origine introuvable : {chemin}")
    if empreinte_fichier(chemin) != source.get("empreinte"):
        raise RuntimeError(f"La lame d'origine a changé depuis l'ingestion : {chemin}. Relancer ingest --force.")
    return chemin
