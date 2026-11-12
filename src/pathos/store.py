"""Un store par lame : un dossier Zarr (format 2) qui contient tout ce que le pipeline
produit pour cette lame, lisible sans le logiciel.

Les pixels ne sont pas copiés : le store référence le fichier de scanner d'origine par
son chemin, sa taille, sa date et une empreinte courte, et refuse de continuer si le
fichier a changé. Voir docs/DESIGN.md, section 1.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import zarr

VERSION_SCHEMA = 1
VERSION_PATHOS = "2.0.0a1"
EXTENSION_STORE = ".zarr"


def horodatage() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def ecrire_json_atomique(chemin: Path, donnees) -> None:
    """Un fichier écrit en entier ou pas du tout."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_name(f"{chemin.name}.{os.getpid()}.tmp")
    with open(temporaire, "w", encoding="utf-8") as flux:
        json.dump(donnees, flux, ensure_ascii=False, indent=2, default=_json_defaut)
        flux.flush()
        os.fsync(flux.fileno())
    os.replace(temporaire, chemin)


def lire_json(chemin: Path, defaut=None):
    chemin = Path(chemin)
    if not chemin.exists():
        return defaut
    try:
        with open(chemin, encoding="utf-8") as flux:
            return json.load(flux)
    except (OSError, ValueError):
        return defaut


def _json_defaut(objet):
    if isinstance(objet, (np.integer,)):
        return int(objet)
    if isinstance(objet, (np.floating,)):
        return float(objet)
    if isinstance(objet, np.ndarray):
        return objet.tolist()
    if isinstance(objet, Path):
        return str(objet)
    raise TypeError(f"Non sérialisable : {type(objet).__name__}")


def empreinte_config(config: dict) -> str:
    """Empreinte courte et stable d'une configuration (clés triées, flottants arrondis)."""
    def canon(v):
        if isinstance(v, float):
            return round(v, 6)
        if isinstance(v, dict):
            return {k: canon(v[k]) for k in sorted(v)}
        if isinstance(v, (list, tuple)):
            return [canon(x) for x in v]
        return v
    brut = json.dumps(canon(config), sort_keys=True, ensure_ascii=False, default=_json_defaut)
    return hashlib.sha256(brut.encode("utf-8")).hexdigest()[:12]


def empreinte_fichier(chemin: Path, octets: int = 1 << 20) -> str:
    """Empreinte rapide d'un gros fichier : taille, date, tête et queue d'un mégaoctet.

    Une lame de scanner pèse des gigaoctets ; la hacher entièrement à chaque commande
    coûterait plus que l'étape elle-même. Tête, queue et taille suffisent à détecter un
    remplacement ou une troncature.
    """
    chemin = Path(chemin)
    h = hashlib.sha256()
    if chemin.is_dir():
        # série DICOM : chaque fichier compte
        for fichier in sorted(chemin.iterdir()):
            if fichier.is_file():
                h.update(fichier.name.encode())
                h.update(str(fichier.stat().st_size).encode())
        return h.hexdigest()[:16]
    stat = chemin.stat()
    h.update(str(stat.st_size).encode())
    with open(chemin, "rb") as flux:
        h.update(flux.read(octets))
        if stat.st_size > 2 * octets:
            flux.seek(-octets, os.SEEK_END)
            h.update(flux.read(octets))
    return h.hexdigest()[:16]


def nom_de_store(chemin_lame: Path) -> str:
    """Nom du store : le nom du fichier sans extension, nettoyé pour le système de fichiers."""
    base = Path(chemin_lame).name
    if not Path(chemin_lame).is_dir():
        base = Path(base).stem
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base) + EXTENSION_STORE


def slug_patches(mpp: float, cote: int) -> str:
    return f"{mpp:g}mpp_{cote}px"


class StoreLame:
    """Accès au store d'une lame : groupes, tableaux, métadonnées, fichiers annexes."""

    def __init__(self, chemin: Path):
        self.chemin = Path(chemin)

    # -- création et ouverture -------------------------------------------------------

    @classmethod
    def creer(cls, dossier_travail: Path, chemin_lame: Path) -> "StoreLame":
        store = cls(Path(dossier_travail) / nom_de_store(chemin_lame))
        store.chemin.mkdir(parents=True, exist_ok=True)
        groupe = zarr.open_group(str(store.chemin), mode="a", zarr_format=2)
        if "version_schema" not in groupe.attrs:
            groupe.attrs.update({
                "version_schema": VERSION_SCHEMA,
                "version_pathos": VERSION_PATHOS,
                "cree_le": horodatage(),
            })
        return store

    @property
    def existe(self) -> bool:
        return (self.chemin / ".zgroup").exists()

    @property
    def nom(self) -> str:
        return self.chemin.name[: -len(EXTENSION_STORE)] if self.chemin.name.endswith(EXTENSION_STORE) else self.chemin.name

    def groupe(self, sous_chemin: str = "", mode: str = "a"):
        racine = zarr.open_group(str(self.chemin), mode=mode, zarr_format=2)
        if not sous_chemin:
            return racine
        if mode == "r":
            return racine[sous_chemin]
        return racine.require_group(sous_chemin)

    # -- métadonnées ---------------------------------------------------------------

    def attrs(self, sous_chemin: str = "") -> dict:
        try:
            return dict(self.groupe(sous_chemin, mode="r").attrs)
        except (KeyError, FileNotFoundError):
            return {}

    def ecrire_attrs(self, sous_chemin: str, valeurs: dict) -> None:
        groupe = self.groupe(sous_chemin)
        groupe.attrs.update(json.loads(json.dumps(valeurs, default=_json_defaut)))

    # -- tableaux ------------------------------------------------------------------

    def ecrire_tableau(self, sous_chemin: str, nom: str, tableau: np.ndarray, dtype=None) -> None:
        tableau = np.asarray(tableau)
        if dtype is not None:
            tableau = tableau.astype(dtype)
        groupe = self.groupe(sous_chemin)
        forme = tableau.shape if tableau.ndim else (1,)
        chunks = tuple(min(d, c) for d, c in zip(forme, (4096,) + (max(1, forme[1]) if len(forme) > 1 else 1,) + forme[2:]))
        sortie = groupe.create_array(nom, shape=forme, dtype=tableau.dtype, chunks=chunks, overwrite=True)
        sortie[...] = tableau.reshape(forme)

    def lire_tableau(self, sous_chemin: str, nom: str) -> np.ndarray:
        groupe = self.groupe(sous_chemin, mode="r")
        return groupe[nom][...]

    def tableau_existe(self, sous_chemin: str, nom: str) -> bool:
        return (self.chemin / sous_chemin / nom / ".zarray").exists() if sous_chemin else (self.chemin / nom / ".zarray").exists()

    # -- fichiers annexes ------------------------------------------------------------

    def fichier(self, *parties: str) -> Path:
        chemin = self.chemin.joinpath(*parties)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        return chemin

    def ecrire_json(self, relatif: str, donnees) -> None:
        ecrire_json_atomique(self.chemin / relatif, donnees)

    def lire_json(self, relatif: str, defaut=None):
        return lire_json(self.chemin / relatif, defaut)

    def existe_fichier(self, relatif: str) -> bool:
        return (self.chemin / relatif).exists()

    # -- arborescence humaine ----------------------------------------------------------

    def rafraichir_structure(self) -> None:
        """Un fichier texte qui décrit le store, régénéré après chaque étape."""
        lignes = [f"{self.chemin.name}/", f"  (Pathos Pro {VERSION_PATHOS}, schéma {VERSION_SCHEMA}, {horodatage()})"]
        for racine, dossiers, fichiers in os.walk(self.chemin):
            rel = os.path.relpath(racine, self.chemin)
            profondeur = 0 if rel == "." else rel.count(os.sep) + 1
            dossiers.sort()
            fichiers.sort()
            if rel != ".":
                nom = os.path.basename(racine)
                if (Path(racine) / ".zarray").exists():
                    meta = lire_json(Path(racine) / ".zarray", {})
                    lignes.append(f"{'  ' * profondeur}{nom}  tableau {meta.get('shape')} {meta.get('dtype')}")
                    dossiers[:] = []
                    continue
                lignes.append(f"{'  ' * profondeur}{nom}/")
            for fichier in fichiers:
                if fichier.startswith(".z") or fichier.endswith(".tmp") or fichier == "structure.txt":
                    continue
                taille = (Path(racine) / fichier).stat().st_size
                lignes.append(f"{'  ' * (profondeur + 1)}{fichier}  {taille} octets")
        contenu = "\n".join(lignes) + "\n"
        temporaire = self.chemin / f"structure.txt.{os.getpid()}.tmp"
        temporaire.write_text(contenu, encoding="utf-8")
        os.replace(temporaire, self.chemin / "structure.txt")


def stores_du_dossier(dossier_travail: Path, filtre: str | None = None) -> list[StoreLame]:
    """Les stores d'un dossier de travail, triés par nom, filtrés par sous-chaîne ou motif."""
    dossier_travail = Path(dossier_travail)
    if not dossier_travail.is_dir():
        return []
    stores = [StoreLame(p) for p in sorted(dossier_travail.iterdir())
              if p.is_dir() and p.name.endswith(EXTENSION_STORE) and (p / ".zgroup").exists()]
    if filtre:
        motif = re.compile(filtre.replace("*", ".*"))
        stores = [s for s in stores if filtre in s.nom or motif.fullmatch(s.nom)]
    return stores
