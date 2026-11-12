"""Extraction de features par patch, une fois pour toutes.

Encodeurs : `hoptimus0` (H-optimus-0, Apache 2.0, Hugging Face gated, 1536 dimensions,
normalisation de la fiche Bioptimus), et deux encodeurs factices pour les tests, nommés
sans ambiguïté `fake1536` et `fake1024` (projection linéaire fixe de la miniature du
patch). Aucun encodeur non commercial n'est proposé. Les features sont écrites en
demi-précision dans `features/<slug>/<encodeur>/features`, avec leurs métadonnées.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

from .device import executer_avec_repli, precision_effective
from .ingest import Lame, verifier_source
from .normalize import Normaliseur
from .store import StoreLame, horodatage

ENCODEURS = {
    "hoptimus0": {"dimension": 1536, "cote": 224, "licence": "Apache-2.0",
                  "mean": (0.707223, 0.578729, 0.703617), "std": (0.211883, 0.230117, 0.177517),
                  "source": "https://huggingface.co/bioptimus/H-optimus-0"},
    "fake1536": {"dimension": 1536, "cote": 224, "licence": "test", "mean": None, "std": None, "source": "encodeur factice de test"},
    "fake1024": {"dimension": 1024, "cote": 224, "licence": "test", "mean": None, "std": None, "source": "encodeur factice de test"},
}


def config_extract(encodeur: str, slug: str, lot: int = 32, precision: str = "fp16", normaliser: bool = True) -> dict:
    if encodeur not in ENCODEURS:
        raise ValueError(f"Encodeur inconnu : {encodeur}. Choix : {', '.join(ENCODEURS)}")
    return {"etape": "extract", "encodeur": encodeur, "slug": slug, "lot": lot, "precision": precision,
            "normaliser": normaliser, "dimension": ENCODEURS[encodeur]["dimension"], "cote": ENCODEURS[encodeur]["cote"]}


class EncodeurFactice:
    """Projection linéaire fixe (graine 0) d'une miniature 16 x 16 du patch : déterministe,
    sans poids à télécharger, de la dimension voulue. Pour les tests seulement."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        rng = np.random.default_rng(0)
        self.projection = rng.standard_normal((16 * 16 * 3, dimension)).astype(np.float32) / 28.0
        self.empreinte_poids = hashlib.sha1(self.projection.tobytes()).hexdigest()[:12]

    def __call__(self, patches: np.ndarray, device: str) -> np.ndarray:
        from PIL import Image
        minis = np.stack([np.asarray(Image.fromarray(p).resize((16, 16), Image.BILINEAR)) for p in patches])
        x = minis.reshape(len(patches), -1).astype(np.float32) / 255.0 - 0.5
        return x @ self.projection


class EncodeurHOptimus0:
    """H-optimus-0 par timm, d'après la fiche publique : ViT-g/14, 224 px, 1536-d."""

    def __init__(self, precision: str, device: str):
        import timm
        import torch
        self.dimension = 1536
        self.modele = timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True,
                                        init_values=1e-5, dynamic_img_size=False)
        self.modele.eval().to(device)
        self.precision = precision
        spec = ENCODEURS["hoptimus0"]
        self.mean = torch.tensor(spec["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(spec["std"]).view(1, 3, 1, 1)
        etat = self.modele.state_dict()
        premiere = next(iter(etat.values()))
        self.empreinte_poids = hashlib.sha1(premiere.detach().cpu().numpy().tobytes()).hexdigest()[:12]

    def __call__(self, patches: np.ndarray, device: str) -> np.ndarray:
        import torch
        self.modele.to(device)
        x = torch.from_numpy(patches).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - self.mean) / self.std).to(device)
        with torch.no_grad():
            if self.precision == "fp16" and device.startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    sortie = self.modele(x)
            else:
                sortie = self.modele(x)
        return sortie.float().cpu().numpy()


def charger_encodeur(nom: str, precision: str, device: str):
    if nom == "hoptimus0":
        return EncodeurHOptimus0(precision, device)
    return EncodeurFactice(ENCODEURS[nom]["dimension"])


def extraire(store: StoreLame, config: dict, device: str = "cpu") -> tuple[list[str], dict]:
    chemin_lame = verifier_source(store)
    sous_patches = f"patches/{config['slug']}"
    coords = store.lire_tableau(sous_patches, "coords")
    cote0 = int(store.attrs(sous_patches)["cote_niveau0"])
    cote = config["cote"]
    precision = precision_effective(config["precision"], device)
    encodeur = charger_encodeur(config["encodeur"], precision, device)
    normaliseur = Normaliseur() if config.get("normaliser") else None
    lame = Lame(chemin_lame, store.attrs().get("mpp") if store.attrs().get("motif_echelle") == "échelle imposée par l'opérateur" else None)
    replis: list = []
    debut = time.perf_counter()
    duree_lecture = 0.0
    duree_normalisation = 0.0
    try:
        if normaliseur is not None and len(coords):
            # La matrice de coloration est estimée une fois par lame, sur une mosaïque de patches.
            indices = np.linspace(0, len(coords) - 1, num=min(64, len(coords))).astype(int)
            echantillon = np.stack([lame.region_reduite(int(x), int(y), cote0, cote) for x, y in coords[indices]])
            normaliseur.calibrer(echantillon)
        features = np.zeros((len(coords), encodeur.dimension), np.float32)

        def traiter(lot: int, dev: str):
            nonlocal duree_lecture, duree_normalisation
            for debut_lot in range(0, len(coords), lot):
                t0 = time.perf_counter()
                patches = np.stack([lame.region_reduite(int(x), int(y), cote0, cote) for x, y in coords[debut_lot:debut_lot + lot]])
                duree_lecture += time.perf_counter() - t0
                if normaliseur is not None and normaliseur.pret:
                    t0 = time.perf_counter()
                    patches = normaliseur.appliquer_lot(patches)
                    duree_normalisation += time.perf_counter() - t0
                features[debut_lot:debut_lot + len(patches)] = encodeur(patches, dev)
            return True

        _, lot_final, device_final = executer_avec_repli(traiter, config["lot"], device, replis)
    finally:
        lame.fermer()
    duree = time.perf_counter() - debut
    sous = f"features/{config['slug']}/{config['encodeur']}"
    store.ecrire_tableau(sous, "features", features, dtype=np.float16)
    resume = {"encodeur": config["encodeur"], "dimension": encodeur.dimension, "n_patches": int(len(coords)),
              "precision": precision, "device": device_final, "lot": lot_final, "replis": replis,
              "normalisation": (normaliseur.resume() if normaliseur else {"methode": "aucune"}),
              "empreinte_poids": encodeur.empreinte_poids, "licence": ENCODEURS[config["encodeur"]]["licence"],
              "source": ENCODEURS[config["encodeur"]]["source"], "extrait_le": horodatage(),
              "duree_s": round(duree, 3), "duree_lecture_s": round(duree_lecture, 3),
              "duree_normalisation_s": round(duree_normalisation, 3),
              "ms_par_patch": round(1000 * duree / max(1, len(coords)), 2)}
    store.ecrire_attrs(sous, resume)
    return ([f"{sous}/features"], resume)
