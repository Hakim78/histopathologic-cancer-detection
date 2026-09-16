"""Prédiction de lame : ABMIL verrouillé, MC Dropout, attention, plus grand foyer en mm.

Un chargeur par encodeur : les poids verrouillés (UNI, 1 024 dimensions, 361 346
paramètres, AUC 0,9954 sur 129 lames Camelyon16) ne s'appliquent qu'à des features de
cette dimension ; aucune projection n'est bricolée. Le modèle pour H-optimus-0
(1 536 dimensions) sera celui réentraîné par l'expérience B ; tant qu'il n'existe pas,
`predict` refuse avec un message clair. Le seuil de décision est celui des performances
publiées, 0,50, et n'est pas réglable.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .store import StoreLame, horodatage

RACINE = Path(__file__).resolve().parents[2]
SEUIL_DECISION = 0.50
MODELES = {
    "abmil_uni_v1": {
        "dimension": 1024, "encodeurs": ("uni_v1", "fake1024"),
        "poids": [RACINE / "evaluation_pro/wsi_step2_cv/abmil_uni_fold0.pt",
                  RACINE / "kaggle_v2/evaluation_pro/wsi_step2_cv/abmil_uni_fold0.pt"],
        "note": "pipeline verrouillé, features UNI 1024-d (UNI est interdit dans le produit : ce modèle sert de référence)",
    },
    "abmil_hoptimus0": {
        "dimension": 1536, "encodeurs": ("hoptimus0", "fake1536"),
        "poids": [RACINE / "experiments/pipeline_v2/poids/abmil_hoptimus0.pt"],
        "note": "à entraîner par l'expérience B ; absent tant que ce n'est pas fait",
    },
}


def config_predict(modele: str, encodeur: str, slug: str, passes_mc: int = 20, seuil_attention: float = 0.5,
                   seuil_incertitude: float = 0.05) -> dict:
    if modele not in MODELES:
        raise ValueError(f"Modèle inconnu : {modele}. Choix : {', '.join(MODELES)}")
    if encodeur not in MODELES[modele]["encodeurs"]:
        raise ValueError(f"Le modèle {modele} attend des features {MODELES[modele]['encodeurs']} "
                         f"({MODELES[modele]['dimension']} dimensions), pas {encodeur}.")
    return {"etape": "predict", "modele": modele, "encodeur": encodeur, "slug": slug, "passes_mc": passes_mc,
            "seuil_decision": SEUIL_DECISION, "seuil_attention": seuil_attention,
            "seuil_incertitude": seuil_incertitude, "dimension": MODELES[modele]["dimension"]}


def construire_abmil(dimension: int, cachee: int = 256, dropout: float = 0.25):
    """Réseau d'attention à porte, même topologie que le checkpoint verrouillé."""
    import torch.nn as nn

    class AttentionPorte(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention_V = nn.Sequential(nn.Linear(cachee, cachee // 2), nn.Tanh())
            self.attention_U = nn.Sequential(nn.Linear(cachee, cachee // 2), nn.Sigmoid())
            self.attention_w = nn.Linear(cachee // 2, 1)
            self.dropout = nn.Dropout(dropout)

        def forward(self, h):
            a = self.attention_w(self.dropout(self.attention_V(h) * self.attention_U(h)))
            return a.softmax(dim=0)

    class ABMIL(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature_extractor = nn.Sequential(nn.Linear(dimension, cachee), nn.ReLU(), nn.Dropout(dropout))
            self.attention = AttentionPorte()
            self.classifier = nn.Sequential(nn.Linear(cachee, cachee // 2), nn.ReLU(), nn.Dropout(dropout),
                                            nn.Linear(cachee // 2, 1))

        def forward(self, sac):
            h = self.feature_extractor(sac)
            a = self.attention(h)
            z = (a * h).sum(dim=0, keepdim=True)
            return self.classifier(z).squeeze(), a.squeeze(-1)

    return ABMIL()


def charger_modele(nom: str, device: str):
    import torch
    spec = MODELES[nom]
    chemin = next((p for p in spec["poids"] if p.exists()), None)
    if chemin is None:
        raise FileNotFoundError(f"Poids du modèle {nom} introuvables ({spec['note']}). Cherché : "
                                + "; ".join(str(p) for p in spec["poids"]))
    charge = torch.load(chemin, map_location="cpu")
    etat = charge.get("state_dict", charge) if isinstance(charge, dict) else charge
    modele = construire_abmil(spec["dimension"])
    modele.load_state_dict(etat, strict=True)
    modele.to(device)
    parametres = sum(p.numel() for p in modele.parameters())
    empreinte = hashlib.sha256(chemin.read_bytes()).hexdigest()[:16]
    return modele, {"chemin": str(chemin), "parametres": parametres, "empreinte": empreinte}


def activer_dropout(modele) -> None:
    import torch.nn as nn
    modele.eval()
    for module in modele.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def plus_grand_foyer(coords: np.ndarray, poids: np.ndarray, seuil: float, cote0: int, pas0: int, mpp: float | None) -> dict:
    """Plus grand groupe de patches contigus dont le poids normalisé dépasse `seuil`.

    Adjacence à 8 voisins sur la grille ; diamètre = plus grande distance entre deux
    patches du groupe plus un côté, en pixels du niveau 0, converti en millimètres.
    """
    if len(coords) == 0:
        return {"patches": 0, "diametre_mm": None, "motif": "aucun patch"}
    normalise = poids / max(float(poids.max()), 1e-12)
    retenus = np.nonzero(normalise >= seuil)[0]
    if len(retenus) == 0:
        return {"patches": 0, "diametre_mm": 0.0 if mpp else None, "motif": "aucun patch au-dessus du seuil"}
    grille = {(int(coords[i, 0] // pas0), int(coords[i, 1] // pas0)): i for i in retenus}
    vus, meilleur = set(), []
    for cle in grille:
        if cle in vus:
            continue
        pile, composante = [cle], []
        vus.add(cle)
        while pile:
            cx, cy = pile.pop()
            composante.append(grille[(cx, cy)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    voisin = (cx + dx, cy + dy)
                    if voisin in grille and voisin not in vus:
                        vus.add(voisin)
                        pile.append(voisin)
        if len(composante) > len(meilleur):
            meilleur = composante
    points = coords[meilleur].astype(np.float64)
    if len(points) == 1:
        diametre_px = float(cote0)
    else:
        d2 = ((points[:, None, :] - points[None, :, :]) ** 2).sum(-1)
        diametre_px = float(np.sqrt(d2.max())) + cote0
    x0, y0 = points.min(0)
    x1, y1 = points.max(0) + cote0
    return {"patches": int(len(meilleur)), "diametre_px": round(diametre_px, 1),
            "diametre_mm": round(diametre_px * mpp / 1000.0, 3) if mpp else None,
            "boite_niveau0": [int(x0), int(y0), int(x1), int(y1)],
            "motif": None if mpp else "échelle inconnue : longueur non calculable"}


def predire(store: StoreLame, config: dict, device: str = "cpu") -> tuple[list[str], dict]:
    import torch
    sous_features = f"features/{config['slug']}/{config['encodeur']}"
    features = store.lire_tableau(sous_features, "features").astype(np.float32)
    if features.shape[1] != config["dimension"]:
        raise ValueError(f"Features de dimension {features.shape[1]}, le modèle {config['modele']} attend {config['dimension']}.")
    sous_patches = f"patches/{config['slug']}"
    coords = store.lire_tableau(sous_patches, "coords")
    attrs_patches = store.attrs(sous_patches)
    modele, infos_modele = charger_modele(config["modele"], device)
    sac = torch.from_numpy(features).to(device)
    modele.eval()
    with torch.no_grad():
        logit, attention = modele(sac)
        score = float(torch.sigmoid(logit))
        attention = attention.cpu().numpy().astype(np.float32)
        activer_dropout(modele)
        scores_mc = np.array([float(torch.sigmoid(modele(sac)[0])) for _ in range(int(config["passes_mc"]))], np.float32)
        modele.eval()
    ecart_type = float(scores_mc.std()) if len(scores_mc) else 0.0
    change_de_cote = bool(len(scores_mc) and (scores_mc.min() < SEUIL_DECISION <= scores_mc.max()))
    incertaine = change_de_cote or ecart_type > config["seuil_incertitude"]
    mpp = store.attrs().get("mpp")
    foyer = plus_grand_foyer(coords, attention, config["seuil_attention"], int(attrs_patches["cote_niveau0"]),
                             int(attrs_patches["pas_niveau0"]), float(mpp) if mpp else None)
    sous = f"predict/{config['slug']}/{config['encodeur']}/{config['modele']}"
    store.ecrire_tableau(sous, "attention", attention, dtype=np.float32)
    store.ecrire_tableau(sous, "mc_scores", scores_mc, dtype=np.float32)
    resume = {
        "score": round(score, 6), "decision": int(score >= SEUIL_DECISION), "seuil_decision": SEUIL_DECISION,
        "mc": {"passes": int(config["passes_mc"]), "moyenne": round(float(scores_mc.mean()), 6) if len(scores_mc) else None,
               "ecart_type": round(ecart_type, 6), "change_de_cote": change_de_cote,
               "seuil_ecart_type": config["seuil_incertitude"]},
        "routee_incertain": bool(incertaine),
        "foyer_principal": foyer,
        "n_patches": int(len(coords)), "modele": {**infos_modele, "nom": config["modele"]},
        "encodeur": config["encodeur"], "device": device, "predit_le": horodatage(),
        "rappel": "aucune catégorie pN : la classification appartient au pathologiste",
    }
    store.ecrire_json(f"{sous}/prediction.json", resume)
    store.ecrire_attrs(sous, {"score": resume["score"], "decision": resume["decision"], "routee_incertain": resume["routee_incertain"]})
    return ([f"{sous}/attention", f"{sous}/mc_scores", f"{sous}/prediction.json"], resume)
