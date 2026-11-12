"""Rapport par lame : report.json et summary.png ; rapport de lot : cohort.csv."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .store import StoreLame, VERSION_PATHOS, horodatage, lire_json


def config_report(slug: str, encodeur: str, modele: str) -> dict:
    return {"etape": "report", "slug": slug, "encodeur": encodeur, "modele": modele}


def carte_attention(store: StoreLame, slug: str, attention: np.ndarray) -> Image.Image:
    """Attention par patch peinte sur la vignette, une seule teinte, légende sur l'image."""
    vignette = store.lire_tableau("thumbnails", "slide")
    echelle = float(store.attrs("thumbnails").get("echelle", 1.0))
    coords = store.lire_tableau(f"patches/{slug}", "coords")
    cote0 = int(store.attrs(f"patches/{slug}")["cote_niveau0"])
    image = Image.fromarray(vignette).convert("RGBA")
    calque = Image.new("RGBA", image.size, (0, 0, 0, 0))
    dessin = ImageDraw.Draw(calque)
    if len(attention):
        normalisee = attention / max(float(attention.max()), 1e-12)
        c = max(1, int(cote0 * echelle))
        for (x, y), a in zip(coords, normalisee):
            alpha = int(30 + 200 * float(a))
            dessin.rectangle([x * echelle, y * echelle, x * echelle + c, y * echelle + c], fill=(179, 64, 58, alpha))
    image.alpha_composite(calque)
    dessin = ImageDraw.Draw(image)
    dessin.rectangle([0, image.height - 22, image.width, image.height], fill=(255, 255, 255, 230))
    dessin.text((8, image.height - 18), "Attention ABMIL par patch, rouge clair = faible, rouge dense = forte (max de la lame = 1)", fill=(0, 0, 0, 255))
    return image.convert("RGB")


def resume_png(store: StoreLame, slug: str, prediction: dict, attention: np.ndarray) -> Image.Image:
    vignette = Image.fromarray(store.lire_tableau("thumbnails", "slide")).convert("RGB")
    masque = Image.open(store.fichier("tissue", "overlay.png")).convert("RGB")
    carte = carte_attention(store, slug, attention)
    largeur = 420
    def redim(im):
        return im.resize((largeur, max(1, int(im.height * largeur / im.width))))
    panneaux = [redim(vignette), redim(masque), redim(carte)]
    hauteur = max(p.height for p in panneaux)
    sortie = Image.new("RGB", (largeur * 3 + 40, hauteur + 150), (255, 255, 255))
    for i, p in enumerate(panneaux):
        sortie.paste(p, (10 + i * (largeur + 10), 130))
    dessin = ImageDraw.Draw(sortie)
    foyer = prediction.get("foyer_principal", {})
    mc = prediction.get("mc", {})
    lignes = [
        f"Pathos Pro {VERSION_PATHOS}  |  lame {store.nom}",
        f"Score de lame {prediction['score']:.3f}  |  décision au seuil {prediction['seuil_decision']:.2f} : "
        f"{'positive' if prediction['decision'] else 'négative'}  |  {'ROUTÉE EN INCERTAIN' if prediction['routee_incertain'] else 'stable'} "
        f"(MC {mc.get('passes')} passes, écart-type {mc.get('ecart_type', 0):.3f})",
        f"Plus grand foyer d'attention : {foyer.get('patches', 0)} patches contigus, "
        + (f"{foyer['diametre_mm']:.2f} mm" if foyer.get("diametre_mm") is not None else "longueur non calculable")
        + "  |  aucune catégorie pN, la classification appartient au pathologiste",
        f"Modèle {prediction['modele']['nom']} ({prediction['modele']['parametres']} paramètres, empreinte {prediction['modele']['empreinte']})"
        f"  |  encodeur {prediction['encodeur']}  |  {prediction['n_patches']} patches  |  {prediction['predit_le']}",
        "Outil d'aide à la relecture, non contraignant : le pathologiste valide et signe.",
    ]
    for i, ligne in enumerate(lignes):
        dessin.text((10, 10 + 22 * i), ligne, fill=(0, 0, 0))
    for i, titre in enumerate(("vignette", "masque tissulaire", "attention ABMIL")):
        dessin.text((10 + i * (largeur + 10), 115), titre, fill=(90, 90, 90))
    return sortie


def rapporter(store: StoreLame, config: dict) -> tuple[list[str], dict]:
    sous = f"predict/{config['slug']}/{config['encodeur']}/{config['modele']}"
    prediction = store.lire_json(f"{sous}/prediction.json")
    if not prediction:
        raise FileNotFoundError(f"Aucune prédiction dans {sous} : lancer predict d'abord.")
    attention = store.lire_tableau(sous, "attention")
    etat = lire_json(store.chemin / "state.json", {}) or {}
    temps = {nom: (e.get("duree_s")) for nom, e in (etat.get("etapes") or {}).items()}
    rapport = {
        "lame": store.nom, "version_pathos": VERSION_PATHOS, "genere_le": horodatage(),
        "source": store.attrs().get("source"), "mpp": store.attrs().get("mpp"),
        "motif_echelle": store.attrs().get("motif_echelle"),
        "tissue": store.attrs("tissue"), "patches": store.attrs(f"patches/{config['slug']}"),
        "features": store.attrs(f"features/{config['slug']}/{config['encodeur']}"),
        "prediction": prediction, "temps_par_etape_s": temps,
    }
    store.ecrire_json("report.json", rapport)
    resume_png(store, config["slug"], prediction, attention).save(store.fichier("summary.png"))
    carte_attention(store, config["slug"], attention).save(store.fichier("attention.png"))
    return (["report.json", "summary.png", "attention.png"],
            {"score": prediction["score"], "decision": prediction["decision"], "routee_incertain": prediction["routee_incertain"]})


def cohorte_csv(dossier_travail: Path, stores: list[StoreLame]) -> Path:
    """Une ligne par lame, à partir des report.json présents."""
    chemin = Path(dossier_travail) / "cohort.csv"
    colonnes = ["lame", "score", "decision", "routee_incertain", "mc_ecart_type", "foyer_patches", "foyer_mm",
                "n_patches", "mpp", "temps_ingest_s", "temps_tissue_s", "temps_patch_s", "temps_extract_s", "temps_predict_s"]
    lignes = []
    for store in stores:
        rapport = store.lire_json("report.json")
        if not rapport:
            continue
        p, t = rapport["prediction"], rapport.get("temps_par_etape_s", {})
        lignes.append({"lame": store.nom, "score": p["score"], "decision": p["decision"],
                       "routee_incertain": int(p["routee_incertain"]), "mc_ecart_type": p["mc"]["ecart_type"],
                       "foyer_patches": p["foyer_principal"].get("patches"), "foyer_mm": p["foyer_principal"].get("diametre_mm"),
                       "n_patches": p["n_patches"], "mpp": rapport.get("mpp"),
                       **{f"temps_{e}_s": t.get(e) for e in ("ingest", "tissue", "patch", "extract", "predict")}})
    with open(chemin, "w", newline="", encoding="utf-8") as flux:
        writer = csv.DictWriter(flux, fieldnames=colonnes)
        writer.writeheader()
        writer.writerows(lignes)
    return chemin
