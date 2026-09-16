"""Benchmark sur site : prédictions par lame contre un CSV de labels, sans rien sortir d'autre.

Sorties : un CSV (une ligne par lame) et un JSON (AUC avec IC 95 % par bootstrap sur les
lames, 1 000 tirages, graine fixe ; sensibilité et spécificité au seuil verrouillé ; temps
par étape). Ni pixels, ni patches, ni features ne quittent le dossier de travail.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .store import StoreLame, VERSION_PATHOS, horodatage, ecrire_json_atomique

TIRAGES = 1000
GRAINE = 0


def lire_labels(chemin: Path) -> dict[str, int]:
    """CSV à deux colonnes : nom de lame (sans extension ou avec), label 0 ou 1."""
    labels = {}
    with open(chemin, newline="", encoding="utf-8") as flux:
        lecteur = csv.reader(flux)
        for ligne in lecteur:
            if len(ligne) < 2 or not ligne[0].strip():
                continue
            nom, label = ligne[0].strip(), ligne[1].strip()
            if label.lower() in ("label", "y", "target"):
                continue
            labels[Path(nom).stem if "." in nom else nom] = int(float(label))
    return labels


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    positifs, negatifs = scores[labels == 1], scores[labels == 0]
    if not len(positifs) or not len(negatifs):
        return float("nan")
    return float((positifs[:, None] > negatifs[None, :]).mean() + 0.5 * (positifs[:, None] == negatifs[None, :]).mean())


def auc_bootstrap(scores: np.ndarray, labels: np.ndarray, tirages: int = TIRAGES, graine: int = GRAINE) -> dict:
    rng = np.random.default_rng(graine)
    valeurs = []
    for _ in range(tirages):
        idx = rng.integers(0, len(scores), len(scores))
        if labels[idx].min() == labels[idx].max():
            continue
        valeurs.append(auc(scores[idx], labels[idx]))
    return {"auc": round(auc(scores, labels), 4), "ic95": [round(float(np.percentile(valeurs, 2.5)), 4),
                                                            round(float(np.percentile(valeurs, 97.5)), 4)] if valeurs else None,
            "tirages": len(valeurs), "graine": graine}


def sensibilite_specificite(decisions: np.ndarray, labels: np.ndarray) -> dict:
    vp = int(((decisions == 1) & (labels == 1)).sum()); fn = int(((decisions == 0) & (labels == 1)).sum())
    vn = int(((decisions == 0) & (labels == 0)).sum()); fp = int(((decisions == 1) & (labels == 0)).sum())
    return {"sensibilite": round(vp / (vp + fn), 4) if vp + fn else None, "specificite": round(vn / (vn + fp), 4) if vn + fp else None,
            "vp": vp, "fn": fn, "vn": vn, "fp": fp}


def benchmark(dossier_travail: Path, stores: list[StoreLame], labels: dict[str, int], sortie: Path,
              modele: str, encodeur: str, slug: str) -> dict:
    lignes, manquantes = [], []
    for store in stores:
        rapport = store.lire_json("report.json")
        if not rapport:
            manquantes.append(store.nom)
            continue
        label = labels.get(store.nom)
        if label is None:
            manquantes.append(store.nom)
            continue
        p, t = rapport["prediction"], rapport.get("temps_par_etape_s", {})
        lignes.append({"lame": store.nom, "label": label, "score": p["score"], "decision": p["decision"],
                       "routee_incertain": int(p["routee_incertain"]), "mc_ecart_type": p["mc"]["ecart_type"],
                       "foyer_mm": p["foyer_principal"].get("diametre_mm"),
                       **{f"temps_{e}_s": t.get(e) for e in ("ingest", "tissue", "patch", "extract", "predict", "report")}})
    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with open(sortie, "w", newline="", encoding="utf-8") as flux:
        colonnes = list(lignes[0].keys()) if lignes else ["lame", "label", "score", "decision"]
        writer = csv.DictWriter(flux, fieldnames=colonnes)
        writer.writeheader()
        writer.writerows(lignes)
    resultat = {"version_pathos": VERSION_PATHOS, "genere_le": horodatage(), "modele": modele, "encodeur": encodeur,
                "slug": slug, "n_lames": len(lignes), "lames_sans_label_ou_sans_rapport": manquantes,
                "seuil_decision": 0.5, "csv": str(sortie)}
    if lignes:
        scores = np.array([l["score"] for l in lignes]); labels_arr = np.array([l["label"] for l in lignes])
        decisions = np.array([l["decision"] for l in lignes])
        resultat["auc"] = auc_bootstrap(scores, labels_arr)
        resultat["au_seuil_verrouille"] = sensibilite_specificite(decisions, labels_arr)
        resultat["part_routees_incertain"] = round(float(np.mean([l["routee_incertain"] for l in lignes])), 4)
        temps = {}
        for e in ("ingest", "tissue", "patch", "extract", "predict", "report"):
            valeurs = [l.get(f"temps_{e}_s") for l in lignes if l.get(f"temps_{e}_s") is not None]
            temps[e] = {"median_s": round(float(np.median(valeurs)), 3), "total_s": round(float(np.sum(valeurs)), 3)} if valeurs else None
        resultat["temps_par_etape"] = temps
    ecrire_json_atomique(sortie.with_suffix(".json"), resultat)
    return resultat
