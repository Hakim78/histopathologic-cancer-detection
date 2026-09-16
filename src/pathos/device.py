"""Sélection du device et repli.

`auto` prend CUDA si disponible, sinon MPS, sinon le CPU. `cuda:N` fixe un GPU ; `--gpu N`
en est le raccourci. Une opération qui échoue faute de mémoire sur le GPU est rejouée avec
un lot deux fois plus petit jusqu'à un, puis sur le CPU ; chaque repli est journalisé et
écrit dans l'état. Voir docs/DESIGN.md, section 4.
"""
from __future__ import annotations

import logging

journal = logging.getLogger("pathos.device")


def resoudre(device: str = "auto", gpu: int | None = None) -> str:
    """Nom du device réellement utilisable."""
    import torch
    if gpu is not None:
        if device not in ("auto", f"cuda:{gpu}"):
            raise ValueError("Donner --device ou --gpu, pas les deux avec des valeurs différentes.")
        device = f"cuda:{gpu}"
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            journal.warning("CUDA demandé mais indisponible : repli sur le CPU.")
            return "cpu"
        indice = int(device.split(":")[1]) if ":" in device else 0
        if indice >= torch.cuda.device_count():
            journal.warning("GPU %d absent (%d présents) : repli sur cuda:0.", indice, torch.cuda.device_count())
            return "cuda:0"
        return f"cuda:{indice}"
    if device == "mps":
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        journal.warning("MPS demandé mais indisponible : repli sur le CPU.")
        return "cpu"
    if device == "cpu":
        return "cpu"
    raise ValueError(f"Device inconnu : {device} (auto, cpu, cuda, cuda:N, mps)")


def precision_effective(precision: str, device: str) -> str:
    """fp16 n'est appliqué que sur CUDA ; ailleurs on reste en fp32 et on le dit."""
    if precision == "fp16" and not device.startswith("cuda"):
        journal.info("fp16 demandé sur %s : exécution en fp32.", device)
        return "fp32"
    return precision


def _manque_de_memoire(erreur: Exception) -> bool:
    texte = str(erreur).lower()
    return "out of memory" in texte or "cuda error" in texte or "mps backend out of memory" in texte


def executer_avec_repli(fonction, lot: int, device: str, replis: list | None = None):
    """Appelle `fonction(lot, device)` ; à court de mémoire, divise le lot puis passe au CPU.

    `replis` reçoit une entrée par tentative ratée, pour l'état du store.
    """
    import torch
    lot_courant, device_courant = max(1, int(lot)), device
    while True:
        try:
            return fonction(lot_courant, device_courant), lot_courant, device_courant
        except (RuntimeError, MemoryError) as erreur:
            if not _manque_de_memoire(erreur) and not isinstance(erreur, MemoryError):
                raise
            if replis is not None:
                replis.append({"lot": lot_courant, "device": device_courant, "erreur": str(erreur)[:200]})
            if device_courant.startswith("cuda"):
                torch.cuda.empty_cache()
            if lot_courant > 1:
                lot_courant = max(1, lot_courant // 2)
                journal.warning("Mémoire insuffisante sur %s : lot réduit à %d.", device_courant, lot_courant)
                continue
            if device_courant != "cpu":
                journal.warning("Mémoire insuffisante sur %s même à lot 1 : passage sur le CPU.", device_courant)
                device_courant = "cpu"
                lot_courant = max(1, int(lot))
                continue
            raise
