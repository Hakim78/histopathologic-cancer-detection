"""Machine d'états d'un store : statuts par étape, verrous, reprise idempotente.

Règle de reprise : une étape n'est refaite que si elle n'est pas `completed`, ou si sa
configuration a changé, ou si l'une de ses sorties manque, ou si `--force` est demandé.
Une étape amont refaite marque les étapes aval `stale`. Voir docs/DESIGN.md, section 2.
"""
from __future__ import annotations

import getpass
import os
import socket
import sys
import time
from pathlib import Path

from .store import StoreLame, VERSION_PATHOS, ecrire_json_atomique, horodatage, lire_json

ETAPES = ("ingest", "tissue", "patch", "extract", "predict", "report")
STATUTS = ("pending", "running", "completed", "failed", "stale")
FICHIER_ETAT = "state.json"
AGE_VERROU_MORT_S = 6 * 3600


class EtapeVerrouillee(RuntimeError):
    """Une autre exécution tient le verrou de cette étape sur ce store."""


class Etat:
    """Lecture et écriture de state.json d'un store, toujours en entier et atomiquement."""

    def __init__(self, store: StoreLame):
        self.store = store
        self.chemin = store.chemin / FICHIER_ETAT
        self.donnees = lire_json(self.chemin, None)
        self.illisible = self.donnees is None and self.chemin.exists()
        if not isinstance(self.donnees, dict):
            self.donnees = {"version_pathos": VERSION_PATHOS, "etapes": {}}
        self.donnees.setdefault("etapes", {})

    # -- lecture -------------------------------------------------------------------

    def etape(self, nom: str) -> dict:
        return self.donnees["etapes"].get(nom, {"statut": "pending"})

    def statut(self, nom: str) -> str:
        return self.etape(nom).get("statut", "pending")

    def sorties_presentes(self, nom: str) -> bool:
        sorties = self.etape(nom).get("sorties") or []
        return all((self.store.chemin / s).exists() for s in sorties)

    def a_faire(self, nom: str, empreinte: str, force: bool = False) -> tuple[bool, str]:
        """(faut-il refaire l'étape, motif lisible)."""
        if force:
            return True, "forcée"
        e = self.etape(nom)
        if e.get("statut") != "completed":
            return True, f"statut {e.get('statut', 'pending')}"
        if e.get("config_hash") != empreinte:
            return True, "configuration différente"
        if not self.sorties_presentes(nom):
            return True, "sortie manquante"
        return False, "déjà faite, configuration identique, sorties présentes"

    # -- écriture --------------------------------------------------------------------

    def _sauver(self) -> None:
        self.donnees["mis_a_jour_le"] = horodatage()
        ecrire_json_atomique(self.chemin, self.donnees)

    def demarrer(self, nom: str, empreinte: str, config: dict, device: str | None = None) -> None:
        self.donnees["etapes"][nom] = {
            "statut": "running", "started_at": horodatage(), "finished_at": None,
            "duree_s": None, "config_hash": empreinte, "config": config,
            "sorties": [], "version_pathos": VERSION_PATHOS, "device": device, "erreur": None,
            "_debut": time.time(),
        }
        self._sauver()

    def terminer(self, nom: str, sorties: list[str], resume: dict | None = None) -> None:
        e = self.donnees["etapes"].get(nom, {})
        debut = e.pop("_debut", None)
        e.update({"statut": "completed", "finished_at": horodatage(),
                  "duree_s": round(time.time() - debut, 3) if debut else None,
                  "sorties": list(sorties), "erreur": None})
        if resume:
            e["resume"] = resume
        self.donnees["etapes"][nom] = e
        # tout ce qui est en aval et déjà fait devient périmé
        for aval in ETAPES[ETAPES.index(nom) + 1:] if nom in ETAPES else ():
            if self.statut(aval) == "completed":
                self.donnees["etapes"][aval]["statut"] = "stale"
        self._sauver()

    def echouer(self, nom: str, erreur: str) -> None:
        e = self.donnees["etapes"].get(nom, {})
        debut = e.pop("_debut", None)
        e.update({"statut": "failed", "finished_at": horodatage(),
                  "duree_s": round(time.time() - debut, 3) if debut else None,
                  "erreur": erreur[:2000]})
        self.donnees["etapes"][nom] = e
        self._sauver()

    def marquer_stale(self, nom: str) -> None:
        if nom in self.donnees["etapes"]:
            self.donnees["etapes"][nom]["statut"] = "stale"
            self._sauver()


class Verrou:
    """Verrou d'étape : un fichier JSON à la racine du store, pid, hôte, heure, commande."""

    def __init__(self, store: StoreLame, nom_etape: str):
        self.chemin = store.chemin / f"{nom_etape}.lock"
        self.nom_etape = nom_etape

    def prendre(self) -> None:
        if self.chemin.exists():
            infos = lire_json(self.chemin, {}) or {}
            if not verrou_mort(infos):
                raise EtapeVerrouillee(
                    f"{self.nom_etape} : en cours ailleurs (pid {infos.get('pid')} sur "
                    f"{infos.get('hote')}, depuis {infos.get('cree_le')})")
            self.chemin.unlink(missing_ok=True)
        ecrire_json_atomique(self.chemin, {
            "pid": os.getpid(), "hote": socket.gethostname(), "utilisateur": getpass.getuser(),
            "cree_le": horodatage(), "cree_ts": time.time(), "commande": " ".join(sys.argv[:6]),
            "etape": self.nom_etape,
        })

    def liberer(self) -> None:
        self.chemin.unlink(missing_ok=True)

    def __enter__(self):
        self.prendre()
        return self

    def __exit__(self, *_):
        self.liberer()


def _processus_vivant(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        noyau = ctypes.windll.kernel32
        poignee = noyau.OpenProcess(0x1000, False, pid)       # PROCESS_QUERY_LIMITED_INFORMATION
        if not poignee:
            return False
        noyau.CloseHandle(poignee)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def verrou_mort(infos: dict, age_max_s: float = AGE_VERROU_MORT_S) -> bool:
    """Un verrou est mort si son processus a disparu sur cet hôte, ou s'il est trop vieux."""
    age = time.time() - float(infos.get("cree_ts") or 0)
    if infos.get("hote") == socket.gethostname() and isinstance(infos.get("pid"), int):
        if not _processus_vivant(infos["pid"]):
            return True
    return age > age_max_s


def nettoyer_verrous_morts(dossier_travail: Path) -> list[str]:
    """Retire, dans tout le dossier de travail, les verrous d'exécutions disparues."""
    retires = []
    for chemin in Path(dossier_travail).glob("*/*.lock"):
        infos = lire_json(chemin, {}) or {}
        if verrou_mort(infos):
            chemin.unlink(missing_ok=True)
            retires.append(str(chemin.relative_to(dossier_travail)))
    return retires


def journaliser(dossier_travail: Path, etape: str, lame: str, statut: str, message: str = "") -> None:
    """Une ligne par lame et par étape dans le journal du dossier de travail."""
    chemin = Path(dossier_travail) / f"_journal_{etape}.txt"
    with open(chemin, "a", encoding="utf-8") as flux:
        flux.write(f"{horodatage()}\t{lame}\t{statut}\t{message}\n")


def executer_etape(store: StoreLame, nom: str, config: dict, fonction, *, force: bool = False,
                   device: str | None = None, dossier_travail: Path | None = None) -> dict:
    """Enchaîne pour une lame : décision de reprise, verrou, exécution, état, journal.

    `fonction(store, config)` fait le travail et rend (sorties, résumé). Rend un compte
    rendu : statut final (`skipped`, `completed`, `failed`, `locked`), motif, durée.
    """
    from .store import empreinte_config
    dossier_travail = Path(dossier_travail or store.chemin.parent)
    etat = Etat(store)
    empreinte = empreinte_config(config)
    refaire, motif = etat.a_faire(nom, empreinte, force)
    if not refaire:
        journaliser(dossier_travail, nom, store.nom, "skipped", motif)
        return {"lame": store.nom, "statut": "skipped", "motif": motif, "duree_s": 0.0}
    verrou = Verrou(store, nom)
    try:
        verrou.prendre()
    except EtapeVerrouillee as erreur:
        journaliser(dossier_travail, nom, store.nom, "locked", str(erreur))
        return {"lame": store.nom, "statut": "locked", "motif": str(erreur), "duree_s": 0.0}
    debut = time.time()
    try:
        etat.demarrer(nom, empreinte, config, device)
        sorties, resume = fonction(store, config)
        etat.terminer(nom, sorties, resume)
        store.rafraichir_structure()
        duree = round(time.time() - debut, 3)
        journaliser(dossier_travail, nom, store.nom, "completed", f"{duree} s ({motif})")
        return {"lame": store.nom, "statut": "completed", "motif": motif, "duree_s": duree, "resume": resume}
    except Exception as erreur:                      # une lame cassée n'arrête pas le lot
        message = f"{type(erreur).__name__}: {erreur}"
        etat.echouer(nom, message)
        duree = round(time.time() - debut, 3)
        journaliser(dossier_travail, nom, store.nom, "failed", message)
        return {"lame": store.nom, "statut": "failed", "motif": message, "duree_s": duree}
    finally:
        verrou.liberer()
