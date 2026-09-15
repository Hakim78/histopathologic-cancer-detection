"""
Dossier surveille : la lame arrive du scanner, pas de l'operateur.

Le probleme
-----------
Un scanner de lames depose ses fichiers dans un dossier reseau, par lots, pendant des
minutes : un fichier NDPI ou BIF grossit jusqu'a plusieurs gigaoctets avant d'etre
complet. Un logiciel qui l'ouvre pendant l'ecriture lit une pyramide tronquee et
conclut sur une lame incomplete, sans le savoir. Aucun scanner ne previent le
logiciel : il n'existe pas d'API gratuite chez Hamamatsu, Roche ou Philips, et le
seul mecanisme universel est le systeme de fichiers lui-meme.

Ce que fait ce module
---------------------
Il surveille un dossier avec `watchdog` (evenements du systeme de fichiers) et, sans
lui, par balayage a la demande. Chaque nouvelle lame est enregistree avec sa taille et
l'heure de son dernier changement. Elle n'est declaree PRETE que lorsque sa taille n'a
plus bouge pendant `DELAI_STABILITE_S` : c'est une heuristique, pas une garantie, et
l'interface le dit. Une serie DICOM est suivie par son dossier, un fichier par niveau
de la pyramide pouvant arriver apres les autres.

Ce qu'il ne fait pas
--------------------
Il n'analyse rien tout seul. L'analyse reste declenchee par l'operateur, apres examen
de la lame : c'est la regle d'affichage des deux seuls dispositifs autorises par la
FDA, et ce module ne la contourne pas.
"""
import os
import threading
import time
from datetime import datetime, timezone

from pathos import lame

try:
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer
    WATCHDOG_DISPONIBLE = True
except Exception:                                   # pragma: no cover
    FileSystemEventHandler = object
    Observer = None
    WATCHDOG_DISPONIBLE = False

# Une lame dont la taille n'a pas change depuis ce delai est consideree ecrite. Les
# scanners ecrivent par blocs et peuvent marquer des pauses : trente secondes est un
# compromis observe sur nos propres copies de fichiers, pas une valeur de fabricant.
DELAI_STABILITE_S = 30


def _horodatage(instant=None):
    return datetime.fromtimestamp(instant or time.time(), timezone.utc).isoformat(
        timespec='seconds')


class _Relais(FileSystemEventHandler):
    """Transmet les evenements du systeme de fichiers a la surveillance."""

    def __init__(self, surveillance):
        super().__init__()
        self.surveillance = surveillance

    def on_created(self, evenement):
        self.surveillance.signaler(evenement.src_path)

    def on_modified(self, evenement):
        self.surveillance.signaler(evenement.src_path)

    def on_moved(self, evenement):
        self.surveillance.signaler(evenement.dest_path)


class Surveillance:
    """Suit les lames qui arrivent dans un dossier, et dit lesquelles sont pretes."""

    def __init__(self, dossier, delai_stabilite=DELAI_STABILITE_S):
        self.dossier = os.path.abspath(dossier) if dossier else None
        self.delai_stabilite = delai_stabilite
        self.arrivees = {}          # chemin relatif -> {taille, vu_le, premiere_fois}
        self.demarree_le = None
        self.erreur = None
        self._observateur = None
        self._verrou = threading.Lock()
        self._connues = set()       # lames presentes au demarrage : pas des arrivees

    # -- cycle de vie -------------------------------------------------------------

    def demarrer(self):
        if not self.dossier or not os.path.isdir(self.dossier):
            self.erreur = "Dossier introuvable" if self.dossier else None
            return self
        self._connues = set(self._lames_presentes())
        self.demarree_le = _horodatage()
        self.erreur = None
        if WATCHDOG_DISPONIBLE:
            try:
                self._observateur = Observer()
                self._observateur.schedule(_Relais(self), self.dossier, recursive=True)
                self._observateur.daemon = True
                self._observateur.start()
            except Exception as erreur:            # pragma: no cover
                self._observateur = None
                self.erreur = f"Surveillance par événements indisponible : {erreur}"
        return self

    def arreter(self):
        if self._observateur is not None:
            try:
                self._observateur.stop()
                self._observateur.join(timeout=2)
            except Exception:                       # pragma: no cover
                pass
            self._observateur = None

    @property
    def active(self):
        return bool(self.dossier) and self.demarree_le is not None and not self.erreur

    @property
    def mecanisme(self):
        if not self.active:
            return 'aucun'
        return 'evenements' if self._observateur is not None else 'balayage'

    # -- enregistrement des arrivees ----------------------------------------------

    def _lames_presentes(self):
        """Chemins relatifs des lames du dossier, un niveau de cas au plus."""
        if not self.dossier or not os.path.isdir(self.dossier):
            return []
        trouvees = []
        for nom in sorted(os.listdir(self.dossier)):
            chemin = os.path.join(self.dossier, nom)
            if lame.est_lame(chemin):
                trouvees.append(nom)
            elif os.path.isdir(chemin):
                for sous in sorted(os.listdir(chemin)):
                    if lame.est_lame(os.path.join(chemin, sous)):
                        trouvees.append(os.path.join(nom, sous))
        return trouvees

    def _unite(self, chemin):
        """Ramene un fichier a la lame qu'il compose : lui-meme, ou sa serie DICOM."""
        chemin = os.path.abspath(chemin)
        if chemin.lower().endswith('.dcm'):
            chemin = os.path.dirname(chemin)
        elif not lame.est_fichier_lame(os.path.basename(chemin)):
            return None
        try:
            relatif = os.path.relpath(chemin, self.dossier)
        except ValueError:
            return None
        if relatif.startswith('..'):
            return None
        return relatif

    def _taille(self, relatif):
        chemin = os.path.join(self.dossier, relatif)
        if os.path.isdir(chemin):
            return sum(os.path.getsize(os.path.join(chemin, f))
                       for f in os.listdir(chemin)
                       if os.path.isfile(os.path.join(chemin, f)))
        return os.path.getsize(chemin) if os.path.exists(chemin) else None

    def signaler(self, chemin):
        """Un fichier vient d'etre cree ou modifie dans le dossier surveille."""
        relatif = self._unite(chemin)
        if relatif is None or relatif in self._connues:
            return
        with self._verrou:
            entree = self.arrivees.setdefault(relatif, {
                'premiere_fois': time.time(), 'taille': None, 'vu_le': time.time()})
            entree['vu_le'] = time.time()

    def balayer(self):
        """Sans evenements, decouvre les lames apparues depuis le demarrage."""
        for relatif in self._lames_presentes():
            if relatif not in self._connues and relatif not in self.arrivees:
                self.signaler(os.path.join(self.dossier, relatif))

    # -- etat expose --------------------------------------------------------------

    def etat(self):
        if self.active and self._observateur is None:
            self.balayer()
        maintenant = time.time()
        lames = []
        with self._verrou:
            for relatif, entree in sorted(self.arrivees.items(),
                                          key=lambda e: e[1]['premiere_fois']):
                taille = self._taille(relatif)
                if taille is None:
                    continue                        # supprimee entre-temps
                if taille != entree['taille']:
                    entree['taille'] = taille
                    entree['vu_le'] = maintenant
                stable_depuis = maintenant - entree['vu_le']
                prete = stable_depuis >= self.delai_stabilite
                lames.append({
                    'lame': relatif.replace(os.sep, '/'),
                    'arrivee_le': _horodatage(entree['premiere_fois']),
                    'octets': taille,
                    'prete': prete,
                    'stable_depuis_s': int(stable_depuis),
                })
        return {
            'dossier': self.dossier,
            'active': self.active,
            'mecanisme': self.mecanisme,
            'watchdog_disponible': WATCHDOG_DISPONIBLE,
            'demarree_le': self.demarree_le,
            'erreur': self.erreur,
            'delai_stabilite_s': self.delai_stabilite,
            'lames_connues_au_demarrage': len(self._connues),
            'arrivees': lames,
            'pretes': sum(1 for l in lames if l['prete']),
            'en_cours_ecriture': sum(1 for l in lames if not l['prete']),
        }
