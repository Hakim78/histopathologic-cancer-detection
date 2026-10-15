"""
File de calcul des representations H-optimus-0 : la lame arrive, le verdict suit, sans ligne de commande.

Pourquoi ce module existe
-------------------------
Jusqu'au 14 octobre 2026, le verdict de lame exigeait qu'un operateur lance a la main
`python -m pathos.lame_entiere extraire LAME` sur le serveur GPU. Dans un service, personne ne le fera :
la lame doit etre calculee des qu'elle est prete, et le pathologiste doit voir ou en est le calcul.

Fonctionnement
--------------
Un seul fil de travail, une lame a la fois : H-optimus-0 occupe tout le GPU, deux calculs paralleles ne
vont pas plus vite. Une lame entre dans la file de deux facons : la surveillance du dossier la declare
prete, ou la visionneuse demande son verdict alors que ses representations manquent. Le resultat est le
fichier `<lame>_hoptimus0.pt` a cote de la lame, que le verdict lit ensuite comme n'importe quel depot.

Sans GPU, le calcul est refuse par defaut : mesure sur ce poste (8 fils, aucun GPU), un patch de 224 px
prend de l'ordre d'une seconde, soit des heures par lame. `PATHOS_CALCUL_CPU=1` l'autorise quand meme,
pour une demonstration sur une petite lame.
"""
import os
import queue
import threading
import time

from pathos import lame_entiere


def gpu_disponible():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def calcul_autorise():
    """(autorise, raison) : le calcul local est-il raisonnable sur ce poste ?"""
    if gpu_disponible():
        return True, 'GPU'
    if os.environ.get('PATHOS_CALCUL_CPU') == '1':
        return True, 'processeur (PATHOS_CALCUL_CPU=1, plusieurs heures par lame)'
    return False, ("Aucun GPU sur ce poste : le calcul des représentations prendrait plusieurs heures par lame. "
                   "Il se fait sur le serveur GPU du laboratoire, ou en posant PATHOS_CALCUL_CPU=1.")


class FileCalcul:
    """File de lames a representer, avec l'etat de chacune pour la visionneuse."""

    def __init__(self, extracteur=None):
        self._extracteur = extracteur
        self._file = queue.Queue()
        self._etats = {}                 # chemin absolu -> etat expose
        self._verrou = threading.Lock()
        self._fil = None

    # -- etat expose ----------------------------------------------------------------

    def etat(self, chemin):
        with self._verrou:
            return dict(self._etats[chemin]) if chemin in self._etats else None

    def resume(self):
        with self._verrou:
            etats = list(self._etats.values())
        return {
            'en_attente': sum(e['etat'] == 'en_attente' for e in etats),
            'en_cours': next((dict(e) for e in etats if e['etat'] == 'en_cours'), None),
            'terminees': sum(e['etat'] == 'terminee' for e in etats),
            'echecs': [dict(e) for e in etats if e['etat'] == 'echec'],
            'autorise': calcul_autorise()[0],
        }

    def _noter(self, chemin, **champs):
        with self._verrou:
            self._etats.setdefault(chemin, {'lame': os.path.basename(chemin)}).update(champs)

    # -- entree dans la file ---------------------------------------------------------

    def demander(self, chemin):
        """Met la lame en file si ses representations manquent. Retourne son etat, ou None si deja faite."""
        chemin = os.path.abspath(chemin)
        if lame_entiere.chemin_representations(chemin):
            return None
        autorise, raison = calcul_autorise()
        if not autorise:
            return {'etat': 'refuse', 'raison': raison, 'lame': os.path.basename(chemin)}
        with self._verrou:
            connu = self._etats.get(chemin)
            if connu and connu['etat'] in ('en_attente', 'en_cours'):
                return dict(connu)
            self._etats[chemin] = {'lame': os.path.basename(chemin), 'etat': 'en_attente',
                                   'demande_le': time.strftime('%Y-%m-%dT%H:%M:%S'), 'faites': 0, 'total': None}
        self._file.put(chemin)
        self._demarrer()
        return self.etat(chemin)

    # -- travail ---------------------------------------------------------------------

    def _demarrer(self):
        if self._fil is None or not self._fil.is_alive():
            self._fil = threading.Thread(target=self._travailler, name='calcul-hoptimus0', daemon=True)
            self._fil.start()

    def _travailler(self):
        while True:
            chemin = self._file.get()
            debut = time.time()
            self._noter(chemin, etat='en_cours', debut=time.strftime('%Y-%m-%dT%H:%M:%S'))
            try:
                if self._extracteur is None:
                    self._extracteur = lame_entiere.ExtracteurHOptimus0(travailleurs=8)
                sortie, resultat = self._extracteur.extraire(
                    chemin, progression=lambda faites, total: self._noter(chemin, faites=faites, total=total))
                self._noter(chemin, etat='terminee', fichier=os.path.basename(sortie),
                            secondes=round(time.time() - debut, 1), total=len(resultat['coords']),
                            faites=len(resultat['coords']))
            except Exception as erreur:
                self._noter(chemin, etat='echec', raison=f"{type(erreur).__name__} : {erreur}"[:400])
            finally:
                self._file.task_done()
