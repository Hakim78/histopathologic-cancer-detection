"""
Journal d'audit : une trace par analyse, une trace par decision humaine.

Repond a l'engagement 6 de la section 3.3.1 du memoire : « journalisation systematique
de chaque prediction, exigence issue des obligations de tracabilite [...] et mecanismes
d'audit permettant de retracer a posteriori chaque decision assistee ».

Et au principe de garantie humaine, article L.4001-3 du code de la sante publique : ce
journal est la preuve que le pathologiste a vu, juge et valide. C'est ce qui rend l'outil
defendable devant un jury comme devant un juge.

Choix de SQLite : un fichier unique, aucun serveur, lisible par n'importe quel outil
d'audit, transportable. Une base serveur imposerait une infrastructure que la majorite
des laboratoires n'a pas.

Ce que ce journal ne contient jamais
------------------------------------
Aucune donnee identifiante de patient. La section 3.1.1 distingue pseudonymisation et
anonymisation : on enregistre l'identifiant de lame tel que fourni par l'operateur, et
c'est a lui de s'assurer qu'il ne porte pas d'information directe.
"""
import getpass
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyse (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    horodatage          TEXT    NOT NULL,
    operateur           TEXT    NOT NULL,
    lame                TEXT    NOT NULL,
    source_type         TEXT    NOT NULL,
    source_chemin       TEXT    NOT NULL,
    empreinte_modele    TEXT    NOT NULL,
    version_logiciel    TEXT    NOT NULL,
    tuilage             TEXT    NOT NULL,
    inference           TEXT    NOT NULL,
    coloration          TEXT,
    alertes             TEXT,
    -- Impression du praticien declaree AVANT l'assistance : la preuve de l'ordre de
    -- lecture. Le copilote ne commente pas un resultat sans elle (ni sans decision).
    impression_prealable TEXT,
    -- Conclusion affichee (lesion la plus etendue, categorie), telle que montree.
    conclusion          TEXT
);

CREATE TABLE IF NOT EXISTS prediction (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    analyse_id          INTEGER NOT NULL REFERENCES analyse(id),
    x                   INTEGER NOT NULL,
    y                   INTEGER NOT NULL,
    cote                INTEGER NOT NULL,
    probabilite         REAL    NOT NULL,
    incertitude         REAL    NOT NULL,
    stabilite_tta       REAL    NOT NULL,
    a_relire            INTEGER NOT NULL,
    motif_relecture     TEXT,
    normalisation       INTEGER NOT NULL,
    incertitude_mesuree INTEGER NOT NULL DEFAULT 1
);

-- La decision est SEPAREE de la prediction, volontairement. Une prediction sans
-- decision est un calcul ; une decision est un acte medical. Les confondre dans une
-- meme table laisserait croire que l'outil decide.
CREATE TABLE IF NOT EXISTS decision (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    analyse_id          INTEGER NOT NULL REFERENCES analyse(id),
    horodatage          TEXT    NOT NULL,
    operateur           TEXT    NOT NULL,
    issue               TEXT    NOT NULL,
    commentaire         TEXT,
    assistance_active   INTEGER NOT NULL,
    duree_lecture_s     REAL
);

CREATE INDEX IF NOT EXISTS idx_prediction_analyse ON prediction(analyse_id);
CREATE INDEX IF NOT EXISTS idx_decision_analyse   ON decision(analyse_id);
CREATE INDEX IF NOT EXISTS idx_analyse_lame       ON analyse(lame);
"""

# Les trois issues de la notice Ibex, reprises telles quelles. Un vocabulaire different
# rendrait le journal incomparable a ce que fait le seul dispositif certifie sur une
# tache voisine.
ISSUES = ('confirmee', 'rejetee', 'complements_requis')


class IssueInconnue(ValueError):
    """L'issue proposee ne fait pas partie des trois issues autorisees."""


class Journal:
    """Journal d'audit adosse a un fichier SQLite.

    Utilisable depuis plusieurs threads. C'est une necessite, pas un confort : un serveur
    web execute les fonctions synchrones dans un pool de threads, et sqlite3 lie par
    defaut une connexion au thread qui l'a creee. Sans `check_same_thread=False`, toute
    ecriture depuis une requete HTTP echoue avec ProgrammingError : apres avoir laisse
    l'inference se derouler entierement, donc de la maniere la plus couteuse possible.

    L'exclusion mutuelle reste indispensable : desactiver le controle de thread n'ajoute
    aucune serialisation, elle se contente de ne plus l'exiger.
    """

    def __init__(self, chemin='pathos_audit.db'):
        self.chemin = os.path.abspath(chemin)
        dossier = os.path.dirname(self.chemin)
        if dossier:
            os.makedirs(dossier, exist_ok=True)
        self._verrou = threading.Lock()
        self._connexion = sqlite3.connect(self.chemin, check_same_thread=False)
        self._connexion.row_factory = sqlite3.Row
        # WAL : les lectures d'audit ne bloquent pas l'ecriture d'une analyse en cours.
        self._connexion.execute('PRAGMA journal_mode=WAL')
        self._connexion.executescript(SCHEMA)
        # Colonnes ajoutees le 7 octobre 2026 : un journal plus ancien les recoit, vides
        # pour les analyses passees. Rien n'est reecrit.
        colonnes = {ligne['name'] for ligne in self._connexion.execute('PRAGMA table_info(analyse)')}
        for colonne in ('impression_prealable', 'conclusion'):
            if colonne not in colonnes:
                self._connexion.execute(f'ALTER TABLE analyse ADD COLUMN {colonne} TEXT')
        self._connexion.commit()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.fermer()

    def fermer(self):
        with self._verrou:
            self._connexion.close()

    @staticmethod
    def _maintenant():
        return datetime.now(timezone.utc).isoformat(timespec='seconds')

    def enregistrer_analyse(self, source, rapport_tuilage, rapport_inference,
                            predictions, tuiles, empreinte_modele,
                            version_logiciel, coloration=None, operateur=None,
                            impression=None, conclusion=None):
        """Enregistre une analyse complete et ses predictions. Retourne l'identifiant.

        L'empreinte du modele est obligatoire : sans elle, on ne peut pas savoir, six
        mois plus tard, quels poids ont produit un resultat. C'est la premiere question
        d'un audit.
        """
        resume = source.resume()
        alertes = list(rapport_tuilage.alertes)

        # L'analyse et ses predictions forment un tout : les ecrire dans la meme
        # transaction evite qu'un audit tombe sur une analyse sans predictions.
        with self._verrou:
            curseur = self._connexion.execute(
                """INSERT INTO analyse (horodatage, operateur, lame, source_type,
                                        source_chemin, empreinte_modele,
                                        version_logiciel, tuilage, inference,
                                        coloration, alertes, impression_prealable,
                                        conclusion)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (self._maintenant(), operateur or getpass.getuser(), resume['nom'],
                 resume['type'], resume['chemin'], empreinte_modele, version_logiciel,
                 json.dumps(rapport_tuilage.resume(), ensure_ascii=False),
                 json.dumps(rapport_inference.resume(), ensure_ascii=False),
                 json.dumps(coloration, ensure_ascii=False) if coloration else None,
                 json.dumps(alertes, ensure_ascii=False) if alertes else None,
                 impression,
                 json.dumps(conclusion, ensure_ascii=False) if conclusion else None),
            )
            analyse_id = curseur.lastrowid

            self._connexion.executemany(
                """INSERT INTO prediction (analyse_id, x, y, cote, probabilite,
                                           incertitude, stabilite_tta, a_relire,
                                           motif_relecture, normalisation,
                                           incertitude_mesuree)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                [(analyse_id, t.x, t.y, t.cote, p.probabilite, p.incertitude,
                  p.stabilite_tta, int(p.a_relire), p.motif_relecture,
                  int(p.normalisation_appliquee), int(p.incertitude_mesuree))
                 for t, p in zip(tuiles, predictions)],
            )
            self._connexion.commit()
        return analyse_id

    def enregistrer_decision(self, analyse_id, issue, commentaire=None,
                             assistance_active=True, duree_lecture_s=None,
                             operateur=None):
        """Enregistre la decision humaine.

        `assistance_active` et `duree_lecture_s` ne servent pas l'audit : ils servent le
        protocole d'evaluation croise decrit en section 6 de la feuille de route. Sans
        cette instrumentation prevue des le depart, aucune etude serieuse ne pourra
        etablir plus tard ce que l'outil apporte reellement.
        """
        if issue not in ISSUES:
            raise IssueInconnue(f"Issue « {issue} » inconnue. Attendu : {', '.join(ISSUES)}")
        with self._verrou:
            curseur = self._connexion.execute(
                """INSERT INTO decision (analyse_id, horodatage, operateur, issue,
                                         commentaire, assistance_active,
                                         duree_lecture_s)
                   VALUES (?,?,?,?,?,?,?)""",
                (analyse_id, self._maintenant(), operateur or getpass.getuser(), issue,
                 commentaire, int(assistance_active), duree_lecture_s),
            )
            self._connexion.commit()
            return curseur.lastrowid

    def _lire(self, requete, parametres=()):
        with self._verrou:
            return [dict(ligne) for ligne
                    in self._connexion.execute(requete, parametres)]

    def analyse(self, analyse_id):
        lignes = self._lire("SELECT * FROM analyse WHERE id = ?", (analyse_id,))
        return lignes[0] if lignes else None

    def predictions(self, analyse_id, seulement_a_relire=False):
        requete = "SELECT * FROM prediction WHERE analyse_id = ?"
        if seulement_a_relire:
            requete += " AND a_relire = 1"
        requete += " ORDER BY probabilite DESC"
        return self._lire(requete, (analyse_id,))

    def decisions(self, analyse_id):
        return self._lire(
            "SELECT * FROM decision WHERE analyse_id = ? ORDER BY horodatage",
            (analyse_id,))

    def piste_audit(self, analyse_id):
        """Reconstitue tout ce qui concerne une analyse, pour un controle a posteriori."""
        analyse = self.analyse(analyse_id)
        if analyse is None:
            return None
        for champ in ('tuilage', 'inference', 'coloration', 'alertes', 'conclusion'):
            if analyse.get(champ):
                analyse[champ] = json.loads(analyse[champ])
        predictions = self.predictions(analyse_id)
        return {
            'analyse': analyse,
            'predictions_total': len(predictions),
            'predictions_a_relire': sum(1 for p in predictions if p['a_relire']),
            'decisions': self.decisions(analyse_id),
            'sans_decision': not self.decisions(analyse_id),
        }

    def analyses_sans_decision(self):
        """Analyses jamais validees par un humain.

        C'est la requete que posera un auditeur : quelles predictions ont ete produites
        sans qu'un praticien ne se prononce ?
        """
        return self._lire(
            """SELECT a.* FROM analyse a
               LEFT JOIN decision d ON d.analyse_id = a.id
               WHERE d.id IS NULL ORDER BY a.horodatage DESC""")

    def statistiques(self):
        def compter(requete):
            return self._lire(f"SELECT COUNT(*) AS n {requete}")[0]['n']
        return {
            'analyses': compter("FROM analyse"),
            'predictions': compter("FROM prediction"),
            'predictions_a_relire': compter("FROM prediction WHERE a_relire = 1"),
            'decisions': compter("FROM decision"),
            'analyses_sans_decision': len(self.analyses_sans_decision()),
            'fichier': self.chemin,
        }


def empreinte_modele(chemin_poids, longueur=16):
    """SHA-256 tronque du fichier de poids, pour tracer quels poids ont predit."""
    import hashlib
    condensat = hashlib.sha256()
    with open(chemin_poids, 'rb') as flux:
        for bloc in iter(lambda: flux.read(1 << 20), b''):
            condensat.update(bloc)
    return condensat.hexdigest()[:longueur]
