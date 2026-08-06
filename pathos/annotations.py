"""
Annotations de lame : ce que le praticien a marque, qui l'a marque, et quand.

Pourquoi elles sont journalisees et non stockees dans le navigateur
-------------------------------------------------------------------
Une annotation n'est pas un ornement. C'est la trace d'un acte de lecture : quelqu'un
a regarde cet endroit precis, a un moment precis, et a juge qu'il fallait le signaler.
Chez FullFocus, survoler un point affiche son auteur et son horodatage — l'annotation
porte sa signature.

Le journal de Pathos Pro separe deja la prediction du modele de la decision du
praticien. Les annotations sont le troisieme registre : le raisonnement intermediaire,
entre ce que la machine a propose et ce que le medecin a conclu. Les laisser dans le
navigateur les rendrait perissables et invérifiables.

Coordonnees
-----------
Toujours dans le repere de la LAME, jamais de l'ecran. Une annotation posee a un
grossissement doit se retrouver a un autre, et la rotation d'affichage ne doit pas la
deplacer.
"""
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone

TYPES = {
    'point': "Point d'interet",
    'mesure': "Mesure",
    'forme': "Region delimitee",
    'note': "Note",
}


class TypeInconnu(ValueError):
    """Le type d'annotation demande ne fait pas partie des types reconnus."""


class Annotations:
    """Registre des annotations, une base par installation."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS annotation (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        lame          TEXT    NOT NULL,
        type          TEXT    NOT NULL,
        horodatage    TEXT    NOT NULL,
        auteur        TEXT    NOT NULL,
        geometrie     TEXT    NOT NULL,   -- JSON, coordonnees de LAME
        texte         TEXT,
        mesure_um     REAL,               -- renseignee pour une mesure
        supprimee_le  TEXT,
        supprimee_par TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_annotation_lame ON annotation(lame);
    """

    def __init__(self, chemin):
        self.chemin = os.path.abspath(chemin)
        os.makedirs(os.path.dirname(self.chemin), exist_ok=True)
        self._verrou = threading.Lock()
        self._connexion = sqlite3.connect(self.chemin, check_same_thread=False)
        self._connexion.row_factory = sqlite3.Row
        with self._verrou:
            self._connexion.execute('PRAGMA journal_mode=WAL')
            self._connexion.executescript(self.SCHEMA)
            self._connexion.commit()

    @staticmethod
    def _maintenant():
        return datetime.now(timezone.utc).isoformat(timespec='seconds')

    def ajouter(self, lame, type_, geometrie, auteur, texte=None, mesure_um=None):
        if type_ not in TYPES:
            raise TypeInconnu(
                f"Type « {type_} » inconnu. Types acceptes : {', '.join(TYPES)}.")
        with self._verrou:
            curseur = self._connexion.execute(
                """INSERT INTO annotation
                   (lame, type, horodatage, auteur, geometrie, texte, mesure_um)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (lame, type_, self._maintenant(), auteur or 'inconnu',
                 json.dumps(geometrie), texte, mesure_um))
            self._connexion.commit()
            return curseur.lastrowid

    def lister(self, lame):
        """Annotations vivantes d'une lame, de la plus ancienne a la plus recente."""
        with self._verrou:
            lignes = self._connexion.execute(
                """SELECT * FROM annotation
                   WHERE lame = ? AND supprimee_le IS NULL
                   ORDER BY id""", (lame,)).fetchall()
        return [self._sortie(ligne) for ligne in lignes]

    def supprimer(self, identifiant, auteur):
        """Marque l'annotation supprimee. Rien n'est efface.

        Une annotation retiree reste dans la base avec la date et l'auteur du
        retrait : dans un registre destine a l'audit, effacer une trace est
        precisement ce qu'il ne faut pas pouvoir faire.
        """
        with self._verrou:
            self._connexion.execute(
                """UPDATE annotation SET supprimee_le = ?, supprimee_par = ?
                   WHERE id = ? AND supprimee_le IS NULL""",
                (self._maintenant(), auteur or 'inconnu', identifiant))
            self._connexion.commit()

    def _sortie(self, ligne):
        return {
            'id': ligne['id'],
            'lame': ligne['lame'],
            'type': ligne['type'],
            'libelle_type': TYPES.get(ligne['type'], ligne['type']),
            'horodatage': ligne['horodatage'],
            'auteur': ligne['auteur'],
            'geometrie': json.loads(ligne['geometrie']),
            'texte': ligne['texte'],
            'mesure_um': ligne['mesure_um'],
        }

    def resume(self, lame):
        """Comptes par type, pour le compte rendu."""
        annotations = self.lister(lame)
        comptes = {}
        for annotation in annotations:
            comptes[annotation['type']] = comptes.get(annotation['type'], 0) + 1
        return {'total': len(annotations), 'par_type': comptes,
                'annotations': annotations}


def densite_par_surface(nombre, tuiles, cote, microns_par_pixel, surface_mm2=2.0):
    """Convertit un compte de tuiles en densite rapportee a une surface.

    « 24 tuiles » ne veut rien dire dans un compte rendu ; « 8 pour 2 mm² » si.
    C'est la forme qu'emploie FullFocus pour ses comptes de mitoses, et c'est la
    seule qui se compare d'une lame a l'autre et d'un laboratoire a l'autre.

    Retourne None sans echelle physique : une densite sans surface est un nombre
    invente.
    """
    if not microns_par_pixel or not tuiles:
        return None
    surface_tuile_mm2 = ((cote * microns_par_pixel) / 1000.0) ** 2
    surface_totale = tuiles * surface_tuile_mm2
    if surface_totale <= 0:
        return None
    return {
        'valeur': round(nombre * surface_mm2 / surface_totale, 2),
        'surface_mm2': surface_mm2,
        'surface_examinee_mm2': round(surface_totale, 3),
        'libelle': f"{nombre * surface_mm2 / surface_totale:.1f} pour {surface_mm2:g} mm²",
    }
