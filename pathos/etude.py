"""
Mode etude : protocole croise randomise.

Repris du schema de Huang et al., Nature Biomedical Engineering 2024 (nuclei.io), dont
l'une des deux etudes porte sur la detection de metastases ganglionnaires — la meme
tache, a l'organe pres. Leur protocole est un croisement randomise avec periode de
sevrage superieure a huit semaines.

Pourquoi ce module existe des maintenant
----------------------------------------
Parce qu'une evaluation ne se rattrape pas apres coup. Si le logiciel n'enregistre pas,
des le premier usage, quelle lame a ete lue avec assistance et en combien de temps,
aucune etude ulterieure ne pourra etablir ce que l'outil apporte. Le journal porte deja
`assistance_active` et `duree_lecture_s` : ce module leur donne un protocole.

Ce que ce module permet de mesurer, et ce qu'il ne permet pas
------------------------------------------------------------
Il mesure le TEMPS de lecture et la CONCORDANCE entre lecteurs ou entre conditions.

Il ne mesure PAS l'exactitude : sans verite terrain, on ne sait pas qui a raison. Et sur
le ganglion sentinelle, cette verite est elle-meme fragile — la reproductibilite entre
experts europeens pour distinguer cellules tumorales isolees et micrometastase donne un
kappa de 0,39 a 0,62 (Cserni, EWGBSP). Toute etude qui pretendrait mesurer une
exactitude sur cette tache devrait d'abord dire comment elle a construit sa reference.

Le biais que le croisement neutralise
-------------------------------------
Sans croisement, un ecart entre groupe assiste et groupe non assiste peut venir des
lecteurs plutot que de l'outil. En faisant lire a chacun les deux conditions, chaque
lecteur devient son propre temoin. Le sevrage evite qu'il se souvienne du cas.
"""
import csv
import hashlib
import json
import os
from dataclasses import dataclass, field

# Duree de sevrage du protocole de reference. En deca, un lecteur peut se souvenir du
# cas, et sa deuxieme lecture ne mesure plus rien.
SEVRAGE_SEMAINES_MIN = 8


class ProtocoleInvalide(ValueError):
    """La configuration de l'etude ne respecte pas le protocole croise."""


@dataclass
class Affectation:
    """Une lame, un lecteur, une condition, une periode."""
    lecteur: str
    lame: str
    periode: int            # 1 ou 2
    assistance: bool
    rang: int               # ordre de presentation dans la periode

    def resume(self):
        return {'lecteur': self.lecteur, 'lame': self.lame, 'periode': self.periode,
                'assistance': self.assistance, 'rang': self.rang}


@dataclass
class Etude:
    """Plan d'etude croise. Deterministe : meme graine, meme plan.

    Le determinisme n'est pas un detail de confort. Un plan qu'on ne peut pas
    reconstituer est un plan qu'on ne peut pas auditer, et une etude non auditable ne
    prouve rien.
    """
    nom: str
    lecteurs: list
    lames: list
    graine: int = 42
    affectations: list = field(default_factory=list)

    def __post_init__(self):
        if len(self.lecteurs) < 2:
            raise ProtocoleInvalide(
                "Un croisement demande au moins deux lecteurs : avec un seul, l'effet "
                "du lecteur reste confondu avec celui de l'outil."
            )
        if len(self.lames) < 2:
            raise ProtocoleInvalide("Au moins deux lames sont necessaires.")
        if not self.affectations:
            self.affectations = self._planifier()

    def _melanger(self, elements, sel):
        """Melange deterministe, sans Random global : la graine et le sel suffisent
        a reconstituer l'ordre exact, meme des annees plus tard."""
        empreinte = lambda e: hashlib.sha256(
            f'{self.graine}:{sel}:{e}'.encode()).hexdigest()
        return sorted(elements, key=empreinte)

    def _planifier(self):
        """Construit le plan croise.

        Chaque lecteur est affecte a un ORDRE : la moitie des lames assistee en periode
        1 et l'autre moitie en periode 2, ou l'inverse. Les deux ordres sont equilibres
        entre lecteurs, de sorte que chaque lame est vue dans les deux conditions.
        """
        milieu = len(self.lames) // 2
        affectations = []

        for indice, lecteur in enumerate(self._melanger(self.lecteurs, 'lecteurs')):
            ordre = indice % 2                      # alternance des deux ordres
            lames = self._melanger(self.lames, f'lames:{lecteur}')
            groupe_a, groupe_b = lames[:milieu], lames[milieu:]

            for periode, (groupe, assiste) in enumerate(
                    [(groupe_a, ordre == 0), (groupe_b, ordre == 1)], start=1):
                for rang, lame in enumerate(
                        self._melanger(groupe, f'ordre:{lecteur}:{periode}'), start=1):
                    affectations.append(Affectation(lecteur, lame, periode,
                                                    assiste, rang))
        return affectations

    def pour(self, lecteur, periode=1):
        """Les lames a lire par ce lecteur dans cette periode, dans l'ordre prevu."""
        return sorted((a for a in self.affectations
                       if a.lecteur == lecteur and a.periode == periode),
                      key=lambda a: a.rang)

    def condition(self, lecteur, lame, periode):
        """L'assistance est-elle active pour ce triplet ? None si non prevu."""
        for affectation in self.affectations:
            if (affectation.lecteur == lecteur and affectation.lame == lame
                    and affectation.periode == periode):
                return affectation.assistance
        return None

    def equilibre(self):
        """Verifie que chaque lame est bien vue dans les deux conditions.

        Un desequilibre invalide l'analyse : une lame toujours lue assistee ne dit rien
        sur l'apport de l'assistance.
        """
        par_lame = {}
        for affectation in self.affectations:
            avec, sans = par_lame.setdefault(affectation.lame, [0, 0])
            par_lame[affectation.lame] = ([avec + 1, sans] if affectation.assistance
                                          else [avec, sans + 1])
        desequilibrees = {lame: compte for lame, compte in par_lame.items()
                          if 0 in compte}
        return {
            'lames': len(par_lame),
            'equilibree': not desequilibrees,
            'desequilibrees': desequilibrees,
            'affectations': len(self.affectations),
        }

    def enregistrer(self, chemin):
        os.makedirs(os.path.dirname(os.path.abspath(chemin)) or '.', exist_ok=True)
        with open(chemin, 'w', encoding='utf-8') as flux:
            json.dump({'nom': self.nom, 'lecteurs': self.lecteurs, 'lames': self.lames,
                       'graine': self.graine, 'sevrage_semaines_min': SEVRAGE_SEMAINES_MIN,
                       'affectations': [a.resume() for a in self.affectations]},
                      flux, indent=2, ensure_ascii=False)
        return chemin

    @classmethod
    def charger(cls, chemin):
        with open(chemin, encoding='utf-8') as flux:
            contenu = json.load(flux)
        etude = cls(nom=contenu['nom'], lecteurs=contenu['lecteurs'],
                    lames=contenu['lames'], graine=contenu['graine'],
                    affectations=[Affectation(**a) for a in contenu['affectations']])
        return etude


def collecter(journal, etude=None):
    """Extrait du journal les mesures exploitables : une ligne par decision.

    On ne retient que les decisions horodatees avec une duree : une decision sans duree
    ne sert a rien dans une etude qui mesure le temps.
    """
    lignes = []
    for analyse in journal._lire("SELECT * FROM analyse ORDER BY id"):
        for decision in journal.decisions(analyse['id']):
            if decision['duree_lecture_s'] is None:
                continue
            inference = json.loads(analyse['inference'])
            lignes.append({
                'analyse_id': analyse['id'],
                'horodatage': decision['horodatage'],
                'lecteur': decision['operateur'],
                'lame': analyse['lame'],
                'assistance': bool(decision['assistance_active']),
                'issue': decision['issue'],
                'duree_s': decision['duree_lecture_s'],
                'tuiles': inference.get('tuiles'),
                'signalees': inference.get('a_relire'),
                'empreinte_modele': analyse['empreinte_modele'],
            })
    return lignes


def synthetiser(lignes):
    """Compare les deux conditions. Mediane, pas moyenne.

    Les durees de lecture sont fortement asymetriques : un cas difficile peut prendre
    dix fois le temps median, et une moyenne serait tiree par ces quelques cas. Steiner
    et al. rapportent d'ailleurs des medianes.
    """
    def mediane(valeurs):
        if not valeurs:
            return None
        tries = sorted(valeurs)
        milieu = len(tries) // 2
        return (tries[milieu] if len(tries) % 2
                else (tries[milieu - 1] + tries[milieu]) / 2)

    avec = [l['duree_s'] for l in lignes if l['assistance']]
    sans = [l['duree_s'] for l in lignes if not l['assistance']]

    resultat = {
        'lectures': len(lignes),
        'avec_assistance': len(avec),
        'sans_assistance': len(sans),
        'duree_mediane_avec': mediane(avec),
        'duree_mediane_sans': mediane(sans),
        'lecteurs': sorted({l['lecteur'] for l in lignes}),
        'lames': sorted({l['lame'] for l in lignes}),
    }

    if resultat['duree_mediane_avec'] and resultat['duree_mediane_sans']:
        resultat['ecart_median_s'] = round(
            resultat['duree_mediane_sans'] - resultat['duree_mediane_avec'], 2)

    # Une comparaison sur trop peu de lectures ne veut rien dire. On le dit plutot que
    # de laisser un chiffre passer pour un resultat.
    if len(avec) < 10 or len(sans) < 10:
        resultat['reserve'] = (
            f"{len(avec)} lectures assistees et {len(sans)} non assistees : trop peu "
            "pour conclure. Ces valeurs decrivent l'echantillon, elles ne l'infererent "
            "pas."
        )
    return resultat


def exporter_csv(lignes, chemin):
    """Export brut, une ligne par lecture, pour analyse par un tiers.

    Le format ouvert est volontaire : une etude dont les donnees ne sortent que par le
    logiciel qui les a produites n'est pas verifiable.
    """
    if not lignes:
        raise ValueError("Aucune lecture a exporter.")
    os.makedirs(os.path.dirname(os.path.abspath(chemin)) or '.', exist_ok=True)
    with open(chemin, 'w', encoding='utf-8', newline='') as flux:
        redacteur = csv.DictWriter(flux, fieldnames=list(lignes[0]), delimiter=';')
        redacteur.writeheader()
        redacteur.writerows(lignes)
    return chemin
