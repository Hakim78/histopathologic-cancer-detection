"""Outils du copilote : ce que le copilote FAIT, en plus de ce qu'il dit.

Deux familles, toutes deux exécutées par le code, jamais par le modèle de langage :

1. Les gestes dans la visionneuse (`actions_pour`). La réponse porte une liste d'actions que la visionneuse
   exécute : centrer la vue sur la tuile la plus suspecte, ouvrir le parcours de relecture, exporter le compte
   rendu. Le geste est décidé par des mots de la question et par les faits présents dans la fiche (une tuile sans
   coordonnées dans la fiche ne peut pas être visée). Rien n'est exécuté avant la décision du praticien quand la
   fiche ne contient pas encore les résultats : il n'y a alors simplement pas de tuile à viser.

2. Les comptes dans le journal (`faits_journal_etendus`). « Combien de lames cette semaine ? », « durée de lecture
   moyenne ce mois ? », « combien de décisions confirmées ? » : la question est lue (période, filtre), une requête
   SQL fixe est exécutée, et le résultat devient un fait numéroté J3, J4... que le modèle cite comme les autres.
   Aucun nom d'opérateur ne sort : seuls des nombres.
"""
import datetime
import re
import sqlite3
import statistics
import unicodedata

from copilote import Fait, nombre

PERIODES = (
    (r"aujourd.?hui", 'aujourd\'hui', 0),
    (r"\bhier\b", 'hier', 1),
    (r"(cette|la) semaine|7 derniers jours|sept derniers jours", 'ces 7 derniers jours', 7),
    (r"(ce|le) mois|30 derniers jours|trente derniers jours", 'ces 30 derniers jours', 30),
    (r"(\d+) derniers jours", None, None),
    (r"(cette|l.)\s*annee|365 derniers jours", 'ces 365 derniers jours', 365),
)
# Un compte est demandé quand la question mesure (combien, moyenne...) QUELQUE CHOSE du journal (analyses, lames,
# décisions, lectures), ou borne une période. « Combien de tuiles ? » porte sur une analyse, pas sur le journal.
MESURE = re.compile(r"combien|nombre|moyenne|mediane|total|taux|part\b|proportion|duree")
SUJET_DU_JOURNAL = re.compile(r"analyses?\b|lames?\b|decisions?|lectures?|journal|confirm|rejet|complement|assistance|praticien|operateur")
ISSUES = {'confirmees': 'confirmee', 'confirmee': 'confirmee', 'rejetees': 'rejetee', 'rejetee': 'rejetee',
          'complements': 'complements_requis'}


def sans_accents(texte):
    brut = unicodedata.normalize('NFD', texte.lower())
    return ''.join(c for c in brut if unicodedata.category(c) != 'Mn')


def periode(question):
    """(libellé, borne de début ISO) ou (None, None) si la question ne borne pas le temps."""
    texte = sans_accents(question)
    for motif, libelle, jours in PERIODES:
        trouve = re.search(motif, texte)
        if not trouve:
            continue
        if jours is None:
            jours, libelle = int(trouve.group(1)), f"ces {trouve.group(1)} derniers jours"
        debut = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=jours)
        if jours == 0:
            debut = debut.replace(hour=0, minute=0, second=0, microsecond=0)
        if jours == 1:
            debut = debut.replace(hour=0, minute=0, second=0, microsecond=0)
            return libelle, (debut.isoformat(timespec='seconds'), (debut + datetime.timedelta(days=1)).isoformat(timespec='seconds'))
        return libelle, (debut.isoformat(timespec='seconds'), None)
    return None, None


def faits_journal_etendus(question, chemin_base):
    """Faits de comptage sur le journal, selon la période et les filtres lus dans la question. [] si hors sujet."""
    texte = sans_accents(question)
    libelle, bornes = periode(question)
    if re.search(r"cette lame|la lame [a-z0-9_]+|cette analyse", texte):
        return []                                          # question sur une lame précise : ce sont ses faits qui répondent
    if not (MESURE.search(texte) and SUJET_DU_JOURNAL.search(texte)) and not libelle:
        return []
    base = sqlite3.connect(f'file:{chemin_base}?mode=ro', uri=True)
    ou, parametres = '', []
    if bornes:
        ou = ' WHERE horodatage >= ?' + (' AND horodatage < ?' if bornes[1] else '')
        parametres = [b for b in bornes if b]
    quand = f" {libelle}" if libelle else ' dans tout le journal'
    faits = []
    n_analyses, n_lames = base.execute(f'SELECT count(*), count(DISTINCT lame) FROM analyse{ou}', parametres).fetchone()
    faits.append(Fait('J3', f"Analyses{quand} : {n_analyses}, portant sur {n_lames} lames distinctes.", 'journal'))
    decisions = base.execute(f'SELECT issue, duree_lecture_s, assistance_active FROM decision{ou}', parametres).fetchall()
    if decisions:
        par_issue = {}
        for issue, _, _ in decisions:
            par_issue[issue] = par_issue.get(issue, 0) + 1
        detail = ', '.join(f"{n} {issue.replace('_', ' ')}" for issue, n in sorted(par_issue.items()))
        faits.append(Fait('J4', f"Décisions{quand} : {len(decisions)} ({detail}).", 'journal'))
        durees = [d for _, d, _ in decisions if d is not None]
        if durees:
            faits.append(Fait('J5', f"Durée de lecture{quand} : médiane {nombre(statistics.median(durees), 0)} secondes, "
                                    f"moyenne {nombre(statistics.mean(durees), 0)} secondes, sur {len(durees)} lectures chronométrées.", 'journal'))
        avec = sum(1 for _, _, a in decisions if a)
        faits.append(Fait('J6', f"Assistance active lors de la décision{quand} : {avec} décisions sur {len(decisions)}.", 'journal'))
    else:
        faits.append(Fait('J4', f"Aucune décision du praticien enregistrée{quand}.", 'journal'))
    voulue = next((ISSUES[m] for m in ISSUES if m in texte), None)
    if voulue and decisions:
        n = sum(1 for issue, _, _ in decisions if issue == voulue)
        faits.append(Fait('J7', f"Décisions « {voulue.replace('_', ' ')} »{quand} : {n} sur {len(decisions)}.", 'journal'))
    base.close()
    return faits


TUILE = re.compile(r"position x (\d+), y (\d+), côté (\d+) px")
VISER = re.compile(r"montre|affiche|centre|ou se trouve|ou est|emmene|va sur|zoom|voir la tuile|la plus suspecte|tuile de rang")
RELIRE = re.compile(r"relire|relecture|tuiles? signalee|parcours")
COMPTE_RENDU = re.compile(r"compte.?rendu|rediger|exporte|rapport")


def actions_pour(question, faits):
    """Gestes que la visionneuse peut exécuter après la réponse, décidés par la question et les faits présents."""
    texte = sans_accents(question)
    actions = []
    if VISER.search(texte):
        rang = re.search(r"tuile de rang (\d)", texte)
        voulu = f".P{rang.group(1)}" if rang else '.P1'
        for f in faits:
            if f.id.endswith(voulu) and f.famille == 'resultat':
                trouve = TUILE.search(f.texte)
                if trouve:
                    x, y, cote = (int(v) for v in trouve.groups())
                    actions.append({'type': 'centrer', 'x': x, 'y': y, 'cote': cote, 'fait': f.id,
                                    'libelle': f"Centrer la vue sur la tuile {f.id.split('.')[-1][1:]}"})
                break
    if RELIRE.search(texte) and any(f.famille == 'resultat' for f in faits):
        actions.append({'type': 'relecture', 'libelle': 'Ouvrir le parcours de relecture des tuiles signalées'})
    if COMPTE_RENDU.search(texte) and any(f.famille == 'decision' and f.id.startswith('D') for f in faits):
        actions.append({'type': 'compte_rendu', 'libelle': 'Exporter le compte rendu'})
    return actions
