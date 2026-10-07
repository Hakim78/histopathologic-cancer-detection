"""Compétences métier : une fiche ciblée par type de question.

Le modèle recevait toute la fiche (15 à 20 faits, environ 1 500 jetons). Un petit modèle s'y perd : le
7 octobre 2026, Ministral 3 3B a cité la coloration [A88.C] pour la taille d'une lésion [A88.CO]. Une
compétence dit, pour un type de question, quels faits garder et quelle consigne ajouter. Moins de faits,
c'est moins de sources où se tromper, et un prompt plus court.

Chaque compétence est un fichier JSON du dossier competences/, lisible par un pathologiste :
  declencheurs  motifs cherchés dans la question (minuscules, sans accents, expressions régulières) ;
  faits         sélecteurs : « analyse » (en-tête), « analyse.T », « analyse.P? », « analyse.AL* », « decision »,
                un identifiant (« S2 », « L1 ») ou « famille:litterature » ;
  consigne      phrase ajoutée à la consigne générale ;
  relue_par     vide tant qu'un pathologiste ne l'a pas validée.

Règles fixes, quelle que soit la compétence :
  - les faits de règle (REGLE1, REGLE2) sont toujours gardés : ce sont les garde-fous ;
  - l'en-tête de l'analyse suit tout fait d'analyse retenu (il nomme la lame : le validateur s'en sert) ;
  - aucune compétence reconnue, ou aucune ne retient de fait : la fiche complète, comme avant.
"""
import fnmatch
import json
import os
import re
import unicodedata

DOSSIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'competences')
# Le défaut observé sur Kaggle (7 octobre 2026) : une phrase de prudence ajoutée sans citation fait rejeter
# toute la réponse. Rappelé à chaque fiche ciblée.
RAPPEL = "N'ajoute aucune phrase sans citation, pas même une phrase de prudence."
FAMILLES_DE_SAVOIR = ('litterature', 'referentiel_local')


def sans_accents(texte):
    brut = unicodedata.normalize('NFD', texte.lower())
    return ''.join(c for c in brut if unicodedata.category(c) != 'Mn')


def charger(dossier=DOSSIER):
    competences = []
    for nom in sorted(os.listdir(dossier)):
        if nom.endswith('.json'):
            with open(os.path.join(dossier, nom), encoding='utf-8') as flux:
                c = json.load(flux)
            c['_motif'] = re.compile(r'\b(?:' + '|'.join(c['declencheurs']) + ')')
            competences.append(c)
    return competences


COMPETENCES = charger()


def cle(fait):
    """Nom générique d'un fait, pour les sélecteurs : A84.T devient « analyse.T », D29 « decision »."""
    if re.fullmatch(r'A\d+', fait.id):
        return 'analyse'
    trouve = re.fullmatch(r'A\d+\.(.+)', fait.id)
    if trouve:
        return 'analyse.' + trouve.group(1)
    if re.fullmatch(r'D\d+', fait.id):
        return 'decision'
    return fait.id


def retenu(fait, selecteurs):
    for selecteur in selecteurs:
        if selecteur.startswith('famille:'):
            if fait.famille == selecteur.split(':', 1)[1]:
                return True
        elif fnmatch.fnmatchcase(cle(fait), selecteur):
            return True
    return False


def cibler(question, faits, competences=COMPETENCES):
    """Renvoie (faits retenus, noms des compétences appliquées, consigne ajoutée).

    Sans compétence applicable, renvoie la fiche entière, aucune compétence et aucune consigne : le
    comportement d'avant les compétences.
    """
    forme = sans_accents(question)
    choisies = [c for c in competences if c['_motif'].search(forme)]
    # La littérature et les référentiels locaux ont déjà été cherchés POUR cette question (savoir.py) : ils sont
    # toujours gardés, avec la consigne de leur compétence, même si la question ne contient aucun déclencheur.
    if any(f.famille in FAMILLES_DE_SAVOIR for f in faits):
        choisies += [c for c in competences if c['nom'] == 'litterature' and c not in choisies]
    selecteurs = [s for c in choisies for s in c['faits']]
    gardes = [f for f in faits if not f.id.startswith('REGLE') and retenu(f, selecteurs)]
    if not gardes:
        return faits, [], None
    choisies = [c for c in choisies if any(retenu(f, c['faits']) for f in gardes)]
    if any(cle(f).startswith('analyse') for f in gardes):          # l'en-tête nomme la lame
        selecteurs.append('analyse')
    retenus = [f for f in faits if f.id.startswith('REGLE') or retenu(f, selecteurs)]
    consigne = ' '.join([c['consigne'] for c in choisies] + [RAPPEL])
    return retenus, [c['nom'] for c in choisies], consigne
