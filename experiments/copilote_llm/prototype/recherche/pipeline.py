"""La chaîne de recherche : candidats, fusion, reclassement, seuil de refus.

Configurations (mesurées une à une par evaluer_recherche.py) :
  bm25                    mots exacts seulement (le seul possible sans les modèles)
  dense                   sens seulement (bge-m3), comme le principal concurrent observé le 8 octobre 2026
  hybride                 les deux, fusionnées par RRF : score = somme de 1 / (60 + rang)
  hybride+reclassement    puis bge-reranker-v2-m3 relit les 30 premiers face à la question
La configuration demandée descend d'elle-même si un modèle manque, et le résultat dit laquelle a servi.

Seuil de refus : sous le seuil calibré (corpus/index/seuil.json, écrit par evaluer_recherche.py), la
recherche renvoie « refus » plutôt qu'un passage faible. Un passage qui ressemble à la question sans y répondre
est le pire cas pour un copilote médical : il donne une citation à une réponse fausse.
"""
import json
import os
import time

import numpy as np

from recherche.decoupage import INDEX, SEPARATEUR_SECTION
from recherche.index_lexical import IndexLexical

VECTEURS = os.path.join(INDEX, 'vecteurs_bge-m3.npy')
IDS_VECTEURS = os.path.join(INDEX, 'vecteurs_ids.json')
SEUIL = os.path.join(INDEX, 'seuil.json')
K_RRF = 60
CONFIGURATIONS = ('bm25', 'dense', 'hybride', 'hybride+reclassement')


def texte_a_lire(passage):
    """Ce que lisent l'encodeur et le reclasseur : le chemin du passage, puis son texte."""
    chemin = SEPARATEUR_SECTION.join(x for x in (passage['titre'], passage['section']) if x)
    return f"{chemin}\n{passage['texte']}"


def fusion_rrf(classements, k=K_RRF):
    scores = {}
    for classement in classements:
        for rang, (identifiant, _) in enumerate(classement, 1):
            scores[identifiant] = scores.get(identifiant, 0.0) + 1.0 / (k + rang)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def construire_vecteurs(encodeur, index=None):
    """Représentations de tous les passages (sur GPU : Kaggle ou serveur d'hôpital)."""
    index = index or IndexLexical()
    passages = index.tous()
    vecteurs = encodeur.encoder([texte_a_lire(p) for p in passages])
    np.save(VECTEURS, vecteurs.astype(np.float16))
    with open(IDS_VECTEURS, 'w', encoding='utf-8') as flux:
        json.dump([p['id'] for p in passages], flux)
    return len(passages)


class Chercheur:
    def __init__(self, configuration='hybride+reclassement', encodeur=None, reclasseur=None):
        self.index = IndexLexical()
        self.encodeur, self.reclasseur = encodeur, reclasseur
        self.vecteurs = self.ids = None
        if os.path.exists(VECTEURS) and os.path.exists(IDS_VECTEURS):
            self.vecteurs = np.load(VECTEURS).astype(np.float32)
            with open(IDS_VECTEURS, encoding='utf-8') as flux:
                self.ids = json.load(flux)
        self.configuration_demandee = configuration
        self.configuration = self.effective(configuration)
        self.seuil = None
        if os.path.exists(SEUIL):
            with open(SEUIL, encoding='utf-8') as flux:
                reglage = json.load(flux)
            if reglage.get('configuration') == self.configuration:
                self.seuil = reglage['seuil']

    def effective(self, configuration):
        """Ce qu'on peut vraiment faire avec les modèles et les vecteurs présents."""
        dense = self.encodeur is not None and self.vecteurs is not None
        if configuration in ('dense', 'hybride', 'hybride+reclassement') and not dense:
            return 'bm25'
        if configuration == 'hybride+reclassement' and self.reclasseur is None:
            return 'hybride'
        return configuration

    def chercher_dense(self, question, nombre):
        requete = self.encodeur.encoder([question])[0]
        similarites = self.vecteurs @ requete
        ordre = np.argsort(-similarites)[:nombre]
        return [(self.ids[i], float(similarites[i])) for i in ordre]

    def chercher(self, question, nombre=5, candidats=50, a_reclasser=30, configuration=None):
        configuration = self.effective(configuration or self.configuration)
        latences, debut = {}, time.perf_counter()
        lexical = self.index.chercher(question, candidats) if configuration != 'dense' else []
        latences['bm25_ms'] = round(1000 * (time.perf_counter() - debut), 1)
        dense = []
        if configuration in ('dense', 'hybride', 'hybride+reclassement'):
            t = time.perf_counter()
            dense = self.chercher_dense(question, candidats)
            latences['dense_ms'] = round(1000 * (time.perf_counter() - t), 1)
        if configuration == 'bm25':
            classement = lexical
        elif configuration == 'dense':
            classement = dense
        else:
            classement = fusion_rrf([lexical, dense])
        details = {i: {'bm25': None, 'dense': None} for i, _ in classement}
        for i, s in lexical:
            details.setdefault(i, {})['bm25'] = round(s, 4)
        for i, s in dense:
            details.setdefault(i, {})['dense'] = round(s, 4)
        resultats = [{'id': i, 'score': round(s, 6), 'scores': dict(details.get(i, {}), fusion=round(s, 6))}
                     for i, s in classement]
        if configuration == 'hybride+reclassement' and resultats:
            t = time.perf_counter()
            tete = resultats[:a_reclasser]
            passages = [self.index.passage(r['id']) for r in tete]
            notes = self.reclasseur.noter(question, [texte_a_lire(p) for p in passages])
            for r, note in zip(tete, notes):
                r['scores']['reclassement'] = round(note, 4)
                r['score'] = round(note, 6)
            resultats = sorted(tete, key=lambda r: r['score'], reverse=True)
            latences['reclassement_ms'] = round(1000 * (time.perf_counter() - t), 1)
        resultats = resultats[:nombre]
        for r in resultats:
            r['passage'] = self.index.passage(r['id'])
        refus = bool(self.seuil is not None and (not resultats or resultats[0]['score'] < self.seuil))
        latences['total_ms'] = round(1000 * (time.perf_counter() - debut), 1)
        return {'configuration': configuration, 'resultats': resultats, 'refus': refus, 'seuil': self.seuil,
                'latences': latences}
