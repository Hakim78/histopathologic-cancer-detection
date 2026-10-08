"""Mesure de la recherche documentaire, configuration par configuration.

  py -3.12 -m recherche.evaluer_recherche                      configurations possibles sur ce poste
  py -3.12 -m recherche.evaluer_recherche --mlflow             idem, enregistré dans l'expérience recherche-pathos
  py -3.12 -m recherche.evaluer_recherche --importer resultats_recherche_kaggle.json --mlflow
                                                               résultats calculés sur Kaggle (avec les modèles)
  ajouter --ecrire-seuil pour écrire le seuil de refus calibré dans corpus/index/seuil.json

Jeu de questions : recherche/questions_recherche.jsonl. Chaque question porte une ou plusieurs « ancres » :
des extraits exacts du passage qui y répond. Un passage est pertinent s'il contient une ancre (comparaison sans
accents ni majuscules, espaces normalisés) : la mesure ne dépend donc pas du découpage. Les questions
`"repondable": false` n'ont pas de réponse dans le corpus : elles servent à calibrer le seuil de refus.

Mesures, sur les questions qui ont une réponse : rappel@1, rappel@5, rappel@20 (le bon passage est-il parmi les
k premiers), MRR@20 (moyenne de 1 / rang du premier bon passage), nDCG@10 ; latence médiane et 95e centile.
Seuil de refus : celui qui maximise l'exactitude équilibrée (moyenne du taux de questions avec réponse gardées
et du taux de questions sans réponse refusées), calculé sur le score du premier passage.
"""
import argparse
import json
import math
import os
import re
import statistics
import time

from recherche.decoupage import INDEX, normaliser
from recherche.index_lexical import IndexLexical
from recherche.pipeline import CONFIGURATIONS, SEUIL, Chercheur

ICI = os.path.dirname(os.path.abspath(__file__))
QUESTIONS = os.path.join(ICI, 'questions_recherche.jsonl')
EXPERIENCE = 'recherche-pathos'


APOSTROPHES = str.maketrans({'’': "'", '‘': "'", '`': "'", ' ': ' ', ' ': ' ', '­': ''})


def forme(texte):
    """Forme de comparaison : sans accents ni majuscules, apostrophes et espaces unifiées. Le 8 octobre 2026, les
    apostrophes typographiques des PDF faisaient manquer 13 ancres sur 40 écrites avec l'apostrophe droite."""
    return re.sub(r'\s+', ' ', normaliser(texte.translate(APOSTROPHES))).strip()


def pertinent(passage, ancres):
    texte = forme(passage['texte'])
    return any(forme(a) in texte for a in ancres)


def charger_questions(chemin=QUESTIONS):
    with open(chemin, encoding='utf-8') as flux:
        return [json.loads(l) for l in flux if l.strip()]


def mesurer(chercheur, configuration, questions, profondeur=20):
    lignes = []
    for q in questions:
        reponse = chercheur.chercher(q['question'], nombre=profondeur, configuration=configuration)
        drapeaux = [pertinent(r['passage'], q.get('ancres', [])) for r in reponse['resultats']]
        rang = next((i + 1 for i, d in enumerate(drapeaux) if d), None)
        lignes.append({'id': q['id'], 'question': q['question'], 'repondable': q.get('repondable', True),
                       'categorie': q.get('categorie', ''), 'rang': rang, 'drapeaux': drapeaux[:10],
                       'score_premier': reponse['resultats'][0]['score'] if reponse['resultats'] else None,
                       'premiers': [(r['id'], r['score']) for r in reponse['resultats']],     # les 20, pour renoter sans GPU
                       'latence_ms': reponse['latences']['total_ms'], 'configuration': reponse['configuration']})
    return lignes


def ndcg(drapeaux, k=10):
    gain = sum(1 / math.log2(i + 2) for i, d in enumerate(drapeaux[:k]) if d)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, sum(drapeaux))))
    return gain / ideal if ideal else 0.0


def seuil_calibre(lignes):
    """Seuil sur le score du premier passage qui sépare au mieux questions avec et sans réponse."""
    avec = [l['score_premier'] for l in lignes if l['repondable'] and l['score_premier'] is not None]
    sans = [l['score_premier'] for l in lignes if not l['repondable'] and l['score_premier'] is not None]
    if not avec or not sans:
        return None
    meilleur = None
    for seuil in sorted(set(avec + sans)):
        gardees = sum(s >= seuil for s in avec) / len(avec)
        refusees = sum(s < seuil for s in sans) / len(sans)
        equilibree = (gardees + refusees) / 2
        if meilleur is None or equilibree > meilleur['exactitude_equilibree']:
            meilleur = {'seuil': seuil, 'exactitude_equilibree': round(equilibree, 4),
                        'questions_avec_reponse_gardees': round(gardees, 4), 'questions_sans_reponse_refusees': round(refusees, 4)}
    return meilleur


def bilan(lignes):
    avec = [l for l in lignes if l['repondable']]
    rangs = [l['rang'] for l in avec]
    latences = sorted(l['latence_ms'] for l in lignes)
    mesures = {f'rappel_{k}': round(sum(1 for r in rangs if r and r <= k) / len(avec), 4) for k in (1, 5, 20)}
    mesures['mrr_20'] = round(sum(1 / r for r in rangs if r) / len(avec), 4)
    mesures['ndcg_10'] = round(sum(ndcg(l['drapeaux']) for l in avec) / len(avec), 4)
    mesures['latence_mediane_ms'] = round(statistics.median(latences), 1)
    mesures['latence_p95_ms'] = round(latences[min(len(latences) - 1, int(0.95 * len(latences)))], 1)
    return mesures, seuil_calibre(lignes)


def renoter(resultats, questions):
    """Recalcule rangs et mesures à partir des listes de résultats enregistrées (les 20 premiers identifiants) et
    des ancres actuelles : un jeu de questions corrigé se renote sans relancer la recherche."""
    index = IndexLexical()
    par_id = {q['id']: q for q in questions}
    for configuration, r in resultats['configurations'].items():
        if any(len(l['premiers']) < 20 for l in r['lignes']):
            continue                                        # anciens résultats : 5 identifiants seulement
        for l in r['lignes']:
            q = par_id.get(l['id'])
            if q is None:
                continue
            drapeaux = [pertinent(index.passage(i), q.get('ancres', [])) for i, _ in l['premiers']]
            l['rang'] = next((k + 1 for k, d in enumerate(drapeaux) if d), None)
            l['drapeaux'] = drapeaux[:10]
        r['mesures'], r['seuil'] = bilan(r['lignes'])


def rapport(resultats):
    sortie = ['| Configuration | Rappel@1 | Rappel@5 | Rappel@20 | MRR@20 | nDCG@10 | Latence médiane | Seuil (exactitude équilibrée) |',
              '|---|---|---|---|---|---|---|---|']
    for configuration, r in resultats['configurations'].items():
        m, s = r['mesures'], r['seuil']
        seuil = f"{s['seuil']:.3f} ({s['exactitude_equilibree']:.2f})" if s else '-'
        sortie.append(f"| {configuration} | {m['rappel_1']:.2f} | {m['rappel_5']:.2f} | {m['rappel_20']:.2f} | {m['mrr_20']:.2f} | "
                      f"{m['ndcg_10']:.2f} | {m['latence_mediane_ms']:.0f} ms | {seuil} |")
    manques = {}
    for configuration, r in resultats['configurations'].items():
        manques[configuration] = [l['id'] for l in r['lignes'] if l['repondable'] and not (l['rang'] and l['rang'] <= 5)]
    sortie += ['', 'Questions dont le bon passage n\'est pas dans les 5 premiers :']
    sortie += [f"- {c} : {', '.join(ids) or 'aucune'}" for c, ids in manques.items()]
    return '\n'.join(sortie)


def evaluer(configurations=None, chemin_questions=QUESTIONS, encodeur=None, reclasseur=None, origine='poste local'):
    questions = charger_questions(chemin_questions)
    chercheur = Chercheur('hybride+reclassement', encodeur=encodeur, reclasseur=reclasseur)
    possibles = [c for c in CONFIGURATIONS if chercheur.effective(c) == c]
    resultats = {'date': time.strftime('%Y-%m-%dT%H:%M:%S'), 'origine': origine,
                 'questions': len(questions), 'avec_reponse': sum(q.get('repondable', True) for q in questions),
                 'passages': len(chercheur.index.tous()), 'configurations': {},
                 'encodeur': getattr(encodeur, 'depot', None), 'reclasseur': getattr(reclasseur, 'depot', None)}
    for configuration in (configurations or possibles):
        if configuration not in possibles:
            print(f"  {configuration} : impossible sur ce poste (modèle ou vecteurs absents)")
            continue
        lignes = mesurer(chercheur, configuration, questions)
        mesures, seuil = bilan(lignes)
        resultats['configurations'][configuration] = {'mesures': mesures, 'seuil': seuil, 'lignes': lignes}
    return resultats


def consigner(resultats, chemin_json):
    import sys
    sys.path.insert(0, os.path.dirname(ICI))
    import suivi
    mlflow = suivi.configurer_experience(EXPERIENCE, {'objet': 'recherche documentaire du copilote : retrouver le bon passage'})
    identifiants = {}
    for configuration, r in resultats['configurations'].items():
        with mlflow.start_run(run_name=f"recherche · {configuration} · {resultats['origine']}") as run:
            mlflow.log_params({'configuration': configuration, 'questions': resultats['questions'],
                               'questions_avec_reponse': resultats['avec_reponse'], 'passages': resultats['passages'],
                               'encodeur': resultats.get('encodeur') or 'aucun', 'reclasseur': resultats.get('reclasseur') or 'aucun',
                               'origine': resultats['origine']})
            mlflow.log_metrics(r['mesures'])
            if r['seuil']:
                mlflow.log_metrics({f"seuil_{k}": v for k, v in r['seuil'].items()})
            mlflow.log_artifact(chemin_json)
            identifiants[configuration] = run.info.run_id
    return identifiants


def main():
    analyseur = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    analyseur.add_argument('--configurations', nargs='*', choices=CONFIGURATIONS)
    analyseur.add_argument('--questions', default=QUESTIONS)
    analyseur.add_argument('--importer', help='résultats JSON produits ailleurs (Kaggle)')
    analyseur.add_argument('--sortie', default=os.path.join(INDEX, 'resultats_recherche.json'))
    analyseur.add_argument('--mlflow', action='store_true')
    analyseur.add_argument('--ecrire-seuil', action='store_true', help='écrit le seuil de la meilleure configuration')
    arguments = analyseur.parse_args()
    if arguments.importer:
        with open(arguments.importer, encoding='utf-8') as flux:
            resultats = json.load(flux)
        chemin_json = arguments.importer
        renoter(resultats, charger_questions(arguments.questions))
    else:
        resultats = evaluer(arguments.configurations, arguments.questions)
        chemin_json = arguments.sortie
        with open(chemin_json, 'w', encoding='utf-8') as flux:
            json.dump(resultats, flux, ensure_ascii=False, indent=1)
    print(f"{resultats['questions']} questions ({resultats['avec_reponse']} avec réponse), {resultats['passages']} passages, "
          f"{resultats['origine']}\n")
    print(rapport(resultats))
    if arguments.ecrire_seuil:
        meilleure = max(resultats['configurations'].items(), key=lambda c: c[1]['mesures']['mrr_20'])
        if meilleure[1]['seuil']:
            with open(SEUIL, 'w', encoding='utf-8') as flux:
                json.dump({'configuration': meilleure[0], **meilleure[1]['seuil'], 'calibre_le': resultats['date'],
                           'origine': resultats['origine']}, flux, ensure_ascii=False, indent=1)
            print(f"\nseuil écrit pour {meilleure[0]} : {meilleure[1]['seuil']['seuil']:.3f}")
    if arguments.mlflow:
        for configuration, identifiant in consigner(resultats, chemin_json).items():
            print(f"run MLflow {configuration} : {identifiant}")


if __name__ == '__main__':
    main()
