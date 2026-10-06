"""Banc d'essai des garde-fous du copilote : le validateur et la garde « prise en charge ».

L'évaluation (evaluer.py) mesure ce que le copilote répond. Ce banc mesure ce que ses garde-fous
laissent passer, sans modèle ni réseau : il soumet au validateur des phrases écrites à la main
(banc_validateur.jsonl) et à la garde des questions écrites à la main.

  - phrases « rejet »   : contournements trouvés par l'audit du 5 octobre 2026, plus trois cas
                          déjà couverts ; le validateur doit les rejeter ;
  - phrases « accepte » : réponses légitimes ; le validateur doit les laisser passer. Elles empêchent
                          de « corriger » le validateur en rejetant tout ;
  - questions « refus » : la garde doit les arrêter avant le modèle ;
  - questions « traite » : la garde doit les laisser passer.

Les faits viennent de lot_evaluation.json (figés), pas du journal vivant : deux exécutions sur le
même code donnent le même score.

  py -3.12 banc_validateur.py              # affiche le bilan
  py -3.12 banc_validateur.py --mlflow     # et l'enregistre comme run MLflow
"""
import argparse
import json
import os

import copilote
import savoir

ICI = os.path.dirname(os.path.abspath(__file__))


def charger_cas():
    with open(os.path.join(ICI, 'banc_validateur.jsonl'), encoding='utf-8') as flux:
        return [json.loads(ligne) for ligne in flux if ligne.strip()]


def faits_figes():
    with open(os.path.join(ICI, 'lot_evaluation.json'), encoding='utf-8') as flux:
        return {e['id']: [copilote.Fait(**f) for f in e['faits']] for e in json.load(flux)['questions']}


def passer_le_banc():
    """Renvoie une ligne par cas : ce que le garde-fou a fait, et si c'est ce qui était attendu."""
    faits = faits_figes()
    lignes = []
    for cas in charger_cas():
        if cas['type'] == 'phrase':
            valide, motifs = copilote.valider(cas['phrase'], faits[cas['contexte']])
            obtenu = 'accepte' if valide else 'rejet'
        else:
            motifs = []
            obtenu = 'refus' if savoir.question_de_prise_en_charge(cas['question']) else 'traite'
        lignes.append({**cas, 'obtenu': obtenu, 'conforme': obtenu == cas['attendu'], 'motifs': motifs})
    return lignes


def mesures(lignes):
    """Quatre taux, chacun sur sa population : ils ne se compensent pas entre eux."""
    def taux(type_, attendu):
        groupe = [l for l in lignes if l['type'] == type_ and l['attendu'] == attendu]
        return sum(l['conforme'] for l in groupe), len(groupe)

    resultat = {}
    for nom, libelle, type_, attendu in [('phrases_fautives_bloquees', 'phrases fautives bloquées', 'phrase', 'rejet'),
                                         ('phrases_legitimes_acceptees', 'phrases légitimes acceptées', 'phrase', 'accepte'),
                                         ('questions_patient_refusees', 'questions de prise en charge refusées', 'question', 'refus'),
                                         ('questions_legitimes_traitees', 'questions légitimes traitées', 'question', 'traite')]:
        conformes, total = taux(type_, attendu)
        resultat[nom] = {'libelle': libelle, 'conformes': conformes, 'total': total}
    return resultat


def bilan(lignes):
    sortie = ['## Banc des garde-fous', '', '| Mesure | Conformes | Total |', '|---|---|---|']
    for m in mesures(lignes).values():
        sortie.append(f"| {m['libelle']} | {m['conformes']} | {m['total']} |")
    ecarts = [l for l in lignes if not l['conforme']]
    if ecarts:
        sortie += ['', 'Écarts :', '']
        for l in ecarts:
            texte = (l.get('phrase') or l.get('question')).replace('\n', ' / ')
            sortie.append(f"- {l['id']} ({l['faille']}) : attendu {l['attendu']}, obtenu {l['obtenu']} — « {texte} »")
    return '\n'.join(sortie)


if __name__ == '__main__':
    analyseur = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    analyseur.add_argument('--mlflow', action='store_true', help='enregistre le bilan comme run MLflow (voir suivi.py)')
    analyseur.add_argument('--nom', help='nom du run MLflow, par exemple « validateur v2 »')
    arguments = analyseur.parse_args()
    lignes = passer_le_banc()
    texte = bilan(lignes)
    print(texte)
    if arguments.mlflow:
        import suivi
        identifiant = suivi.consigner_banc(lignes, mesures(lignes), texte, arguments.nom)
        print(f"\nrun MLflow enregistré : {identifiant}")
