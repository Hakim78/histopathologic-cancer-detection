"""Analyse de l'expérience A' : verdicts de l'ABMIL verrouillé sur les lames TCGA-BRCA.

Lit `resultats_abmil/verdicts.jsonl` (un enregistrement par lame et condition ; le dernier
compte si une lame a été rejouée, et seulement si son .npz existe) et produit :
  - par condition congelée : AUC tumeur/normal sur la probabilité ABMIL, IC 95 % bootstrap
    (1000 tirages, graine 0, comme analyse_a.py), sensibilité et spécificité au seuil
    verrouillé 0,50, médianes par classe ;
  - condition dx : part de lames positives au seuil, médiane ;
  - concentration de l'attention (part des 10 patches les plus lourds) ;
  - temps médians par lame.
Écrit `analyse_a_abmil.md` et `analyse_a_abmil.json` dans le même dossier.
"""
import json
import os
import sys

import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

RACINE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.dirname(__file__))
from analyse_a import auc_bootstrap          # noqa: E402  (même définition que l'expérience A)

SORTIE = os.path.join(RACINE, 'experiments', 'frozen_2026-09-16', 'resultats_abmil')
SEUIL = 0.50
CHAMPS_TEMPS = ('temps_tuilage_s', 'temps_lecture_s', 'temps_conversion_s', 'temps_uni_s', 'temps_abmil_s')


def charger():
    enregistrements = {}
    with open(os.path.join(SORTIE, 'verdicts.jsonl'), encoding='utf-8') as flux:
        for ligne in flux:
            e = json.loads(ligne)
            if os.path.exists(os.path.join(SORTIE, f"{e['lame']}__{e['condition']}.npz")):
                enregistrements[(e['lame'], e['condition'])] = e
    return list(enregistrements.values())


def fmt(x, n=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 'sans objet'
    return f"{x:.{n}f}".replace('.', ',')


def main():
    donnees = charger()
    conditions = sorted({e['condition'] for e in donnees}, key=lambda c: (c != 'brut', c))
    resume = {'seuil': SEUIL, 'conditions': {}}
    lignes_auc, lignes_temps = [], []
    for condition in conditions:
        sous = [e for e in donnees if e['condition'] == condition]
        tumeurs = [e for e in sous if e['categorie'] in ('tumeur_congele', 'tumeur_dx')]
        normaux = [e for e in sous if e['categorie'] == 'normal_congele']
        bloc = {
            'lames': len(sous), 'tumeurs': len(tumeurs), 'normaux': len(normaux),
            'patches_median': float(np.median([e['patches'] for e in sous])),
            'echantillonnees': int(sum(e['echantillonne'] for e in sous)),
            'attention_top10_part_median': float(np.median([e['attention_top10_part'] for e in sous])),
            'temps_median_s': float(np.median([sum(e[c] for c in CHAMPS_TEMPS) for e in sous])),
            'temps_uni_median_s': float(np.median([e['temps_uni_s'] for e in sous])),
            'temps_conversion_median_s': float(np.median([e['temps_conversion_s'] for e in sous])),
        }
        if tumeurs:
            p = np.array([e['probabilite'] for e in tumeurs])
            bloc['sensibilite'] = float((p >= SEUIL).mean())
            bloc['tumeurs_mediane'] = float(np.median(p))
        if normaux:
            p = np.array([e['probabilite'] for e in normaux])
            bloc['specificite'] = float((p < SEUIL).mean())
            bloc['normaux_mediane'] = float(np.median(p))
        if tumeurs and normaux:
            scores = [e['probabilite'] for e in tumeurs + normaux]
            etiquettes = [1] * len(tumeurs) + [0] * len(normaux)
            valeur, bas, haut = auc_bootstrap(scores, etiquettes)
            bloc['auc'] = valeur
            bloc['auc_ic95'] = [bas, haut]
            lignes_auc.append(
                f"| {condition} | {len(tumeurs)} / {len(normaux)} | {fmt(valeur)} [{fmt(bas)} ; {fmt(haut)}] "
                f"| {fmt(bloc['sensibilite'])} | {fmt(bloc['specificite'])} "
                f"| {fmt(bloc['tumeurs_mediane'])} / {fmt(bloc['normaux_mediane'])} |")
        else:
            lignes_auc.append(
                f"| {condition} | {len(tumeurs)} / {len(normaux)} | sans objet (pas de normal) "
                f"| {fmt(bloc.get('sensibilite'))} | sans objet | {fmt(bloc.get('tumeurs_mediane'))} / sans objet |")
        lignes_temps.append(
            f"| {condition} | {bloc['patches_median']:.0f} | {bloc['echantillonnees']} "
            f"| {fmt(bloc['attention_top10_part_median'])} | {bloc['temps_uni_median_s']:.0f} s "
            f"| {bloc['temps_conversion_median_s']:.0f} s | {bloc['temps_median_s']:.0f} s |")
        resume['conditions'][condition] = bloc

    detail = sorted(donnees, key=lambda e: (e['condition'], e['categorie'], e['lame']))
    lignes_detail = [
        f"| {e['lame']} | {e['condition']} | {e['categorie']} | {fmt(e['probabilite'])} | {e['patches']} "
        f"| {fmt(e['attention_top10_part'])} |" for e in detail]

    texte = [
        "# Expérience A' : ABMIL verrouillé (UNI 1024-d) sur TCGA-BRCA congelé",
        "",
        f"Seuil de décision verrouillé : {fmt(SEUIL, 2)}. AUC sur la probabilité de lame, "
        "IC 95 % bootstrap (1000 tirages).",
        "Patches de 128 µm (taille physique du jeu d'entraînement kaczmarj/camelyon16-uni), "
        "tissu ≥ 50 % par patch.",
        "",
        "| Condition | Lames tumeur / normal | AUC [IC 95 %] | Sensibilité à 0,50 | Spécificité à 0,50 "
        "| Médiane p tumeur / normal |",
        "|---|---|---|---|---|---|",
        *lignes_auc,
        "",
        "| Condition | Patches par lame (médiane) | Lames plafonnées | Part d'attention des 10 premiers "
        "patches (médiane) | UNI par lame (médiane) | Conversion par lame (médiane) | Total par lame (médiane) |",
        "|---|---|---|---|---|---|---|",
        *lignes_temps,
        "",
        "## Détail par lame",
        "",
        "| Lame | Condition | Catégorie | Probabilité ABMIL | Patches | Attention top 10 |",
        "|---|---|---|---|---|---|",
        *lignes_detail,
        "",
    ]
    with open(os.path.join(SORTIE, 'analyse_a_abmil.md'), 'w', encoding='utf-8') as flux:
        flux.write('\n'.join(texte))
    with open(os.path.join(SORTIE, 'analyse_a_abmil.json'), 'w', encoding='utf-8') as flux:
        json.dump(resume, flux, ensure_ascii=False, indent=1)
    print('\n'.join(texte[:len(texte) - len(lignes_detail) - 5]))


if __name__ == '__main__':
    main()
