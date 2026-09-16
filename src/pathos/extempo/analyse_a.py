"""Analyse de l'expérience A : AUC par condition, décalage de domaine, incertitude, temps.

Lit `experiments/frozen_2026-09-16/resultats/resumes.jsonl` et les `.npz` par lame, écrit
`resultats/analyse_a.json`, `resultats/analyse_a.md` et les histogrammes PNG.

Tâche proxy : tumeur (code 01) contre normal (code 11) sur lame congelée, score de lame =
moyenne des 10 tuiles les plus positives (choisi avant de voir les résultats) ; l'AUC est
aussi donnée pour la moyenne des tuiles. IC 95 % par bootstrap sur les lames (1 000 tirages,
graine 0). La condition FFPE DX n'a pas de normal : elle sert de référence de domaine.
"""
import json
import os
import sys

import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

RACINE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SORTIE = os.path.join(RACINE, 'experiments', 'frozen_2026-09-16', 'resultats')
GRAINE = 0
TIRAGES = 1000


def auc(scores, etiquettes):
    scores, etiquettes = np.asarray(scores, float), np.asarray(etiquettes, int)
    positifs, negatifs = scores[etiquettes == 1], scores[etiquettes == 0]
    if not len(positifs) or not len(negatifs):
        return float('nan')
    comparaisons = (positifs[:, None] > negatifs[None, :]).mean() \
        + 0.5 * (positifs[:, None] == negatifs[None, :]).mean()
    return float(comparaisons)


def auc_bootstrap(scores, etiquettes, tirages=TIRAGES, graine=GRAINE):
    aleatoire = np.random.default_rng(graine)
    scores, etiquettes = np.asarray(scores, float), np.asarray(etiquettes, int)
    valeurs = []
    n = len(scores)
    for _ in range(tirages):
        indices = aleatoire.integers(0, n, n)
        if etiquettes[indices].min() == etiquettes[indices].max():
            continue
        valeurs.append(auc(scores[indices], etiquettes[indices]))
    return auc(scores, etiquettes), float(np.percentile(valeurs, 2.5)), float(np.percentile(valeurs, 97.5))


def mmd_gaussien(x, y, graine=GRAINE, maximum=1500):
    """MMD au carré (noyau gaussien, largeur par heuristique de la médiane sur l'union)."""
    aleatoire = np.random.default_rng(graine)
    if len(x) > maximum:
        x = x[aleatoire.choice(len(x), maximum, replace=False)]
    if len(y) > maximum:
        y = y[aleatoire.choice(len(y), maximum, replace=False)]
    z = np.concatenate([x, y]).astype(np.float64)
    carres = (z ** 2).sum(1)
    distances = carres[:, None] + carres[None, :] - 2 * z @ z.T
    distances = np.maximum(distances, 0)
    sigma2 = np.median(distances[np.triu_indices(len(z), 1)]) or 1.0
    noyau = np.exp(-distances / (2 * sigma2))
    n, m = len(x), len(y)
    kxx = (noyau[:n, :n].sum() - np.trace(noyau[:n, :n])) / (n * (n - 1))
    kyy = (noyau[n:, n:].sum() - np.trace(noyau[n:, n:])) / (m * (m - 1))
    kxy = noyau[:n, n:].mean()
    return float(kxx + kyy - 2 * kxy)


def lames_completes():
    """Lames dont le fichier sur disque a exactement la taille publiée par le GDC."""
    dossier = os.path.dirname(SORTIE)
    completes = set()
    for ligne in open(os.path.join(dossier, 'a_telecharger_ordonne.txt'), encoding='utf-8'):
        ligne = ligne.rstrip('\r\n')
        if not ligne:
            continue
        _, fichier, octets = ligne.split('\t')
        chemin = os.path.join(dossier, 'lames_tcga', fichier)
        if os.path.exists(chemin) and os.path.getsize(chemin) == int(octets):
            completes.add(fichier.split('.')[0])
    return completes


def charger():
    resumes = [json.loads(l) for l in open(os.path.join(SORTIE, 'resumes.jsonl'), encoding='utf-8') if l.strip()]
    # une lame et une condition peuvent apparaître deux fois (essai puis lot) : la dernière gagne
    dernier = {}
    for r in resumes:
        dernier[(r['lame'], r['condition'])] = r
    resumes = list(dernier.values())
    # Une lame tronquée au téléchargement peut s'ouvrir et lire du blanc : exclue.
    completes = lames_completes()
    exclues = sorted({r['lame'] for r in resumes if r['lame'] not in completes})
    if exclues:
        print('lames exclues (fichier incomplet) :', exclues)
    resumes = [r for r in resumes if r['lame'] in completes]
    # Un résumé sans fichier .npz (lame rejouée, fichier supprimé) est écarté avec lui.
    representations = {}
    for r in resumes:
        chemin = os.path.join(SORTIE, f"{r['lame']}__{r['condition']}.npz")
        if os.path.exists(chemin):
            representations[(r['lame'], r['condition'])] = np.load(chemin)
    resumes = [r for r in resumes if (r['lame'], r['condition']) in representations]
    return resumes, representations


def normaliser_lignes(v):
    v = v.astype(np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


def main():
    resumes, donnees = charger()
    conditions = sorted({r['condition'] for r in resumes})
    resultat = {'lames_par_condition': {}, 'auc': {}, 'decalage': {}, 'incertitude': {}, 'temps': {}}
    lignes_md = []

    # AUC tumeur vs normal sur congelé, par condition.
    for condition in conditions:
        sous = [r for r in resumes if r['condition'] == condition]
        resultat['lames_par_condition'][condition] = {
            'tumeur': sum(r['categorie'].startswith('tumeur') for r in sous),
            'normal': sum(r['categorie'] == 'normal_congele' for r in sous)}
        etiquettes = [1 if r['categorie'].startswith('tumeur') else 0 for r in sous]
        if 0 < sum(etiquettes) < len(etiquettes):
            for cle in ('score_top10', 'score_moyen', 'part_positives'):
                valeur, bas, haut = auc_bootstrap([r[cle] for r in sous], etiquettes)
                resultat['auc'][f"{condition}:{cle}"] = {'auc': round(valeur, 4), 'ic95': [round(bas, 4), round(haut, 4)],
                                                          'n_tumeur': sum(etiquettes), 'n_normal': len(etiquettes) - sum(etiquettes)}

    # Décalage de domaine dans l'espace des représentations, référence = FFPE DX.
    def empiler(condition):
        cles = [k for k in donnees if k[1] == condition]
        if not cles:
            return None, None
        tuiles = np.concatenate([normaliser_lignes(donnees[k]['representations']) for k in cles])
        lames = np.stack([normaliser_lignes(donnees[k]['representations']).mean(0) for k in cles])
        return tuiles, lames
    tuiles_dx, lames_dx = empiler('dx')
    if tuiles_dx is not None:
        centroide = tuiles_dx.mean(0)
        aleatoire = np.random.default_rng(GRAINE)
        melange = aleatoire.permutation(len(tuiles_dx))
        moitie = len(tuiles_dx) // 2
        resultat['decalage']['dx_vs_dx_moities'] = {
            'mmd2': round(mmd_gaussien(tuiles_dx[melange[:moitie]], tuiles_dx[melange[moitie:]]), 5)}
        for condition in conditions:
            tuiles, lames = empiler(condition)
            if tuiles is None:
                continue
            resultat['decalage'][condition] = {
                'distance_moyenne_tuiles_au_centroide_dx': round(float(np.linalg.norm(tuiles - centroide, axis=1).mean()), 4),
                'distance_moyenne_lames_au_centroide_dx': round(float(np.linalg.norm(lames - centroide, axis=1).mean()), 4),
                'mmd2_vs_dx': round(mmd_gaussien(tuiles, tuiles_dx), 5),
                'n_tuiles': int(len(tuiles)), 'n_lames': int(len(lames)),
            }
            # Le même calcul sur les seules lames tumeur, pour comparer à armes égales.
            cles_tumeur = [k for k in donnees if k[1] == condition and any(
                r['lame'] == k[0] and r['categorie'].startswith('tumeur') for r in resumes)]
            if cles_tumeur:
                tuiles_t = np.concatenate([normaliser_lignes(donnees[k]['representations']) for k in cles_tumeur])
                resultat['decalage'][condition]['mmd2_vs_dx_tumeurs_seulement'] = round(mmd_gaussien(tuiles_t, tuiles_dx), 5)

    # Incertitude : part de tuiles à relire, et lames « routées en incertain » sous deux seuils
    # descriptifs (au moins une tuile signalée ; au moins 10 % des tuiles signalées).
    for condition in conditions:
        sous = [r for r in resumes if r['condition'] == condition]
        parts = np.array([r['part_a_relire'] for r in sous])
        resultat['incertitude'][condition] = {
            'part_tuiles_a_relire_moyenne': round(float(parts.mean()), 4),
            'part_tuiles_a_relire_mediane': round(float(np.median(parts)), 4),
            'lames_avec_au_moins_une_tuile_signalee': round(float((parts > 0).mean()), 4),
            'lames_avec_au_moins_10_pct_signalees': round(float((parts >= 0.10).mean()), 4),
            'part_incertitude_mesuree_moyenne': round(float(np.mean([r['part_incertitude_mesuree'] for r in sous])), 4),
            'n_lames': len(sous),
        }

    # Temps par lame, par étape.
    for condition in conditions:
        sous = [r for r in resumes if r['condition'] == condition]
        etapes = ['tuilage', 'lecture', 'conversion', 'normalisation', 'inference_tta_mc', 'representations']
        resultat['temps'][condition] = {e: round(float(np.median([r[f"temps_{e}_s"] for r in sous])), 2) for e in etapes}
        resultat['temps'][condition]['total_median_s'] = round(sum(resultat['temps'][condition].values()), 2)
        resultat['temps'][condition]['tuiles_par_lame'] = int(np.median([r['tuiles'] for r in sous]))

    # Histogrammes des scores par condition.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, len(conditions), figsize=(4.2 * len(conditions), 3.4), sharey=True)
        axes = np.atleast_1d(axes)
        for axe, condition in zip(axes, conditions):
            cles = [k for k in donnees if k[1] == condition]
            for categorie, couleur in (('tumeur', '#B3403A'), ('normal', '#2E7D4F')):
                lames = [k for k in cles if any(r['lame'] == k[0] and r['categorie'].startswith(categorie) for r in resumes)]
                if not lames:
                    continue
                valeurs = np.concatenate([donnees[k]['probabilites'] for k in lames])
                axe.hist(valeurs, bins=40, range=(0, 1), alpha=0.55, color=couleur, label=f"{categorie} ({len(lames)} lames)")
            axe.set_title(condition)
            axe.set_xlabel('probabilité par tuile')
            axe.legend(fontsize=8)
        axes[0].set_ylabel('tuiles')
        figure.tight_layout()
        figure.savefig(os.path.join(SORTIE, 'histogrammes_scores.png'), dpi=130)
        resultat['histogrammes'] = 'histogrammes_scores.png'
    except Exception as erreur:
        resultat['histogrammes'] = f"non produits : {erreur}"

    with open(os.path.join(SORTIE, 'analyse_a.json'), 'w', encoding='utf-8') as flux:
        json.dump(resultat, flux, ensure_ascii=False, indent=1)

    # Rendu Markdown court pour le rapport.
    lignes_md.append('| Condition | Lames tumeur / normal | AUC top10 [IC 95 %] | AUC moyenne [IC 95 %] |')
    lignes_md.append('|---|---|---|---|')
    for condition in conditions:
        n = resultat['lames_par_condition'][condition]
        a1 = resultat['auc'].get(f"{condition}:score_top10")
        a2 = resultat['auc'].get(f"{condition}:score_moyen")
        f = lambda a: f"{a['auc']:.3f} [{a['ic95'][0]:.3f} ; {a['ic95'][1]:.3f}]".replace('.', ',') if a else 'sans objet (pas de normal)'
        lignes_md.append(f"| {condition} | {n['tumeur']} / {n['normal']} | {f(a1)} | {f(a2)} |")
    lignes_md.append('')
    lignes_md.append('| Condition | Distance moyenne au centroïde DX (tuiles) | MMD² vs DX (toutes) | MMD² vs DX (tumeurs) | Tuiles à relire (moy.) | Lames ≥ 10 % signalées |')
    lignes_md.append('|---|---|---|---|---|---|')
    for condition in conditions:
        d = resultat['decalage'].get(condition, {})
        i = resultat['incertitude'][condition]
        lignes_md.append(f"| {condition} | {d.get('distance_moyenne_tuiles_au_centroide_dx', 'n/d')} | {d.get('mmd2_vs_dx', 'n/d')} | {d.get('mmd2_vs_dx_tumeurs_seulement', 'n/d')} | {i['part_tuiles_a_relire_moyenne']:.2f} | {i['lames_avec_au_moins_10_pct_signalees']:.2f} |".replace('.', ','))
    if 'dx_vs_dx_moities' in resultat['decalage']:
        lignes_md.append(f"\nRéférence : MMD² entre deux moitiés aléatoires des tuiles DX = {resultat['decalage']['dx_vs_dx_moities']['mmd2']}".replace('.', ','))
    lignes_md.append('')
    lignes_md.append('| Condition | Tuiles | Tuilage | Lecture | Conversion | Normalisation | Inférence TTA+MC | Représentations | Total médian |')
    lignes_md.append('|---|---|---|---|---|---|---|---|---|')
    for condition in conditions:
        t = resultat['temps'][condition]
        lignes_md.append(f"| {condition} | {t['tuiles_par_lame']} | {t['tuilage']} s | {t['lecture']} s | {t['conversion']} s | {t['normalisation']} s | {t['inference_tta_mc']} s | {t['representations']} s | {t['total_median_s']} s |".replace('.', ','))
    with open(os.path.join(SORTIE, 'analyse_a.md'), 'w', encoding='utf-8') as flux:
        flux.write('\n'.join(lignes_md) + '\n')
    print('\n'.join(lignes_md))
    print(json.dumps(resultat['auc'], indent=1))


if __name__ == '__main__':
    main()
