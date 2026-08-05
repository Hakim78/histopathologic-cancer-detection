"""
Evaluation zero-shot du modele v2 sur CAMELYON17-WILDS, split hors distribution.

Ce que cette evaluation etablit
-------------------------------
Le modele a ete entraine sur PatchCamelyon, derive de CAMELYON16 : deux centres
neerlandais. Le split test de WILDS provient d'un hopital tenu a l'ecart. Aucun
reentrainement, aucun reglage : on mesure ce que le modele fait face a des lames qu'il
n'a jamais vues, produites par un autre scanner dans un autre laboratoire.

C'est la seule mesure qui dise quelque chose sur un deploiement reel. Une AUC sur le
jeu d'origine dit ce que le modele fait chez lui.

Reperes publies du benchmark WILDS
----------------------------------
La baseline ERM du benchmark obtient 93,2 % d'exactitude en intra-distribution contre
70,3 % hors distribution, soit 22,9 points perdus par le seul changement d'hopital.
C'est a cet ecart qu'il faut se comparer, pas a une valeur absolue.

Reference du modele sur son propre jeu : AUC 0,9979 (IC 95 % 0,9975-0,9982) et
exactitude 98,47 % sur le test verrouille de PatchCamelyon, n = 33 004.

Precaution de lecture
---------------------
CAMELYON17-WILDS et PatchCamelyon partagent leur origine (le corpus CAMELYON) mais pas
leurs centres. Ce n'est donc pas une validation externe complete au sens d'un autre
continent : c'est une mesure de decalage inter-hopital, ce qui est deja le point dur.

Usage :  py -3.12 evaluation_pro/evaluer_c17.py [--maximum 20000]
"""
import argparse
import glob
import io
import json
import os
import sys
import time

import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

SOURCE = os.path.join(RACINE, 'donnees', 'c17')
SORTIE = os.path.join(RACINE, 'evaluation_pro', 'results', 'c17_zeroshot.json')

# Reperes publies, a ne jamais recalculer ni arrondir.
REPERES = {
    'wilds_erm_intra_distribution': 0.932,
    'wilds_erm_hors_distribution': 0.703,
    'pcam_test_verrouille_auc': 0.9979,
    'pcam_test_verrouille_exactitude': 0.9847,
}


def charger_patches(maximum, graine=42):
    """Lit les Parquet et renvoie (images uint8, etiquettes).

    On echantillonne au hasard plutot que de prendre les premiers : les fichiers sont
    ordonnes par lame, et les premiers milliers viendraient tous du meme patient.
    """
    import pyarrow.parquet as pq
    from PIL import Image

    fichiers = sorted(glob.glob(os.path.join(SOURCE, 'test-*.parquet')))
    if not fichiers:
        raise SystemExit(f"Aucun Parquet dans {SOURCE}. Lancer telecharger_c17.py.")

    images, etiquettes = [], []
    generateur = np.random.default_rng(graine)
    par_fichier = maximum // len(fichiers) + 1

    for chemin in fichiers:
        fichier = pq.ParquetFile(chemin)
        colonnes = fichier.schema_arrow.names
        col_image = next(c for c in colonnes if 'image' in c.lower())
        col_label = next(c for c in colonnes
                         if c.lower() in ('label', 'tumor', 'y', 'labels'))

        # Lecture par groupes de lignes : charger le fichier entier puis appeler
        # to_pylist() materialiserait toutes les images du Parquet en objets Python
        # d'un seul coup, soit plusieurs gigaoctets par fichier. On ne garde que les
        # lignes tirees, et l'on relache chaque lot avant de passer au suivant.
        # Taux d'echantillonnage constant sur tout le fichier : chaque lot contribue en
        # proportion de sa taille. Prendre les premieres lignes reviendrait a n'echantillonner
        # que les premieres lames du fichier, qui sont ordonnees par patient.
        taille_lot = 2048
        total_lignes = fichier.metadata.num_rows
        nb_lots = max(1, -(-total_lignes // taille_lot))
        par_lot = max(1, -(-par_fichier // nb_lots))

        retenues_fichier = 0
        for lot in fichier.iter_batches(batch_size=taille_lot,
                                        columns=[col_image, col_label]):
            if retenues_fichier >= par_fichier:
                break
            hauteur = lot.num_rows
            garde = min(hauteur, par_lot, par_fichier - retenues_fichier)
            indices = generateur.choice(hauteur, size=garde, replace=False)

            brut_images = lot.column(0).to_pylist()
            brut_labels = lot.column(1).to_pylist()
            for indice in indices:
                donnee = brut_images[indice]
                octets = donnee['bytes'] if isinstance(donnee, dict) else donnee
                with Image.open(io.BytesIO(octets)) as image:
                    tableau = np.array(image.convert('RGB'))
                # WILDS fournit du 96x96, comme PatchCamelyon. On redimensionne
                # seulement si la source differe, pour ne pas alterer les patches
                # deja conformes.
                if tableau.shape[:2] != (96, 96):
                    tableau = np.array(Image.fromarray(tableau).resize((96, 96)))
                images.append(tableau)
                etiquettes.append(int(brut_labels[indice]))
                retenues_fichier += 1
            del brut_images, brut_labels

            if len(images) % 2000 < garde:
                print(f'    {len(images)} patches lus...', flush=True)

        fichier.close()
        if len(images) >= maximum:
            break

    return images[:maximum], np.array(etiquettes[:maximum])


def metriques(probabilites, verite, seuil=0.5):
    """AUC par la statistique de Mann-Whitney, plus les metriques au seuil.

    L'AUC est calculee sans scikit-learn : la relation avec le rang de Mann-Whitney est
    exacte, et cela evite une dependance pour trois lignes.
    """
    ordre = np.argsort(probabilites)
    rangs = np.empty(len(probabilites), float)
    rangs[ordre] = np.arange(1, len(probabilites) + 1)

    positifs, negatifs = verite == 1, verite == 0
    n_pos, n_neg = positifs.sum(), negatifs.sum()
    auc = ((rangs[positifs].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
           if n_pos and n_neg else float('nan'))

    prediction = (probabilites >= seuil).astype(int)
    vp = int(((prediction == 1) & positifs).sum())
    vn = int(((prediction == 0) & negatifs).sum())
    fp = int(((prediction == 1) & negatifs).sum())
    fn = int(((prediction == 0) & positifs).sum())

    return {
        'n': len(verite), 'positifs': int(n_pos), 'negatifs': int(n_neg),
        'auc': round(float(auc), 6),
        'exactitude': round((vp + vn) / len(verite), 6),
        'sensibilite': round(vp / max(1, vp + fn), 6),
        'specificite': round(vn / max(1, vn + fp), 6),
        'vrais_positifs': vp, 'vrais_negatifs': vn,
        'faux_positifs': fp, 'faux_negatifs': fn,
    }


def main():
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument('--maximum', type=int, default=20000)
    analyseur.add_argument('--sans-tta', action='store_true')
    arguments = analyseur.parse_args()

    from pathos import inference, modele

    print(f"  chargement de {arguments.maximum} patches hors distribution...")
    t0 = time.perf_counter()
    images, verite = charger_patches(arguments.maximum)
    print(f"  {len(images)} patches en {time.perf_counter() - t0:.0f} s "
          f"| {int(verite.sum())} positifs ({verite.mean():.1%})")

    reseau, infos = modele.charger()
    print(f"  modele {infos['parametres_total']:,} parametres, "
          f"conforme : {infos['coherence']['conforme']}")

    moteur = inference.MoteurLocal(reseau, lot=64)
    t0 = time.perf_counter()
    # Pas de Monte Carlo ici : on mesure la discrimination, pas l'incertitude, et
    # 30 passes supplementaires par patch couteraient des heures sans rien apporter.
    predictions = moteur.predire(images, tta=not arguments.sans_tta,
                                 incertitude=False)
    duree = time.perf_counter() - t0
    probabilites = np.array([p.probabilite for p in predictions])
    print(f"  inference en {duree:.0f} s ({1000 * duree / len(images):.0f} ms/patch)")

    resultat = metriques(probabilites, verite)
    resultat.update({
        'jeu': 'CAMELYON17-WILDS, split test (hors distribution)',
        'protocole': 'zero-shot, aucun reentrainement',
        'tta': not arguments.sans_tta,
        'duree_s': round(duree, 1),
        'ms_par_patch': round(1000 * duree / len(images), 1),
        'empreinte_modele': infos['chemin'],
        'reperes': REPERES,
        'ecart_exactitude_vs_pcam': round(
            REPERES['pcam_test_verrouille_exactitude'] - resultat['exactitude'], 4),
        'ecart_auc_vs_pcam': round(
            REPERES['pcam_test_verrouille_auc'] - resultat['auc'], 4),
    })

    os.makedirs(os.path.dirname(SORTIE), exist_ok=True)
    with open(SORTIE, 'w', encoding='utf-8') as flux:
        json.dump(resultat, flux, indent=2, ensure_ascii=False)

    print()
    print(f"  === HORS DISTRIBUTION, {resultat['n']} patches ===")
    print(f"  AUC          {resultat['auc']:.4f}   (PatchCamelyon : "
          f"{REPERES['pcam_test_verrouille_auc']})")
    print(f"  exactitude   {resultat['exactitude']:.4f}   (PatchCamelyon : "
          f"{REPERES['pcam_test_verrouille_exactitude']})")
    print(f"  sensibilite  {resultat['sensibilite']:.4f}")
    print(f"  specificite  {resultat['specificite']:.4f}")
    print()
    print(f"  chute d'exactitude : {resultat['ecart_exactitude_vs_pcam']:+.4f}")
    print(f"  baseline ERM du benchmark : "
          f"{REPERES['wilds_erm_intra_distribution']:.3f} -> "
          f"{REPERES['wilds_erm_hors_distribution']:.3f}, soit "
          f"{REPERES['wilds_erm_intra_distribution'] - REPERES['wilds_erm_hors_distribution']:+.3f}")
    print(f"\n  ecrit dans {os.path.relpath(SORTIE, RACINE)}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
