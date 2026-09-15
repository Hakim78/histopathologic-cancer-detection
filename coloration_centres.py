"""Une signature de coloration par centre hospitalier, et augmentation multi-cibles.

Pourquoi. Les deux equipes gagnantes du challenge MIDOG 2025 emploient la meme idee :
au lieu de normaliser vers UNE reference, elles exposent le modele a un eventail de
colorations reelles pendant l'entrainement. Bourgade et al. (arXiv 2509.02593) tirent au
sort parmi cinquante matrices Macenko avec 25 % de probabilite ; Balezo et al.
(arXiv 2508.21041) font de meme en classification. Le modele n'apprend pas a corriger la
coloration, il apprend a l'ignorer.

Ce que ce module apporte ici. CAMELYON17 provient de cinq centres hospitaliers, chacun
avec son protocole de coloration. Plutot que d'emprunter les cinquante matrices de MIDOG
— majoritairement veterinaires, cinq des sept tumeurs y sont canines — on estime les
notres sur le tissu qui nous concerne : du ganglion lymphatique humain.

Contrainte de methode. La coloration est une propriete de la LAME, pas de la tuile :
`estimer_matrice` exige 50 000 pixels de tissu. On assemble donc une mosaique par centre
a partir des tuiles deja extraites, plutot que d'estimer tuile par tuile.
"""
import argparse
import collections
import csv
import json
import os

import numpy as np

from pathos import coloration


def centres_par_lame(chemin='donnees/camelyon17/stages.csv'):
    """Centre hospitalier de chaque lame, depuis le fichier officiel de CAMELYON17."""
    with open(chemin, encoding='utf-8') as fichier:
        return {ligne['patient'].replace('.tif', ''): ligne['center']
                for ligne in csv.DictReader(fichier)
                if ligne['patient'].endswith('.tif')}


def charger_manifeste(dossier):
    with open(os.path.join(dossier, 'manifeste.csv'), encoding='utf-8') as fichier:
        return list(csv.DictReader(fichier))


def mosaique(dossier, fichiers, cote_max=40):
    """Assemble des tuiles en une image carree, pour atteindre le seuil de pixels.

    On prend les tuiles telles qu'elles sont : leur juxtaposition ne cree pas de tissu
    qui n'existe pas, et l'estimation de Macenko travaille sur la distribution des
    densites optiques, indifferente a l'agencement spatial.
    """
    images = [np.load(os.path.join(dossier, f)) for f in fichiers[:cote_max ** 2]]
    if not images:
        return None
    cote_tuile = images[0].shape[0]
    n = int(np.ceil(np.sqrt(len(images))))
    grille = np.full((n * cote_tuile, n * cote_tuile, 3), 255, dtype=np.uint8)
    for indice, image in enumerate(images):
        ligne, colonne = divmod(indice, n)
        grille[ligne * cote_tuile:(ligne + 1) * cote_tuile,
               colonne * cote_tuile:(colonne + 1) * cote_tuile] = image
    return grille


def signatures(dossier_tuiles, seulement_negatives=True):
    """Une matrice Macenko par centre, estimee sur une mosaique de ses tuiles.

    On prefere les tuiles negatives : elles portent du tissu ganglionnaire ordinaire,
    representatif de ce que le laboratoire colore habituellement. Une lesion n'a pas
    vocation a definir la coloration d'un centre.
    """
    centres = centres_par_lame()
    lignes = charger_manifeste(dossier_tuiles)
    if seulement_negatives:
        lignes = [l for l in lignes if l['classe'] == 'negative']

    par_centre = collections.defaultdict(list)
    lames_par_centre = collections.defaultdict(set)
    for ligne in lignes:
        centre = centres.get(ligne['lame'])
        if centre is not None:
            par_centre[centre].append(ligne['fichier'])
            lames_par_centre[centre].add(ligne['lame'])

    resultats = {}
    for centre in sorted(par_centre):
        fichiers = par_centre[centre]
        image = mosaique(dossier_tuiles, fichiers)
        pixels = image.shape[0] * image.shape[1] if image is not None else 0
        try:
            he, max_c = coloration.estimer_matrice(image)
            ratio = coloration.qualite_ratio_he(image, he)
            resultats[centre] = {
                'he': he.tolist(), 'max_c': max_c.tolist(),
                'ratio_he': round(float(ratio), 4),
                'tuiles': len(fichiers), 'pixels_mosaique': int(pixels),
                'lames': sorted(lames_par_centre[centre]),
            }
            print(f"  centre {centre} : {len(fichiers):4d} tuiles, "
                  f"{len(lames_par_centre[centre])} lame(s), ratio H:E {ratio:.4f}")
        except (coloration.ReferenceInstable, np.linalg.LinAlgError) as erreur:
            print(f"  centre {centre} : ECHEC — {erreur}")
            resultats[centre] = {'echec': str(erreur), 'tuiles': len(fichiers)}
    return resultats


def ecarts(resultats):
    """De combien les centres different-ils les uns des autres ?

    On compare les matrices deux a deux par l'angle entre leurs vecteurs de teinte.
    Un angle proche de zero signifie deux laboratoires qui colorent pareil.
    """
    valides = {c: r for c, r in resultats.items() if 'he' in r}
    if len(valides) < 2:
        return []
    lignes = []
    noms = sorted(valides)
    for i, a in enumerate(noms):
        for b in noms[i + 1:]:
            ha, hb = np.array(valides[a]['he']), np.array(valides[b]['he'])
            angles = []
            for colonne, teinte in enumerate(('hematoxyline', 'eosine')):
                va, vb = ha[:, colonne], hb[:, colonne]
                cos = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))
                angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
            lignes.append({'a': a, 'b': b,
                           'angle_hematoxyline': round(angles[0], 2),
                           'angle_eosine': round(angles[1], 2)})
    return lignes


class AugmentationMultiMacenko:
    """Tire au sort une coloration de centre et y transporte l'image.

    C'est la strategie des deux gagnants de MIDOG 2025, appliquee ici a des matrices
    estimees sur du ganglion humain plutot que sur le corpus majoritairement veterinaire
    de MIDOG++.

    `probabilite` reproduit le 25 % de Bourgade et al. : la plupart des tuiles passent
    inchangees, pour que le modele voie aussi la coloration d'origine.
    """

    def __init__(self, references, probabilite=0.25, graine=None):
        self.references = [(np.array(r['he']), np.array(r['max_c']))
                           for r in references.values() if 'he' in r]
        if not self.references:
            raise ValueError("Aucune reference exploitable.")
        self.probabilite = probabilite
        self.alea = np.random.default_rng(graine)

    def __call__(self, image_rgb, he_source, maxc_source):
        """Retourne (image, applique). L'image d'origine si le tirage ne sort pas."""
        if self.alea.random() >= self.probabilite:
            return image_rgb, False
        he_cible, maxc_cible = self.references[
            self.alea.integers(len(self.references))]
        sortie, faite = coloration.normaliser(
            image_rgb, he_source, maxc_source, he_ref=he_cible, maxc_ref=maxc_cible)
        return sortie, faite


if __name__ == '__main__':
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument('--tuiles', default='donnees/camelyon17/tuiles_f4')
    parseur.add_argument('--sortie',
                         default='evaluation_pro/results/coloration_centres.json')
    args = parseur.parse_args()

    print("Estimation d'une signature de coloration par centre CAMELYON17")
    print(f"Source : {args.tuiles}, tuiles negatives uniquement\n")
    resultats = signatures(args.tuiles)

    comparaisons = ecarts(resultats)
    if comparaisons:
        print(f"\n{'paire':>12s}{'hematoxyline':>16s}{'eosine':>12s}")
        print('-' * 40)
        for c in comparaisons:
            print(f"  {c['a']} vs {c['b']:>5s}{c['angle_hematoxyline']:14.2f}deg"
                  f"{c['angle_eosine']:10.2f}deg")
        h = [c['angle_hematoxyline'] for c in comparaisons]
        e = [c['angle_eosine'] for c in comparaisons]
        print('-' * 40)
        print(f"  ecart maximal : {max(h):.2f} deg (H), {max(e):.2f} deg (E)")

    os.makedirs(os.path.dirname(args.sortie), exist_ok=True)
    json.dump({'references': resultats, 'ecarts_angulaires': comparaisons,
               'source': args.tuiles},
              open(args.sortie, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"\nEnregistre dans {args.sortie}")
