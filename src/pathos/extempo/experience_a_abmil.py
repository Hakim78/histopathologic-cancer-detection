"""Expérience A' : l'ABMIL verrouillé (représentations UNI) sur les lames congelées TCGA-BRCA.

Ce qui est mesuré, et avec quoi
--------------------------------
Complément de l'expérience A (branche FRAGMENT). Ici c'est la branche LAME verrouillée de
Pathos Pro qui est appliquée telle quelle : représentations UNI (ViT-L, 1024-d) puis ABMIL
`evaluation_pro/wsi_step2_cv/abmil_uni_fold0.pt` (AUC CAMELYON16 0,9954 ± 0,0039, seuil 0,50).

Le jeu d'entraînement de cet ABMIL (kaczmarj/camelyon16-uni) a été extrait sur des patches
de 128 µm × 128 µm (fiche du dépôt : « Patches are 128x128 micrometers », CLAM modifié pour
une taille physique constante), redimensionnés à l'entrée 224 px d'UNI. On reproduit donc :
grille de 128 µm au niveau 0 (côté = 128 / mpp pixels), tissu retenu si au moins 50 % de la
surface du patch dépasse le seuil d'Otsu sur la saturation (vignette 4 × 4 px par patch),
lecture au niveau 0, redimensionnement bilinéaire à 224 px, normalisation ImageNet.
Le mode exact de redimensionnement et le seuil de tissu de kaczmarj ne sont pas documentés
publiquement ; ce sont les deux écarts possibles avec les features d'entraînement.

Conditions :
  brut      : lames congelées (tumeur 01, normal 11), patches lus tels quels ;
  dx        : lames FFPE diagnostiques des mêmes cas tumeur ;
  converti_<organe> : patches congelés lus à 256 px (0,5 µm/px), passés par le générateur
              AI-FFPE de l'organe, puis ramenés à 224 px (option --organes).

Chaque (lame, condition) donne un fichier .npz (représentations UNI float32, coordonnées)
et une ligne de `verdicts.jsonl` (probabilité ABMIL, attention, temps). Reprise idempotente :
un couple déjà présent sur disque est sauté.

Rappel imposé par le brief : ces lames sont des tumeurs mammaires primitives et du sein
normal, pas des ganglions. L'ABMIL n'a jamais vu de sein normal comme négatif : le résultat
est un proxy de domaine congelé, pas une validation clinique.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

RACINE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, RACINE)
import pathos                                                      # noqa: E402
pathos.__path__.append(os.path.join(RACINE, 'src', 'pathos'))
from pathos import lame_entiere                                    # noqa: E402

DOSSIER = os.path.join(RACINE, 'experiments', 'frozen_2026-09-16')
LAMES = os.path.join(DOSSIER, 'lames_tcga')
SORTIE = os.path.join(DOSSIER, 'resultats_abmil')
COTE_UM = 128.0            # taille physique des patches d'entraînement (kaczmarj/camelyon16-uni)
COTE_UNI = 224             # entrée d'UNI
COTE_CONVERSION = 256      # 0,5 µm/px pour AI-FFPE, comme les tuiles de l'expérience A
COUVERTURE_MIN = 0.5
SATURATION_MIN = 20
GRAINE = 20260917


def journal(message):
    ligne = f"{time.strftime('%H:%M:%S')} {message}"
    print(ligne, flush=True)
    with open(os.path.join(SORTIE, 'experience_a_abmil.log'), 'a', encoding='utf-8') as flux:
        flux.write(ligne + '\n')


def lames_a_traiter(selection):
    """(identifiant, chemin, categorie, cas) pour chaque lame complète sur disque."""
    entrees = []
    for paire in selection['tumeur']:
        entrees.append((paire['congele']['nom'], paire['congele']['fichier'], 'tumeur_congele', paire['cas']))
        entrees.append((paire['dx']['nom'], paire['dx']['fichier'], 'tumeur_dx', paire['cas']))
    for normal in selection['normal']:
        entrees.append((normal['nom'], normal['fichier'], 'normal_congele', normal['cas']))
    presentes = []
    for identifiant, fichier, categorie, cas in entrees:
        chemin = os.path.join(LAMES, fichier)
        if os.path.exists(chemin):
            presentes.append((identifiant, chemin, categorie, cas))
    return presentes


def seuil_otsu(valeurs):
    histogramme = np.bincount(valeurs.ravel(), minlength=256).astype(float)
    p = histogramme / max(histogramme.sum(), 1)
    poids = np.cumsum(p)
    moyenne = np.cumsum(p * np.arange(256))
    variance = (moyenne[-1] * poids - moyenne) ** 2 / (poids * (1 - poids) + 1e-12)
    return int(np.argmax(variance))


def grille_tissu(source, mpp):
    """Coordonnées (x, y) niveau 0 des patches de 128 µm dont au moins 50 % est du tissu."""
    largeur, hauteur = source.dimensions
    cote = COTE_UM / mpp
    nx, ny = int(largeur // cote), int(hauteur // cote)
    vignette = source.get_thumbnail((nx * 4, ny * 4)).convert('HSV')
    saturation = np.asarray(vignette)[..., 1]
    seuil = max(seuil_otsu(saturation), SATURATION_MIN)
    tissu = (saturation > seuil).astype(np.float32)
    h, w = tissu.shape[0] // 4 * 4, tissu.shape[1] // 4 * 4
    couverture = tissu[:h, :w].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3))
    lignes, colonnes = np.nonzero(couverture >= COUVERTURE_MIN)
    coords = np.stack([np.round(colonnes * cote), np.round(lignes * cote)], axis=1).astype(np.int64)
    return coords, int(round(cote)), seuil


def lire_patches(source, coords, cote, cote_sortie):
    images = []
    for x, y in coords:
        image = source.read_region((int(x), int(y)), 0, (cote, cote)).convert('RGB')
        if cote != cote_sortie:
            image = image.resize((cote_sortie, cote_sortie), Image.BILINEAR)
        images.append(np.asarray(image, dtype=np.uint8))
    return images


def vers_224(images):
    return [np.asarray(Image.fromarray(image).resize((COTE_UNI, COTE_UNI), Image.BILINEAR), dtype=np.uint8)
            for image in images]


def deja_fait(identifiant, condition):
    npz = os.path.join(SORTIE, f"{identifiant}__{condition}.npz")
    chemin_verdicts = os.path.join(SORTIE, 'verdicts.jsonl')
    if not os.path.exists(npz) or not os.path.exists(chemin_verdicts):
        return False
    with open(chemin_verdicts, encoding='utf-8') as flux:
        for ligne in flux:
            enregistrement = json.loads(ligne)
            if enregistrement['lame'] == identifiant and enregistrement['condition'] == condition:
                return True
    return False


def traiter_lame(identifiant, chemin, categorie, cas, extracteur, verdict, convertisseurs,
                 organes, max_patches, lot_lecture):
    import openslide
    conditions = ['dx'] if categorie == 'tumeur_dx' else ['brut', *[f"converti_{o}" for o in organes]]
    restantes = [c for c in conditions if not deja_fait(identifiant, c)]
    if not restantes:
        journal(f"deja fait : {identifiant}")
        return

    debut = time.perf_counter()
    source = openslide.OpenSlide(chemin)
    mpp = float(source.properties.get('openslide.mpp-x', 'nan'))
    if not np.isfinite(mpp):
        journal(f"mpp absent : {identifiant}, lame sautee")
        source.close()
        return
    coords, cote, seuil = grille_tissu(source, mpp)
    duree_tuilage = time.perf_counter() - debut
    if len(coords) == 0:
        journal(f"aucun patch de tissu : {identifiant}")
        source.close()
        return
    echantillonne = False
    if max_patches and len(coords) > max_patches:
        aleatoire = np.random.default_rng(GRAINE)
        coords = coords[np.sort(aleatoire.choice(len(coords), max_patches, replace=False))]
        echantillonne = True

    for condition in restantes:
        organe = condition.replace('converti_', '') if condition.startswith('converti_') else None
        convertisseur = convertisseurs.get(organe) if organe else None
        cote_lecture = COTE_CONVERSION if convertisseur else COTE_UNI
        representations = []
        temps = {'lecture': 0.0, 'conversion': 0.0, 'uni': 0.0}
        for debut_lot in range(0, len(coords), lot_lecture):
            t0 = time.perf_counter()
            images = lire_patches(source, coords[debut_lot:debut_lot + lot_lecture], cote, cote_lecture)
            temps['lecture'] += time.perf_counter() - t0
            if convertisseur:
                t0 = time.perf_counter()
                images = list(convertisseur.convertir(np.stack(images), lot=8))
                temps['conversion'] += time.perf_counter() - t0
                images = vers_224(images)
            t0 = time.perf_counter()
            representations.append(extracteur.representer(images, lot=32))
            temps['uni'] += time.perf_counter() - t0
        representations = np.concatenate(representations).astype(np.float32)

        t0 = time.perf_counter()
        resultat = verdict.predire(representations)
        temps['abmil'] = time.perf_counter() - t0
        attention = np.asarray(resultat['attention'], np.float32)
        np.savez_compressed(os.path.join(SORTIE, f"{identifiant}__{condition}.npz"),
                            representations=representations, coords=coords.astype(np.int32),
                            attention=attention, cote_px=cote, mpp=mpp)
        enregistrement = {
            'lame': identifiant, 'condition': condition, 'categorie': categorie, 'cas': cas,
            'probabilite': resultat['probabilite'], 'positive': bool(resultat['positive']),
            'patches': int(len(coords)), 'echantillonne': echantillonne,
            'mpp': round(mpp, 4), 'cote_px': cote, 'seuil_saturation': seuil,
            'attention_max': float(attention.max()),
            'attention_top10_part': float(np.sort(attention)[-10:].sum()),
            'temps_tuilage_s': round(duree_tuilage, 2),
            **{f"temps_{k}_s": round(v, 2) for k, v in temps.items()},
        }
        with open(os.path.join(SORTIE, 'verdicts.jsonl'), 'a', encoding='utf-8') as flux:
            flux.write(json.dumps(enregistrement, ensure_ascii=False) + '\n')
        journal(f"{identifiant} {condition} : p={resultat['probabilite']:.3f} "
                f"patches={len(coords)} lecture={temps['lecture']:.0f}s "
                f"conversion={temps['conversion']:.0f}s uni={temps['uni']:.0f}s")
    source.close()


def main():
    analyseur = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    analyseur.add_argument('--organes', default='',
                           help="organes AI-FFPE, séparés par des virgules (vide : aucun)")
    analyseur.add_argument('--max-patches', type=int, default=0,
                           help="plafond de patches par lame (0 : tous)")
    analyseur.add_argument('--lames', default='', help="ne traiter que les identifiants contenant ce texte")
    analyseur.add_argument('--limite', type=int, default=0, help="nombre maximal de lames (0 : toutes)")
    analyseur.add_argument('--fils', type=int, default=0, help="fils torch (0 : défaut)")
    analyseur.add_argument('--lot-lecture', type=int, default=64)
    arguments = analyseur.parse_args()

    os.makedirs(SORTIE, exist_ok=True)
    import torch
    if arguments.fils:
        torch.set_num_threads(arguments.fils)
    with open(os.path.join(DOSSIER, 'selection_tcga_brca.json'), encoding='utf-8') as flux:
        selection = json.load(flux)
    lames = lames_a_traiter(selection)
    if arguments.lames:
        lames = [entree for entree in lames if arguments.lames in entree[0]]
    if arguments.limite:
        lames = lames[:arguments.limite]
    organes = [o for o in arguments.organes.split(',') if o]

    journal(f"debut : {len(lames)} lames, organes={organes or 'aucun'}, "
            f"max_patches={arguments.max_patches}, fils torch={torch.get_num_threads()}")
    extracteur = lame_entiere.ExtracteurUNI()
    extracteur._charger()
    verdict = lame_entiere.VerdictLame()
    journal(f"UNI charge ; ABMIL {os.path.relpath(verdict.chemin, RACINE)} "
            f"({verdict.parametres} parametres, AUC CV {verdict.performances['auc_validation_croisee']})")
    convertisseurs = {}
    if organes:
        from pathos.extempo.conversion import ConvertisseurAIFFPE
        for organe in organes:
            convertisseurs[organe] = ConvertisseurAIFFPE(organe=organe)
            journal(f"AI-FFPE {organe} charge : {os.path.relpath(convertisseurs[organe].chemin_poids, RACINE)}")

    debut = time.perf_counter()
    for numero, (identifiant, chemin, categorie, cas) in enumerate(lames, 1):
        try:
            journal(f"[{numero}/{len(lames)}] {identifiant} ({categorie})")
            traiter_lame(identifiant, chemin, categorie, cas, extracteur, verdict, convertisseurs,
                         organes, arguments.max_patches, arguments.lot_lecture)
        except Exception as erreur:
            journal(f"ECHEC {identifiant} : {type(erreur).__name__} : {erreur}")
    journal(f"fin : {(time.perf_counter() - debut) / 60:.1f} min")


if __name__ == '__main__':
    main()
