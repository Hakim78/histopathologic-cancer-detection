"""Expérience A : tenue du pipeline FFPE verrouillé sur des lames congelées TCGA-BRCA.

Ce qui est mesuré, et avec quoi
--------------------------------
Sans jeton Hugging Face ni GPU sur ce poste, l'ABMIL verrouillé (features UNI 1024-d) ne
peut pas être appliqué : aucune extraction UNI n'est possible. La branche testée est donc la
branche FRAGMENT verrouillée de Pathos Pro (ConvNeXt-Tiny fine-tuné sur PatchCamelyon,
TTA x5, MC Dropout 30 passes, normalisation Macenko), sur trois conditions :

  brut      : tuiles congelées (tumeur 01 et normal 11), lues à 0,5 µm/px, ramenées au côté
              du modèle par le facteur de lecture du pipeline ;
  converti  : mêmes tuiles congelées passées par le générateur AI-FFPE (poumon par défaut)
              avant réduction ;
  dx        : tuiles des lames FFPE diagnostiques (DX) des mêmes cas tumeur, même chemin.

Chaque lame donne : probabilités par tuile, écart-type MC, marque « à relire »,
représentations du backbone (768-d), temps par étape. L'analyse (AUC, décalage de domaine,
histogrammes) est faite par `analyse_a.py` sur ces fichiers.

Rappel imposé par le brief : ces lames sont des tumeurs mammaires primitives, pas des
ganglions. Elles servent de proxy de domaine congelé.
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
from pathos import coloration, inference, lame, modele, similarite, tuilage   # noqa: E402
from pathos.extempo.conversion import ConvertisseurAIFFPE                     # noqa: E402

DOSSIER = os.path.join(RACINE, 'experiments', 'frozen_2026-09-16')
LAMES = os.path.join(DOSSIER, 'lames_tcga')
SORTIE = os.path.join(DOSSIER, 'resultats')
COTE_MODELE = 96
COTE_20X = 192              # deux fois le côté du modèle : environ 0,5 µm/px
TUILES_PAR_LAME = 100
GRAINE = 20260916


def journal(message):
    ligne = f"{time.strftime('%H:%M:%S')} {message}"
    print(ligne, flush=True)
    with open(os.path.join(SORTIE, 'experience_a.log'), 'a', encoding='utf-8') as flux:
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


def tuiles_20x(source, tuiles):
    """Lit chaque tuile au niveau 0 et la ramène à 192 px (0,5 µm/px environ)."""
    images = []
    for tuile in tuiles:
        image = source.region(tuile.x, tuile.y, tuile.cote, tuile.cote)
        if image.shape[0] != COTE_20X:
            image = np.array(Image.fromarray(image).resize((COTE_20X, COTE_20X), Image.BILINEAR))
        images.append(image)
    return np.stack(images)


def vers_modele(images_20x):
    """192 px vers 96 px par la réduction du pipeline (facteur 2, comme une lame à 0,5 µm/px)."""
    return np.stack([tuilage.reduire(image, 2) for image in images_20x])


def mosaique(images):
    """Grille carrée de tuiles, pour estimer la matrice de coloration comme le pipeline."""
    n = len(images)
    colonnes = int(np.ceil(np.sqrt(n)))
    lignes = int(np.ceil(n / colonnes))
    cote = images.shape[1]
    grille = np.full((lignes * cote, colonnes * cote, 3), 255, np.uint8)
    for i, image in enumerate(images):
        y, x = divmod(i, colonnes)
        grille[y * cote:(y + 1) * cote, x * cote:(x + 1) * cote] = image
    return grille


def normaliser_condition(images):
    """Macenko estimé sur la mosaïque de la condition, appliqué tuile par tuile."""
    try:
        he, max_c = coloration.estimer_matrice(mosaique(images))
    except coloration.ReferenceInstable as erreur:
        return images, False, f"reference instable : {erreur}"
    sortie, appliquees = [], 0
    for image in images:
        normalisee, applique = coloration.normaliser(image, he, max_c)
        sortie.append(normalisee)
        appliquees += bool(applique)
    return np.stack(sortie), appliquees == len(images), f"{appliquees}/{len(images)} normalisees"


def inferer(moteur, reseau, images):
    debut = time.perf_counter()
    predictions = moteur.predire(list(images), tta=True, incertitude=True)
    duree_inference = time.perf_counter() - debut
    debut = time.perf_counter()
    representations = similarite.extraire(reseau, list(images))
    duree_representations = time.perf_counter() - debut
    return predictions, representations, duree_inference, duree_representations


def enregistrer(identifiant, condition, categorie, cas, predictions, representations,
                infos, temps):
    probabilites = np.array([p.probabilite for p in predictions], np.float32)
    incertitudes = np.array([p.incertitude for p in predictions], np.float32)
    mesurees = np.array([p.incertitude_mesuree for p in predictions], bool)
    a_relire = np.array([p.a_relire for p in predictions], bool)
    stabilite = np.array([p.stabilite_tta for p in predictions], np.float32)
    chemin = os.path.join(SORTIE, f"{identifiant}__{condition}.npz")
    np.savez_compressed(chemin, probabilites=probabilites, incertitudes=incertitudes,
                        mesurees=mesurees, a_relire=a_relire, stabilite=stabilite,
                        representations=representations.astype(np.float16))
    resume = {
        'lame': identifiant, 'condition': condition, 'categorie': categorie, 'cas': cas,
        'tuiles': int(len(predictions)),
        'score_moyen': float(probabilites.mean()),
        'score_top10': float(np.sort(probabilites)[-10:].mean()),
        'part_positives': float((probabilites > 0.5).mean()),
        'part_a_relire': float(a_relire.mean()),
        'part_incertitude_mesuree': float(mesurees.mean()),
        'ecart_type_mc_moyen': float(incertitudes[mesurees].mean()) if mesurees.any() else None,
        **infos, **{f"temps_{k}_s": round(v, 3) for k, v in temps.items()},
    }
    with open(os.path.join(SORTIE, 'resumes.jsonl'), 'a', encoding='utf-8') as flux:
        flux.write(json.dumps(resume, ensure_ascii=False) + '\n')
    return resume


def traiter_lame(identifiant, chemin, categorie, cas, reseau, moteur, convertisseurs, aleatoire):
    conditions_faites = {c for c in ('brut', 'dx', *[f"converti_{o}" for o in convertisseurs])
                         if os.path.exists(os.path.join(SORTIE, f"{identifiant}__{c}.npz"))}
    attendues = {'dx'} if categorie == 'tumeur_dx' else {'brut', *[f"converti_{o}" for o in convertisseurs]}
    if attendues <= conditions_faites:
        journal(f"deja fait : {identifiant}")
        return

    debut = time.perf_counter()
    source = lame.ouvrir(chemin)
    facteur, motif = tuilage.facteur_lecture(source)
    tuiles, rapport = tuilage.tuiler(source, cote=COTE_MODELE, controler_flou=False)
    duree_tuilage = time.perf_counter() - debut
    if not tuiles:
        journal(f"aucune tuile : {identifiant} ({rapport.alertes})")
        source.fermer()
        return
    indices = aleatoire.choice(len(tuiles), size=min(TUILES_PAR_LAME, len(tuiles)), replace=False)
    retenues = [tuiles[i] for i in sorted(indices)]

    debut = time.perf_counter()
    images_20x = tuiles_20x(source, retenues)
    duree_lecture = time.perf_counter() - debut
    source.fermer()
    infos_lame = {
        'mpp': source.microns_par_pixel, 'facteur_lecture': facteur, 'motif_echelle': motif,
        'tuiles_tissu_disponibles': int(rapport.tuiles_retenues),
        'couverture_tissulaire': round(float(rapport.couverture_tissulaire), 4),
        'largeur': source.largeur, 'hauteur': source.hauteur,
    }
    journal(f"{identifiant} [{categorie}] mpp={source.microns_par_pixel} facteur={facteur} "
            f"tuiles tissu={rapport.tuiles_retenues} retenues={len(retenues)} "
            f"tuilage {duree_tuilage:.1f}s lecture {duree_lecture:.1f}s")

    variantes = {}
    if categorie == 'tumeur_dx':
        variantes['dx'] = (images_20x, 0.0)
    else:
        variantes['brut'] = (images_20x, 0.0)
        for organe, convertisseur in convertisseurs.items():
            debut = time.perf_counter()
            converties = convertisseur.convertir(images_20x, lot=8)
            variantes[f"converti_{organe}"] = (converties, time.perf_counter() - debut)

    for condition, (images, duree_conversion) in variantes.items():
        if condition in conditions_faites:
            continue
        debut = time.perf_counter()
        petites = vers_modele(images)
        normalisees, toutes, detail = normaliser_condition(petites)
        duree_normalisation = time.perf_counter() - debut
        predictions, representations, duree_inf, duree_rep = inferer(moteur, reseau, normalisees)
        temps = {'tuilage': duree_tuilage, 'lecture': duree_lecture,
                 'conversion': duree_conversion, 'normalisation': duree_normalisation,
                 'inference_tta_mc': duree_inf, 'representations': duree_rep}
        resume = enregistrer(identifiant, condition, categorie, cas, predictions,
                             representations, {**infos_lame, 'normalisation': detail}, temps)
        journal(f"  {condition}: top10={resume['score_top10']:.3f} moy={resume['score_moyen']:.3f} "
                f"relire={resume['part_a_relire']:.2f} conv {duree_conversion:.1f}s "
                f"inf {duree_inf:.1f}s rep {duree_rep:.1f}s ({detail})")
        # Quelques tuiles brutes et converties, pour l'oeil.
        if condition != 'dx' and identifiant.endswith(('TS1', 'TSA', 'BS1', 'BS3')) and len(images) >= 4:
            apercu = np.concatenate([np.concatenate(list(images[:4]), axis=1)], axis=0)
            Image.fromarray(apercu).save(os.path.join(SORTIE, 'apercus', f"{identifiant}__{condition}.png"))


def main():
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument('--organes', default='poumon', help='poumon, cerveau ou poumon,cerveau')
    analyseur.add_argument('--limite', type=int, default=None, help='nombre de lames, pour un essai')
    analyseur.add_argument('--fils', type=int, default=4)
    arguments = analyseur.parse_args()

    os.makedirs(os.path.join(SORTIE, 'apercus'), exist_ok=True)
    import torch
    torch.set_num_threads(arguments.fils)
    selection = json.load(open(os.path.join(DOSSIER, 'selection_tcga_brca.json'), encoding='utf-8'))
    entrees = lames_a_traiter(selection)
    if arguments.limite:
        entrees = entrees[:arguments.limite]
    journal(f"demarrage : {len(entrees)} lames, organes {arguments.organes}, {arguments.fils} fils")

    reseau, infos = modele.charger()
    journal(f"modele fragment : {infos.get('chemin')} empreinte conforme={infos.get('coherence', {}).get('conforme')}")
    moteur = inference.MoteurLocal(reseau, lot=16)
    convertisseurs = {organe: ConvertisseurAIFFPE(organe) for organe in arguments.organes.split(',')}
    for organe, convertisseur in convertisseurs.items():
        journal(f"AI-FFPE {organe} : {convertisseur.chemin_poids}")
    aleatoire = np.random.default_rng(GRAINE)

    depart = time.perf_counter()
    for numero, (identifiant, chemin, categorie, cas) in enumerate(entrees, 1):
        try:
            traiter_lame(identifiant, chemin, categorie, cas, reseau, moteur, convertisseurs, aleatoire)
        except Exception as erreur:                       # une lame cassee n'arrete pas le lot
            journal(f"ECHEC {identifiant} : {type(erreur).__name__} : {erreur}")
        journal(f"progression {numero}/{len(entrees)}, {(time.perf_counter() - depart) / 60:.1f} min")
    journal("termine")


if __name__ == '__main__':
    main()
