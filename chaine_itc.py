"""Traitement en chaine des lames CAMELYON17 etiquetees ITC et annotees au pixel.

Le disque n'a que treize gigaoctets libres pour des lames de un a sept. On ne peut donc
pas telecharger d'abord et traiter ensuite. Chaque lame suit le cycle complet avant que
la suivante commence : telecharger, verifier l'empreinte, extraire les tuiles aux deux
grossissements, effacer la lame. Ne restent que les tuiles, quelques megaoctets.

Si une lame echoue, la chaine continue sur les suivantes et le rapport final dit
laquelle a echoue et pourquoi. Interrompre tout parce qu'une lame manque ferait perdre
les heures de telechargement deja investies dans les autres.

Reprise : une lame dont les tuiles figurent deja dans le manifeste est sautee. La chaine
peut donc etre relancee sans refaire ce qui est fait.
"""
import argparse
import csv
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import extraire_tuiles_itc
import telecharger_camelyon17

DOSSIER_LAMES = 'donnees/camelyon17/lames'
ANNOTATIONS = 'donnees/camelyon17/annotations_itc'
SORTIES = {4: 'donnees/camelyon17/tuiles_f4', 1: 'donnees/camelyon17/tuiles_f1'}


def deja_traitee(nom, sortie):
    """La lame figure-t-elle deja dans le manifeste de ce grossissement ?"""
    manifeste = os.path.join(sortie, 'manifeste.csv')
    if not os.path.exists(manifeste):
        return False
    with open(manifeste, encoding='utf-8') as fichier:
        return any(ligne['lame'] == nom for ligne in csv.DictReader(fichier))


def traiter(nom, negatives, facteurs):
    restants = [f for f in facteurs if not deja_traitee(nom, SORTIES[f])]
    if not restants:
        print(f"\n### {nom} : deja traitee aux facteurs {facteurs}, sautee.")
        return {'lame': nom, 'etat': 'deja_faite'}

    xml = os.path.join(ANNOTATIONS, f"{nom}.xml")
    if not os.path.exists(xml):
        print(f"\n### {nom} : pas d'annotation pixel, sautee.")
        return {'lame': nom, 'etat': 'sans_annotation'}

    print(f"\n{'#' * 72}\n### {nom} : facteurs {restants}\n{'#' * 72}")
    depart = time.time()
    chemin = None
    try:
        chemin = telecharger_camelyon17.telecharger(nom, DOSSIER_LAMES)
        lignes = 0
        for facteur in restants:
            resultat = extraire_tuiles_itc.extraire(
                chemin, xml, SORTIES[facteur], cote_modele=96, facteur=facteur,
                negatives_par_lame=negatives,
                mpp_declare=extraire_tuiles_itc.MPP_CAMELYON17)
            if resultat:
                _ecrire_manifeste(SORTIES[facteur], resultat)
                lignes += len(resultat)
        return {'lame': nom, 'etat': 'ok', 'tuiles': lignes,
                'minutes': round((time.time() - depart) / 60, 1)}
    except Exception as erreur:
        traceback.print_exc(limit=3)
        return {'lame': nom, 'etat': 'echec', 'erreur': f"{type(erreur).__name__}: {erreur}"}
    finally:
        # La lame part dans tous les cas : c'est elle qui remplit le disque, et elle est
        # retelechargeable. Les tuiles, elles, sont le produit qu'on garde.
        if chemin and os.path.exists(chemin):
            os.remove(chemin)
            print(f"  lame effacee, disque libere")


def _ecrire_manifeste(sortie, lignes):
    manifeste = os.path.join(sortie, 'manifeste.csv')
    nouveau = not os.path.exists(manifeste)
    with open(manifeste, 'a', newline='', encoding='utf-8') as fichier:
        ecrivain = csv.DictWriter(fichier, fieldnames=list(lignes[0].keys()))
        if nouveau:
            ecrivain.writeheader()
        ecrivain.writerows(lignes)


if __name__ == '__main__':
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument('lames', nargs='*',
                         help='par defaut, toutes celles qui ont une annotation')
    parseur.add_argument('--negatives', type=int, default=80)
    parseur.add_argument('--facteurs', type=int, nargs='+', default=[4, 1])
    args = parseur.parse_args()

    noms = args.lames or sorted(
        f.replace('.xml', '') for f in os.listdir(ANNOTATIONS) if f.endswith('.xml'))

    print(f"{len(noms)} lame(s) a traiter, facteurs {args.facteurs}")
    rapport = []
    for indice, nom in enumerate(noms, 1):
        print(f"\n[{indice}/{len(noms)}]", end='')
        rapport.append(traiter(nom, args.negatives, args.facteurs))

    print(f"\n{'=' * 72}\nRAPPORT DE CHAINE\n{'=' * 72}")
    for r in rapport:
        detail = r.get('erreur') or (f"{r.get('tuiles', 0)} tuiles, "
                                     f"{r.get('minutes', 0)} min")
        print(f"  {r['lame']:24s} {r['etat']:16s} {detail}")
    echecs = [r for r in rapport if r['etat'] == 'echec']
    print(f"\n{len(rapport) - len(echecs)}/{len(rapport)} lames traitees.")
    if echecs:
        print("Relancer la chaine reprendra uniquement les lames manquantes.")
