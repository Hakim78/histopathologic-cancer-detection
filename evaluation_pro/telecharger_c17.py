"""
Telecharge le split TEST de CAMELYON17-WILDS.

Pourquoi seulement le test
--------------------------
Le split test de WILDS est l'ensemble HORS DISTRIBUTION : il provient d'un hopital tenu
a l'ecart de l'entrainement. C'est exactement ce qu'il faut pour une evaluation
zero-shot, et cela evite de telecharger les 10,7 Go du corpus complet dont l'essentiel
sert a entrainer, ce que l'on ne fait pas ici.

Le serveur officiel de WILDS renvoie une erreur 500 ; on passe par le miroir HuggingFace
`wltjr1007/Camelyon17-WILDS`, qui expose les memes 455 954 exemples en Parquet.

Usage :  py -3.12 evaluation_pro/telecharger_c17.py
"""
import os
import sys
import time
import urllib.request

DEPOT = 'wltjr1007/Camelyon17-WILDS'
FICHIERS = [f'data/test-{i:05d}-of-00004.parquet' for i in range(4)]
DESTINATION = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'donnees', 'c17')


def telecharger(nom):
    url = f'https://huggingface.co/datasets/{DEPOT}/resolve/main/{nom}'
    cible = os.path.join(DESTINATION, os.path.basename(nom))
    if os.path.exists(cible) and os.path.getsize(cible) > 1_000_000:
        print(f'  {nom} deja present ({os.path.getsize(cible)/1e6:.0f} Mo)')
        return cible

    depart = time.perf_counter()
    with urllib.request.urlopen(url, timeout=120) as flux, open(cible, 'wb') as sortie:
        total = int(flux.headers.get('Content-Length', 0))
        recu = 0
        while True:
            bloc = flux.read(1 << 20)
            if not bloc:
                break
            sortie.write(bloc)
            recu += len(bloc)
            if total:
                sys.stdout.write(f'\r  {nom} : {100*recu/total:5.1f} % '
                                 f'({recu/1e6:.0f} / {total/1e6:.0f} Mo)')
                sys.stdout.flush()
    duree = time.perf_counter() - depart
    print(f'\r  {nom} : {recu/1e6:.0f} Mo en {duree:.0f} s'
          f' ({recu/1e6/max(duree, 1):.1f} Mo/s)')
    return cible


def main():
    os.makedirs(DESTINATION, exist_ok=True)
    total = 0
    for nom in FICHIERS:
        total += os.path.getsize(telecharger(nom))
    print(f'\n  {len(FICHIERS)} fichiers, {total/1e9:.2f} Go dans {DESTINATION}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
