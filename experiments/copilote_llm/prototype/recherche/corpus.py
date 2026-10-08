"""Registre et téléchargement des documents du corpus.

  py -3.12 -m recherche.corpus --liste        ce qui serait téléchargé, sans rien écrire
  py -3.12 -m recherche.corpus                télécharge ce qui manque dans corpus/brut/

Un document n'entre dans le corpus que si `sources.json` le marque `"indexer": true` et porte sa licence,
recopiée de la page de l'éditeur avec l'adresse de cette page. Chaque fichier est gardé avec son empreinte
SHA-256 et sa date de téléchargement dans corpus/brut/manifeste.json : un passage cité doit pouvoir être
retrouvé dans le document exact dont il vient.
"""
import argparse
import hashlib
import json
import os
import shutil
import time

ICI = os.path.dirname(os.path.abspath(__file__))
PROTOTYPE = os.path.dirname(ICI)
SOURCES = os.path.join(ICI, 'sources.json')
BRUT = os.path.join(PROTOTYPE, 'corpus', 'brut')
MANIFESTE = os.path.join(BRUT, 'manifeste.json')
MARGE_DISQUE = 500 * 1024 * 1024          # on ne remplit jamais le disque au-delà de 500 Mo de marge
CHAMPS_OBLIGATOIRES = ('id', 'titre', 'editeur', 'url', 'format', 'date', 'licence', 'licence_url', 'indexer')
EXTENSIONS = {'pdf': '.pdf', 'html': '.html', 'txt': '.txt', 'csv': '.csv', 'xlsx': '.xlsx', 'zip': '.zip'}


def charger_sources(chemin=SOURCES):
    with open(chemin, encoding='utf-8') as flux:
        sources = json.load(flux)['sources']
    for s in sources:
        manquants = [c for c in CHAMPS_OBLIGATOIRES if c not in s]
        if manquants:
            raise ValueError(f"source {s.get('id', '?')} : champs manquants {manquants}")
    return sources


def chemin_brut(source):
    return os.path.join(BRUT, source['id'] + EXTENSIONS.get(source['format'], '.bin'))


def lire_manifeste():
    if os.path.exists(MANIFESTE):
        with open(MANIFESTE, encoding='utf-8') as flux:
            return json.load(flux)
    return {}


def empreinte(chemin):
    h = hashlib.sha256()
    with open(chemin, 'rb') as flux:
        for bloc in iter(lambda: flux.read(1 << 20), b''):
            h.update(bloc)
    return h.hexdigest()


def telecharger(source, delai=120):
    """Télécharge un document dans corpus/brut/. Refuse si le disque n'a plus sa marge."""
    import requests
    os.makedirs(BRUT, exist_ok=True)
    libre = shutil.disk_usage(BRUT).free
    if libre < MARGE_DISQUE:
        raise OSError(f"disque presque plein ({libre // 2**20} Mo libres) : téléchargement de {source['id']} refusé")
    destination = chemin_brut(source)
    provisoire = destination + '.partiel'
    entetes = {'User-Agent': 'PathosPro-corpus/1.0 (recherche documentaire, contact via le dépôt du projet)'}
    with requests.get(source['url'], headers=entetes, timeout=delai, stream=True) as reponse:
        reponse.raise_for_status()
        with open(provisoire, 'wb') as flux:
            for bloc in reponse.iter_content(1 << 16):
                flux.write(bloc)
                if shutil.disk_usage(BRUT).free < MARGE_DISQUE:
                    flux.close()
                    os.remove(provisoire)
                    raise OSError(f"disque presque plein pendant le téléchargement de {source['id']} : arrêté")
    os.replace(provisoire, destination)
    return {'fichier': os.path.basename(destination), 'octets': os.path.getsize(destination),
            'sha256': empreinte(destination), 'telecharge_le': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'url': source['url'], 'licence': source['licence'], 'date_document': source['date']}


def main():
    analyseur = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    analyseur.add_argument('--liste', action='store_true', help="montre ce qui serait téléchargé")
    analyseur.add_argument('--forcer', action='store_true', help="retélécharge même si le fichier existe")
    arguments = analyseur.parse_args()
    manifeste = lire_manifeste()
    for source in charger_sources():
        if not source['indexer']:
            print(f"  ignoré   {source['id']} : {source.get('raison', 'licence à obtenir')}")
            continue
        present = os.path.exists(chemin_brut(source)) and source['id'] in manifeste
        if present and not arguments.forcer:
            print(f"  présent  {source['id']}")
            continue
        if arguments.liste:
            print(f"  à prendre {source['id']} : {source['url']}")
            continue
        try:
            manifeste[source['id']] = telecharger(source)
            print(f"  téléchargé {source['id']} ({manifeste[source['id']]['octets'] // 1024} Ko)")
        except Exception as erreur:
            print(f"  ÉCHEC    {source['id']} : {type(erreur).__name__}: {erreur}")
        with open(MANIFESTE, 'w', encoding='utf-8') as flux:
            json.dump(manifeste, flux, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
