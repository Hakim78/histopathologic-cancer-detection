"""Lance Pathos Pro en une commande : la visionneuse, le copilote ET MLflow, avec la configuration de ce poste.

    py -3.12 lancer_pathos.py                 # dossier de lames de démonstration
    py -3.12 lancer_pathos.py --lames D:\\lames

Pourquoi ce script existe (14 octobre 2026) : la visionneuse se lançait seule, le copilote était un second service à
démarrer à la main avec une dizaine de variables d'environnement. Sans lui, l'onglet Questions affichait « copilote
injoignable ». Ce script lit le fichier .env (clés), déduit les modes possibles sur ce poste, démarre les deux
services et vérifie qu'ils répondent.

Règles appliquées, les mêmes que dans le code des services :
- une question sur la lame ne part jamais dans le cloud : modèle de l'hôpital (COPILOTE_URL_SITE) s'il est
  déclaré, sinon moteur sans modèle (extractif) ;
- une question générale peut aller au modèle Mistral hébergé à Paris, seulement si MISTRAL_API_KEY est posée ;
- les référentiels indexés (corpus/) servent de source si l'index existe.
"""
import argparse
import os
import subprocess
import sys
import time
import urllib.request

RACINE = os.path.dirname(os.path.abspath(__file__))
COPILOTE = os.path.join(RACINE, 'experiments', 'copilote_llm', 'prototype')


def lire_env(chemin):
    """Variables du fichier .env, sans écraser celles déjà posées dans le shell."""
    valeurs = {}
    if os.path.exists(chemin):
        with open(chemin, encoding='utf-8') as flux:
            for ligne in flux:
                ligne = ligne.strip()
                if ligne and not ligne.startswith('#') and '=' in ligne:
                    cle, valeur = ligne.split('=', 1)
                    valeurs[cle.strip()] = valeur.strip().strip('"').strip("'")
    return valeurs


def attendre(url, delai):
    fin = time.time() + delai
    while time.time() < fin:
        try:
            with urllib.request.urlopen(url, timeout=3) as reponse:
                return reponse.status < 500
        except Exception:
            time.sleep(1)
    return False


def main():
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument('--lames', default=os.path.join(RACINE, 'lames_demo'))
    analyseur.add_argument('--port', type=int, default=8000)
    analyseur.add_argument('--port-copilote', type=int, default=8100)
    analyseur.add_argument('--port-mlflow', type=int, default=5000)
    analyseur.add_argument('--sans-mlflow', action='store_true', help='ne pas ouvrir le suivi MLflow')
    analyseur.add_argument('--port-gervis', type=int, default=8200)
    analyseur.add_argument('--sans-gervis', action='store_true', help='ne pas ouvrir la supervision Gervis')
    options = analyseur.parse_args()

    env = {**lire_env(os.path.join(RACINE, '.env')), **os.environ}
    env.setdefault('COPILOTE_MODES', 'site,extractif' if env.get('COPILOTE_URL_SITE') else 'extractif')
    env.setdefault('COPILOTE_MODES_GENERALES', 'mistral,extractif' if env.get('MISTRAL_API_KEY') else env['COPILOTE_MODES'])
    env.setdefault('COPILOTE_SAVOIR', 'local')
    env['PATHOS_COPILOTE_URL'] = f'http://127.0.0.1:{options.port_copilote}'
    env['PYTHONIOENCODING'] = 'utf-8'

    print(f"Questions sur la lame : {env['COPILOTE_MODES']}")
    print(f"Questions générales   : {env['COPILOTE_MODES_GENERALES']}")
    print(f"Référentiels          : {env['COPILOTE_SAVOIR']}")
    print(f"Traces Langfuse       : {'oui' if env.get('COPILOTE_TRACES') == 'langfuse' else 'non'}")

    copilote = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'service:app', '--host', '127.0.0.1',
                                 '--port', str(options.port_copilote)], cwd=COPILOTE, env=env)
    visionneuse = subprocess.Popen([sys.executable, '-m', 'pathos.serveur', '--lames', options.lames,
                                    '--port', str(options.port)], cwd=RACINE, env=env)
    # MLflow n'est qu'une fenêtre sur la base mlflow/mlflow.db : l'historique y reste même serveur éteint. On l'ouvre
    # avec le reste pour qu'il ne soit plus jamais « oublié » au moment de montrer les mesures (20 oct. 2026).
    mlflow = None if options.sans_mlflow else subprocess.Popen(
        [sys.executable, 'suivi.py', 'ui', '--port', str(options.port_mlflow)], cwd=COPILOTE, env=env)
    gervis = None if options.sans_gervis else subprocess.Popen(
        [sys.executable, os.path.join(RACINE, 'supervision', 'tableau.py')], cwd=RACINE,
        env={**env, 'GERVIS_PORT': str(options.port_gervis)})
    services = [p for p in (copilote, visionneuse, mlflow, gervis) if p is not None]
    try:
        ok_copilote = attendre(f'http://127.0.0.1:{options.port_copilote}/sante', 180)
        ok_visionneuse = attendre(f'http://127.0.0.1:{options.port}/api/etat', 180)
        print(f"\nCopilote    : {'prêt' if ok_copilote else 'NE RÉPOND PAS (voir les messages ci-dessus)'}")
        print(f"Visionneuse : {'prête' if ok_visionneuse else 'NE RÉPOND PAS'}  ->  http://127.0.0.1:{options.port}")
        if mlflow is not None:
            ok_mlflow = attendre(f'http://127.0.0.1:{options.port_mlflow}/', 60)
            print(f"MLflow      : {'prêt' if ok_mlflow else 'NE RÉPOND PAS'}  ->  http://127.0.0.1:{options.port_mlflow}")
        if gervis is not None:
            ok_gervis = attendre(f'http://127.0.0.1:{options.port_gervis}/api/etat', 60)
            print(f"Gervis      : {'prêt' if ok_gervis else 'NE RÉPOND PAS'}  ->  http://127.0.0.1:{options.port_gervis}")
        print('Ctrl+C pour tout arrêter.')
        while all(p.poll() is None for p in services):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for processus in services:
            if processus.poll() is None:
                processus.terminate()


if __name__ == '__main__':
    main()
