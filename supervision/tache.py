"""Enveloppe pour le Planificateur de tâches Windows : lance un script du projet sans fenêtre, journal dans supervision/journal/.

    pythonw.exe supervision/tache.py collecteur
    pythonw.exe supervision/tache.py agent --alertes
    pythonw.exe supervision/tache.py agent --veille
    pythonw.exe supervision/tache.py archiver

Pourquoi : une tâche planifiée qui lance python.exe ouvre une console toutes les dix minutes ; pythonw.exe n'en ouvre pas
mais perd la sortie. Cette enveloppe lance le vrai script dans un processus sans fenêtre et range sa sortie, datée, dans
supervision/journal/<nom>.log (coupé à 2 Mo). Les tâches sont créées par `py -3.12 supervision/tache.py --installer`
et retirées par `--desinstaller`.
"""
import datetime
import os
import subprocess
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = ICI.parent
JOURNAL = ICI / 'journal'
SCRIPTS = {'collecteur': ICI / 'collecteur.py', 'agent': ICI / 'agent.py',
           'archiver': RACINE / 'experiments' / 'copilote_llm' / 'prototype' / 'archiver.py'}
PYTHON = Path(sys.executable).with_name('python.exe')
PYTHONW = Path(sys.executable).with_name('pythonw.exe')
TACHES = [
    ('Pathos Pro\\Gervis collecte', ['collecteur'], ['/SC', 'MINUTE', '/MO', '10']),
    ('Pathos Pro\\Gervis alertes', ['agent', '--alertes'], ['/SC', 'DAILY', '/ST', '08:00']),
    ('Pathos Pro\\Gervis veille', ['agent', '--veille'], ['/SC', 'WEEKLY', '/D', 'MON', '/ST', '08:30']),
    ('Pathos Pro\\Archive du suivi', ['archiver'], ['/SC', 'WEEKLY', '/D', 'SUN', '/ST', '20:00']),
]


def executer(nom, arguments):
    JOURNAL.mkdir(exist_ok=True)
    journal = JOURNAL / f'{nom}.log'
    if journal.exists() and journal.stat().st_size > 2_000_000:
        journal.write_text(journal.read_text(encoding='utf-8', errors='replace')[-500_000:], encoding='utf-8')
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'MLFLOW_DISABLE_TELEMETRY': 'true', 'HF_HUB_DISABLE_PROGRESS_BARS': '1'}
    drapeaux = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
    with open(journal, 'a', encoding='utf-8') as flux:
        flux.write(f"\n===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {nom} {' '.join(arguments)}\n")
        flux.flush()
        code = subprocess.run([str(PYTHON), str(SCRIPTS[nom]), *arguments], cwd=RACINE, env=env, stdout=flux,
                              stderr=subprocess.STDOUT, creationflags=drapeaux, timeout=3600).returncode
        flux.write(f"===== fin, code {code}\n")
    return code


def installer():
    for nom, arguments, horaire in TACHES:
        commande = f'"{PYTHONW}" "{ICI / "tache.py"}" ' + ' '.join(arguments)
        subprocess.run(['schtasks', '/Create', '/F', '/TN', nom, '/TR', commande, *horaire], check=True)
    print('Tâches créées (Planificateur de tâches, dossier « Pathos Pro ») :')
    for nom, _, horaire in TACHES:
        print('  ', nom, ' '.join(horaire))


def desinstaller():
    for nom, _, _ in TACHES:
        subprocess.run(['schtasks', '/Delete', '/F', '/TN', nom])


if __name__ == '__main__':
    if '--installer' in sys.argv:
        installer()
    elif '--desinstaller' in sys.argv:
        desinstaller()
    elif len(sys.argv) > 1 and sys.argv[1] in SCRIPTS:
        sys.exit(executer(sys.argv[1], sys.argv[2:]))
    else:
        print(__doc__)
