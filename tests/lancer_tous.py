"""Lance toute la verification en une commande, et dit ce qui a ete saute.

    py -3.12 tests/lancer_tous.py            # unitaires, puis ecran si le serveur tourne
    py -3.12 tests/lancer_tous.py --sans-ecran

Les tests d'ecran exigent le serveur : py -3.12 -m pathos.serveur --lames lames_demo --port 8000
Un test saute est affiche comme tel, jamais compte comme reussi.
"""
import os
import re
import subprocess
import sys
import time
import urllib.request

# La console Windows est souvent en cp1252 : les sorties des scripts contiennent des
# accents et des caracteres de remplacement. On ne plante pas pour un caractere.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
PYTHON = sys.executable

UNITAIRES = ['test_echelle_physique.py', 'test_echelle_lecture.py', 'test_lame_entiere.py',
             'test_lecture_formats.py', 'test_robustesse.py']
ECRAN = ['test_parcours_ecran.py', 'test_ouverture_lames.py']


def serveur_pret():
    try:
        urllib.request.urlopen('http://127.0.0.1:8000/api/etat', timeout=5)
        return True
    except Exception:
        return False


def lancer(script):
    debut = time.perf_counter()
    resultat = subprocess.run([PYTHON, os.path.join(ICI, script)], cwd=RACINE,
                              capture_output=True, text=True, encoding='utf-8',
                              errors='replace')
    duree = time.perf_counter() - debut
    sortie = resultat.stdout + resultat.stderr
    bilan = next((l.strip() for l in reversed(sortie.splitlines())
                  if 'tests passes' in l or 'verifications reussies' in l
                  or 'constats' in l), '')
    # Un constat en echec commence sa ligne par ECHEC ; un « ECHEC CONNU » est un
    # constat documente, pas un echec. Les scripts unitaires ne fixent pas tous leur
    # code de retour : la sortie fait foi.
    echec = (resultat.returncode != 0
             or re.search(r'^\s{0,2}ECHEC\s(?!CONNU)', sortie, re.M) is not None
             or 'Traceback' in sortie)
    return echec, bilan, duree, sortie


def main():
    sans_ecran = '--sans-ecran' in sys.argv
    lignes, echecs = [], 0
    for script in UNITAIRES:
        echec, bilan, duree, sortie = lancer(script)
        echecs += echec
        lignes.append((script, 'ECHEC' if echec else 'OK', bilan, duree))
        if echec:
            print(sortie)
    if sans_ecran:
        for script in ECRAN:
            lignes.append((script, 'SAUTE', 'option --sans-ecran', 0))
    elif not serveur_pret():
        for script in ECRAN:
            lignes.append((script, 'SAUTE', 'serveur absent sur 127.0.0.1:8000', 0))
    else:
        for script in ECRAN:
            echec, bilan, duree, sortie = lancer(script)
            echecs += echec
            lignes.append((script, 'ECHEC' if echec else 'OK', bilan, duree))
            if echec:
                print(sortie)

    print(f"\n{'script':<28} {'etat':<6} {'bilan':<34} duree")
    for script, etat, bilan, duree in lignes:
        print(f"{script:<28} {etat:<6} {bilan:<34} {duree:5.1f} s")
    sautes = sum(1 for l in lignes if l[1] == 'SAUTE')
    print(f"\n{len(lignes) - echecs - sautes} reussis, {echecs} en echec, {sautes} sautes")
    sys.exit(1 if echecs else 0)


if __name__ == '__main__':
    main()
