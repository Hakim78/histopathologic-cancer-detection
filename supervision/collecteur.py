"""Gervis, le collecteur : mesure l'état de toute la chaîne et écrit les suggestions du jour.

    py -3.12 supervision/collecteur.py            # une collecte, puis les suggestions
    py -3.12 supervision/collecteur.py --boucle   # toutes les 10 minutes

Pourquoi (20 octobre 2026) : les automatisations (extraction Kaggle, entraînement, archives, services) vivent dans
des endroits différents et il faut quatre terminaux pour savoir si tout va bien. Ce collecteur interroge chaque source
et range ce qu'il voit dans supervision/gervis.db ; le tableau de bord (tableau.py) l'affiche, l'avatar présente les
cinq suggestions les plus urgentes. L'agent OpenCode, quand il existera, ÉCRIRA dans la même base (table
suggestions, origine 'agent') ; ici, les suggestions sont mécaniques : déduites des mesures par des règles lisibles.

Sources, toutes en lecture :
- Kaggle (API) : statut de la session d'extraction ; Hugging Face : lames CAMELYON17 extraites par classe ;
- MLflow (mlflow.db en direct) : AUC par modèle, banc des garde-fous, dernière archive Langfuse ;
- services locaux : visionneuse, copilote, MLflow, file de calcul ; disque du poste ;
- Langfuse : âge de la plus vieille trace non archivée (plan gratuit : 30 jours) ;
- archive Hugging Face hakim78/pathos-suivi : date de la dernière sauvegarde.
Une source injoignable n'arrête pas la collecte : elle devient une mesure 'indisponible', donc visible.
"""
import argparse
import csv
import datetime
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = ICI.parent
BASE = ICI / 'gervis.db'
MLFLOW_DB = RACINE / 'experiments' / 'copilote_llm' / 'prototype' / 'mlflow' / 'mlflow.db'
LANGFUSE_EXPORT = RACINE / 'experiments' / 'copilote_llm' / 'prototype' / 'mlflow' / 'langfuse'
NOTEBOOK_EXTRACTION = 'haks78/extraction-camelyon17-v2'
DEPOT_C17 = 'hakim78/camelyon17-hoptimus0-112um'
DEPOT_SUIVI = 'hakim78/pathos-suivi'
SEUIL_C17 = 400                      # fixé par Hakim, ne pas changer ici (train_abmil_multicentre.py)
SERVICES = {'visionneuse': 'http://127.0.0.1:8000/api/etat', 'copilote': 'http://127.0.0.1:8100/sante',
            'mlflow': 'http://127.0.0.1:5000/', 'calcul': 'http://127.0.0.1:8000/api/calcul'}

# Actions que le tableau de bord a le droit de déclencher (bouton « Fais-le ») : sans risque et réversibles.
ACTIONS_AUTORISEES = {
    'archiver': [sys.executable, str(RACINE / 'experiments' / 'copilote_llm' / 'prototype' / 'archiver.py')],
    'collecter': [sys.executable, str(ICI / 'collecteur.py')],
    'lancer_services': [sys.executable, str(RACINE / 'lancer_pathos.py')],
}


def maintenant():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def charger_env():
    chemin = RACINE / '.env'
    if chemin.exists():
        for ligne in chemin.read_text(encoding='utf-8').splitlines():
            if '=' in ligne and not ligne.lstrip().startswith('#'):
                cle, valeur = ligne.split('=', 1)
                os.environ.setdefault(cle.strip(), valeur.strip().strip('"').strip("'"))


def ouvrir():
    base = sqlite3.connect(BASE)
    base.executescript("""
        create table if not exists mesures (
            horodatage text, source text, cle text, valeur real, texte text, detail text);
        create index if not exists mesures_cle on mesures (source, cle, horodatage);
        create table if not exists suggestions (
            id integer primary key, horodatage text, origine text, gravite integer, titre text, preuve text,
            action text, vue integer default 0, faite integer default 0, cle text unique);
        create table if not exists journal_actions (horodatage text, action text, resultat text);
    """)
    return base


def noter(base, source, cle, valeur=None, texte=None, detail=None):
    base.execute('insert into mesures values (?,?,?,?,?,?)',
                 (maintenant(), source, cle, valeur, texte, json.dumps(detail, ensure_ascii=False) if detail else None))


# ----------------------------------------------------------------------------- collectes
def collecter_services(base):
    for nom, url in SERVICES.items():
        try:
            with urllib.request.urlopen(url, timeout=4) as reponse:
                corps = reponse.read().decode('utf-8', 'replace')
            noter(base, 'services', nom, 1, 'joignable')
            if nom == 'copilote':
                sante = json.loads(corps)
                noter(base, 'copilote', 'autotest', 1 if sante.get('autotest', {}).get('reussi') else 0,
                      ','.join(sante.get('modes_generales', [])))
            if nom == 'calcul':
                calcul = json.loads(corps)
                noter(base, 'calcul', 'en_attente', calcul.get('en_attente', 0))
                noter(base, 'calcul', 'echecs', len(calcul.get('echecs', [])))
                noter(base, 'calcul', 'autorise', 1 if calcul.get('autorise') else 0)
        except Exception as erreur:
            noter(base, 'services', nom, 0, f'injoignable : {type(erreur).__name__}')
    usage = shutil.disk_usage(RACINE.anchor)
    noter(base, 'poste', 'disque_libre_go', round(usage.free / 1e9, 1))
    noter(base, 'poste', 'disque_plein_pct', round(100 * usage.used / usage.total, 1))


def collecter_kaggle(base):
    try:
        sortie = subprocess.run([sys.executable, '-m', 'kaggle', 'kernels', 'status', NOTEBOOK_EXTRACTION],
                                capture_output=True, text=True, timeout=60).stdout.lower()
        statut = next((s for s in ('running', 'queued', 'complete', 'error', 'cancel') if s in sortie), 'inconnu')
        noter(base, 'kaggle', 'extraction_statut', {'running': 1, 'queued': 1}.get(statut, 0), statut)
    except Exception as erreur:
        noter(base, 'kaggle', 'extraction_statut', None, f'indisponible : {type(erreur).__name__}')


def collecter_huggingface(base):
    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
        from huggingface_hub import HfApi
        api = HfApi()
        s3 = boto3.client('s3', region_name='eu-west-1', config=Config(signature_version=UNSIGNED))
        texte = s3.get_object(Bucket='camelyon-dataset', Key='CAMELYON17/stages.csv')['Body'].read().decode()
        stades = {l['patient'][:-4]: l['stage'] for l in csv.DictReader(io.StringIO(texte)) if l['patient'].endswith('.tif')}
        fichiers = api.list_repo_files(DEPOT_C17, repo_type='dataset')
        faites = {os.path.basename(f)[:-3] for f in fichiers if f.startswith('features/') and f.endswith('.pt')} & set(stades)
        par_classe = {c: sum(1 for l in faites if stades[l] == c) for c in ('negative', 'micro', 'macro', 'itc')}
        total = {c: sum(1 for s in stades.values() if s == c) for c in par_classe}
        hors_itc = sum(v for c, v in par_classe.items() if c != 'itc')
        noter(base, 'extraction', 'lames_faites', len(faites), f'{len(faites)}/{len(stades)}', {'faites': par_classe, 'total': total})
        noter(base, 'extraction', 'lames_hors_itc', hors_itc, f'{hors_itc}/{SEUIL_C17} pour le seuil')
        commits = list(api.list_repo_commits(DEPOT_C17, repo_type='dataset'))
        noter(base, 'extraction', 'dernier_envoi', None, commits[0].created_at.isoformat())
        try:
            api.model_info('hakim78/pathos-abmil-multicentre')
            noter(base, 'entrainement', 'multicentre', 1, 'modèle publié')
        except Exception:
            noter(base, 'entrainement', 'multicentre', 0, 'pas encore entraîné')
        try:
            archive = list(api.list_repo_commits(DEPOT_SUIVI, repo_type='dataset'))[0].created_at
            noter(base, 'archive', 'derniere_sauvegarde', None, archive.isoformat())
        except Exception:
            noter(base, 'archive', 'derniere_sauvegarde', None, 'aucune')
    except Exception as erreur:
        noter(base, 'extraction', 'lames_faites', None, f'indisponible : {type(erreur).__name__}')


def collecter_mlflow(base):
    if not MLFLOW_DB.exists():
        noter(base, 'mlflow', 'base', 0, 'absente')
        return
    m = sqlite3.connect(f'file:{MLFLOW_DB}?mode=ro', uri=True)
    runs = m.execute("""select r.run_uuid, r.name, e.name, r.start_time from runs r
                        join experiments e on e.experiment_id = r.experiment_id
                        where r.lifecycle_stage = 'active' order by r.start_time""").fetchall()
    noter(base, 'mlflow', 'runs', len(runs))
    modeles = []
    for run_id, nom, experience, debut in runs:
        metriques = dict(m.execute('select key, value from latest_metrics where run_uuid = ?', (run_id,)).fetchall())
        if experience == 'vision-pathos' and ' pli ' not in nom:
            auc = metriques.get('test/auc_moyenne') or metriques.get('c16_auc') or metriques.get('test/auc')
            externe = metriques.get('ensemble_auc')
            if auc or externe:
                modeles.append({'nom': nom, 'date': datetime.datetime.fromtimestamp(debut / 1000).strftime('%Y-%m-%d'),
                                'auc': auc, 'auc_externe': externe, 'ecart_type': metriques.get('test/auc_ecart_type')})
        if nom.startswith('banc'):
            # La date du run MLflow voyage avec la mesure : c'est elle qui ordonne les versions sur le graphe.
            noter(base, 'copilote', 'banc_fautives', metriques.get('compte/phrases_fautives_bloquees'), nom, {'debut': debut})
            noter(base, 'copilote', 'banc_legitimes', metriques.get('compte/phrases_legitimes_acceptees'), nom, {'debut': debut})
        if nom.startswith('langfuse-archive'):
            noter(base, 'copilote', 'questions_archivees', metriques.get('questions'), nom,
                  {k: v for k, v in metriques.items()})
    noter(base, 'mlflow', 'modeles', len(modeles), None, modeles)
    m.close()


def collecter_langfuse(base):
    if not (LANGFUSE_EXPORT / 'etat.json').exists():
        noter(base, 'langfuse', 'derniere_passe', None, 'jamais exporté')
        return
    etat = json.loads((LANGFUSE_EXPORT / 'etat.json').read_text(encoding='utf-8'))
    noter(base, 'langfuse', 'derniere_passe', None, etat.get('derniere_passe'))
    jours = etat.get('jours_exportes') or []
    if jours:
        age = (datetime.date.today() - datetime.date.fromisoformat(jours[0])).days
        noter(base, 'langfuse', 'age_plus_vieille_trace_jours', age, jours[0])


# ----------------------------------------------------------------------------- suggestions du jour
def derniere(base, source, cle):
    ligne = base.execute('select valeur, texte, detail from mesures where source=? and cle=? order by horodatage desc limit 1',
                         (source, cle)).fetchone()
    return (ligne[0], ligne[1], json.loads(ligne[2]) if ligne and ligne[2] else None) if ligne else (None, None, None)


def suggerer(base):
    """Règles lisibles -> suggestions mécaniques. Une clé stable par sujet : une suggestion se met à jour, ne se
    duplique pas ; elle disparaît quand sa condition n'est plus vraie."""
    propositions = []
    faites, texte_faites, detail = derniere(base, 'extraction', 'lames_faites')
    hors_itc, _, _ = derniere(base, 'extraction', 'lames_hors_itc')
    statut_val, statut, _ = derniere(base, 'kaggle', 'extraction_statut')
    multicentre, _, _ = derniere(base, 'entrainement', 'multicentre')
    if faites is not None and faites < 500:
        if statut in ('running', 'queued'):
            propositions.append(('extraction', 2, f"Extraction CAMELYON17 en cours : {texte_faites} lames",
                                 f"Session Kaggle {statut}. Par classe : {detail['faites'] if detail else '?'}", None))
        else:
            propositions.append(('extraction', 4, f"Extraction CAMELYON17 arrêtée à {texte_faites} lames",
                                 f"Dernière session Kaggle : {statut}. Relancer : ouvrir le notebook, cocher les secrets "
                                 f"HF_TOKEN et GITHUB_TOKEN, Save & Run All. https://www.kaggle.com/code/{NOTEBOOK_EXTRACTION}",
                                 None))
    if hors_itc is not None and multicentre == 0:
        if hors_itc >= SEUIL_C17:
            propositions.append(('entrainement', 5, "Seuil atteint : lancer l'entraînement multicentre",
                                 f"{int(hors_itc)} lames CAMELYON17 hors ITC, seuil {SEUIL_C17}. Notebook à créer avec "
                                 "train_abmil_multicentre.py (GPU T4, secrets cochés). Une à deux heures.", None))
        else:
            propositions.append(('entrainement', 1, f"Entraînement multicentre : {int(SEUIL_C17 - hors_itc)} lames manquantes",
                                 f"{int(hors_itc)}/{SEUIL_C17} lames hors ITC. Rien à faire avant la fin de l'extraction.", None))
    pct, _, _ = derniere(base, 'poste', 'disque_plein_pct')
    libre, _, _ = derniere(base, 'poste', 'disque_libre_go')
    if pct is not None and pct >= 95:
        propositions.append(('disque', 5 if libre < 3 else 4, f"Disque du poste plein à {pct:.0f} % ({libre} Go libres)",
                             "Docker (46 Go, vhdx) et les caches Hugging Face sont les premiers candidats. Une extraction "
                             "ou une archive peut échouer sans place.", None))
    for nom in ('visionneuse', 'copilote', 'mlflow'):
        etat, texte, _ = derniere(base, 'services', nom)
        if etat == 0:
            propositions.append((f'service_{nom}', 3, f"Service {nom} éteint",
                                 f"{texte}. Le lanceur unique les démarre tous : py -3.12 lancer_pathos.py", 'lancer_services'))
            break                                              # une seule carte pour les trois
    age, premier, _ = derniere(base, 'langfuse', 'age_plus_vieille_trace_jours')
    passe, date_passe, _ = derniere(base, 'langfuse', 'derniere_passe')
    if date_passe in (None, 'jamais exporté'):
        propositions.append(('archive', 4, "Langfuse jamais archivé : le plan gratuit efface après 30 jours",
                             "archiver.py exporte les traces et pousse MLflow sur Hugging Face.", 'archiver'))
    elif (datetime.date.today() - datetime.date.fromisoformat(date_passe)).days >= 7:
        propositions.append(('archive', 3, f"Dernière archive il y a {(datetime.date.today() - datetime.date.fromisoformat(date_passe)).days} jours",
                             f"Plus vieille trace exportée : {premier} ({age} jours). Relancer archiver.py avant 30 jours.", 'archiver'))
    sauvegarde_val, sauvegarde, _ = derniere(base, 'archive', 'derniere_sauvegarde')
    if sauvegarde == 'aucune':
        propositions.append(('sauvegarde', 4, "Aucune sauvegarde de l'historique MLflow hors du poste",
                             "Le disque est plein à 99 % : une panne efface tout. archiver.py pousse mlflow/ sur Hugging Face.",
                             'archiver'))
    autotest, modes, _ = derniere(base, 'copilote', 'autotest')
    if autotest == 0:
        propositions.append(('autotest', 5, "Le copilote a échoué à son autotest des garde-fous",
                             "Il refuse de répondre (503) tant que le banc est sous les minimums. Voir /sante.", None))
    echecs, _, _ = derniere(base, 'calcul', 'echecs')
    if echecs:
        propositions.append(('calcul', 4, f"{int(echecs)} lame(s) en échec dans la file de calcul GPU",
                             "Détail dans /api/calcul de la visionneuse.", None))

    cles = {p[0] for p in propositions}
    base.execute("delete from suggestions where origine='collecteur' and cle not in (%s)" % ','.join('?' * len(cles)) if cles
                 else "delete from suggestions where origine='collecteur'", tuple(cles))
    for cle, gravite, titre, preuve, action in propositions:
        base.execute("""insert into suggestions (horodatage, origine, gravite, titre, preuve, action, cle)
                        values (?,?,?,?,?,?,?) on conflict(cle) do update set
                        horodatage=excluded.horodatage, gravite=excluded.gravite, titre=excluded.titre,
                        preuve=excluded.preuve, action=excluded.action""",
                     (maintenant(), 'collecteur', gravite, titre, preuve, action, cle))


def collecter():
    charger_env()
    base = ouvrir()
    for collecte in (collecter_services, collecter_kaggle, collecter_huggingface, collecter_mlflow, collecter_langfuse):
        try:
            collecte(base)
        except Exception as erreur:
            noter(base, 'collecteur', collecte.__name__, 0, f'{type(erreur).__name__}: {erreur}'[:200])
    suggerer(base)
    base.commit()
    n = base.execute("select count(*) from suggestions where vue=0").fetchone()[0]
    print(f"{datetime.datetime.now():%H:%M:%S} collecte faite, {n} suggestion(s) à voir", flush=True)
    base.close()


def executer_action(nom):
    """Appelé par le tableau de bord : seulement la liste blanche, et tout est journalisé."""
    if nom not in ACTIONS_AUTORISEES:
        return f"action refusée : {nom}"
    base = ouvrir()
    try:
        if nom == 'lancer_services':
            subprocess.Popen(ACTIONS_AUTORISEES[nom], cwd=RACINE)
            resultat = 'lancé'
        else:
            sortie = subprocess.run(ACTIONS_AUTORISEES[nom], cwd=RACINE, capture_output=True, text=True, timeout=1800)
            resultat = (sortie.stdout + sortie.stderr)[-400:]
    except Exception as erreur:
        resultat = f'{type(erreur).__name__}: {erreur}'
    base.execute('insert into journal_actions values (?,?,?)', (maintenant(), nom, resultat))
    base.commit()
    base.close()
    return resultat


if __name__ == '__main__':
    analyseur = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    analyseur.add_argument('--boucle', action='store_true', help='collecter toutes les 10 minutes')
    analyseur.add_argument('--minutes', type=int, default=10)
    options = analyseur.parse_args()
    collecter()
    while options.boucle:
        time.sleep(options.minutes * 60)
        collecter()
