"""Archive l'historique de suivi du projet hors de ce poste : MLflow (base + artefacts) et Langfuse (traces, scores).

    py -3.12 archiver.py                 # exporte Langfuse puis pousse tout sur Hugging Face
    py -3.12 archiver.py --langfuse      # seulement l'export Langfuse (dans mlflow/langfuse/, puis un run MLflow)
    py -3.12 archiver.py --restaurer     # rapatrie la base et les artefacts depuis Hugging Face (nouveau poste)

Pourquoi (20 octobre 2026)
--------------------------
La base MLflow (mlflow/mlflow.db + mlflow/artefacts/) contient tout l'historique depuis le 6 octobre, mais elle est
git-ignorée et n'existe que sur ce poste, dont le disque est plein. Langfuse Cloud, plan gratuit, n'ouvre les traces
que 30 jours : les premières (10 octobre) disparaîtront vers le 9 novembre. Ce script rend l'historique durable :

1. Langfuse -> fichiers. Observations et scores sont lus par l'API (pagination par curseur), rangés par jour dans
   mlflow/langfuse/observations/AAAA-MM-JJ.jsonl et scores/AAAA-MM-JJ.jsonl. Un jour déjà exporté et révolu n'est pas
   relu : seuls les 3 derniers jours sont rafraîchis (une trace peut arriver en retard). Un `etat.json` note la date de
   la dernière passe.
2. Langfuse -> MLflow. Chaque export est aussi un run `langfuse-archive` de l'expérience copilote-pathos, avec les
   fichiers du jour en artefacts et les comptes en métriques (questions, silences, moteurs, scores utiles). MLflow
   devient le seul endroit qui retrace les deux histoires, mesures et usage réel, du premier au dernier jour.
3. Tout -> Hugging Face. Le dossier mlflow/ est poussé dans le dépôt de données PRIVÉ hakim78/pathos-suivi
   (base SQLite, artefacts, exports Langfuse). `--restaurer` le rapatrie sur un autre poste.

Données : Langfuse ne reçoit que des traces de démonstration, déjà masquées (traces.py) ; aucune donnée patient ne
transite ici. Le dépôt reste privé.
"""
import argparse
import collections
import datetime
import json
import os
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = ICI.parents[2]
STOCKAGE = ICI / 'mlflow'
DOSSIER_LANGFUSE = STOCKAGE / 'langfuse'
DEPOT = 'hakim78/pathos-suivi'
JOURS_RAFRAICHIS = 3


def charger_env():
    chemin = RACINE / '.env'
    if chemin.exists():
        for ligne in chemin.read_text(encoding='utf-8').splitlines():
            if '=' in ligne and not ligne.lstrip().startswith('#'):
                cle, valeur = ligne.split('=', 1)
                os.environ.setdefault(cle.strip(), valeur.strip().strip('"').strip("'"))


def journal(message):
    print(f"{datetime.datetime.now():%H:%M:%S} {message}", flush=True)


# ----------------------------------------------------------------------------- Langfuse -> fichiers
def serialiser(objet):
    """Dictionnaire JSON aux noms de l'API Langfuse (startTime, traceId) ; input/output rendus en objets."""
    d = objet.model_dump(mode='json') if hasattr(objet, 'model_dump') else dict(objet)
    for cle in ('input', 'output', 'metadata'):
        if isinstance(d.get(cle), str):
            try:
                d[cle] = json.loads(d[cle])
            except ValueError:
                pass
    return d


def jour_de(dico, *cles):
    for cle in cles:
        if dico.get(cle):
            return str(dico[cle])[:10]
    return 'sans-date'


def pages(appel, **filtres):
    """Toutes les pages d'une liste Langfuse (curseur), avec un garde-fou."""
    curseur = None
    for _ in range(500):
        page = appel(limit=100, cursor=curseur, **filtres)
        yield from page.data
        curseur = getattr(getattr(page, 'meta', None), 'cursor', None)
        if not curseur:
            break


def exporter_langfuse():
    """Écrit un fichier par jour ; rend la liste des jours réécrits."""
    from langfuse import Langfuse
    lf = Langfuse()
    (DOSSIER_LANGFUSE / 'observations').mkdir(parents=True, exist_ok=True)
    (DOSSIER_LANGFUSE / 'scores').mkdir(parents=True, exist_ok=True)
    etat_chemin = DOSSIER_LANGFUSE / 'etat.json'
    etat = json.loads(etat_chemin.read_text(encoding='utf-8')) if etat_chemin.exists() else {}
    aujourdhui = datetime.datetime.now(datetime.timezone.utc).date()
    # Première passe : tout ce que le plan gratuit laisse voir (30 jours). Ensuite : les 3 derniers jours.
    depuis = (datetime.date.fromisoformat(etat['derniere_passe']) - datetime.timedelta(days=JOURS_RAFRAICHIS)
              if etat.get('derniere_passe') else aujourdhui - datetime.timedelta(days=31))
    debut = datetime.datetime.combine(depuis, datetime.time.min, tzinfo=datetime.timezone.utc)

    par_jour = collections.defaultdict(list)
    for o in pages(lf.api.observations.get_many, fields='core,io,metrics,metadata', from_start_time=debut):
        d = serialiser(o)
        par_jour[jour_de(d, 'start_time', 'startTime')].append(d)
    scores_par_jour = collections.defaultdict(list)
    for s in pages(lf.api.scores_v3.get_many_v3, from_timestamp=debut):
        d = serialiser(s)
        scores_par_jour[jour_de(d, 'timestamp', 'created_at', 'createdAt')].append(d)

    jours = sorted(set(par_jour) | set(scores_par_jour))
    for jour in jours:
        for dossier, lignes in (('observations', par_jour[jour]), ('scores', scores_par_jour[jour])):
            chemin = DOSSIER_LANGFUSE / dossier / f'{jour}.jsonl'
            with open(chemin, 'w', encoding='utf-8') as flux:
                for ligne in sorted(lignes, key=lambda x: str(x.get('start_time') or x.get('startTime')
                                                               or x.get('timestamp') or '')):
                    flux.write(json.dumps(ligne, ensure_ascii=False, default=str) + '\n')
    etat['derniere_passe'] = aujourdhui.isoformat()
    etat['jours_exportes'] = sorted({p.stem for p in (DOSSIER_LANGFUSE / 'observations').glob('*.jsonl')})
    etat_chemin.write_text(json.dumps(etat, indent=1, ensure_ascii=False), encoding='utf-8')
    journal(f"Langfuse : {sum(len(v) for v in par_jour.values())} observations et "
            f"{sum(len(v) for v in scores_par_jour.values())} scores sur {len(jours)} jour(s) depuis {depuis}")
    return jours


def resume_langfuse():
    """Comptes sur TOUT l'export : ce que l'archive contient, pas seulement la dernière passe."""
    questions, silences, moteurs, utiles, total_utiles = 0, 0, collections.Counter(), 0, 0
    for chemin in (DOSSIER_LANGFUSE / 'observations').glob('*.jsonl'):
        for ligne in chemin.read_text(encoding='utf-8').splitlines():
            o = json.loads(ligne)
            # L'API observations ne renvoie ni name ni isRootObservation : la question est le CHAIN racine
            # (sans parent) ouvert par traces.question(), avec moteur/silence dans sa sortie.
            if o.get('type') == 'CHAIN' and not o.get('parentObservationId'):
                questions += 1
                sortie = o.get('output') if isinstance(o.get('output'), dict) else {}
                silences += bool(sortie.get('silence'))
                if sortie.get('moteur'):
                    moteurs[sortie['moteur']] += 1
    for chemin in (DOSSIER_LANGFUSE / 'scores').glob('*.jsonl'):
        for ligne in chemin.read_text(encoding='utf-8').splitlines():
            s = json.loads(ligne)
            if s.get('name') == 'reponse_utile':
                total_utiles += 1
                utiles += float(s.get('value') or 0) >= 1
    jours = sorted(p.stem for p in (DOSSIER_LANGFUSE / 'observations').glob('*.jsonl'))
    return {'questions': questions, 'silences': silences, 'moteurs': dict(moteurs), 'retours_utiles': utiles,
            'retours_total': total_utiles, 'jours': len(jours), 'premier_jour': jours[0] if jours else None,
            'dernier_jour': jours[-1] if jours else None}


def consigner_dans_mlflow(jours):
    """Un run `langfuse-archive` par passe : fichiers du jour en artefacts, comptes cumulés en métriques."""
    import suivi
    mlflow = suivi.configurer()
    resume = resume_langfuse()
    with mlflow.start_run(run_name=f"langfuse-archive · {datetime.date.today():%Y-%m-%d}",
                          tags={'origine': 'archive Langfuse', 'archive_par': 'archiver.py',
                                'hebergement_langfuse': os.environ.get('LANGFUSE_BASE_URL', ''),
                                'mlflow.note.content': ("Export des traces et scores Langfuse (démonstration, données "
                                                        "masquées) : le plan gratuit n'ouvre que 30 jours, MLflow "
                                                        "garde tout. Les métriques sont cumulées sur toute l'archive.")}):
        mlflow.log_params({'jours_reecrits': ', '.join(jours) or 'aucun', 'premier_jour': resume['premier_jour'],
                           'dernier_jour': resume['dernier_jour']})
        mlflow.log_metrics({'questions': resume['questions'], 'silences': resume['silences'],
                            'retours_utiles': resume['retours_utiles'], 'retours_total': resume['retours_total'],
                            'jours_archives': resume['jours'],
                            **{f"moteur_{m}": n for m, n in resume['moteurs'].items()}})
        for jour in jours:
            for dossier in ('observations', 'scores'):
                chemin = DOSSIER_LANGFUSE / dossier / f'{jour}.jsonl'
                if chemin.exists():
                    mlflow.log_artifact(str(chemin), f'langfuse/{dossier}')
        mlflow.log_dict(resume, 'langfuse/resume.json')
    journal(f"MLflow : run langfuse-archive, {resume['questions']} questions archivées sur {resume['jours']} jour(s)")


# ----------------------------------------------------------------------------- Hugging Face
def pousser():
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(DEPOT, repo_type='dataset', private=True, exist_ok=True)
    api.upload_folder(folder_path=str(STOCKAGE), repo_id=DEPOT, repo_type='dataset', path_in_repo='mlflow',
                      commit_message=f"archive du {datetime.datetime.now():%Y-%m-%d %H:%M}",
                      ignore_patterns=['*.tmp', '*.lock'])
    journal(f"Hugging Face : mlflow/ poussé sur {DEPOT} (privé)")


def restaurer():
    from huggingface_hub import snapshot_download
    if (STOCKAGE / 'mlflow.db').exists():
        raise SystemExit(f"{STOCKAGE / 'mlflow.db'} existe déjà : déplacer ou renommer avant de restaurer.")
    snapshot_download(DEPOT, repo_type='dataset', local_dir=str(ICI), allow_patterns=['mlflow/*', 'mlflow/**'])
    journal(f"restauré depuis {DEPOT} dans {STOCKAGE}")


def main():
    analyseur = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    analyseur.add_argument('--langfuse', action='store_true', help="export Langfuse seulement, sans pousser")
    analyseur.add_argument('--restaurer', action='store_true', help='rapatrier mlflow/ depuis Hugging Face')
    options = analyseur.parse_args()
    charger_env()
    os.environ.setdefault('MLFLOW_DISABLE_TELEMETRY', 'true')
    sys.path.insert(0, str(ICI))
    if options.restaurer:
        return restaurer()
    if os.environ.get('LANGFUSE_SECRET_KEY'):
        jours = exporter_langfuse()
        consigner_dans_mlflow(jours)
    else:
        journal('Langfuse : clés absentes du .env, export sauté')
    if not options.langfuse:
        pousser()


if __name__ == '__main__':
    main()
