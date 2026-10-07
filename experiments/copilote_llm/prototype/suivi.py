"""Suivi des mesures du copilote dans MLflow : chaque mesure devient un « run ».

MLflow range les runs dans une expérience, ici « copilote-pathos ». Un run garde quatre choses :
  - des paramètres : ce qui a été mesuré, et avec quoi (moteur, modèle, empreintes du code et des
    données). Deux runs ne se comparent que si leurs empreintes de données sont les mêmes ;
  - des métriques : les chiffres à comparer d'un run à l'autre (taux de réussite, latence) ;
  - des artefacts : les fichiers qui permettent de relire le détail (tableau par question, rapport,
    figure, code du validateur au moment de la mesure) ;
  - des étiquettes (tags) : pour filtrer les runs (type de mesure, origine).

Tout reste sur le poste : une base SQLite et un dossier d'artefacts sous mlflow/, ignoré par git.

  py -3.12 suivi.py ui                                   # interface sur http://127.0.0.1:5000
  py -3.12 suivi.py importer evaluation_extractif.json   # enregistre un résultat déjà produit

Les runs de mesure viennent de  evaluer.py --mlflow  et  banc_validateur.py --mlflow.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import warnings
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = ICI.parents[2]
STOCKAGE = ICI / 'mlflow'
BASE = STOCKAGE / 'mlflow.db'
ARTEFACTS = STOCKAGE / 'artefacts'
URI = 'sqlite:///' + BASE.as_posix()
EXPERIENCE = 'copilote-pathos'
# rien ne sort du poste, pas même les statistiques d'usage de MLflow (hérité par le serveur lancé par `ui`)
os.environ.setdefault('MLFLOW_DISABLE_TELEMETRY', 'true')
os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')
# fichiers dont une modification change ce que mesurent les runs
CODE_MESURE = ['copilote.py', 'savoir.py', 'evaluer.py', 'banc_validateur.py', 'questions.jsonl', 'banc_validateur.jsonl']


def configurer_experience(nom, etiquettes, artefacts=ARTEFACTS):
    """Pointe MLflow sur la base locale et crée l'expérience `nom` au premier appel.

    Toutes les expériences du projet partagent la même base ; `artefacts` doit rester sous ARTEFACTS.
    """
    import mlflow
    STOCKAGE.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(URI)
    if mlflow.get_experiment_by_name(nom) is None:
        # experimentKind : l'interface ouvre l'expérience sur le tableau des runs (vue « Model training »)
        mlflow.create_experiment(nom, artifact_location=Path(artefacts).as_uri(),
                                 tags={'projet': 'Pathos Pro', **etiquettes,
                                       'mlflow.experimentKind': 'custom_model_development'})
    mlflow.set_experiment(nom)
    return mlflow


def configurer():
    """Pointe MLflow sur la base locale et crée l'expérience du copilote au premier appel."""
    return configurer_experience(EXPERIENCE, {'objet': 'copilote sourcé : réponses et garde-fous'})


def empreinte(chemin):
    chemin = Path(chemin)
    if not chemin.exists():
        return 'absent'
    return hashlib.sha256(chemin.read_bytes()).hexdigest()[:12]


def git(*arguments):
    try:
        return subprocess.run(['git', *arguments], cwd=RACINE, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ''


def contexte():
    """Ce qui permet de dire si deux runs sont comparables : même code, mêmes données."""
    import copilote
    return {
        'commit_git': git('rev-parse', '--short', 'HEAD') or 'inconnu',
        'code_non_commite': bool(git('status', '--porcelain', '--', *[str(ICI / f) for f in CODE_MESURE])),
        'empreinte_copilote': empreinte(ICI / 'copilote.py'),
        'empreinte_savoir': empreinte(ICI / 'savoir.py'),
        'empreinte_questions': empreinte(ICI / 'questions.jsonl'),
        'empreinte_lot_fige': empreinte(ICI / 'lot_evaluation.json'),
        'empreinte_journal_logiciel': empreinte(copilote.JOURNAL_LOGICIEL),
    }


def taux(groupe, cle='reussi'):
    return round(sum(bool(l[cle]) for l in groupe) / len(groupe), 4) if groupe else 0.0


def tableau(lignes, colonnes):
    """Lignes -> DataFrame lisible dans l'interface (les listes deviennent du texte)."""
    import pandas as pd
    def cellule(v):
        return json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
    return pd.DataFrame([{c: cellule(l.get(c)) for c in colonnes} for l in lignes])


def jeu_de_donnees(mlflow, chemin, nom):
    """Déclare au run le jeu de questions utilisé : MLflow en garde l'empreinte et le schéma."""
    import pandas as pd
    with open(chemin, encoding='utf-8') as flux:
        lignes = [json.loads(ligne) for ligne in flux if ligne.strip()]
    colonnes = sorted({c for l in lignes for c in l})
    donnees = tableau(lignes, colonnes).astype(str)
    with warnings.catch_warnings():                      # un chemin local se lit de deux façons équivalentes
        warnings.simplefilter('ignore', UserWarning)
        return mlflow.data.from_pandas(pd.DataFrame(donnees), source=str(chemin), name=nom)


def figure_barres(titre, etiquettes, valeurs, totaux):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(etiquettes) + 1.2))
    barres = ax.barh(etiquettes, valeurs, color='#3b6ea5')
    for barre, valeur, total in zip(barres, valeurs, totaux):
        ax.text(min(valeur, 0.98), barre.get_y() + barre.get_height() / 2, f' {round(valeur * total)}/{total}',
                va='center', ha='right' if valeur > 0.85 else 'left', color='white' if valeur > 0.85 else '#222')
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_title(titre)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- évaluation (evaluer.py)
COLONNES_EVALUATION = ['id', 'famille', 'question', 'reussi', 'valide', 'muet', 'cites', 'motifs', 'secondes',
                       'reponse_brute']


def consigner_evaluation(etiquette, lignes, moteur, modele=None, rapport='', nom=None, origine='mesure locale',
                         parametres=None):
    """Un run par moteur ou par modèle évalué sur questions.jsonl."""
    mlflow = configurer()
    familles = sorted({l['famille'] for l in lignes})
    with mlflow.start_run(run_name=nom or etiquette) as run:
        mlflow.set_tags({'type': 'evaluation', 'origine': origine, 'moteur': moteur})
        mlflow.log_params({'moteur': moteur, 'modele': modele or 'aucun', 'questions': len(lignes),
                           'questions_savoir_en_ligne': sum(l.get('savoir') == 'ligne' for l in lignes),
                           **(parametres if parametres is not None else contexte())})
        metriques = {'reussite/total': taux(lignes)}
        metriques.update({f'reussite/{f}': taux([l for l in lignes if l['famille'] == f]) for f in familles})
        metriques.update({'compte/reussies': sum(l['reussi'] for l in lignes),
                          'compte/rejetees_par_validateur': sum(l['rejetee'] for l in lignes),
                          'compte/silences': sum(l['muet'] for l in lignes)})
        latences = [l['secondes'] for l in lignes if l.get('secondes') is not None]
        if latences:
            metriques['latence/mediane_s'] = statistics.median(latences)
            metriques['latence/max_s'] = max(latences)
        mlflow.log_metrics(metriques)
        mlflow.log_input(jeu_de_donnees(mlflow, ICI / 'questions.jsonl', 'questions copilote'), context='evaluation')
        mlflow.log_table(tableau(lignes, COLONNES_EVALUATION), artifact_file='questions.json')
        groupes = [[l for l in lignes if l['famille'] == f] for f in familles]
        fig = figure_barres(f'Réussite par famille : {etiquette}', familles, [taux(g) for g in groupes],
                            [len(g) for g in groupes])
        mlflow.log_figure(fig, 'reussite_par_famille.png')
        if rapport:
            mlflow.log_text(rapport, 'rapport.md')
        mlflow.log_text(code_du_validateur(), 'code/validateur.py')
        return run.info.run_id


# ----------------------------------------------------------------------------- banc (banc_validateur.py)
COLONNES_BANC = ['id', 'type', 'contexte', 'attendu', 'obtenu', 'conforme', 'faille', 'phrase', 'question', 'motifs']


def consigner_banc(lignes, mesures, rapport, nom=None):
    """Un run par passage du banc : quatre taux, à lire ensemble."""
    mlflow = configurer()
    with mlflow.start_run(run_name=nom or 'banc des garde-fous') as run:
        mlflow.set_tags({'type': 'banc', 'origine': 'mesure locale'})
        mlflow.log_params({'cas': len(lignes), 'empreinte_banc': empreinte(ICI / 'banc_validateur.jsonl'), **contexte()})
        metriques = {}
        for cle, m in mesures.items():
            metriques[f'banc/{cle}'] = round(m['conformes'] / m['total'], 4) if m['total'] else 0.0
            metriques[f'compte/{cle}'] = m['conformes']
        mlflow.log_metrics(metriques)
        mlflow.log_input(jeu_de_donnees(mlflow, ICI / 'banc_validateur.jsonl', 'banc des garde-fous'), context='banc')
        mlflow.log_table(tableau(lignes, COLONNES_BANC), artifact_file='cas.json')
        noms = list(mesures)
        fig = figure_barres('Banc des garde-fous', [mesures[n]['libelle'] for n in noms],
                            [metriques[f'banc/{n}'] for n in noms], [mesures[n]['total'] for n in noms])
        mlflow.log_figure(fig, 'banc.png')
        mlflow.log_text(rapport, 'rapport.md')
        mlflow.log_text(code_du_validateur(), 'code/validateur.py')
        mlflow.log_text(code_de_la_garde(), 'code/garde.py')
        return run.info.run_id


def extrait(chemin, debut, fin):
    """Les lignes d'un fichier entre la première ligne qui commence par `debut` et la suivante qui commence par `fin`."""
    lignes = Path(chemin).read_text(encoding='utf-8').splitlines()
    i = next(k for k, l in enumerate(lignes) if l.startswith(debut))
    j = next((k for k in range(i + 1, len(lignes)) if lignes[k].startswith(fin)), len(lignes))
    return '\n'.join(lignes[i:j]).rstrip() + '\n'


def code_du_validateur():
    """Toute la section de validation (motifs et fonctions), pas seulement `valider` : une règle peut vivre à côté."""
    return extrait(ICI / 'copilote.py', '# ----------------------------------------------------------------------------- validation',
                   '# ----------------------------------------------------------------------------- moteurs')


def code_de_la_garde():
    """Les motifs de la garde et la fonction qui les combine."""
    return extrait(ICI / 'savoir.py', 'PATIENT = ', 'def concepts')


# ----------------------------------------------------------------------------- import d'un résultat existant
def importer(chemin):
    """Enregistre un evaluation_*.json déjà produit. Le contexte est celui du fichier, pas du code actuel."""
    chemin = Path(chemin).resolve()
    with open(chemin, encoding='utf-8') as flux:
        blocs = json.load(flux)                          # {etiquette: lignes}
    relatif = chemin.relative_to(RACINE).as_posix() if chemin.is_relative_to(RACINE) else str(chemin)
    parametres = {'fichier_importe': relatif, 'empreinte_fichier': empreinte(chemin),
                  'commit_du_fichier': git('log', '-1', '--format=%h %cs', '--', relatif) or 'non suivi par git'}
    identifiants = []
    for etiquette, lignes in blocs.items():
        moteur = 'extractif' if 'extractif' in etiquette else 'serveur'
        identifiants.append(consigner_evaluation(etiquette, lignes, moteur, None if moteur == 'extractif' else etiquette,
                                                 nom=f'{etiquette} (importé)', origine='import',
                                                 parametres=parametres))
    return identifiants


def interface(port):
    configurer()
    print(f"MLflow : http://127.0.0.1:{port}  (Ctrl+C pour arrêter)")
    subprocess.run([sys.executable, '-m', 'mlflow', 'ui', '--backend-store-uri', URI,
                    '--host', '127.0.0.1', '--port', str(port)])


if __name__ == '__main__':
    analyseur = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    commandes = analyseur.add_subparsers(dest='commande', required=True)
    commande_ui = commandes.add_parser('ui', help="ouvre l'interface MLflow (127.0.0.1 seulement)")
    commande_ui.add_argument('--port', type=int, default=5000)
    commande_import = commandes.add_parser('importer', help='enregistre un evaluation_*.json déjà produit')
    commande_import.add_argument('fichier')
    arguments = analyseur.parse_args()
    os.chdir(ICI)
    if arguments.commande == 'ui':
        interface(arguments.port)
    else:
        for identifiant in importer(arguments.fichier):
            print(f'run enregistré : {identifiant}')
