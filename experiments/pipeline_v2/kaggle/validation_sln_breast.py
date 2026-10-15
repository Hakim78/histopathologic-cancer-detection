"""Répétition générale sur de vraies lames d'hôpital : le PRODUIT (pathos/lame_entiere.py, H-optimus-0 + ABMIL)
sur SLN-Breast, sans aucun réentraînement.

SLN-Breast (TCIA, Campanella et al. 2019, CC BY 3.0) : 130 lames H&E de ganglions axillaires, 78 patients,
36 lames métastatiques, Memorial Sloan Kettering, scanner Aperio AT2 à 20x (0,5 µm/px), SVS, 53 Go.
Autre pays, autre centre, autre scanner que CAMELYON16 : c'est une validation externe réelle.

À lancer sur Kaggle : GPU T4 x2, Internet ON, secrets `HF_TOKEN` (H-optimus-0, dépôts hakim78) et
`GITHUB_TOKEN` (lecture du module sur la branche indiquée). Session longue : « Save Version », « Save & Run All ».

Étapes
1. Installe le client Aspera (ascli) : TCIA ne distribue SLN-Breast que par un paquet Aspera Faspex public.
2. Reçoit le paquet entier dans /kaggle/tmp (53 Go), si le disque le permet.
3. Pour chaque lame absente du dépôt de résultats : extraction H-optimus-0 par le module du produit, verdict ABMIL
   (pli 0, le modèle du produit) et moyenne des 5 plis (pour information), puis envoi sur le dépôt HF privé
   hakim78/sln-breast-hoptimus0 : une session coupée reprend où elle s'est arrêtée.
4. Calcule l'AUC avec IC bootstrap, la sensibilité et la spécificité au seuil 0,5, et écrit
   /kaggle/working/resultats_sln_breast.json et probabilites_sln_breast.csv.

Limite à dire avec le chiffre : l'IC bootstrap est tiré par lame ; 130 lames viennent de 78 patients, les lames d'un
même patient ne sont pas indépendantes, l'intervalle réel est un peu plus large.
"""
import subprocess
import sys

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.25', 'timm>=1.0.9',
                'openslide-python', 'openslide-bin', 'scikit-learn'], check=True)

import base64     # noqa: E402
import glob       # noqa: E402
import importlib.util  # noqa: E402
import io         # noqa: E402
import json       # noqa: E402
import os         # noqa: E402
import shutil     # noqa: E402
import time       # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests   # noqa: E402
import torch      # noqa: E402
from huggingface_hub import CommitScheduler, HfApi, hf_hub_download, login  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

DEPOT_GITHUB = os.environ.get('DEPOT_GITHUB', 'Hakim78/histopathologic-cancer-detection')
BRANCHE = os.environ.get('BRANCHE_GITHUB', 'feat/frozen-extempo')
DEPOT_RESULTATS = 'hakim78/sln-breast-hoptimus0'
LIEN_FASPEX = ('https://faspex.cancerimagingarchive.net/aspera/faspex/public/package?context=eyJyZXNvdXJjZSI6InBhY2th'
               'Z2VzIiwidHlwZSI6ImV4dGVybmFsX2Rvd25sb2FkX3BhY2thZ2UiLCJpZCI6Ijc0OSIsInBhc3Njb2RlIjoiMDZjYTgzNjczMjE3MDAz'
               'NzM4MzhlNDBhNzg2MTgxNmU4MDQ3ZmE2OSIsInBhY2thZ2VfaWQiOiI3NDkiLCJlbWFpbCI6ImhlbHBAY2FuY2VyaW1hZ2luZ2Fy'
               'Y2hpdmUubmV0In0=')
ETIQUETTES = 'https://www.cancerimagingarchive.net/wp-content/uploads/target.csv'
LAMES = '/kaggle/tmp/sln_breast'
TRAVAIL = '/kaggle/tmp/resultats'
MAX_HEURES = float(os.environ.get('MAX_HEURES', '11.2'))
DEBUT = time.time()
os.makedirs(LAMES, exist_ok=True)
os.makedirs(TRAVAIL, exist_ok=True)


def journal(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def secret(nom):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(nom)
    except Exception:
        return os.environ.get(nom)


JETON_HF, JETON_GITHUB = secret('HF_TOKEN'), secret('GITHUB_TOKEN')
assert JETON_HF, "HF_TOKEN introuvable : Add-ons > Secrets > HF_TOKEN."
login(token=JETON_HF, add_to_git_credential=False)
api = HfApi()

# ----------------------------------------------------------------------------- module du produit
entetes = {'Accept': 'application/vnd.github+json'}
if JETON_GITHUB:
    entetes['Authorization'] = f'Bearer {JETON_GITHUB}'
reponse = requests.get(f'https://api.github.com/repos/{DEPOT_GITHUB}/contents/pathos/lame_entiere.py',
                       headers=entetes, params={'ref': BRANCHE}, timeout=30)
assert reponse.ok, f"GitHub {reponse.status_code} : pousser la branche {BRANCHE}, ou poser le secret GITHUB_TOKEN."
os.makedirs('/kaggle/tmp/produit', exist_ok=True)
with open('/kaggle/tmp/produit/lame_entiere.py', 'wb') as flux:
    flux.write(base64.b64decode(reponse.json()['content']))
specification = importlib.util.spec_from_file_location('lame_entiere', '/kaggle/tmp/produit/lame_entiere.py')
produit = importlib.util.module_from_spec(specification)
specification.loader.exec_module(produit)
journal(f"module du produit lu sur {DEPOT_GITHUB}@{BRANCHE}, configuration {produit.EMPREINTE_CONFIG}")

# ----------------------------------------------------------------------------- étiquettes et reprise
etiquettes = pd.read_csv(io.StringIO(requests.get(ETIQUETTES, timeout=60).text))
etiquettes['lame'] = etiquettes['slide'].str.replace(r'\.svs$', '', regex=True)
journal(f"{len(etiquettes)} lames étiquetées, {int(etiquettes['target'].sum())} métastatiques")
api.create_repo(DEPOT_RESULTATS, repo_type='dataset', private=True, exist_ok=True)
faites = {os.path.basename(f)[:-5] for f in api.list_repo_files(DEPOT_RESULTATS, repo_type='dataset')
          if f.startswith('verdicts/') and f.endswith('.json')}
a_faire = [l for l in etiquettes['lame'] if l not in faites]
journal(f"{len(faites)} lames déjà traitées, {len(a_faire)} à faire")

# ----------------------------------------------------------------------------- téléchargement Aspera
if a_faire and not glob.glob(f'{LAMES}/**/*.svs', recursive=True):
    libre = shutil.disk_usage('/kaggle/tmp').free / 1e9
    journal(f"disque libre dans /kaggle/tmp : {libre:.0f} Go (paquet : 53 Go)")
    assert libre > 58, "Disque insuffisant pour le paquet entier : me renvoyer cette ligne."
    if not shutil.which('ascli'):
        subprocess.run('apt-get -qq update && apt-get -qq install -y ruby-full > /dev/null', shell=True, check=True)
        subprocess.run(['gem', 'install', '--no-document', 'aspera-cli'], check=True)
        subprocess.run(['ascli', 'config', 'ascp', 'install'], check=True)
    # Le lien TCIA est un lien public Faspex 5 (contexte : paquet 749). Les formes acceptées varient selon la
    # version d'ascli : on les essaie dans l'ordre, la première qui aboutit gagne (4.27.5 au 14 oct. 2026).
    essais = [
        ['ascli', 'faspex5', 'packages', 'receive', f'--url={LIEN_FASPEX}', f'--to-folder={LAMES}'],
        ['ascli', 'faspex5', 'packages', 'receive', '749', f'--url={LIEN_FASPEX}', f'--to-folder={LAMES}'],
        ['ascli', 'faspex5', 'packages', 'receive', 'ALL', f'--url={LIEN_FASPEX}', f'--to-folder={LAMES}'],
        ['ascli', 'faspex', 'package', 'receive', f'--link={LIEN_FASPEX}', f'--to-folder={LAMES}'],
    ]
    t0 = time.time()
    for commande in essais:
        journal('essai : ' + ' '.join(commande[:5]))
        if subprocess.run(commande).returncode == 0 and glob.glob(f'{LAMES}/**/*.svs', recursive=True):
            break
    else:
        subprocess.run(['ascli', 'faspex5', 'packages', 'receive', '-h'])
        raise SystemExit("Aucune forme de téléchargement Aspera n'a abouti : me renvoyer les 40 dernières lignes.")
    journal(f"paquet reçu en {(time.time() - t0) / 60:.0f} min")
chemins = {os.path.basename(c)[:-4]: c for c in glob.glob(f'{LAMES}/**/*.svs', recursive=True)}
journal(f"{len(chemins)} fichiers SVS sur le disque")

# ----------------------------------------------------------------------------- modèles
extracteur = produit.ExtracteurHOptimus0('cuda', lot=128, travailleurs=8)
reseau = extracteur._charger()
if torch.cuda.device_count() > 1:
    extracteur._reseau = torch.nn.DataParallel(reseau)
depot_abmil = produit.DEPOT_ABMIL
modele_produit = produit.VerdictLame(hf_hub_download(depot_abmil, produit.FICHIER_ABMIL), appareil='cpu')
plis = []
for pli in range(5):
    etat_pli = torch.load(hf_hub_download(depot_abmil, f'plis/fold{pli}.pt'), map_location='cpu', weights_only=False)
    reseau_pli = produit.ABMIL(produit.DIMENSION_ENCODEUR)
    reseau_pli.load_state_dict(etat_pli)
    plis.append(reseau_pli.eval())
journal(f"H-optimus-0 sur {torch.cuda.device_count()} GPU, ABMIL du produit et 5 plis chargés")

# ----------------------------------------------------------------------------- boucle
planificateur = CommitScheduler(repo_id=DEPOT_RESULTATS, repo_type='dataset', folder_path=TRAVAIL,
                                every=5, private=True, token=JETON_HF)
for numero, lame in enumerate(a_faire):
    if (time.time() - DEBUT) / 3600 > MAX_HEURES:
        journal(f"garde-fou {MAX_HEURES} h : arrêt propre, relancer une session pour finir")
        break
    if lame not in chemins:
        journal(f"{lame} : fichier absent du paquet")
        continue
    try:
        os.makedirs(f'{TRAVAIL}/representations', exist_ok=True)
        os.makedirs(f'{TRAVAIL}/verdicts', exist_ok=True)
        _, resultat = extracteur.extraire(chemins[lame], f'{TRAVAIL}/representations/{lame}.pt')
        features = resultat['features'].float()
        verdict = modele_produit.predire(features.numpy(), empreinte=resultat['config_hash'])
        with torch.no_grad():
            probas_plis = [float(torch.sigmoid(r(features)).item()) for r in plis]
        cible = int(etiquettes.loc[etiquettes['lame'] == lame, 'target'].iloc[0])
        ligne = {'lame': lame, 'cible': cible, 'probabilite_produit': verdict['probabilite'],
                 'probabilite_plis': probas_plis, 'tuiles': verdict['tuiles'], 'mpp': resultat['mpp'],
                 'niveau_lu': resultat['niveau_lu'], 'cote_lu_px': resultat['cote_lu_px'],
                 'secondes': resultat['secondes'], 'config_hash': resultat['config_hash']}
        with open(f'{TRAVAIL}/verdicts/{lame}.json', 'w', encoding='utf-8') as flux:
            json.dump(ligne, flux)
        journal(f"[{numero + 1}/{len(a_faire)}] {lame} cible {cible} : p = {verdict['probabilite']:.4f}, "
                f"{verdict['tuiles']} tuiles en {resultat['secondes']:.0f} s")
    except Exception as erreur:
        journal(f"ECHEC {lame} : {type(erreur).__name__}: {erreur}")
    finally:
        if lame in chemins and os.path.exists(chemins[lame]):
            os.remove(chemins[lame])
planificateur.trigger().result()
planificateur.stop()

# ----------------------------------------------------------------------------- métriques
lignes = []
for fichier in api.list_repo_files(DEPOT_RESULTATS, repo_type='dataset'):
    if fichier.startswith('verdicts/') and fichier.endswith('.json'):
        with open(hf_hub_download(DEPOT_RESULTATS, fichier, repo_type='dataset'), encoding='utf-8') as flux:
            lignes.append(json.load(flux))
tableau = pd.DataFrame(lignes)
tableau['probabilite_moyenne_plis'] = tableau['probabilite_plis'].apply(np.mean)
tableau.drop(columns=['probabilite_plis']).to_csv('/kaggle/working/probabilites_sln_breast.csv', index=False)
y = tableau['cible'].to_numpy()


def bootstrap(probas, tirages=2000, graine=0):
    alea = np.random.default_rng(graine)
    valeurs = []
    for _ in range(tirages):
        i = alea.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            valeurs.append(roc_auc_score(y[i], probas[i]))
    return [round(float(np.percentile(valeurs, 2.5)), 4), round(float(np.percentile(valeurs, 97.5)), 4)]


bilan = {'lames_evaluees': int(len(tableau)), 'positives': int(y.sum()), 'jeu': 'SLN-Breast (TCIA), sans réentraînement'}
if 0 < y.sum() < len(y):
    for nom in ('probabilite_produit', 'probabilite_moyenne_plis'):
        p = tableau[nom].to_numpy()
        bilan[nom] = {'auc': round(float(roc_auc_score(y, p)), 4), 'ic95_bootstrap_par_lame': bootstrap(p),
                      'sensibilite@0.5': round(float((p[y == 1] >= 0.5).mean()), 4),
                      'specificite@0.5': round(float((p[y == 0] < 0.5).mean()), 4)}
bilan['secondes_par_lame_mediane'] = float(tableau['secondes'].median())
bilan['tuiles_par_lame_mediane'] = float(tableau['tuiles'].median())
print(json.dumps(bilan, indent=1, ensure_ascii=False))
with open('/kaggle/working/resultats_sln_breast.json', 'w', encoding='utf-8') as flux:
    json.dump(bilan, flux, indent=1, ensure_ascii=False)
journal('terminé' if len(tableau) == len(etiquettes) else f"partiel : {len(tableau)}/{len(etiquettes)} lames, relancer")
