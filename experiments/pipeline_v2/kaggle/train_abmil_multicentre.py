"""ABMIL multicentre avec tête par tuile : CAMELYON16 + CAMELYON17, évalué sur CAMELYON16 test et SLN-Breast.

Réponse aux trois erreurs vues sur les planches SLN-Breast (15 oct. 2026) :
1. Métastase manquée, attention dispersée (poids max 0,02) : une TÊTE PAR TUILE apprend, sur les contours tracés par
   les pathologistes de CAMELYON16 (111 lames) et CAMELYON17 (50 lames), ce qu'est une tuile tumorale. Chaque tuile
   reçoit une probabilité : on classe TOUS les foyers suspects, pas seulement le premier. Deux scores de lame en plus
   de l'ABMIL sont mesurés : la tuile la plus probable, et la moyenne des 5 plus probables.
2. Fausse alerte sur un amas de grandes cellules pâles : chaque tuile d'une lame négative (318 lames de 5 centres en
   plus) est une tuile NÉGATIVE pour la tête par tuile. Les amas d'histiocytes de sinus des lames saines deviennent
   des exemples à ne pas signaler, au lieu d'être noyés dans un sac.
3. Incertitude : Monte Carlo dropout (20 passes par réseau, 5 réseaux) donne une moyenne et un écart-type par lame.
   On mesure si les erreurs sont plus incertaines que les bonnes réponses, condition pour afficher « à relire ».
Les tuiles floues (variance du laplacien, champ `nettete`) ne sont mesurées que sur CAMELYON17 : leur filtrage sera
évalué quand SLN-Breast aura aussi ce champ.

Protocole : 5 plis groupés par patient (une lame CAMELYON16 = un groupe, un patient CAMELYON17 = un groupe), stratifiés.
Entraînement : CAMELYON16 train (270) + CAMELYON17 étiquetées sauf cellules tumorales isolées (464). Les 36 lames ITC
sont rapportées à part (pN0(i+), sans conséquence thérapeutique, étiquette ambiguë pour un détecteur). Test : les 129
lames de test de CAMELYON16 (jamais vues) et les 130 de SLN-Breast (autre pays, autre scanner). Référence à battre,
mesurée le 14 oct. 2026 sur ces mêmes lames : ensemble ABMIL CAMELYON16 seul, AUC 0,9949 et 0,9566 ; à 0,5 sur SLN,
33/36 positives et 7/94 fausses alertes.

À lancer sur Kaggle APRÈS extract_hoptimus0_camelyon17.py : GPU T4, Internet ON, secrets HF_TOKEN et GITHUB_TOKEN.
Sortie : dépôt modèle privé hakim78/pathos-abmil-multicentre (plis, enveloppe au format du produit, métriques,
probabilités par lame) et /kaggle/working.
"""
import subprocess
import sys

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.25', 'boto3', 'scikit-learn'],
               check=True)

import base64     # noqa: E402
import collections  # noqa: E402
import glob       # noqa: E402
import importlib.util  # noqa: E402
import io         # noqa: E402
import json       # noqa: E402
import os         # noqa: E402
import random     # noqa: E402
import re         # noqa: E402
import time       # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

import boto3      # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests   # noqa: E402
import torch      # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from botocore import UNSIGNED  # noqa: E402
from botocore.config import Config  # noqa: E402
from huggingface_hub import HfApi, login, snapshot_download  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

DEPOT_GITHUB = os.environ.get('DEPOT_GITHUB', 'Hakim78/histopathologic-cancer-detection')
BRANCHE = os.environ.get('BRANCHE_GITHUB', 'feat/frozen-extempo')
DEPOT_C16, DEPOT_C17, DEPOT_SLN = ('hakim78/camelyon16-hoptimus0-112um', 'hakim78/camelyon17-hoptimus0-112um',
                                   'hakim78/sln-breast-hoptimus0')
DEPOT_MODELE = 'hakim78/pathos-abmil-multicentre'
SEED, N_SPLITS = 42, 5
HIDDEN_DIM, DROPOUT, LR, WEIGHT_DECAY = 256, 0.25, 1e-4, 1e-5
EPOCHS, PATIENCE, MAX_PATCHES_TRAIN = 40, 8, 10000
POIDS_TUILES = 0.5            # part de la perte par tuile dans la perte totale
TUILES_PAR_SAC = 512          # tuiles étiquetées tirées par sac pour la perte par tuile
PASSES_MC = 20
REFERENCE = {'camelyon16_test': 0.9949, 'sln_breast': 0.9566, 'sln_sens@0.5': '33/36', 'sln_fp@0.5': '7/94'}
OUT, DATA = '/kaggle/working', '/kaggle/tmp/donnees'
os.makedirs(f'{OUT}/plis', exist_ok=True)
DEBUT = time.time()


def journal(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def graine(valeur):
    random.seed(valeur)
    np.random.seed(valeur)
    torch.manual_seed(valeur)
    torch.cuda.manual_seed_all(valeur)


def secret(nom):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(nom)
    except Exception:
        return os.environ.get(nom)


JETON_HF, JETON_GITHUB = secret('HF_TOKEN'), secret('GITHUB_TOKEN')
assert JETON_HF, "HF_TOKEN introuvable."
login(token=JETON_HF, add_to_git_credential=False)
api = HfApi()
appareil = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
graine(SEED)

# ----------------------------------------------------------------------------- réseau : celui du produit
entetes = {'Accept': 'application/vnd.github+json'}
if JETON_GITHUB:
    entetes['Authorization'] = f'Bearer {JETON_GITHUB}'
reponse = requests.get(f'https://api.github.com/repos/{DEPOT_GITHUB}/contents/pathos/lame_entiere.py',
                       headers=entetes, params={'ref': BRANCHE}, timeout=30)
assert reponse.ok, f"GitHub {reponse.status_code}"
os.makedirs('/kaggle/tmp/produit', exist_ok=True)
with open('/kaggle/tmp/produit/lame_entiere.py', 'wb') as flux:
    flux.write(base64.b64decode(reponse.json()['content']))
specification = importlib.util.spec_from_file_location('lame_entiere', '/kaggle/tmp/produit/lame_entiere.py')
produit = importlib.util.module_from_spec(specification)
specification.loader.exec_module(produit)
assert 'tete_tuiles' in produit.ABMIL.__init__.__code__.co_varnames, "Module du produit trop ancien : pousser la branche."

# ----------------------------------------------------------------------------- représentations
for depot, motifs in ((DEPOT_C16, ['features/*.pt']), (DEPOT_C17, ['features/*.pt']), (DEPOT_SLN, ['representations/*.pt'])):
    journal(f"téléchargement {depot}")
    snapshot_download(depot, repo_type='dataset', local_dir=f"{DATA}/{depot.split('/')[1]}", allow_patterns=motifs)
chemins = {}
for fichier in glob.glob(f'{DATA}/*/*/*.pt'):
    chemins[os.path.basename(fichier)[:-3]] = fichier

# ----------------------------------------------------------------------------- étiquettes de lame
s3 = boto3.client('s3', region_name='eu-west-1', config=Config(signature_version=UNSIGNED))
lire_s3 = lambda cle: s3.get_object(Bucket='camelyon-dataset', Key=cle)['Body'].read().decode()  # noqa: E731
ref16 = pd.read_csv(io.StringIO(lire_s3('CAMELYON16/evaluation/reference.csv')))
etiquette, groupe, origine = {}, {}, {}
for _, r in ref16.iterrows():
    lame = r['image'].replace('.tif', '')
    etiquette[lame], groupe[lame] = int(r['type'] == 'tumor'), lame
    origine[lame] = 'c16_test' if lame.startswith('test_') else 'c16_train'
itc = []
for r in pd.read_csv(io.StringIO(lire_s3('CAMELYON17/stages.csv'))).itertuples():
    if not r.patient.endswith('.tif'):
        continue
    lame = r.patient[:-4]
    if r.stage == 'itc':
        itc.append(lame)
        continue
    etiquette[lame], groupe[lame], origine[lame] = int(r.stage in ('micro', 'macro')), lame[:11], 'c17'
sln = pd.read_csv(io.StringIO(requests.get('https://www.cancerimagingarchive.net/wp-content/uploads/target.csv', timeout=60).text))
for r in sln.itertuples():
    lame = r.slide[:-4]
    etiquette[lame], groupe[lame], origine[lame] = int(r.target), lame, 'sln'

entrainement = sorted(l for l in etiquette if origine[l] in ('c16_train', 'c17') and l in chemins)
test16 = sorted(l for l in etiquette if origine[l] == 'c16_test' and l in chemins)
test_sln = sorted(l for l in etiquette if origine[l] == 'sln' and l in chemins)
itc = sorted(l for l in itc if l in chemins)
journal(f"entraînement {len(entrainement)} lames ({sum(origine[l] == 'c17' for l in entrainement)} de CAMELYON17), "
        f"test CAMELYON16 {len(test16)}, SLN-Breast {len(test_sln)}, ITC {len(itc)}")


def classes(lames, titre):
    """Lames par origine et par classe : affiché à chaque étape, pour qu'aucun effectif ne change en silence."""
    compte = collections.Counter((origine[l], etiquette[l]) for l in lames)
    detail = ', '.join(f"{o} : {compte.get((o, 1), 0)} positives / {compte.get((o, 0), 0)} négatives"
                       for o in ('c16_train', 'c17', 'c16_test', 'sln') if compte.get((o, 0)) or compte.get((o, 1)))
    journal(f"{titre} : {len(lames)} lames ({detail})")


stades17 = collections.Counter(r.stage for r in pd.read_csv(io.StringIO(lire_s3('CAMELYON17/stages.csv'))).itertuples()
                               if r.patient.endswith('.tif') and r.patient[:-4] in chemins)
journal(f"CAMELYON17 extraites, par stade : {dict(stades17)} (ITC exclues de l'entraînement)")
classes(entrainement, 'entraînement')
classes(test16, 'test CAMELYON16')
classes(test_sln, 'test SLN-Breast')
# Seuil fixé par Hakim : 400 lames CAMELYON17 hors ITC. Ne pas le changer sans son accord (16 oct. 2026) ; s'il n'est
# pas atteint, le script s'arrête et affiche les effectifs ci-dessus pour qu'il décide.
MIN_LAMES_C17 = int(os.environ.get('MIN_LAMES_C17', '400'))
n_c17 = sum(origine[l] == 'c17' for l in entrainement)
assert n_c17 >= MIN_LAMES_C17, (f"{n_c17} lames CAMELYON17 hors ITC, seuil {MIN_LAMES_C17} : poursuivre l'extraction, "
                                "ou décider explicitement d'un autre seuil (variable MIN_LAMES_C17).")

# ----------------------------------------------------------------------------- étiquettes de tuile
def polygones(texte):
    """(tumeur, exclusion) : listes de Path, groupes _0/_1/Tumor = tumeur, _2/Exclusion = exclusion."""
    tumeur, exclusion = [], []
    for annotation in ET.fromstring(texte).iter('Annotation'):
        points = [(float(c.get('X')), float(c.get('Y'))) for c in annotation.iter('Coordinate')]
        if len(points) < 3:
            continue
        (exclusion if annotation.get('PartOfGroup') in ('_2', 'Exclusion') else tumeur).append(Path(points))
    return tumeur, exclusion


annotations = {}
for prefixe in ('CAMELYON16/annotations/', 'CAMELYON17/annotations/'):
    for objet in s3.list_objects_v2(Bucket='camelyon-dataset', Prefix=prefixe, MaxKeys=1000).get('Contents', []):
        lame = os.path.basename(objet['Key'])[:-4]
        if lame in entrainement:                     # jamais les annotations des lames de test
            annotations[lame] = polygones(lire_s3(objet['Key']))
journal(f"{len(annotations)} lames d'entraînement annotées au contour")


class Sacs:
    """Représentations en mémoire (float16) et étiquette de chaque tuile : 1, 0, ou -1 (inconnue)."""

    def __init__(self):
        self.cache = {}

    def get(self, lame):
        if lame not in self.cache:
            contenu = torch.load(chemins[lame], map_location='cpu', weights_only=False)
            features = contenu['features'].half()
            n = len(features)
            tuiles = torch.full((n,), -1, dtype=torch.int8)
            if etiquette.get(lame) == 0:
                tuiles[:] = 0                                  # lame négative : aucune tuile tumorale
            elif lame in annotations:
                coords = contenu['coords'].numpy().astype(np.float64)
                centres = coords + contenu['patch_px_niveau0'] / 2
                tumeur, exclusion = annotations[lame]
                dedans = np.zeros(n, bool)
                for p in tumeur:
                    dedans |= p.contains_points(centres)
                for p in exclusion:
                    dedans &= ~p.contains_points(centres)
                tuiles[:] = torch.from_numpy(dedans.astype(np.int8))
            self.cache[lame] = (features, tuiles)
        return self.cache[lame]


sacs = Sacs()


# ----------------------------------------------------------------------------- entraînement
def scores(reseau, lame, passes=0):
    """Scores de lame : ABMIL, tuile max, moyenne des 5 meilleures tuiles ; avec MC dropout si passes > 0."""
    features = sacs.get(lame)[0].to(appareil).float()
    reseau.train(passes > 0)
    sorties = []
    with torch.no_grad():
        for _ in range(max(1, passes)):
            logit, _, tuiles = reseau(features, retourner_tuiles=True)
            p_tuiles = torch.sigmoid(tuiles)
            haut = torch.topk(p_tuiles, min(5, len(p_tuiles))).values
            sorties.append((torch.sigmoid(logit).item(), p_tuiles.max().item(), haut.mean().item()))
    reseau.eval()
    sorties = np.array(sorties)
    return sorties.mean(0), sorties[:, 0].std()


def entrainer(lames_train, lames_val, graine_pli):
    graine(graine_pli)
    reseau = produit.ABMIL(produit.DIMENSION_ENCODEUR, HIDDEN_DIM, 1, DROPOUT, tete_tuiles=True).to(appareil)
    n_pos = sum(etiquette[l] for l in lames_train)
    critere = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(lames_train) - n_pos) / max(n_pos, 1)], device=appareil))
    optimiseur = torch.optim.AdamW(reseau.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    planning = torch.optim.lr_scheduler.CosineAnnealingLR(optimiseur, T_max=EPOCHS)
    meilleur, patience = {'auc': -1.0, 'etat': None, 'epoque': -1}, 0
    for epoque in range(1, EPOCHS + 1):
        reseau.train()
        for lame in random.sample(lames_train, len(lames_train)):
            features, tuiles = sacs.get(lame)
            if len(features) > MAX_PATCHES_TRAIN:
                choix = torch.randperm(len(features))[:MAX_PATCHES_TRAIN]
                features, tuiles = features[choix], tuiles[choix]
            features = features.to(appareil).float()
            logit, _, logits_tuiles = reseau(features, retourner_tuiles=True)
            perte = critere(logit.view(1), torch.tensor([float(etiquette[lame])], device=appareil))
            connues = (tuiles >= 0).nonzero().squeeze(1)
            if len(connues):
                positives = connues[tuiles[connues] == 1]
                negatives = connues[tuiles[connues] == 0]
                tirage = torch.cat([positives[torch.randperm(len(positives))[:TUILES_PAR_SAC // 2]],
                                    negatives[torch.randperm(len(negatives))[:TUILES_PAR_SAC // 2 if len(positives) else TUILES_PAR_SAC]]])
                cibles = tuiles[tirage].float().to(appareil)
                perte = perte + POIDS_TUILES * F.binary_cross_entropy_with_logits(logits_tuiles[tirage.to(appareil)], cibles)
            optimiseur.zero_grad()
            perte.backward()
            torch.nn.utils.clip_grad_norm_(reseau.parameters(), 1.0)
            optimiseur.step()
        planning.step()
        p_val = [scores(reseau, l)[0][0] for l in lames_val]
        auc = roc_auc_score([etiquette[l] for l in lames_val], p_val)
        if auc > meilleur['auc'] + 1e-6:
            meilleur = {'auc': auc, 'epoque': epoque, 'etat': {k: v.detach().cpu().clone() for k, v in reseau.state_dict().items()}}
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    reseau.load_state_dict(meilleur['etat'])
    return reseau.eval(), meilleur


y_entrainement = [etiquette[l] for l in entrainement]
plis = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
reseaux, lignes = [], []
for pli, (i_tr, i_va) in enumerate(plis.split(entrainement, y_entrainement, [groupe[l] for l in entrainement])):
    t0 = time.time()
    classes([entrainement[i] for i in i_tr], f'pli {pli}, apprentissage')
    classes([entrainement[i] for i in i_va], f'pli {pli}, validation')
    reseau, meilleur = entrainer([entrainement[i] for i in i_tr], [entrainement[i] for i in i_va], SEED + pli)
    torch.save(meilleur['etat'], f'{OUT}/plis/fold{pli}.pt')
    reseaux.append(reseau)
    p16 = [scores(reseau, l)[0][0] for l in test16]
    psl = [scores(reseau, l)[0][0] for l in test_sln]
    lignes.append({'pli': pli, 'epoque': meilleur['epoque'], 'auc_validation': round(meilleur['auc'], 4),
                   'auc_c16_test': round(roc_auc_score([etiquette[l] for l in test16], p16), 4),
                   'auc_sln': round(roc_auc_score([etiquette[l] for l in test_sln], psl), 4),
                   'minutes': round((time.time() - t0) / 60, 1)})
    journal(f"pli {pli} : {lignes[-1]}")


# ----------------------------------------------------------------------------- évaluation de l'ensemble
def evaluer(lames, nom):
    y = np.array([etiquette[l] for l in lames])
    sorties = {l: [scores(r, l, PASSES_MC) for r in reseaux] for l in lames}
    abmil = np.array([np.mean([s[0][0] for s in sorties[l]]) for l in lames])
    tuile_max = np.array([np.mean([s[0][1] for s in sorties[l]]) for l in lames])
    top5 = np.array([np.mean([s[0][2] for s in sorties[l]]) for l in lames])
    ecart = np.array([np.mean([s[1] for s in sorties[l]]) for l in lames])

    def ic(p, tirages=2000):
        alea, valeurs = np.random.default_rng(0), []
        for _ in range(tirages):
            i = alea.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(i):
                valeurs.append(roc_auc_score(y[i], p[i]))
        return [round(float(v), 4) for v in np.percentile(valeurs, [2.5, 97.5])]

    erreurs = (abmil >= 0.5) != (y == 1)
    bilan = {'lames': int(len(y)), 'positives': int(y.sum())}
    for cle, p in (('abmil_mc', abmil), ('tuile_max', tuile_max), ('top5_tuiles', top5)):
        bilan[cle] = {'auc': round(float(roc_auc_score(y, p)), 4), 'ic95': ic(p),
                      'positives_trouvees@0.5': f"{int((p[y == 1] >= 0.5).sum())}/{int(y.sum())}",
                      'fausses_alertes@0.5': f"{int((p[y == 0] >= 0.5).sum())}/{int((y == 0).sum())}"}
    bilan['incertitude'] = {'ecart_type_median_erreurs': round(float(np.median(ecart[erreurs])), 4) if erreurs.any() else None,
                            'ecart_type_median_justes': round(float(np.median(ecart[~erreurs])), 4),
                            'auc_ecart_type_vs_erreur': round(float(roc_auc_score(erreurs, ecart)), 4) if 0 < erreurs.sum() < len(y) else None}
    pd.DataFrame({'lame': lames, 'cible': y, 'abmil_mc': abmil, 'tuile_max': tuile_max, 'top5_tuiles': top5,
                  'ecart_type_mc': ecart}).to_csv(f'{OUT}/probabilites_{nom}.csv', index=False)
    return bilan


bilan = {'reference_a_battre': REFERENCE, 'plis': lignes, 'camelyon16_test': evaluer(test16, 'camelyon16_test'),
         'sln_breast': evaluer(test_sln, 'sln_breast'),
         'protocole': {'entrainement': len(entrainement), 'annotees': len(annotations), 'poids_tuiles': POIDS_TUILES,
                       'passes_mc': PASSES_MC, 'itc_exclues': len(itc), 'graine': SEED}}
if itc:
    p_itc = [np.mean([scores(r, l)[0][0] for r in reseaux]) for l in itc]
    bilan['itc_camelyon17'] = {'lames': len(itc), 'signalees@0.5': int(sum(p >= 0.5 for p in p_itc))}
print(json.dumps(bilan, indent=1, ensure_ascii=False))
with open(f'{OUT}/metrics_multicentre.json', 'w', encoding='utf-8') as flux:
    json.dump(bilan, flux, indent=1, ensure_ascii=False)

# ----------------------------------------------------------------------------- enveloppe au format du produit
empreinte = torch.load(chemins[test16[0]], map_location='cpu', weights_only=False)['config_hash']
torch.save({'state_dict': torch.load(f'{OUT}/plis/fold0.pt'), 'config': {
    'embed_dim': produit.DIMENSION_ENCODEUR, 'hidden_dim': HIDDEN_DIM, 'dropout': DROPOUT, 'n_classes': 1,
    'model': 'ABMIL_gated+instance', 'instance_head': True, 'encoder': produit.DEPOT_ENCODEUR, 'patch_um': 112.0,
    'extraction_config_hash': [empreinte], 'fold': 0, 'jeux': 'CAMELYON16 train + CAMELYON17 sans ITC'},
    'cv_test_auc_mean': float(np.mean([l['auc_c16_test'] for l in lignes])),
    'cv_test_auc_std': float(np.std([l['auc_c16_test'] for l in lignes], ddof=1)),
    'fold0_test_auc': lignes[0]['auc_c16_test'], 'seed': SEED}, f'{OUT}/abmil_multicentre.pt')
api.create_repo(DEPOT_MODELE, repo_type='model', private=True, exist_ok=True)
api.upload_folder(folder_path=OUT, repo_id=DEPOT_MODELE, repo_type='model',
                  allow_patterns=['plis/*', '*.pt', '*.json', '*.csv'], commit_message='ABMIL multicentre')
journal(f"terminé en {(time.time() - DEBUT) / 60:.0f} min ; modèle sur {DEPOT_MODELE}")
