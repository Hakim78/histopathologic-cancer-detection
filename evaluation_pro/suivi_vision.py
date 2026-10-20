"""Import historique des modèles de vision dans MLflow : expérience « vision-pathos ».

Les modèles de vision ont été entraînés sur Kaggle avant que MLflow existe dans le projet. Ce script
ne réentraîne rien et ne régénère aucune figure : il lit les fichiers de résultats déjà produits et
les range dans la même base que le copilote (experiments/copilote_llm/prototype/mlflow/), comme une
équipe qui reprend son historique dans son outil de suivi.

  - un run par modèle, avec ses paramètres, ses métriques lues dans les fichiers sources (une
    étiquette « source.* » par groupe de métriques) et quelques figures existantes ;
  - pour les ABMIL, un run parent et un run enfant par pli ;
  - le Model Registry : « cnn-patch-convnext » (alias champion) et « abmil-lame-entiere »
    (H-optimus-0 112 µm, alias candidat-produit ; UNI pour la recherche uniquement, sans alias).

  py -3.12 evaluation_pro/suivi_vision.py

Idempotent : chaque run et chaque version porte une étiquette import_id. Relancé, le script saute
ce qui existe déjà ; un run resté incomplet (sans import_complet = oui) est mis à la corbeille et
refait.
"""
import csv
import hashlib
import importlib.util
import json
import os
import re
import statistics
import sys
import warnings
from pathlib import Path

os.environ.setdefault('MLFLOW_DISABLE_TELEMETRY', 'true')
os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')

ICI = Path(__file__).resolve().parent                      # evaluation_pro/
RACINE = ICI.parent
sys.path.insert(0, str(RACINE / 'experiments' / 'copilote_llm' / 'prototype'))
import suivi  # noqa: E402  (même base, même dossier d'artefacts que le copilote)

EXPERIENCE = 'vision-pathos'
ARTEFACTS = suivi.ARTEFACTS / EXPERIENCE
RESULTATS = ICI / 'results'
FIGURES_V2 = RACINE / 'figures_v2'
SPLITS = RACINE / 'kaggle_v2' / 'evaluation_pro' / 'splits'
NOTEBOOK_V2 = ICI / 'cancer-eval-pro.ipynb'                 # entraînement et évaluation du modèle v2
NOTEBOOK_V1 = RACINE / 'notebooks' / 'notebook_complet_8step.ipynb'
SCRIPT_UNI = ICI / 'wsi_step2_cv.py'
DOSSIER_UNI = ICI / 'wsi_step2_cv'
SCRIPT_HOPTIMUS = RACINE / 'experiments' / 'pipeline_v2' / 'kaggle' / 'train_abmil_hoptimus0_cv.py'
RESULTATS_B = RACINE / 'experiments' / 'pipeline_v2' / 'kaggle' / 'RESULTATS_B.md'
RAPPORT_A = RACINE / 'experiments' / 'frozen_2026-09-16' / 'REPORT.md'   # taille physique des patches UNI

# Licences relevées sur les fiches Hugging Face le 7 octobre 2026 (champ license).
LICENCE_CONVNEXT = 'Apache-2.0'          # timm/convnext_tiny.in12k_ft_in1k
LICENCE_HOPTIMUS = 'Apache-2.0'          # bioptimus/H-optimus-0
LICENCE_UNI = 'CC-BY-NC-ND-4.0'          # MahmoodLab/UNI

MODELE_CNN = 'cnn-patch-convnext'
MODELE_ABMIL = 'abmil-lame-entiere'
DEPOT_CNN = 'hakim78/Cancer_pathos'
POIDS_CNN_HF = 'models/final_model_v2_locked.pth'

mlflow = None                            # module MLflow configuré par main()
client = None
cree, saute, absents = [], [], []        # bilan affiché à la fin


# ----------------------------------------------------------------------------- utilitaires
def relatif(chemin):
    chemin = Path(chemin)
    return chemin.relative_to(RACINE).as_posix() if chemin.is_relative_to(RACINE) else str(chemin)


def lire_json(chemin):
    with open(chemin, encoding='utf-8') as flux:
        return json.load(flux)


def lire_csv(chemin):
    with open(chemin, encoding='utf-8', newline='') as flux:
        return list(csv.DictReader(flux))


def sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, 'rb') as flux:
        for bloc in iter(lambda: flux.read(1 << 20), b''):
            h.update(bloc)
    return h.hexdigest()


def provenance(chemin):
    """Empreinte et dernier commit d'un fichier source local."""
    rel = relatif(chemin)
    return {'fichier': rel, 'empreinte': suivi.empreinte(chemin),
            'commit': suivi.git('log', '-1', '--format=%h %cs', '--', rel) or 'non suivi par git'}


def code_notebook(chemin):
    nb = lire_json(chemin)
    return '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')


def sorties_notebook(chemin):
    """Texte des sorties exécutées, cellule par cellule."""
    textes = []
    for cellule in lire_json(chemin)['cells']:
        morceaux = []
        for sortie in cellule.get('outputs', []):
            if 'text' in sortie:
                morceaux.append(''.join(sortie['text']))
            elif 'text/plain' in sortie.get('data', {}):
                morceaux.append(''.join(sortie['data']['text/plain']))
        textes.append(''.join(morceaux))
    return textes


def constantes(texte, noms):
    """Lit des affectations `NOM = valeur` en tête de ligne (réglages d'un script ou d'un notebook)."""
    trouve = {}
    for nom in noms:
        m = re.search(rf'^{nom}\s*=\s*([^\s#]+)', texte, flags=re.M)
        if m:
            trouve[nom] = m.group(1).strip("'\"")
    return trouve


def convention_ecart_type(valeurs, ecart_du_fichier):
    """Dit si l'écart-type d'un fichier a été calculé avec ddof = 1 ou ddof = 0."""
    if abs(statistics.stdev(valeurs) - ecart_du_fichier) < 1e-6:
        return 'ddof=1'
    if abs(statistics.pstdev(valeurs) - ecart_du_fichier) < 1e-6:
        return 'ddof=0'
    return 'inconnue'


def telecharger_hf(depot, fichier):
    """Fichier d'un dépôt Hugging Face (cache local), avec la révision lue dans le chemin du cache."""
    from huggingface_hub import hf_hub_download
    chemin = Path(hf_hub_download(depot, fichier))
    revision = chemin.parts[chemin.parts.index('snapshots') + 1] if 'snapshots' in chemin.parts else 'inconnue'
    return chemin, revision


def figure(chemin, dossier='figures'):
    """Journalise une figure existante si elle est présente ; ne la régénère jamais."""
    if Path(chemin).exists():
        mlflow.log_artifact(str(chemin), dossier)
    else:
        absents.append(f'figure absente : {relatif(chemin)}')


def sources(*chemins):
    """Copie les fichiers sources (petits JSON/CSV) dans le run, pour relire le chiffre d'origine."""
    for chemin in chemins:
        mlflow.log_artifact(str(chemin), 'sources')


# ----------------------------------------------------------------------------- idempotence
def run_existant(experience_id, import_id):
    trouves = client.search_runs([experience_id], filter_string=f"tags.import_id = '{import_id}'")
    for run in trouves:
        if run.data.tags.get('import_complet') == 'oui':
            return run
        client.delete_run(run.info.run_id)               # import interrompu : à la corbeille, on le refait
    return None


def importer_run(experience_id, import_id, nom, remplir, parent_id=None):
    """Crée le run s'il n'existe pas encore. Rend son identifiant."""
    existant = run_existant(experience_id, import_id)
    if existant:
        saute.append(f'{nom} ({existant.info.run_id})')
        return existant.info.run_id
    with mlflow.start_run(run_name=nom, parent_run_id=parent_id,
                          tags={'import_id': import_id, 'origine': 'import historique',
                                'importe_par': 'evaluation_pro/suivi_vision.py',
                                'commit_import': suivi.git('rev-parse', '--short', 'HEAD') or 'inconnu'}) as run:
        remplir()
        mlflow.set_tag('import_complet', 'oui')
    cree.append(f'{nom} ({run.info.run_id})')
    return run.info.run_id


def version_existante(nom, import_id):
    for version in client.search_model_versions(f"name='{nom}'"):
        if version.tags.get('import_id') == import_id:
            return version
    return None


def modele_enregistre(nom, description, etiquettes):
    from mlflow.exceptions import MlflowException
    try:
        client.get_registered_model(nom)
    except MlflowException:
        client.create_registered_model(nom, tags=etiquettes, description=description)


# ----------------------------------------------------------------------------- CNN patch v2
def decoupage():
    """Effectifs et proportion de cancer des trois sous-ensembles, lus dans les CSV du protocole v2."""
    tailles = {}
    for nom in ('train', 'val', 'test'):
        lignes = lire_csv(SPLITS / f'{nom}.csv')
        tailles[nom] = (len(lignes), sum(l['label'] == '1' for l in lignes) / len(lignes))
    return tailles


def remplir_cnn_v2():
    test = lire_json(RESULTATS / 'test_results.json')
    detail = lire_json(RESULTATS / 'test_metrics_v2.json')
    cv = lire_json(RESULTATS / 'cv_results.json')
    tta = lire_json(RESULTATS / 'tta_significance.json')
    expl = lire_json(RESULTATS / 'explainability_v2.json')
    courbes = lire_json(RESULTATS / 'final_hist_v2.json')
    code = code_notebook(NOTEBOOK_V2)
    reglages = constantes(code, ['SEED', 'IMG_SIZE', 'BATCH_SIZE', 'LR', 'WEIGHT_DECAY', 'N_FOLDS',
                                 'EPOCHS_CV', 'EPOCHS_FINAL', 'PATIENCE'])
    focale = re.search(r'alpha=([\d.]+), gamma=([\d.]+)', code)
    abandon = re.search(r'CancerClassifier\(pretrained=True, dropout=([\d.]+)\)', code)
    passes_tta = re.search(r"label='TTA x(\d+)'", code)
    pre_entraine = lire_json(RACINE / 'kaggle_v2' / '__huggingface_repos__.json')['repos'][0]['repoId']
    tailles = decoupage()
    total = sum(n for n, _ in tailles.values())
    parametres = {
        'architecture': 'ConvNeXt-Tiny + tête résiduelle (model.py)',
        'backbone_timm': re.search(r"model_name='([\w.]+)'", code).group(1),
        'encodeur_pre_entraine': pre_entraine,
        'licence_encodeur': LICENCE_CONVNEXT,
        'taille_patch_px': reglages['IMG_SIZE'],
        'jeu': 'PatchCamelyon (Kaggle histopathologic-cancer-detection)',
        'decoupage': '/'.join(str(round(100 * tailles[k][0] / total)) for k in ('train', 'val', 'test'))
                     + ' stratifié, test verrouillé',
        'n_train': tailles['train'][0], 'n_validation': tailles['val'][0], 'n_test': tailles['test'][0],
        'proportion_cancer_test': round(tailles['test'][1], 4),
        'batch': reglages['BATCH_SIZE'], 'lr': reglages['LR'], 'weight_decay': reglages['WEIGHT_DECAY'],
        'epoques_max_final': reglages['EPOCHS_FINAL'], 'epoques_max_cv': reglages['EPOCHS_CV'],
        'patience': reglages['PATIENCE'], 'plis_cv': reglages['N_FOLDS'], 'graine': reglages['SEED'],
        'optimiseur': 'AdamW' if 'optim.AdamW' in code else 'inconnu',
        'planificateur': 'CosineAnnealingLR' if 'CosineAnnealingLR' in code else 'inconnu',
        'perte': f'Focal Loss (alpha={focale.group(1)}, gamma={focale.group(2)})' if focale else 'inconnue',
        'dropout': abandon.group(1) if abandon else 'inconnu',
        'precision_mixte': 'GradScaler' in code,
        'tta_passes': passes_tta.group(1) if passes_tta else 'inconnu',
    }
    poids = trouver_poids_cnn(telecharger=False)
    if poids:
        import torch
        etat = torch.load(poids[0], map_location='cpu', weights_only=True)
        tampons = ('running_mean', 'running_var', 'num_batches_tracked')
        parametres['nombre_parametres'] = sum(t.numel() for k, t in etat.items() if not k.endswith(tampons))
    mlflow.log_params(parametres)

    tt, sp = test['test_tta'], test['test_plain']
    op = detail['operating_points']
    metriques = {
        'test/auc': tt['AUC'], 'test/exactitude': tt['Accuracy'], 'test/f1': tt['F1'], 'test/brier': tt['Brier'],
        'test/sensibilite': tt['Sensitivity'], 'test/specificite': tt['Specificity'],
        'test_sans_tta/auc': sp['AUC'], 'test_sans_tta/exactitude': sp['Accuracy'], 'test_sans_tta/brier': sp['Brier'],
        'validation/meilleure_auc': test['best_val_auc'],
        'test/auc_ic95_bas': detail['auc_ci95'][0], 'test/auc_ic95_haut': detail['auc_ci95'][1],
        'test/n_patches': detail['n'], 'test/n_cancer': detail['n_cancer'],
        'seuil_0.5/vrais_positifs': detail['at_0.5']['tp'], 'seuil_0.5/faux_positifs': detail['at_0.5']['fp'],
        'seuil_0.5/faux_negatifs': detail['at_0.5']['fn'], 'seuil_0.5/vrais_negatifs': detail['at_0.5']['tn'],
        'seuil_0.5/vpp': detail['at_0.5']['ppv'], 'seuil_0.5/vpn': detail['at_0.5']['npv'],
        'seuil_sens_99/seuil': op['sensibilite_99pct']['threshold'],
        'seuil_sens_99/sensibilite': op['sensibilite_99pct']['sensitivity'],
        'seuil_sens_99/specificite': op['sensibilite_99pct']['specificity'],
        'cv/auc_moyenne': cv['summary']['AUC'][0], 'cv/auc_ecart_type': cv['summary']['AUC'][1],
        'cv/exactitude_moyenne': cv['summary']['Accuracy'][0],
        'cv/sensibilite_moyenne': cv['summary']['Sensitivity'][0],
        'cv/specificite_moyenne': cv['summary']['Specificity'][0],
        'tta/gain_auc': tta['bootstrap_diff']['AUC']['delta'],
        'tta/gain_auc_ic95_bas': tta['bootstrap_diff']['AUC']['ci_low'],
        'tta/gain_auc_ic95_haut': tta['bootstrap_diff']['AUC']['ci_high'],
        'tta/delong_z': tta['delong_auc']['z'], 'tta/delong_p': tta['delong_auc']['p'],
        'gradcam/ratio_centre_cancer': expl['center_ratio']['cancer_mean'],
        'gradcam/ratio_centre_sain': expl['center_ratio']['noncancer_mean'],
        'contrefactuel/chute_mediane': expl['counterfactual']['median'],
        'mc_dropout/rapport_ecart_type': expl['mc_dropout']['ratio_error_over_correct'],
        'mc_dropout/erreurs_captees_10pct': expl['mc_dropout']['pct_errors_captured_at_10pct'],
        'mc_dropout/enrichissement': expl['mc_dropout']['enrichment_factor'],
        'faiss/precision_rang5': expl['faiss']['precision']['global']['p@5'],
    }
    mlflow.log_metrics(metriques)
    for i, pli in enumerate(cv['folds']):                 # une valeur par pli : l'interface en trace la courbe
        mlflow.log_metric('cv/auc_par_pli', pli['AUC'], step=i)
    for ligne in courbes:                                 # courbes d'apprentissage du modèle final
        mlflow.log_metrics({'entrainement/train_auc': ligne['train_auc'], 'entrainement/val_auc': ligne['val_auc'],
                            'entrainement/val_loss': ligne['val_loss']}, step=ligne['epoch'])

    auc_plis = [p['AUC'] for p in cv['folds']]
    mlflow.set_tags({
        'niveau': 'patch', 'famille': 'cnn', 'jeu_evalue': 'test verrouillé, ouvert une seule fois',
        'source.test': relatif(RESULTATS / 'test_results.json'),
        'source.test_detail': relatif(RESULTATS / 'test_metrics_v2.json'),
        'source.cv': relatif(RESULTATS / 'cv_results.json'),
        'source.tta': relatif(RESULTATS / 'tta_significance.json'),
        'source.explicabilite': relatif(RESULTATS / 'explainability_v2.json'),
        'source.courbes': relatif(RESULTATS / 'final_hist_v2.json'),
        'source.hyperparametres': relatif(NOTEBOOK_V2),
        'source.decoupage': relatif(SPLITS),
        'ecart_type_cv': convention_ecart_type(auc_plis, cv['summary']['AUC'][1]) + ' (valeur du fichier)',
        'avertissement.seuil_sens_99': ("seuil choisi sur le test verrouillé lui-même (make_figures_v2_npz.py, audit du "
                                        "5 octobre 2026) : point de fonctionnement optimiste, à ne pas citer comme performance"),
        'avertissement.decoupage': ("découpage par patch et non par lame : des patches d'une même lame sont dans "
                                    "l'entraînement et le test, l'AUC est optimiste et non comparable à Veeling 0,963"),
        'mlflow.note.content': (
            "Classifieur de patches 96 px, protocole v2. Métriques sur le test verrouillé (TTA x5), "
            "lues dans evaluation_pro/results/. À citer : l'AUC avec son IC 95 % bootstrap, en disant que le "
            "découpage est fait par patch. Le seuil « sens 99 » a été choisi sur le test : ne pas le citer. "
            "Le run v1 (validation) n'est pas comparable à celui-ci."),
    })
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        import pandas as pd
        for nom, contexte in (('train', 'entrainement'), ('val', 'validation'), ('test', 'test')):
            df = pd.read_csv(SPLITS / f'{nom}.csv')
            mlflow.log_input(mlflow.data.from_pandas(df, source=relatif(SPLITS / f'{nom}.csv'),
                                                     name=f'PCam v2 {nom}', targets='label'), context=contexte)
    sources(*(RESULTATS / f for f in ('test_results.json', 'test_metrics_v2.json', 'cv_results.json',
                                     'tta_significance.json', 'explainability_v2.json', 'final_hist_v2.json')))
    mlflow.log_dict({f: provenance(RESULTATS / f) for f in ('test_results.json', 'test_metrics_v2.json',
                     'cv_results.json', 'tta_significance.json', 'explainability_v2.json', 'final_hist_v2.json')},
                    'sources/provenance.json')
    for nom in ('12_auc_bootstrap_ci.png', '03_calibration_reliability.png', '04_confusion_matrix_test.png',
                '02_roc_cv_confidence.png', '09_learning_curves_final.png'):
        figure(FIGURES_V2 / nom)


# ----------------------------------------------------------------------------- CNN patch v1 (validation)
def lire_v1():
    """Chiffres du run v1, lus dans les sorties exécutées du notebook. None si la source manque."""
    if not NOTEBOOK_V1.exists():
        return None
    for texte in sorties_notebook(NOTEBOOK_V1):
        if 'METRIQUES FINALES' not in texte:
            continue
        motifs = {'auc_sans_tta': r'Standard AUC: ([\d.]+) ->', 'auc_tta': r'-> TTA AUC: ([\d.]+)',
                  'exactitude_tta': r'-> TTA Acc: ([\d.]+)', 'f1': r'F1-Score:\s+([\d.]+)',
                  'brier': r'Brier Score:\s+([\d.]+)', 'n': r'Predictions: ([\d,]+) samples',
                  'epoque': r'Best model: Epoch (\d+)'}
        lu = {k: re.search(m, texte) for k, m in motifs.items()}
        if all(lu.values()):
            return {k: float(v.group(1).replace(',', '')) for k, v in lu.items()}
    return None


def remplir_cnn_v1(v1):
    mlflow.log_params({'architecture': 'ConvNeXt-Tiny + tête résiduelle (model.py)',
                       'n_validation_v1': int(v1['n']), 'epoque_retenue': int(v1['epoque']),
                       'poids_v1': f'{DEPOT_CNN} models/best_model_epoch50_auc0.9980.pth (non enregistrés)'})
    mlflow.log_metrics({'validation/auc_tta': v1['auc_tta'], 'validation/auc_sans_tta': v1['auc_sans_tta'],
                        'validation/exactitude_tta': v1['exactitude_tta'], 'validation/f1': v1['f1'],
                        'validation/brier': v1['brier']})
    mlflow.set_tags({
        'niveau': 'patch', 'famille': 'cnn', 'jeu': 'validation, optimiste',
        'comparable': "non : cette validation a piloté l'arrêt précoce ; découpage v1, différent du protocole v2",
        'source.validation': relatif(NOTEBOOK_V1) + " (sorties de la cellule « ETAPE 7 »)",
        'mlflow.note.content': (
            "Run v1, gardé pour l'historique. AUC de validation, optimiste : ne jamais la présenter comme le "
            "résultat final. Le chiffre de référence est celui du run v2 sur le test verrouillé."),
    })
    mlflow.log_dict(provenance(NOTEBOOK_V1), 'sources/provenance.json')
    figure(RACINE / 'figures' / 'evaluation' / '02_roc_curve.png')


# ----------------------------------------------------------------------------- ABMIL
def reglages_abmil(script):
    texte = script.read_text(encoding='utf-8')
    lus = constantes(texte, ['SEED', 'N_SPLITS', 'EMBED_DIM', 'HIDDEN_DIM', 'DROPOUT', 'LR', 'WEIGHT_DECAY',
                             'EPOCHS', 'PATIENCE', 'MAX_PATCHES_TRAIN'])
    return {'graine': lus['SEED'], 'plis': lus['N_SPLITS'], 'dimension_representation': lus['EMBED_DIM'],
            'dimension_cachee': lus['HIDDEN_DIM'], 'dropout': lus['DROPOUT'], 'lr': lus['LR'],
            'weight_decay': lus['WEIGHT_DECAY'], 'epoques_max': lus['EPOCHS'], 'patience': lus['PATIENCE'],
            'patches_max_entrainement': lus['MAX_PATCHES_TRAIN'], 'optimiseur': 'AdamW',
            'planificateur': 'CosineAnnealingLR', 'perte': 'BCE avec pos_weight = négatifs / positifs'}


def lames_entrainement(script):
    """Nombre de lames d'entraînement contrôlé par le script quand metrics_cv.json ne le donne pas."""
    m = re.search(r'assert len\(train_all\) == (\d+)', script.read_text(encoding='utf-8'))
    return int(m.group(1)) if m else 'inconnu'


def resume_plis(plis, metriques_fichier, cle_moyenne, cle_ecart):
    """Moyennes et écarts-types (ddof = 1) recalculés depuis cv_results.csv, contrôlés contre metrics_cv.json."""
    auc = [float(p['test_auc']) for p in plis]
    assert abs(statistics.mean(auc) - metriques_fichier[cle_moyenne]) < 1e-4, 'moyenne CSV différente du JSON'
    resume = {'test/auc_moyenne': statistics.mean(auc), 'test/auc_ecart_type': statistics.stdev(auc),
              'test/auc_min': min(auc), 'test/auc_max': max(auc)}
    for colonne, cle in (('acc@0.5', 'seuil_0.5/exactitude'), ('sens@0.5', 'seuil_0.5/sensibilite'),
                         ('spec@0.5', 'seuil_0.5/specificite'), ('sens@J', 'youden/sensibilite'),
                         ('spec@J', 'youden/specificite')):
        valeurs = [float(p[colonne]) for p in plis]
        resume[f'{cle}_moyenne'] = statistics.mean(valeurs)
        resume[f'{cle}_ecart_type'] = statistics.stdev(valeurs)
    return resume, convention_ecart_type(auc, metriques_fichier[cle_ecart])


def importer_abmil(experience_id, cle, libelle, encodeur, licence, patch_um, script, fichiers, provenances,
                   figure_roc, etiquettes_en_plus):
    """Run parent (5 plis) puis un run enfant par pli. Rend {pli: run_id}."""
    metriques_fichier = lire_json(fichiers['metrics'])
    plis = lire_csv(fichiers['csv'])
    cle_ecart = 'test_auc_std'
    resume, convention = resume_plis(plis, metriques_fichier, 'test_auc_mean', cle_ecart)
    ecart_fichier = metriques_fichier[cle_ecart]

    def remplir_parent():
        mlflow.log_params({
            'architecture': 'ABMIL à attention gated (Ilse et al. 2018)', 'encodeur': encodeur,
            'licence_encodeur': licence, 'taille_patch_um': patch_um, 'jeu': 'CAMELYON16',
            'n_train': metriques_fichier.get('n_train') or lames_entrainement(script),
            'n_test': metriques_fichier['n_test'], 'lames_test_absentes': ','.join(metriques_fichier['missing_test']),
            'protocole': metriques_fichier['protocol'][:500], **reglages_abmil(script)})
        mlflow.log_metrics(resume)
        if 'difference_vs_uni_mean' in metriques_fichier:
            mlflow.log_metric('comparaison/ecart_vs_uni_moyen', metriques_fichier['difference_vs_uni_mean'])
        for p in plis:
            mlflow.log_metric('test/auc_par_pli', float(p['test_auc']), step=int(p['fold']))
        note_ecart = 'ddof=1, recalculé depuis cv_results.csv'
        if convention != 'ddof=1':
            note_ecart += (f' ; le metrics_cv.json publié donne {ecart_fichier:.4f}, calculé avec {convention}, '
                           'convention différente de celle du run UNI')
        mlflow.set_tags({'niveau': 'lame', 'famille': 'abmil', 'jeu_evalue': 'test officiel CAMELYON16',
                         'source.metriques': fichiers['etiquette_metrics'], 'source.plis': fichiers['etiquette_csv'],
                         'source.hyperparametres': relatif(script), 'ecart_type': note_ecart,
                         **etiquettes_en_plus})
        sources(fichiers['metrics'], fichiers['csv'])
        mlflow.log_dict(provenances, 'sources/provenance.json')
        figure(figure_roc)

    parent = importer_run(experience_id, f'{cle}/parent', f'abmil · {libelle} · 5 plis', remplir_parent)
    enfants = {}
    for p in plis:
        pli = int(p['fold'])

        def remplir_pli(p=p, pli=pli):
            mlflow.log_params({'pli': pli, 'encodeur': encodeur, 'taille_patch_um': patch_um})
            m = {'test/auc': float(p['test_auc']), 'validation/auc': float(p['val_auc']),
                 'entrainement/epoque_retenue': int(p['best_epoch']),
                 'seuil_0.5/exactitude': float(p['acc@0.5']), 'seuil_0.5/sensibilite': float(p['sens@0.5']),
                 'seuil_0.5/specificite': float(p['spec@0.5']), 'youden/seuil': float(p['youden_thr']),
                 'youden/sensibilite': float(p['sens@J']), 'youden/specificite': float(p['spec@J'])}
            if p.get('f1@0.5'):
                m['seuil_0.5/f1'] = float(p['f1@0.5'])
            if p.get('test_auc_ic95'):
                bas, haut = json.loads(p['test_auc_ic95'])
                m['test/auc_ic95_bas'], m['test/auc_ic95_haut'] = bas, haut
            if p.get('minutes'):
                m['entrainement/minutes'] = float(p['minutes'])
            mlflow.log_metrics(m)
            mlflow.set_tags({'niveau': 'lame', 'famille': 'abmil', 'source.metriques': fichiers['etiquette_csv']})

        enfants[pli] = importer_run(experience_id, f'{cle}/pli-{pli}', f'abmil · {libelle} · pli {pli}',
                                    remplir_pli, parent_id=parent)
    return enfants


def fichiers_hf(depot):
    metrics, revision = telecharger_hf(depot, 'metrics_cv.json')
    plis, _ = telecharger_hf(depot, 'cv_results.csv')
    roc, _ = telecharger_hf(depot, 'cv_roc.png')
    fichiers = {'metrics': metrics, 'csv': plis, 'etiquette_metrics': f'hf://{depot}@{revision[:8]}/metrics_cv.json',
                'etiquette_csv': f'hf://{depot}@{revision[:8]}/cv_results.csv'}
    provenances = {'depot': depot, 'revision': revision,
                   'metrics_cv.json': sha256(metrics)[:12], 'cv_results.csv': sha256(plis)[:12]}
    return fichiers, provenances, roc, revision


# ----------------------------------------------------------------------------- Model Registry
def trouver_poids_cnn(telecharger=True):
    """Poids du modèle v2 verrouillé : en local d'abord, sinon depuis Hugging Face."""
    for candidat in (RACINE / 'models' / 'final_model_v2_locked.pth',
                     RACINE / 'kaggle_v2' / 'evaluation_pro' / 'results' / 'final_model.pth'):
        if candidat.exists():
            return candidat, relatif(candidat)
    if not telecharger:
        return None
    chemin, revision = telecharger_hf(DEPOT_CNN, POIDS_CNN_HF)
    return chemin, f'hf://{DEPOT_CNN}@{revision[:8]}/{POIDS_CNN_HF}'


def sha_publie_cnn():
    """Empreinte LFS du fichier publié sur Hugging Face, pour vérifier que la copie locale est la même."""
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(DEPOT_CNN, files_metadata=True)
        for f in info.siblings:
            if f.rfilename == POIDS_CNN_HF and f.lfs:
                return f.lfs.sha256 if hasattr(f.lfs, 'sha256') else f.lfs['sha256']
    except Exception:
        pass
    return None


def enregistrer_cnn(run_id):
    import_id = 'cnn-v2-verrouille/poids'
    modele_enregistre(MODELE_CNN, "Classifieur de patches 96 px (PatchCamelyon), ConvNeXt-Tiny + tête résiduelle. "
                      "Sortie : un logit, la sigmoïde donne la probabilité de tissu métastatique.",
                      {'projet': 'Pathos Pro', 'niveau': 'patch', 'licence_encodeur': LICENCE_CONVNEXT})
    existante = version_existante(MODELE_CNN, import_id)
    if existante:                                   # l'alias est reposé : un import interrompu a pu le manquer
        client.set_registered_model_alias(MODELE_CNN, 'champion', existante.version)
        saute.append(f'{MODELE_CNN} version {existante.version}')
        return existante.version, 'déjà enregistrée'
    import numpy as np
    import torch
    from mlflow.models import infer_signature
    chemin, origine = trouver_poids_cnn()
    empreinte = sha256(chemin)
    publie = sha_publie_cnn()
    # model.py est chargé seul : la racine contient un datasets.py qui masquerait le paquet du même nom
    spec = importlib.util.spec_from_file_location('model', RACINE / 'model.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['model'] = module
    spec.loader.exec_module(module)
    reseau = module.CancerClassifier(model_name='convnext_tiny', pretrained=False, dropout=0.3)
    reseau.load_state_dict(torch.load(chemin, map_location='cpu', weights_only=True), strict=True)
    reseau.eval()
    exemple = np.zeros((1, 3, 96, 96), dtype=np.float32)
    with torch.no_grad():
        signature = infer_signature(exemple, reseau(torch.from_numpy(exemple)).numpy())
    with mlflow.start_run(run_id=run_id):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            info = mlflow.pytorch.log_model(
                reseau, name='modele', signature=signature, code_paths=[str(RACINE / 'model.py')],
                serialization_format='pickle', registered_model_name=MODELE_CNN,
                pip_requirements=[f"torch=={torch.__version__.split('+')[0]}",
                                  f"timm=={importlib.import_module('timm').__version__}", 'huggingface_hub', 'numpy'])
    version = str(info.registered_model_version)
    etiquettes = {'import_id': import_id, 'poids_source': origine, 'sha256_poids': empreinte,
                  'identique_a_hf': ('oui' if publie == empreinte else 'non') if publie else 'non vérifié (hors ligne)',
                  'depot_publie': f'{DEPOT_CNN}/{POIDS_CNN_HF}', 'licence_encodeur': LICENCE_CONVNEXT,
                  'entree': 'patch RGB 96 x 96, normalisation ImageNet, tenseur (n, 3, 96, 96)',
                  'sortie': 'logit (n, 1)', 'evaluation': 'run cnn-patch v2, test verrouillé'}
    for cle, valeur in etiquettes.items():
        client.set_model_version_tag(MODELE_CNN, version, cle, valeur)
    client.update_model_version(MODELE_CNN, version, description=(
        "Poids final_model_v2_locked.pth reconstruits dans model.CancerClassifier et journalisés avec "
        "mlflow.pytorch.log_model (format pickle, model.py joint)."))
    client.set_registered_model_alias(MODELE_CNN, 'champion', version)
    cree.append(f'{MODELE_CNN} version {version} (alias champion)')
    return version, 'mlflow.pytorch.log_model'


def enregistrer_abmil(run_id_pli, chemin_pt, import_id, etiquettes, description, alias=None):
    existante = version_existante(MODELE_ABMIL, import_id)
    if existante:                                   # l'alias est reposé : un import interrompu a pu le manquer
        if alias:
            client.set_registered_model_alias(MODELE_ABMIL, alias, existante.version)
        saute.append(f'{MODELE_ABMIL} version {existante.version}')
        return existante.version
    import torch
    contenu = torch.load(chemin_pt, map_location='cpu', weights_only=True)
    etat = contenu['state_dict'] if isinstance(contenu, dict) and 'state_dict' in contenu else contenu
    with mlflow.start_run(run_id=run_id_pli) as run:
        mlflow.log_artifact(str(chemin_pt), 'modele_abmil')
        artefacts = run.info.artifact_uri
    version = client.create_model_version(
        MODELE_ABMIL, f'{artefacts}/modele_abmil', run_id=run_id_pli, description=description,
        tags={'import_id': import_id, 'sha256_poids': sha256(chemin_pt),
              'nombre_parametres': str(sum(t.numel() for t in etat.values())), **etiquettes}).version
    if alias:
        client.set_registered_model_alias(MODELE_ABMIL, alias, version)
    cree.append(f'{MODELE_ABMIL} version {version}' + (f' (alias {alias})' if alias else ' (sans alias)'))
    return version


# ----------------------------------------------------------------------------- programme
# ----------------------------------------------------------------------------- produit et validation externe (14 oct. 2026)
DEPOT_ABMIL_112 = 'hakim78/pathos-abmil-hoptimus0-112um'
DEPOT_SLN = 'hakim78/sln-breast-hoptimus0'
VERIFICATION_KAGGLE = RACINE / 'experiments' / 'pipeline_v2' / 'kaggle' / 'verifier_extraction_produit.py'
SCRIPT_SLN = RACINE / 'experiments' / 'pipeline_v2' / 'kaggle' / 'validation_sln_breast.py'


def metriques_lame(prefixe, y, p, tirages=2000):
    """AUC, IC bootstrap par lame, positives trouvées et fausses alertes au seuil 0,5."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    alea, valeurs = np.random.default_rng(0), []
    for _ in range(tirages):
        i = alea.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            valeurs.append(roc_auc_score(y[i], p[i]))
    bas, haut = np.percentile(valeurs, [2.5, 97.5])
    mlflow.log_metrics({f'{prefixe}auc': float(roc_auc_score(y, p)), f'{prefixe}auc_ic95_bas': float(bas),
                        f'{prefixe}auc_ic95_haut': float(haut),
                        f'{prefixe}positives_trouvees_0_5': int((p[y == 1] >= 0.5).sum()),
                        f'{prefixe}fausses_alertes_0_5': int((p[y == 0] >= 0.5).sum()),
                        f'{prefixe}sensibilite_0_5': float((p[y == 1] >= 0.5).mean()),
                        f'{prefixe}specificite_0_5': float((p[y == 0] < 0.5).mean())})


def remplir_ensemble_c16():
    """Moyenne des 5 plis sur les 129 lames de test : le verdict par défaut du produit depuis le 14 oct. 2026."""
    chemin, revision = telecharger_hf(DEPOT_ABMIL_112, 'test_probabilities.csv')
    lignes = lire_csv(chemin)
    y = [int(l['label']) for l in lignes]
    moyenne = [sum(float(l[f'fold{k}']) for k in range(5)) / 5 for l in lignes]
    mlflow.log_params({'encodeur': 'bioptimus/H-optimus-0', 'taille_patch_um': 112, 'reseaux': 5,
                       'agregation': 'moyenne des probabilités des 5 plis', 'seuil': 0.5, 'lames_test': len(y),
                       'jeu': 'CAMELYON16 test'})
    metriques_lame('c16_', y, moyenne)
    reference = next(m for l, m in zip(lignes, moyenne) if l['slide_id'] == 'test_070')
    mlflow.log_metric('test_070_probabilite_reference', reference)
    mlflow.set_tags({'source.probabilites': f'hf://{DEPOT_ABMIL_112}@{revision[:8]}/test_probabilities.csv',
                     'depot_hf': DEPOT_ABMIL_112, 'test_reference': 'tests/test_lame_entiere.py',
                     'mlflow.note.content': ("Verdict par défaut du produit (pathos/lame_entiere.py, VerdictLame). "
                                             "Une seule évaluation sur 129 lames : pas d'écart-type entre plis.")})
    sources(chemin)


def remplir_verification_extraction():
    """Le code du produit refait l'extraction de test_070 sur GPU : sortie Kaggle du 13 oct. 2026."""
    mlflow.log_params({'lame': 'test_070', 'gpu': 'Tesla T4', 'module': 'pathos/lame_entiere.py',
                       'branche': 'feat/frozen-extempo', 'script': relatif(VERIFICATION_KAGGLE)})
    mlflow.log_metrics({'tuiles': 3826, 'secondes_extraction_t4': 207.3, 'tuiles_par_seconde': 18.5,
                        'cosinus_median': 1.0, 'cosinus_min': 1.0, 'ecart_relatif_probabilite': 9.851877911229923e-07,
                        'empreinte_identique': 1, 'grille_identique': 1})
    mlflow.set_tags({'verdict': 'VERIFICATION REUSSIE', 'empreinte_extraction': '03b29762f660',
                     'source.resultat': 'sortie du notebook Kaggle verification-produit-hoptimus0, collée le 13 oct. 2026',
                     'mlflow.note.content': ("Le produit relit la lame brute, découpe les mêmes tuiles et retrouve les "
                                             "représentations d'entraînement à l'identique. Lecture séquentielle à 18 "
                                             "tuiles/s, passée en parallèle ensuite (environ 30 tuiles/s sur SLN-Breast).")})


def remplir_sln_breast():
    """Validation externe : 130 lames de MSK, sans réentraînement, produit pli 0 et moyenne des 5 plis."""
    import tempfile
    from huggingface_hub import snapshot_download
    dossier = Path(snapshot_download(DEPOT_SLN, repo_type='dataset',
                                     allow_patterns=['verdicts/*', 'planches/*', 'planches.md']))
    verdicts = [lire_json(p) for p in sorted((dossier / 'verdicts').glob('*.json'))]
    y = [v['cible'] for v in verdicts]
    secondes = sorted(v['secondes'] for v in verdicts)
    mlflow.log_params({'jeu': 'SLN-Breast (TCIA, Campanella 2019, CC BY 3.0)', 'centre': 'Memorial Sloan Kettering',
                       'scanner': 'Aperio AT2 20x', 'lames': len(verdicts), 'positives': sum(y), 'reentrainement': 'aucun',
                       'gpu': '2 x Tesla T4', 'script': relatif(SCRIPT_SLN)})
    metriques_lame('pli0_', y, [v['probabilite_produit'] for v in verdicts])
    metriques_lame('ensemble_', y, [sum(v['probabilite_plis']) / 5 for v in verdicts])
    mlflow.log_metrics({'secondes_par_lame_mediane': secondes[len(secondes) // 2], 'secondes_par_lame_max': secondes[-1],
                        'heures_total': sum(secondes) / 3600,
                        'tuiles_par_lame_mediane': sorted(v['tuiles'] for v in verdicts)[len(verdicts) // 2]})
    mlflow.set_tags({'depot_hf': DEPOT_SLN, 'source.verdicts': f'hf://{DEPOT_SLN}/verdicts/ ({len(verdicts)} fichiers)',
                     'mlflow.note.content': (
                         "Première mesure sur des lames d'un autre hôpital. IC bootstrap tiré par lame : 130 lames "
                         "viennent de 78 patients, l'intervalle réel est plus large. Les planches montrent les 10 "
                         "erreurs de l'ensemble (3 métastases manquées, 7 fausses alertes) avec leurs 8 tuiles "
                         "décisives : hypothèses d'ingénieur à faire relire par un pathologiste.")})
    with tempfile.TemporaryDirectory() as tmp:
        tableau = Path(tmp) / 'probabilites_sln_breast.csv'
        with open(tableau, 'w', encoding='utf-8', newline='') as flux:
            ecrit = csv.writer(flux)
            ecrit.writerow(['lame', 'cible', 'probabilite_pli0', 'probabilite_ensemble', 'tuiles', 'secondes'])
            for v in verdicts:
                ecrit.writerow([v['lame'], v['cible'], v['probabilite_produit'], sum(v['probabilite_plis']) / 5,
                                v['tuiles'], v['secondes']])
        mlflow.log_artifact(str(tableau), 'sources')
    for planche in sorted((dossier / 'planches').glob('*.png')):
        mlflow.log_artifact(str(planche), 'planches_erreurs')
    if (dossier / 'planches.md').exists():
        mlflow.log_artifact(str(dossier / 'planches.md'), 'planches_erreurs')


def main():
    global mlflow, client
    mlflow = suivi.configurer_experience(EXPERIENCE, {
        'objet': 'modèles de vision : patch (CNN) et lame entière (ABMIL), import historique'}, ARTEFACTS)
    import mlflow.pytorch  # noqa: F401
    client = mlflow.MlflowClient()
    experience = mlflow.get_experiment_by_name(EXPERIENCE)
    client.set_experiment_tag(experience.experiment_id, 'mlflow.note.content', (
        "Modèles de vision de Pathos Pro, entraînés sur Kaggle avant l'arrivée de MLflow et importés par "
        "evaluation_pro/suivi_vision.py. Chaque métrique porte la trace de son fichier source (étiquettes "
        "source.*). Les runs patch et lame ne se comparent pas entre eux : tâches et jeux différents."))
    eid = experience.experiment_id

    # 1. CNN patch v2, test verrouillé
    run_cnn = importer_run(eid, 'cnn-v2-verrouille', 'cnn-patch · ConvNeXt-Tiny v2 · test verrouillé', remplir_cnn_v2)

    # 2. CNN patch v1 : seulement si sa source est lisible
    v1 = lire_v1()
    if v1:
        importer_run(eid, 'cnn-v1-validation', 'cnn-patch · ConvNeXt-Tiny v1 · validation (optimiste)',
                     lambda: remplir_cnn_v1(v1))
    else:
        absents.append('run v1 : aucune sortie lisible dans notebooks/notebook_complet_8step.ipynb')

    # 3. ABMIL + UNI
    fichiers_uni = {'metrics': DOSSIER_UNI / 'metrics_cv.json', 'csv': DOSSIER_UNI / 'cv_results.csv',
                    'etiquette_metrics': relatif(DOSSIER_UNI / 'metrics_cv.json'),
                    'etiquette_csv': relatif(DOSSIER_UNI / 'cv_results.csv')}
    plis_uni = importer_abmil(
        eid, 'abmil-uni', 'UNI', 'MahmoodLab/UNI (ViT-L, 1024-d), représentations kaczmarj/camelyon16-uni',
        LICENCE_UNI, 128, SCRIPT_UNI, fichiers_uni,
        {f: provenance(DOSSIER_UNI / f) for f in ('metrics_cv.json', 'cv_results.csv')},
        DOSSIER_UNI / 'cv_roc.png',
        {'licence_representations': 'CC-BY-NC-SA-4.0 (kaczmarj/camelyon16-uni)', 'usage': 'recherche uniquement',
         'source.taille_patch': relatif(RAPPORT_A),
         'mlflow.note.content': ("Chiffre verrouillé du mémoire. UNI est sous licence non commerciale : "
                                 "résultat de recherche, non réutilisable dans le produit.")})

    # 4. ABMIL + H-optimus-0, 128 µm puis 112 µm (Hugging Face)
    plis_hopt = {}
    for cle, libelle, depot, patch in (('abmil-hoptimus0-128um', 'H-optimus-0 128 µm', 'hakim78/pathos-abmil-hoptimus0', 128),
                                       ('abmil-hoptimus0-112um', 'H-optimus-0 112 µm',
                                        'hakim78/pathos-abmil-hoptimus0-112um', 112)):
        try:
            fichiers, prov, roc, revision = fichiers_hf(depot)
        except Exception as erreur:                       # hors ligne ou jeton absent
            absents.append(f'{libelle} : téléchargement Hugging Face impossible ({type(erreur).__name__})')
            continue
        meta = lire_json(fichiers['metrics'])
        plis_hopt[patch] = (importer_abmil(
            eid, cle, libelle, f"{meta['encoder']} (1536-d)", LICENCE_HOPTIMUS, patch, SCRIPT_HOPTIMUS,
            fichiers, prov, roc,
            {'depot_hf': depot, 'revision_hf': revision, 'hash_extraction': ','.join(meta['extraction_config_hash']),
             'source.analyse': relatif(RESULTATS_B),
             'mlflow.note.content': ("Encodeur Apache 2.0, même protocole que le run UNI. Seuil 0,50 mal calibré, "
                                     "probabilités saturées (RESULTATS_B.md) : ne pas citer la sensibilité à 0,50 "
                                     "sans le dire.")}), depot)

    # 4 bis. Produit et validation externe (14 oct. 2026)
    for cle, nom, remplir in (
            ('abmil-hoptimus0-112um/ensemble-c16', 'abmil · H-optimus-0 112 µm · moyenne 5 plis · CAMELYON16 test',
             remplir_ensemble_c16),
            ('verification-extraction-test070', 'produit · extraction H-optimus-0 refaite sur GPU · test_070',
             remplir_verification_extraction),
            ('validation-externe-sln-breast', 'abmil · H-optimus-0 112 µm · validation externe SLN-Breast',
             remplir_sln_breast)):
        try:
            importer_run(eid, cle, nom, remplir)
        except Exception as erreur:
            absents.append(f'{nom} : {type(erreur).__name__} {erreur}'[:200])

    # 5. Model Registry
    version_cnn, mode_cnn = enregistrer_cnn(run_cnn)
    modele_enregistre(MODELE_ABMIL, "Agrégateur ABMIL : représentations de patches d'une lame entière vers une "
                      "probabilité de métastase. Chaque version est le modèle du pli 0 de sa validation croisée.",
                      {'projet': 'Pathos Pro', 'niveau': 'lame'})
    versions_abmil = {}
    if 112 in plis_hopt:
        enfants, depot = plis_hopt[112]
        try:
            chemin, revision = telecharger_hf(depot, 'abmil_hoptimus0-112um.pt')
            versions_abmil['H-optimus-0 112 µm'] = enregistrer_abmil(
                enfants[0], chemin, 'abmil-hoptimus0-112um/poids-pli-0',
                {'encodeur': 'bioptimus/H-optimus-0', 'licence_encodeur': LICENCE_HOPTIMUS,
                 'taille_patch_um': '112', 'pli': '0', 'poids_source': f'hf://{depot}@{revision[:8]}/abmil_hoptimus0-112um.pt',
                 'avertissement': 'seuil 0,50 non recalibré, probabilités saturées (RESULTATS_B.md)'},
                "ABMIL sur H-optimus-0, patches de 112 µm (échelle native de l'encodeur), modèle du pli 0. "
                "Checkpoint qui correspond au produit (pathos predict).", alias='candidat-produit')
        except Exception as erreur:
            absents.append(f'version ABMIL H-optimus-0 112 µm : poids indisponibles ({type(erreur).__name__})')
    poids_uni = DOSSIER_UNI / 'abmil_uni_fold0.pt'
    if poids_uni.exists():
        versions_abmil['UNI'] = enregistrer_abmil(
            plis_uni[0], poids_uni, 'abmil-uni/poids-pli-0',
            {'encodeur': 'MahmoodLab/UNI', 'licence_encodeur': LICENCE_UNI, 'usage': 'recherche uniquement',
             'taille_patch_um': '128', 'pli': '0', 'poids_source': relatif(poids_uni)},
            "ABMIL sur UNI, modèle du pli 0. Licence non commerciale : recherche uniquement, jamais en production.")
    else:
        absents.append(f'version ABMIL UNI : {relatif(poids_uni)} absent')

    print('\nRuns et versions créés :' if cree else '\nRien de nouveau : tout était déjà importé.')
    for ligne in cree:
        print('  +', ligne)
    if saute:
        print(f'Déjà présents, non recréés : {len(saute)}')
    for ligne in absents:
        print('  non importé :', ligne)
    print(f'\nCNN : version {version_cnn} ({mode_cnn}) ; ABMIL : {versions_abmil}')
    print('Interface : http://127.0.0.1:5000, expérience', EXPERIENCE)


if __name__ == '__main__':
    main()
