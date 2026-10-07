"""Copilote sourcé : mesure de modèles ouverts sur GPU (Kaggle T4), classe « serveur d'hôpital d'entrée de gamme ».

À lancer sur Kaggle : GPU T4 (une ou deux), Internet ON, un seul secret `HF_TOKEN` (droit d'écriture).

Entrée : `lot_evaluation.json`, produit par `evaluer.py --exporter`, lu dans le dépôt Hugging Face PRIVÉ des
résultats. Il ne contient que des prompts construits sur le journal de DÉMONSTRATION et des référentiels
publics : aucune donnée de patient, aucun nom d'opérateur, aucun chemin de fichier. Après chaque nouvel export :
  hf upload hakim78/pathos-copilote-eval lot_evaluation.json lot_evaluation.json --repo-type dataset
LOT_DEPUIS_GITHUB=1 le relit dans le dépôt GitHub, avec un secret `GITHUB_TOKEN` (ou GH_TOKEN, GITHUB_PAT) valide :
le 7 octobre 2026, un jeton expiré a fait échouer le lancement (401), d'où la lecture sur Hugging Face par défaut.

Modèles par défaut, tous sous licence Apache 2.0 (vérifié sur Hugging Face le 7 octobre 2026) :
  - Ministral 3 8B et 14B Instruct (Mistral AI), le choix recommandé par la note de stratégie du 7 octobre.
    Les poids officiels sont en FP8, que la T4 ne sait pas exécuter : on prend les versions BF16 publiées par
    Mistral, chargées en 4 bits. Ce sont des modèles texte et image (Mistral3ForConditionalGeneration) ; seul le
    texte sert ici. Ils exigent transformers 5 ;
  - Qwen2.5 7B Instruct, la référence des mesures précédentes.

Pour chaque modèle : génération gloutonne des 35 réponses, 400 jetons au plus comme en production
(copilote.py), temps par réponse, débit, mémoire GPU. Les réponses brutes vont dans `reponses_kaggle.json`,
poussé sur le dépôt Hugging Face PRIVÉ `hakim78/pathos-copilote-eval`. La notation se fait en local, par le
même validateur que pour tous les moteurs :
  hf download hakim78/pathos-copilote-eval --repo-type dataset --local-dir .
  py -3.12 evaluer.py --reponses reponses_kaggle.json --mlflow
Les résultats ne sont plus poussés sur la branche GitHub (conflits avec les commits locaux) ; POUSSER_GITHUB=1
rétablit l'ancien comportement.
"""
import subprocess
import sys

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=5.0', 'accelerate', 'bitsandbytes',
                'huggingface_hub>=0.25'], check=True)

import base64   # noqa: E402
import gc       # noqa: E402
import json     # noqa: E402
import os       # noqa: E402
import time     # noqa: E402

import requests      # noqa: E402
import torch         # noqa: E402
import transformers  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download, login  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

DEPOT_GITHUB = os.environ.get('DEPOT_GITHUB', 'Hakim78/histopathologic-cancer-detection')
BRANCHE_GITHUB = os.environ.get('BRANCHE_GITHUB', 'feat/frozen-extempo')
DOSSIER = 'experiments/copilote_llm/prototype'
DEPOT_HF = os.environ.get('DEPOT_HF', 'hakim78/pathos-copilote-eval')
MODELES = [m.strip() for m in os.environ.get(
    'MODELES', 'mistralai/Ministral-3-8B-Instruct-2512-BF16,mistralai/Ministral-3-14B-Instruct-2512-BF16,'
               'Qwen/Qwen2.5-7B-Instruct').split(',') if m.strip()]
JETONS_MAX = 400                                     # = max_tokens de repondre_serveur dans copilote.py
POUSSER_GITHUB = os.environ.get('POUSSER_GITHUB') == '1'
LOT_DEPUIS_GITHUB = os.environ.get('LOT_DEPUIS_GITHUB') == '1'
SORTIE = '/kaggle/working/reponses_kaggle.json'


def journal(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def secret(*noms):
    for nom in noms:
        try:
            from kaggle_secrets import UserSecretsClient
            return UserSecretsClient().get_secret(nom)
        except Exception:
            if os.environ.get(nom):
                return os.environ[nom]
    return None


TOKEN_HF = secret('HF_TOKEN')
TOKEN_GITHUB = secret('GITHUB_TOKEN', 'GH_TOKEN', 'GITHUB_PAT')
assert TOKEN_HF, "HF_TOKEN introuvable : Add-ons > Secrets."
login(token=TOKEN_HF, add_to_git_credential=False)
ENTETES = {'Accept': 'application/vnd.github+json', **({'Authorization': f'Bearer {TOKEN_GITHUB}'} if TOKEN_GITHUB else {})}


def lire_github(chemin):
    reponse = requests.get(f'https://api.github.com/repos/{DEPOT_GITHUB}/contents/{chemin}', headers=ENTETES,
                           params={'ref': BRANCHE_GITHUB}, timeout=60)
    reponse.raise_for_status()
    corps = reponse.json()
    if corps.get('content'):
        return base64.b64decode(corps['content']).decode('utf-8')
    return requests.get(corps['download_url'], headers=ENTETES, timeout=60).text      # fichier de plus de 1 Mo


def pousser_github(chemin_local, chemin_depot, message):
    if not (POUSSER_GITHUB and TOKEN_GITHUB):
        return
    url = f'https://api.github.com/repos/{DEPOT_GITHUB}/contents/{chemin_depot}'
    with open(chemin_local, 'rb') as flux:
        corps = {'message': message, 'content': base64.b64encode(flux.read()).decode(), 'branch': BRANCHE_GITHUB}
    existant = requests.get(url, headers=ENTETES, params={'ref': BRANCHE_GITHUB}, timeout=30)
    if existant.status_code == 200:
        corps['sha'] = existant.json()['sha']
    reponse = requests.put(url, headers=ENTETES, json=corps, timeout=60)
    journal(f"GitHub {chemin_depot} : {reponse.status_code}")


def charger(nom):
    """Modèle en 4 bits et tokenizer. Les modèles texte et image (Ministral 3) passent par leur classe dédiée ;
    la tour de vision et le projecteur restent en 16 bits, ils ne servent pas."""
    config = AutoConfig.from_pretrained(nom, token=TOKEN_HF)
    multimodal = any(a.endswith('ForConditionalGeneration') for a in (config.architectures or []))
    quantification = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type='nf4',
                                        llm_int8_skip_modules=['vision_tower', 'multi_modal_projector'] if multimodal else None)
    if multimodal:
        from transformers import AutoModelForImageTextToText
        classe = AutoModelForImageTextToText
    else:
        classe = AutoModelForCausalLM
    modele = classe.from_pretrained(nom, token=TOKEN_HF, device_map='auto', dtype=torch.float16,
                                    quantization_config=quantification)
    return modele.eval(), AutoTokenizer.from_pretrained(nom, token=TOKEN_HF), classe.__name__


def encoder(tokenizer, messages):
    """Prompt prêt pour generate. Si le gabarit refuse le rôle système, la consigne passe dans le tour utilisateur,
    et on le note : ce n'est plus tout à fait le prompt de production."""
    try:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors='pt'), False
    except Exception:
        fusion = [{'role': 'user', 'content': messages[0]['content'] + '\n\n' + messages[1]['content']}]
        return tokenizer.apply_chat_template(fusion, add_generation_prompt=True, return_dict=True, return_tensors='pt'), True


if LOT_DEPUIS_GITHUB:
    lot = json.loads(lire_github(f'{DOSSIER}/lot_evaluation.json'))
    origine = f'{DEPOT_GITHUB}@{BRANCHE_GITHUB}'
else:
    with open(hf_hub_download(DEPOT_HF, 'lot_evaluation.json', repo_type='dataset', token=TOKEN_HF), encoding='utf-8') as flux:
        lot = json.load(flux)
    origine = f'{DEPOT_HF} (Hugging Face)'
questions = lot['questions']
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
journal(f"{len(questions)} prompts lus depuis {origine} ; GPU : {gpus or 'aucun'} ; "
        f"transformers {transformers.__version__}")

resultats, materiel = {}, {}
for nom in MODELES:
    modele = tokenizer = None
    try:
        journal(f"chargement de {nom} en 4 bits")
        t0 = time.perf_counter()
        modele, tokenizer, classe = charger(nom)
        chargement = time.perf_counter() - t0
        torch.cuda.reset_peak_memory_stats()
        par_question, jetons_total, secondes_total, fusions = {}, 0, 0.0, 0
        for q in questions:
            entree, fusionne = encoder(tokenizer, q['messages'])
            fusions += fusionne
            entree = {k: v.to(modele.device) for k, v in entree.items()}
            debut = time.perf_counter()
            with torch.no_grad():
                sortie = modele.generate(**entree, max_new_tokens=JETONS_MAX, do_sample=False,
                                         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
            duree = time.perf_counter() - debut
            longueur = entree['input_ids'].shape[1]
            nouveaux = sortie[0, longueur:]
            texte = tokenizer.decode(nouveaux, skip_special_tokens=True).strip()
            par_question[q['id']] = {'reponse': texte, 'secondes': round(duree, 2), 'jetons_entree': int(longueur),
                                     'jetons_sortie': int(len(nouveaux)), 'consigne_fusionnee': fusionne}
            jetons_total += len(nouveaux)
            secondes_total += duree
            journal(f"{nom.split('/')[-1]} {q['id']} : {duree:.1f} s, {len(nouveaux)} jetons, {texte[:90]}")
        resultats[nom] = par_question
        materiel[nom] = {'chargement_s': round(chargement, 1), 'classe': classe,
                         'memoire_gpu_go': round(torch.cuda.max_memory_allocated() / 1e9, 2),
                         'jetons_par_s': round(jetons_total / max(secondes_total, 1e-9), 1),
                         'secondes_mediane': sorted(v['secondes'] for v in par_question.values())[len(par_question) // 2],
                         'consignes_fusionnees': fusions, 'jetons_max': JETONS_MAX, 'gpu': gpus,
                         'transformers': transformers.__version__, 'torch': torch.__version__}
        journal(f"{nom} : {materiel[nom]}")
    except Exception as erreur:
        journal(f"ECHEC {nom} : {type(erreur).__name__}: {str(erreur)[:300]}")
        materiel[nom] = {'echec': f"{type(erreur).__name__}: {str(erreur)[:300]}"}
    finally:                                         # libérer le GPU même après un échec, sinon le modèle suivant sature
        del modele, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    with open(SORTIE, 'w', encoding='utf-8') as flux:                         # sauvegarde après chaque modèle
        json.dump(resultats, flux, ensure_ascii=False, indent=1)
    with open('/kaggle/working/materiel_kaggle.json', 'w', encoding='utf-8') as flux:
        json.dump(materiel, flux, ensure_ascii=False, indent=1)
    api = HfApi()
    api.create_repo(DEPOT_HF, repo_type='dataset', private=True, exist_ok=True)
    for fichier in ('reponses_kaggle.json', 'materiel_kaggle.json'):
        api.upload_file(path_or_fileobj=f'/kaggle/working/{fichier}', path_in_repo=fichier, repo_id=DEPOT_HF,
                        repo_type='dataset', commit_message=f'copilote : {nom}')
        pousser_github(f'/kaggle/working/{fichier}', f'{DOSSIER}/{fichier}', f'copilote, mesure GPU : {nom}')

journal(f'terminé : en local, hf download {DEPOT_HF} --repo-type dataset --local-dir . '
        f'puis py -3.12 evaluer.py --reponses reponses_kaggle.json --mlflow')
