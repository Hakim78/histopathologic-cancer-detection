"""Copilote sourcé : mesure de modèles ouverts sur GPU (Kaggle T4), classe « serveur d'hôpital d'entrée de gamme ».

À lancer sur Kaggle : GPU T4 (une ou deux), Internet ON, un seul secret `HF_TOKEN` (droit d'écriture).

Entrée : les lots de prompts produits par `evaluer.py --exporter`, lus dans le dépôt Hugging Face PRIVÉ des
résultats. Ils ne contiennent que des prompts construits sur le journal de DÉMONSTRATION et des référentiels
publics : aucune donnée de patient, aucun nom d'opérateur, aucun chemin de fichier. Quatre lots par défaut :
  lot_evaluation.json                 les 35 questions, fiche complète
  lot_evaluation_competences.json     les mêmes, fiche ciblée par les compétences métier (competences.py)
  lot_variantes.json                  15 questions formulées autrement (questions_variantes.jsonl)
  lot_variantes_competences.json      les mêmes, avec les compétences
Après chaque nouvel export : hf upload hakim78/pathos-copilote-eval <lot> <lot> --repo-type dataset
LOT_DEPUIS_GITHUB=1 les relit dans le dépôt GitHub, avec un secret `GITHUB_TOKEN` (ou GH_TOKEN, GITHUB_PAT) valide :
le 7 octobre 2026, un jeton expiré a fait échouer le lancement (401), d'où la lecture sur Hugging Face par défaut.

Modèles par défaut, tous sous licence Apache 2.0 (vérifié sur Hugging Face le 8 octobre 2026) :
  - Ministral 3 8B et 14B Instruct (Mistral AI). Les poids officiels sont en FP8, que la T4 ne sait pas exécuter :
    on prend les versions BF16 publiées par Mistral, chargées en 4 bits. Modèles texte et image
    (Mistral3ForConditionalGeneration), seul le texte sert ici. Ils exigent transformers 5 ;
  - Mistral Small 3.2 24B Instruct, dans la copie d'Unsloth : mêmes poids (base_model = mistralai/...-2506), mais
    avec un tokenizer au format Hugging Face, que le dépôt officiel ne fournit pas (tekken.json seulement).
  Qwen2.5 7B, mesuré le 7 octobre (26/35), n'est plus relancé.

Pour chaque modèle et chaque lot : génération gloutonne, 400 jetons au plus comme en production (copilote.py),
temps par réponse, débit, mémoire GPU. Réponses brutes dans `reponses_<lot sans « lot_ »>`, par exemple
`reponses_evaluation_competences.json`, poussées sur le dépôt Hugging Face PRIVÉ `hakim78/pathos-copilote-eval`.
La notation se fait en local, par le même validateur que pour tous les moteurs :
  hf download hakim78/pathos-copilote-eval --repo-type dataset --local-dir .
  py -3.12 evaluer.py --reponses reponses_evaluation.json --mlflow
  py -3.12 evaluer.py --reponses reponses_evaluation_competences.json --lot lot_evaluation_competences.json --competences --mlflow
  py -3.12 evaluer.py --reponses reponses_variantes.json --lot lot_variantes.json --questions questions_variantes.jsonl --mlflow
  (et de même pour reponses_variantes_competences.json)
Les résultats ne sont plus poussés sur la branche GitHub (conflits avec les commits locaux) ; POUSSER_GITHUB=1
rétablit l'ancien comportement.
"""
import socket
import subprocess
import sys

# Le 8 octobre 2026, un lancement a échoué en une minute : Internet était coupé dans les réglages de la session,
# et pip n'affichait qu'une erreur de résolution de nom. On le dit en clair, avant de perdre du temps.
try:
    socket.gethostbyname('pypi.org')
except OSError:
    raise SystemExit("Internet est coupé dans cette session Kaggle. Panneau de droite : Session options > Internet > On, "
                     "puis Save Version > Save & Run All.")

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
               'unsloth/Mistral-Small-3.2-24B-Instruct-2506').split(',') if m.strip()]
LOTS = [l.strip() for l in os.environ.get(
    'LOTS', 'lot_evaluation.json,lot_evaluation_competences.json,lot_variantes.json,'
            'lot_variantes_competences.json').split(',') if l.strip()]
JETONS_MAX = 400                                     # = max_tokens de repondre_serveur dans copilote.py
POUSSER_GITHUB = os.environ.get('POUSSER_GITHUB') == '1'
LOT_DEPUIS_GITHUB = os.environ.get('LOT_DEPUIS_GITHUB') == '1'
TRAVAIL = '/kaggle/working'


def sortie(lot):
    """lot_evaluation_competences.json donne reponses_evaluation_competences.json."""
    return 'reponses_' + lot.removeprefix('lot_')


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
    return modele.eval(), charger_tokenizer(nom), classe.__name__


def charger_tokenizer(nom):
    """Les tokenizers Mistral publiés fin 2025 portent une expression régulière fautive (transformers l'annonce :
    « incorrect regex pattern [...] set fix_mistral_regex=True »). Corrigé à partir du 8 octobre 2026 : les mesures
    du 7 et du 8 octobre, faites avec le défaut, restent comparables entre elles, pas avec les suivantes."""
    if 'istral' in nom:
        try:
            return AutoTokenizer.from_pretrained(nom, token=TOKEN_HF, fix_mistral_regex=True)
        except TypeError:
            pass
    return AutoTokenizer.from_pretrained(nom, token=TOKEN_HF)


def encoder(tokenizer, messages):
    """Prompt prêt pour generate. Si le gabarit refuse le rôle système, la consigne passe dans le tour utilisateur,
    et on le note : ce n'est plus tout à fait le prompt de production."""
    try:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors='pt'), False
    except Exception:
        fusion = [{'role': 'user', 'content': messages[0]['content'] + '\n\n' + messages[1]['content']}]
        return tokenizer.apply_chat_template(fusion, add_generation_prompt=True, return_dict=True, return_tensors='pt'), True


def lire_lot(nom):
    if LOT_DEPUIS_GITHUB:
        return json.loads(lire_github(f'{DOSSIER}/{nom}'))
    with open(hf_hub_download(DEPOT_HF, nom, repo_type='dataset', token=TOKEN_HF), encoding='utf-8') as flux:
        return json.load(flux)


lots = {nom: lire_lot(nom)['questions'] for nom in LOTS}
origine = f'{DEPOT_GITHUB}@{BRANCHE_GITHUB}' if LOT_DEPUIS_GITHUB else f'{DEPOT_HF} (Hugging Face)'
gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
journal(f"{sum(len(q) for q in lots.values())} prompts dans {len(lots)} lots lus depuis {origine} ; GPU : {gpus or 'aucun'} ; "
        f"transformers {transformers.__version__}")

resultats, materiel = {lot: {} for lot in LOTS}, {}
for nom in MODELES:
    modele = tokenizer = None
    try:
        journal(f"chargement de {nom} en 4 bits")
        t0 = time.perf_counter()
        modele, tokenizer, classe = charger(nom)
        chargement = time.perf_counter() - t0
        torch.cuda.reset_peak_memory_stats()
        jetons_total, secondes_total, fusions, par_lot = 0, 0.0, 0, {}
        for lot, questions in lots.items():                 # le modèle est chargé une fois pour tous les lots
            par_question = {}
            for q in questions:
                entree, fusionne = encoder(tokenizer, q['messages'])
                fusions += fusionne
                entree = {k: v.to(modele.device) for k, v in entree.items()}
                debut = time.perf_counter()
                with torch.no_grad():
                    generee = modele.generate(**entree, max_new_tokens=JETONS_MAX, do_sample=False,
                                              pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
                duree = time.perf_counter() - debut
                longueur = entree['input_ids'].shape[1]
                nouveaux = generee[0, longueur:]
                texte = tokenizer.decode(nouveaux, skip_special_tokens=True).strip()
                par_question[q['id']] = {'reponse': texte, 'secondes': round(duree, 2), 'jetons_entree': int(longueur),
                                         'jetons_sortie': int(len(nouveaux)), 'consigne_fusionnee': fusionne}
                jetons_total += len(nouveaux)
                secondes_total += duree
                journal(f"{nom.split('/')[-1]} {lot} {q['id']} : {duree:.1f} s, {len(nouveaux)} jetons, {texte[:80]}")
            resultats[lot][nom] = par_question
            secondes = sorted(v['secondes'] for v in par_question.values())
            par_lot[lot] = {'secondes_mediane': secondes[len(secondes) // 2],
                            'jetons_entree_moyen': round(sum(v['jetons_entree'] for v in par_question.values()) / len(par_question))}
        materiel[nom] = {'chargement_s': round(chargement, 1), 'classe': classe,
                         'memoire_gpu_go': round(torch.cuda.max_memory_allocated() / 1e9, 2),
                         'jetons_par_s': round(jetons_total / max(secondes_total, 1e-9), 1), 'par_lot': par_lot,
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
    fichiers = [sortie(lot) for lot in LOTS] + ['materiel_kaggle.json']
    for lot in LOTS:                                                          # sauvegarde après chaque modèle
        with open(f'{TRAVAIL}/{sortie(lot)}', 'w', encoding='utf-8') as flux:
            json.dump(resultats[lot], flux, ensure_ascii=False, indent=1)
    with open(f'{TRAVAIL}/materiel_kaggle.json', 'w', encoding='utf-8') as flux:
        json.dump(materiel, flux, ensure_ascii=False, indent=1)
    api = HfApi()
    api.create_repo(DEPOT_HF, repo_type='dataset', private=True, exist_ok=True)
    for fichier in fichiers:
        api.upload_file(path_or_fileobj=f'{TRAVAIL}/{fichier}', path_in_repo=fichier, repo_id=DEPOT_HF,
                        repo_type='dataset', commit_message=f'copilote : {nom}')
        pousser_github(f'{TRAVAIL}/{fichier}', f'{DOSSIER}/{fichier}', f'copilote, mesure GPU : {nom}')

journal(f'terminé : en local, hf download {DEPOT_HF} --repo-type dataset --local-dir . puis evaluer.py (voir l\'en-tête)')
