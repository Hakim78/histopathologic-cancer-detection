"""Copilote sourcé : mesure de modèles ouverts sur GPU (Kaggle T4), classe « serveur d'hôpital d'entrée de gamme ».

À lancer sur Kaggle : GPU T4, Internet ON, secrets `HF_TOKEN` et `GITHUB_TOKEN` (ou GH_TOKEN, GITHUB_PAT).

Entrée : `lot_evaluation.json`, produit par `evaluer.py --exporter`, lu dans le dépôt GitHub. Il ne contient
que des prompts construits sur le journal de DÉMONSTRATION et des référentiels publics : aucune donnée de
patient, aucun nom d'opérateur, aucun chemin de fichier.

Pour chaque modèle (licence Apache 2.0, chargé en 4 bits) : génération gloutonne des 28 réponses, temps par
réponse, débit en jetons par seconde, mémoire GPU. Les réponses brutes sont écrites dans
`reponses_kaggle.json`, poussées sur Hugging Face et sur GitHub. La notation se fait ensuite en local :
`py -3.12 evaluer.py --reponses reponses_kaggle.json` (le validateur ne tourne pas ici, exprès : le même
code note tous les moteurs).
"""
import subprocess
import sys

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.45', 'accelerate', 'bitsandbytes',
                'huggingface_hub>=0.25'], check=True)

import base64   # noqa: E402
import json     # noqa: E402
import os       # noqa: E402
import time     # noqa: E402

import requests  # noqa: E402
import torch     # noqa: E402
from huggingface_hub import HfApi, login  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

DEPOT_GITHUB = os.environ.get('DEPOT_GITHUB', 'Hakim78/histopathologic-cancer-detection')
BRANCHE_GITHUB = os.environ.get('BRANCHE_GITHUB', 'feat/frozen-extempo')
DOSSIER = 'experiments/copilote_llm/prototype'
DEPOT_HF = os.environ.get('DEPOT_HF', 'hakim78/pathos-copilote-eval')
MODELES = [m.strip() for m in os.environ.get(
    'MODELES', 'Qwen/Qwen2.5-7B-Instruct,Qwen/Qwen2.5-1.5B-Instruct,mistralai/Mistral-7B-Instruct-v0.3').split(',') if m.strip()]
JETONS_MAX = 300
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
    if not TOKEN_GITHUB:
        return
    url = f'https://api.github.com/repos/{DEPOT_GITHUB}/contents/{chemin_depot}'
    with open(chemin_local, 'rb') as flux:
        corps = {'message': message, 'content': base64.b64encode(flux.read()).decode(), 'branch': BRANCHE_GITHUB}
    existant = requests.get(url, headers=ENTETES, params={'ref': BRANCHE_GITHUB}, timeout=30)
    if existant.status_code == 200:
        corps['sha'] = existant.json()['sha']
    reponse = requests.put(url, headers=ENTETES, json=corps, timeout=60)
    journal(f"GitHub {chemin_depot} : {reponse.status_code}")


lot = json.loads(lire_github(f'{DOSSIER}/lot_evaluation.json'))
questions = lot['questions']
journal(f"{len(questions)} prompts lus depuis {DEPOT_GITHUB}@{BRANCHE_GITHUB} ; GPU : "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'aucun'}")

resultats, materiel = {}, {}
for nom in MODELES:
    try:
        journal(f"chargement de {nom} en 4 bits")
        t0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(nom, token=TOKEN_HF)
        modele = AutoModelForCausalLM.from_pretrained(
            nom, token=TOKEN_HF, device_map={'': 0},
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                                   bnb_4bit_quant_type='nf4'))
        modele.eval()
        chargement = time.perf_counter() - t0
        torch.cuda.reset_peak_memory_stats()
        par_question, jetons_total, secondes_total = {}, 0, 0.0
        for q in questions:
            messages = q['messages']
            try:
                entree = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors='pt')
            except Exception:                       # gabarit sans rôle système : la consigne passe dans le tour utilisateur
                fusion = [{'role': 'user', 'content': messages[0]['content'] + '\n\n' + messages[1]['content']}]
                entree = tokenizer.apply_chat_template(fusion, add_generation_prompt=True, return_tensors='pt')
            entree = entree.to(modele.device)
            debut = time.perf_counter()
            with torch.no_grad():
                sortie = modele.generate(entree, max_new_tokens=JETONS_MAX, do_sample=False,
                                         pad_token_id=tokenizer.eos_token_id)
            duree = time.perf_counter() - debut
            nouveaux = sortie[0, entree.shape[1]:]
            texte = tokenizer.decode(nouveaux, skip_special_tokens=True).strip()
            par_question[q['id']] = {'reponse': texte, 'secondes': round(duree, 2), 'jetons_entree': int(entree.shape[1]),
                                     'jetons_sortie': int(len(nouveaux))}
            jetons_total += len(nouveaux)
            secondes_total += duree
            journal(f"{nom.split('/')[-1]} {q['id']} : {duree:.1f} s, {len(nouveaux)} jetons — {texte[:90]}")
        resultats[nom] = par_question
        materiel[nom] = {'chargement_s': round(chargement, 1), 'memoire_gpu_go': round(torch.cuda.max_memory_allocated() / 1e9, 2),
                         'jetons_par_s': round(jetons_total / max(secondes_total, 1e-9), 1),
                         'secondes_mediane': sorted(v['secondes'] for v in par_question.values())[len(par_question) // 2],
                         'gpu': torch.cuda.get_device_name(0)}
        journal(f"{nom} : {materiel[nom]}")
        del modele, tokenizer
        torch.cuda.empty_cache()
    except Exception as erreur:
        journal(f"ECHEC {nom} : {type(erreur).__name__}: {str(erreur)[:300]}")
        materiel[nom] = {'echec': f"{type(erreur).__name__}: {str(erreur)[:300]}"}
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

journal('terminé : noter en local avec  py -3.12 evaluer.py --reponses reponses_kaggle.json')
