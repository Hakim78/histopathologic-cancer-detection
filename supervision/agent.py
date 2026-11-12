"""Gervis, l'agent : Claude Code en mode script explique les alertes et fait la veille. Il propose ; rien n'exécute.

    py -3.12 supervision/agent.py --alertes              # chaque matin : causes et corrections des points rouges et orange
    py -3.12 supervision/agent.py --veille               # chaque semaine : concurrents et état de l'art, classés face à nous
    py -3.12 supervision/agent.py --alertes --a-blanc    # affiche la consigne et la réponse brute, n'écrit rien

Pourquoi Claude Code et pas OpenCode (20 octobre 2026) : l'abonnement Claude d'Hakim n'est utilisable que dans Claude
Code et Claude.ai ; OpenCode a retiré sa connexion Anthropic en mars 2026. Claude Code est installé ici, connecté, et
connaît déjà le projet (.claude/agents, .claude/skills). `claude -p` le fait tourner sans interface.

Ce que l'agent fait, et ce qu'il ne fait pas :
- il reçoit l'état mesuré par le collecteur (suggestions, mesures, fin du dernier journal Kaggle), lit ce qu'il veut dans
  le dépôt (alertes) ou sur le web (veille), et répond par un tableau JSON de cartes ;
- CE SCRIPT valide chaque carte (gravité de 1 à 5, titre, preuve ; pour la veille, au moins une URL réellement ouverte)
  et l'écrit dans gervis.db avec origine 'agent'. L'agent n'a accès ni à la base, ni au .env, ni aux poids, ni aux seuils ;
- une carte ne peut proposer qu'une action de la liste blanche du collecteur ; c'est le bouton « Fais-le » du tableau
  qui l'exécute, jamais l'agent ;
- les cartes expirent : 7 jours pour les alertes, 30 pour la veille.
"""
import argparse
import datetime
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = ICI.parent
sys.path.insert(0, str(ICI))
import collecteur  # noqa: E402

JOURNAL_KAGGLE = RACINE / 'kaggle_sorties'
OUTILS = {'alertes': 'Read,Grep,Glob', 'veille': 'WebSearch,WebFetch,Read,Grep,Glob'}
TOURS = {'alertes': 12, 'veille': 30}
EXPIRATION_JOURS = {'alertes': 7, 'veille': 30}
GRAVITE_VEILLE = {'a_egaler': 3, 'a_surveiller': 2, 'depasse': 1}

CE_QUE_FAIT_PATHOS = """Pathos Pro (Hakim Djaalal, projet solo, France) : aide au diagnostic des métastases du ganglion sentinelle du sein
sur lame numérisée. Verdict de lame par H-optimus-0 (Apache 2.0) + moyenne de 5 ABMIL : AUC 0,9949 sur CAMELYON16 test
(129 lames), 0,9566 sur SLN-Breast (130 lames d'un autre hôpital, sans réentraînement). Branche fragment ConvNeXt-Tiny
avec incertitude Monte Carlo. Visionneuse web (disposition type Paige FullFocus, formats SVS, NDPI, MRXS, DICOM, iSyntax),
journal d'audit, décision signée, compte rendu. Copilote sourcé : chaque phrase cite le journal ou un référentiel sinon
elle est effacée ; recherche hybride (BM25 + bge-m3 + reclasseur) sur HAS et BDPM ; modèle local Mistral Small 24B ou
Ministral hébergé à Paris pour les questions générales. Installation Docker sur serveur d'hôpital, sans sortie réseau.
Suivi : MLflow (mesures) et Langfuse (traces). Pas de marquage CE, pas encore de lames françaises (demande en cours au
CH de Versailles). Entraînement multicentre CAMELYON17 en cours."""


def charger_env_lecture():
    """Seulement ce que l'agent a le droit de voir : rien du .env n'est transmis."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(('HF_', 'MISTRAL', 'AWS_', 'LANGFUSE', 'KAGGLE', 'GITHUB'))}
    env.pop('CLAUDECODE', None)
    env.pop('CLAUDE_CODE_ENTRYPOINT', None)
    return env


def etat_pour_agent():
    base = sqlite3.connect(f'file:{collecteur.BASE}?mode=ro', uri=True)
    base.row_factory = sqlite3.Row
    suggestions = [dict(l) for l in base.execute("select gravite, titre, preuve, action, cle from suggestions where origine='collecteur' order by gravite desc")]
    mesures = {}
    for l in base.execute("""select m.source, m.cle, m.valeur, m.texte from mesures m join (select source, cle, max(horodatage) h
                             from mesures group by source, cle) d on d.source=m.source and d.cle=m.cle and d.h=m.horodatage"""):
        mesures[f"{l['source']}.{l['cle']}"] = l['texte'] if l['valeur'] is None else l['valeur']
    base.close()
    journal = ''
    logs = sorted(JOURNAL_KAGGLE.glob('*/*/*.log')) if JOURNAL_KAGGLE.exists() else []
    if logs:
        texte = logs[-1].read_text(encoding='utf-8', errors='replace')
        try:
            lignes = [e.get('data', '') for e in json.loads(texte)]
        except ValueError:
            lignes = texte.splitlines()
        lignes = [l.rstrip() for l in lignes if l.strip() and 'pydevd' not in l and 'frozen' not in l]
        journal = f"\nFin du dernier journal Kaggle récupéré ({logs[-1].relative_to(RACINE)}) :\n" + '\n'.join(lignes[-40:])
    return suggestions, mesures, journal


def consigne(mode):
    suggestions, mesures, journal = etat_pour_agent()
    date = datetime.date.today().strftime('%d %B %Y')
    cadre = f"""Tu es Gervis, le surveillant du projet Pathos Pro. Nous sommes le {date}.
{CE_QUE_FAIT_PATHOS}

Réponds UNIQUEMENT par un tableau JSON (aucun texte avant ou après, pas de ```), de 0 à 5 cartes, chacune de la forme :
{{"cle": "mot-cle-stable-sans-espace", "gravite": 1 à 5, "titre": "au plus 90 caractères, en français, sans jargon",
  "preuve": "au plus 700 caractères : ce que tu as lu (chemin et ligne, ou URL), et ce que tu en déduis",
  "action": null ou l'une de {sorted(collecteur.ACTIONS_AUTORISEES)}, "sources": ["URL que tu as réellement ouverte", ...]}}
Règles : jamais de chiffre sans sa source ; jamais le tiret cadratin ; pas de carte pour dire que tout va bien ;
si tu n'es sûr de rien, rends [].
"""
    if mode == 'alertes':
        return cadre + f"""
Tâche du jour : expliquer. Pour chaque suggestion du collecteur de gravité 3 ou plus ci-dessous, donne la cause la plus
probable et la correction concrète, en lisant si besoin les fichiers du dépôt (supervision/, experiments/pipeline_v2/kaggle/,
kaggle_sorties/). Une carte par cause, pas une par symptôme. Si une erreur Kaggle apparaît dans le journal, cite sa ligne.
"sources" reste vide ici.

Suggestions du collecteur :
{json.dumps(suggestions, ensure_ascii=False, indent=1)}

Dernières mesures :
{json.dumps(mesures, ensure_ascii=False, indent=1)}
{journal}"""
    return cadre + """
Tâche de la semaine : la veille. Cherche ce qui est sorti depuis 30 jours chez Paige (FullFocus, Tempus), Ibex, Primaa,
Owkin, Tribun Health (CaloPix), Aiforia, Proscia, Sectra, nuclei.io, MedGPT, et dans la littérature (modèles de fondation
en pathologie : H-optimus, Virchow, UNI, Prov-GigaPath, DistillPath ; ganglion sentinelle ; copilotes sourcés). Ouvre
réellement les pages (WebFetch) avant de citer. Pour chaque constat, dis ce que ça change pour Pathos Pro et classe-le
dans "cle" avec un préfixe : "a_egaler-" (ils ont, nous pas), "depasse-" (nous faisons mieux ou autrement), ou
"a_surveiller-". Au plus 5 cartes, les plus utiles d'abord. Une carte sans URL ouverte sera rejetée."""


def lancer_claude(texte, mode):
    claude = shutil.which('claude')
    if not claude:
        raise SystemExit("claude introuvable : installer Claude Code et se connecter (claude login).")
    # La consigne passe par l'entrée standard : sur Windows, `claude` est un script .cmd et une consigne de plusieurs
    # lignes passée en argument est coupée à la première (20 oct. 2026 : sortie vide, aucune carte).
    commande = [claude, '-p', '--output-format', 'json', '--allowedTools', OUTILS[mode], '--max-turns', str(TOURS[mode])]
    resultat = subprocess.run(commande, input=texte, capture_output=True, text=True, encoding='utf-8', errors='replace',
                              cwd=RACINE, env=charger_env_lecture(), timeout=1500)
    brut = ICI / 'journal' / f'agent-{mode}-brut.log'
    brut.parent.mkdir(exist_ok=True)
    brut.write_text(f"code {resultat.returncode}\n--- stdout\n{resultat.stdout}\n--- stderr\n{resultat.stderr}", encoding='utf-8')
    if resultat.returncode != 0:
        raise RuntimeError(f"claude a échoué ({resultat.returncode}) : {resultat.stderr[-600:]}")
    try:
        reponse = json.loads(resultat.stdout)
    except ValueError as erreur:
        raise RuntimeError(f"sortie de claude illisible ({erreur}) ; voir {brut}") from erreur
    return reponse.get('result', ''), reponse


def extraire_cartes(texte):
    texte = re.sub(r'^```(?:json)?\s*|\s*```$', '', texte.strip())
    debut, fin = texte.find('['), texte.rfind(']')
    if debut < 0 or fin < 0:
        return []
    try:
        cartes = json.loads(texte[debut:fin + 1])
    except ValueError:
        return []
    return cartes if isinstance(cartes, list) else []


def valider(carte, mode):
    if not isinstance(carte, dict):
        return None
    titre, preuve = str(carte.get('titre', '')).strip(), str(carte.get('preuve', '')).strip()
    cle = re.sub(r'[^a-z0-9_-]', '-', str(carte.get('cle', '')).lower())[:60]
    sources = [s for s in (carte.get('sources') or []) if isinstance(s, str) and s.startswith('http')]
    if not titre or not preuve or not cle or '—' in titre + preuve:
        return None
    if mode == 'veille':
        if not sources:
            return None
        prefixe = next((p for p in GRAVITE_VEILLE if cle.startswith(p)), 'a_surveiller')
        gravite = GRAVITE_VEILLE[prefixe]
        titre = {'a_egaler': 'À égaler : ', 'depasse': 'Dépassé : ', 'a_surveiller': 'À surveiller : '}[prefixe] + titre
    else:
        gravite = max(1, min(5, int(carte.get('gravite', 2) or 2)))
    action = carte.get('action')
    if action not in collecteur.ACTIONS_AUTORISEES:
        action = None
    if sources:
        preuve += '\nSources : ' + ', '.join(sources)
    return {'cle': f'agent-{mode}-{cle}', 'gravite': gravite, 'titre': titre[:120], 'preuve': preuve[:1200], 'action': action}


def ecrire(cartes, mode):
    base = collecteur.ouvrir()
    limite = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=EXPIRATION_JOURS[mode])).isoformat()
    base.execute("delete from suggestions where origine='agent' and cle like ? and horodatage < ?", (f'agent-{mode}-%', limite))
    for c in cartes:
        base.execute("""insert into suggestions (horodatage, origine, gravite, titre, preuve, action, cle)
                        values (?,?,?,?,?,?,?) on conflict(cle) do update set horodatage=excluded.horodatage,
                        gravite=excluded.gravite, titre=excluded.titre, preuve=excluded.preuve, action=excluded.action, vue=0""",
                     (collecteur.maintenant(), 'agent', c['gravite'], c['titre'], c['preuve'], c['action'], c['cle']))
    base.execute('insert into journal_actions values (?,?,?)', (collecteur.maintenant(), f'agent-{mode}', f'{len(cartes)} carte(s)'))
    base.commit()
    base.close()


def main():
    analyseur = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    groupe = analyseur.add_mutually_exclusive_group(required=True)
    groupe.add_argument('--alertes', action='store_true')
    groupe.add_argument('--veille', action='store_true')
    analyseur.add_argument('--a-blanc', action='store_true', help="afficher sans écrire dans la base")
    options = analyseur.parse_args()
    mode = 'alertes' if options.alertes else 'veille'
    texte = consigne(mode)
    if options.a_blanc:
        print(texte, '\n' + '=' * 80)
    debut = datetime.datetime.now()
    try:
        brut, reponse = lancer_claude(texte, mode)
    except Exception as erreur:
        base = collecteur.ouvrir()
        base.execute('insert into journal_actions values (?,?,?)', (collecteur.maintenant(), f'agent-{mode}', f'ÉCHEC {erreur}'[:400]))
        base.commit()
        raise
    cartes = [v for v in (valider(c, mode) for c in extraire_cartes(brut)) if v]
    duree = (datetime.datetime.now() - debut).seconds
    if options.a_blanc:
        print(brut, '\n' + '=' * 80)
        print(json.dumps(cartes, ensure_ascii=False, indent=1))
    else:
        ecrire(cartes, mode)
    print(f"{datetime.datetime.now():%H:%M:%S} agent {mode} : {len(cartes)} carte(s) en {duree} s, "
          f"{reponse.get('num_turns')} tour(s)" + (" (à blanc, rien écrit)" if options.a_blanc else ''), flush=True)


if __name__ == '__main__':
    main()
