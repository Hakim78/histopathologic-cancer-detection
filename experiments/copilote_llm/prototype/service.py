"""Service web du copilote : une seule prise entre la visionneuse et un serveur de modèle.

Le copilote ne connaît qu'une API, compatible OpenAI. Trois sources possibles, essayées dans l'ordre que
l'établissement déclare dans COPILOTE_MODES :
  - site      : serveur de modèle sur le réseau de l'hôpital (llama.cpp sans GPU, vLLM avec GPU) ;
  - cloud     : hébergeur certifié HDS. Seulement s'il figure dans COPILOTE_MODES : on ne bascule jamais
                vers l'extérieur sans une décision écrite de l'établissement ;
  - extractif : moteur sans modèle, toujours disponible, rien ne sort.
Un mode injoignable, ou dont la réponse est rejetée par le validateur, passe la main au suivant. Chaque
tentative est journalisée, et la réponse dit quel moteur a répondu.

Autotest au démarrage : le banc des garde-fous (faits figés) doit atteindre les minimums de
reference_garde_fous.json. Sinon le service refuse de répondre (503) et /sante dit pourquoi. C'est la
même mesure que dans MLflow : un établissement peut vérifier, sur son propre serveur, que le copilote
installé est celui qui a été évalué.

  uvicorn service:app --host 0.0.0.0 --port 8100

Variables : COPILOTE_MODES (« site,extractif »), COPILOTE_URL_SITE, COPILOTE_MODELE_SITE, COPILOTE_URL_CLOUD,
COPILOTE_MODELE_CLOUD, COPILOTE_CLE_CLOUD, COPILOTE_JOURNAL_LOGICIEL (base d'audit de Pathos Pro),
COPILOTE_JOURNAL (journal du copilote), COPILOTE_SAVOIR (« aucun », « local » ; « ligne » interroge Europe PMC
et n'a de sens que si le réseau le permet).
"""
import html
import json
import os
import threading
import time

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import banc_validateur
import copilote

ICI = os.path.dirname(os.path.abspath(__file__))
MODES = [m.strip() for m in os.environ.get('COPILOTE_MODES', 'site,extractif').split(',') if m.strip()]
SERVEURS = {
    'site': (os.environ.get('COPILOTE_URL_SITE'), os.environ.get('COPILOTE_MODELE_SITE'), None),
    'cloud': (os.environ.get('COPILOTE_URL_CLOUD'), os.environ.get('COPILOTE_MODELE_CLOUD'), os.environ.get('COPILOTE_CLE_CLOUD')),
}
JOURNAL_LOGICIEL = os.environ.get('COPILOTE_JOURNAL_LOGICIEL', copilote.JOURNAL_LOGICIEL)
JOURNAL = os.environ.get('COPILOTE_JOURNAL', copilote.JOURNAL_COPILOTE)
SAVOIR = os.environ.get('COPILOTE_SAVOIR', 'aucun')
VERROU_JOURNAL = threading.Lock()

inconnus = [m for m in MODES if m not in ('site', 'cloud', 'extractif')]
if inconnus:
    raise SystemExit(f'COPILOTE_MODES : mode inconnu {inconnus} (site, cloud, extractif)')


def autotest():
    """Le banc des garde-fous, comparé aux minimums de référence."""
    with open(os.path.join(ICI, 'reference_garde_fous.json'), encoding='utf-8') as flux:
        minimums = json.load(flux)['minimums']
    mesures = banc_validateur.mesures(banc_validateur.passer_le_banc())
    detail, echecs = {}, []
    for cle, m in mesures.items():
        taux = m['conformes'] / m['total'] if m['total'] else 0.0
        detail[cle] = {'conformes': m['conformes'], 'total': m['total'], 'taux': round(taux, 4), 'minimum': minimums.get(cle)}
        if cle in minimums and taux < minimums[cle]:
            echecs.append(f"{m['libelle']} : {m['conformes']}/{m['total']}, minimum {minimums[cle]:.0%}")
    return {'reussi': not echecs, 'echecs': echecs, 'mesures': detail, 'horodatage': time.strftime('%Y-%m-%dT%H:%M:%S')}


AUTOTEST = autotest()


def joignable(mode):
    url, _, cle = SERVEURS[mode]
    if not url:
        return False
    try:
        entetes = {'Authorization': f'Bearer {cle}'} if cle else {}
        return requests.get(url.rstrip('/') + '/models', headers=entetes, timeout=3).ok
    except requests.RequestException:
        return False


def journaliser(entree):
    with VERROU_JOURNAL, open(JOURNAL, 'a', encoding='utf-8') as flux:
        flux.write(json.dumps(entree, ensure_ascii=False) + '\n')


class Question(BaseModel):
    question: str
    lame: str | None = None
    analyse_id: int | None = None


app = FastAPI(title='Copilote Pathos Pro', docs_url=None, redoc_url=None)


@app.get('/sante')
def sante():
    serveurs = {m: joignable(m) for m in MODES if m != 'extractif'}
    corps = {'etat': 'pret' if AUTOTEST['reussi'] else 'refuse', 'modes': MODES, 'serveurs_joignables': serveurs,
             'autotest': AUTOTEST, 'savoir': SAVOIR}
    if not AUTOTEST['reussi']:
        raise HTTPException(503, corps)
    return corps


@app.post('/question')
def question(entree: Question):
    if not AUTOTEST['reussi']:
        raise HTTPException(503, {'raison': "autotest des garde-fous en échec", 'echecs': AUTOTEST['echecs']})
    debut = time.perf_counter()
    faits, identifiant, trace = copilote.fiche_complete(entree.question, entree.lame, entree.analyse_id, SAVOIR,
                                                        JOURNAL_LOGICIEL)
    index = {f.id: f for f in faits}
    tentatives, retenue = [], None
    for mode in MODES:
        essai = {'mode': mode}
        t0 = time.perf_counter()
        try:
            if mode == 'extractif':
                brut = copilote.repondre(entree.question, faits)
            else:
                url, modele, cle = SERVEURS[mode]
                if not url:
                    raise RuntimeError(f'aucune URL configurée pour le mode {mode}')
                brut = copilote.repondre(entree.question, faits, 'serveur', url, modele, cle)
                essai['modele'] = modele
        except Exception as erreur:                        # injoignable, délai dépassé : on passe au suivant
            essai.update(erreur=f'{type(erreur).__name__}: {erreur}'[:200], secondes=round(time.perf_counter() - t0, 2))
            tentatives.append(essai)
            continue
        valide, motifs = copilote.valider(brut, faits)
        essai.update(valide=valide, motifs=motifs, secondes=round(time.perf_counter() - t0, 2), reponse_brute=brut)
        tentatives.append(essai)
        if valide:
            retenue = (mode, brut)
            break
    reponse = retenue[1] if retenue else copilote.SILENCE
    cites = sorted(set(copilote.CITATION.findall(reponse)) & set(index)) if retenue else []
    resultat = {
        'reponse': reponse,
        'moteur': retenue[0] if retenue else 'silence',
        'faits_cites': [{'id': c, 'texte': index[c].texte, 'source': index[c].source} for c in cites],
        'tentatives': tentatives,
        'secondes': round(time.perf_counter() - debut, 2),
    }
    journaliser({'horodatage': time.strftime('%Y-%m-%dT%H:%M:%S'), 'question': entree.question, 'lame': entree.lame,
                 'analyse_id': identifiant, 'savoir': trace, **resultat})
    return resultat


PAGE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Copilote Pathos Pro</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1b2430;background:#fafbfc}
 .avis{background:#eef4fb;border-left:4px solid #3b6ea5;padding:.7rem 1rem;margin-bottom:1rem}
 .etat{font-size:.9rem;color:#4a5563}
 textarea{width:100%;min-height:4rem;font:inherit;padding:.5rem}
 input{font:inherit;padding:.3rem;width:16rem}
 button{font:inherit;padding:.5rem 1.2rem;margin-top:.5rem;cursor:pointer}
 .reponse{background:#fff;border:1px solid #d5dbe3;padding:1rem;margin-top:1rem;white-space:pre-wrap}
 .fait{font-size:.9rem;border-top:1px solid #e3e7ed;padding:.4rem 0}
 .fait b{color:#3b6ea5}
</style></head><body>
<h1>Copilote Pathos Pro</h1>
<div class="avis"><b>Vous échangez avec un système d'intelligence artificielle.</b> Chaque phrase de la réponse
doit citer un fait du journal ou d'un référentiel, sinon elle est effacée. Le copilote ne propose ni diagnostic,
ni stade, ni traitement : la décision appartient au pathologiste.</div>
<p class="etat">Modes dans l'ordre : __MODES__. Autotest des garde-fous : __AUTOTEST__.</p>
<label>Lame (facultatif) <input id="lame" placeholder="par exemple lame_A_ganglion"></label>
<textarea id="question" placeholder="Votre question sur l'analyse ou les référentiels"></textarea>
<button id="envoyer">Demander</button>
<div id="sortie"></div>
<script>
const echapper = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
document.getElementById('envoyer').onclick = async () => {
  const sortie = document.getElementById('sortie');
  sortie.innerHTML = '<p class="etat">Recherche des faits et génération en cours…</p>';
  const corps = {question: document.getElementById('question').value, lame: document.getElementById('lame').value || null};
  const r = await fetch('question', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(corps)});
  const d = await r.json();
  if (!r.ok) { sortie.innerHTML = '<div class="reponse">' + echapper(JSON.stringify(d.detail)) + '</div>'; return; }
  let faits = d.faits_cites.map(f => '<div class="fait"><b>[' + echapper(f.id) + ']</b> ' + echapper(f.texte) +
      (f.source ? ' <i>(' + echapper(f.source) + ')</i>' : '') + '</div>').join('');
  sortie.innerHTML = '<div class="reponse">' + echapper(d.reponse) + '</div><p class="etat">Moteur : ' + echapper(d.moteur) +
      ', ' + d.secondes + ' s</p>' + (faits ? '<h3>Faits cités, mot pour mot</h3>' + faits : '');
};
</script></body></html>"""


@app.get('/', response_class=HTMLResponse)
def accueil():
    etat = 'réussi' if AUTOTEST['reussi'] else 'ÉCHEC, le copilote ne répondra pas'
    return PAGE.replace('__MODES__', html.escape(' puis '.join(MODES))).replace('__AUTOTEST__', html.escape(etat))
