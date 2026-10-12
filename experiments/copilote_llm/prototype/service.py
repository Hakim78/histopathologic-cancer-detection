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
COPILOTE_MODELE_CLOUD, COPILOTE_CLE_CLOUD, COPILOTE_MODES_GENERALES (étage cloud des questions générales : mistral, bedrock), MISTRAL_API_KEY, AWS_ACCESS_KEY_ID et AWS_SECRET_ACCESS_KEY, COPILOTE_JOURNAL_LOGICIEL (base d'audit de Pathos Pro),
COPILOTE_JOURNAL (journal du copilote), COPILOTE_TRACES (« langfuse » : traces.py, démonstration seulement), COPILOTE_SAVOIR (« aucun », « local » ; « ligne » interroge Europe PMC
et n'a de sens que si le réseau le permet), COPILOTE_COMPETENCES (« 1 » par défaut : fiche ciblée par les
compétences métier, competences.py ; « 0 » : fiche complète).
"""
import json
import os
import threading
import time

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import banc_validateur
import competences
import copilote
import outils
import traces

ICI = os.path.dirname(os.path.abspath(__file__))
def liste(nom, defaut):
    return [m.strip() for m in os.environ.get(nom, defaut).split(',') if m.strip()]


# Deux étages (10 octobre 2026). Une question sur la LAME (sa fiche contient des faits d'analyse ou de décision) suit
# COPILOTE_MODES : le modèle de l'hôpital, puis le moteur sans modèle ; rien ne sort. Une question GÉNÉRALE (sa fiche
# ne contient que référentiels, corpus, littérature et compteurs du journal) peut suivre COPILOTE_MODES_GENERALES, où
# l'établissement a le droit de déclarer un modèle de pointe dans le cloud européen : « mistral » (API Mistral, Paris,
# compatible OpenAI ; ministral-14b-latest par défaut : le plan gratuit Experiment met Medium, Small et Large à zéro requête par minute ; 14B hébergé avec compétences = 14/15 sur les questions nouvelles, 10 oct. 2026) ou « bedrock » (Claude via Amazon Bedrock, profil d'inférence européen). Le filtre à lexique de
# savoir.py et l'absence de fait d'analyse garantissent qu'aucune donnée de lame ou de patient n'y part.
MODES = liste('COPILOTE_MODES', 'site,extractif')
MODES_GENERALES = liste('COPILOTE_MODES_GENERALES', ','.join(MODES))
SERVEURS = {
    # mode : (type de moteur, URL ou région, modèle, clé)
    'site': ('serveur', os.environ.get('COPILOTE_URL_SITE'), os.environ.get('COPILOTE_MODELE_SITE'), None),
    'cloud': ('serveur', os.environ.get('COPILOTE_URL_CLOUD'), os.environ.get('COPILOTE_MODELE_CLOUD'), os.environ.get('COPILOTE_CLE_CLOUD')),
    'mistral': ('serveur', os.environ.get('MISTRAL_URL', 'https://api.mistral.ai/v1'), os.environ.get('MISTRAL_MODELE', 'ministral-14b-latest'),
                os.environ.get('MISTRAL_API_KEY')),
    'bedrock': ('bedrock', os.environ.get('AWS_REGION', 'eu-central-1'), os.environ.get('BEDROCK_MODELE', 'eu.anthropic.claude-sonnet-5-5'),
                os.environ.get('AWS_SECRET_ACCESS_KEY')),
}
JOURNAL_LOGICIEL = os.environ.get('COPILOTE_JOURNAL_LOGICIEL', copilote.JOURNAL_LOGICIEL)
JOURNAL = os.environ.get('COPILOTE_JOURNAL', copilote.JOURNAL_COPILOTE)
SAVOIR = os.environ.get('COPILOTE_SAVOIR', 'aucun')
# Mesuré le 8 octobre 2026 sans modèle : 33/35 avec ou sans, 10/15 contre 6/15 sur des questions jamais vues, et
# un prompt deux à dix fois plus court.
COMPETENCES = os.environ.get('COPILOTE_COMPETENCES', '1') != '0'
VERROU_JOURNAL = threading.Lock()

inconnus = [m for m in MODES + MODES_GENERALES if m not in ('site', 'cloud', 'mistral', 'bedrock', 'extractif')]
if inconnus:
    raise SystemExit(f'COPILOTE_MODES : mode inconnu {inconnus} (site, cloud, mistral, bedrock, extractif)')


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
    genre, url, _, cle = SERVEURS[mode]
    if not url:
        return False
    if genre == 'bedrock':
        return bool(cle and os.environ.get('AWS_ACCESS_KEY_ID'))      # pas d'appel : l'identité suffit à dire « configuré »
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
    utilisateur: str | None = None        # pseudonyme (empreinte), jamais un nom : pour le suivi par praticien
    origine: str | None = None            # visionneuse, page, api


class Retour(BaseModel):
    trace_id: str
    utile: bool
    commentaire: str | None = None


app = FastAPI(title='Copilote Pathos Pro', docs_url=None, redoc_url=None, on_shutdown=[traces.arreter])


@app.get('/sante')
def sante():
    serveurs = {m: joignable(m) for m in dict.fromkeys(MODES + MODES_GENERALES) if m != 'extractif'}
    corps = {'etat': 'pret' if AUTOTEST['reussi'] else 'refuse', 'modes': MODES, 'modes_generales': MODES_GENERALES,
             'serveurs_joignables': serveurs, 'modeles': {m: SERVEURS[m][2] for m in serveurs}, 'autotest': AUTOTEST,
             'savoir': SAVOIR}
    if not AUTOTEST['reussi']:
        raise HTTPException(503, corps)
    return corps


@app.post('/question')
def question(entree: Question):
    if not AUTOTEST['reussi']:
        raise HTTPException(503, {'raison': "autotest des garde-fous en échec", 'echecs': AUTOTEST['echecs']})
    with traces.question(entree.question, entree.lame, entree.analyse_id, entree.utilisateur, entree.origine) as suivi:
        return repondre(entree, suivi)


def repondre(entree, suivi):
    debut = time.perf_counter()
    faits, identifiant, trace = copilote.fiche_complete(entree.question, entree.lame, entree.analyse_id, SAVOIR,
                                                        JOURNAL_LOGICIEL)
    noms, consigne = [], None
    if COMPETENCES:
        faits, noms, consigne = competences.cibler(entree.question, faits)
    suivi.fiche(faits, trace, noms, consigne, len(faits))
    index = {f.id: f for f in faits}
    # Question sur la lame, ou question générale ? Décidé sur la fiche réellement envoyée, pas sur des mots.
    generale = not any(f.id[:1] in ('A', 'D') for f in faits)
    modes = MODES_GENERALES if generale else MODES
    tentatives, retenue = [], None
    for mode in modes:
        essai = {'mode': mode}
        t0 = time.perf_counter()
        try:
            if mode == 'extractif':
                brut = copilote.repondre(entree.question, faits)
            else:
                genre, url, modele, cle = SERVEURS[mode]
                if not url or (mode in ('mistral', 'bedrock') and not cle):
                    raise RuntimeError(f'mode {mode} non configuré (URL ou clé absente)')
                brut = copilote.repondre(entree.question, faits, genre, url, modele, cle, consigne=consigne)
                essai['modele'] = modele
        except Exception as erreur:                        # injoignable, délai dépassé : on passe au suivant
            essai.update(erreur=f'{type(erreur).__name__}: {erreur}'[:200], secondes=round(time.perf_counter() - t0, 2))
            tentatives.append(essai)
            suivi.tentative(essai)
            continue
        valide, motifs = copilote.valider(brut, faits)
        essai.update(valide=valide, motifs=motifs, secondes=round(time.perf_counter() - t0, 2), reponse_brute=brut)
        tentatives.append(essai)
        suivi.tentative(essai)
        if valide:
            # Pas de source affichée sur un refus ; la phrase de refus ajoutée après une réponse est retirée.
            retenue = (mode, copilote.SILENCE if motifs == ['silence'] else copilote.sans_silence_superflu(brut))
            break
    reponse = retenue[1] if retenue else copilote.SILENCE
    cites = sorted(set(copilote.citations(reponse)) & set(index)) if retenue else []
    resultat = {
        'reponse': reponse,
        'moteur': retenue[0] if retenue else 'silence',
        'silence': reponse == copilote.SILENCE,
        'faits_cites': [{'id': c, 'texte': index[c].texte, 'source': index[c].source} for c in cites],
        'tentatives': tentatives,
        'competences': noms,
        'faits_envoyes': len(faits),
        'generale': generale,
        'actions': outils.actions_pour(entree.question, faits) if retenue else [],
        'secondes': round(time.perf_counter() - debut, 2),
        'trace_id': suivi.identifiant,                     # None sans Langfuse ; sert au retour du pathologiste
    }
    journaliser({'horodatage': time.strftime('%Y-%m-%dT%H:%M:%S'), 'question': entree.question, 'lame': entree.lame,
                 'analyse_id': identifiant, 'savoir': trace, **resultat})
    suivi.fin(resultat)
    return resultat


@app.post('/retour')
def retour(entree: Retour):
    """Le pathologiste dit si la réponse lui a servi. Journalisé toujours, envoyé à Langfuse si les traces sont actives."""
    journaliser({'horodatage': time.strftime('%Y-%m-%dT%H:%M:%S'), 'retour': True, 'trace_id': entree.trace_id,
                 'utile': entree.utile, 'commentaire': entree.commentaire})
    return {'envoye': traces.retour(entree.trace_id, entree.utile, entree.commentaire)}


# Page de démonstration. Mêmes couleurs que la visionneuse (pathos/web/style.css), aucune ressource externe : elle
# doit marcher sur un réseau d'hôpital sans Internet. Tout texte venant du serveur passe par echapper().
PAGE = r"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Copilote Pathos Pro</title>
<style>
:root{
  --fond:#F2F2F2; --panneau:#FFFFFF; --bloc:#F7F6FA; --creux:#EFEDF4; --bordure:#E2DFEA; --bordure-douce:#EAE7F1;
  --texte:#121417; --second:#6B6676; --tertiaire:#77747F;
  --valide:rgb(51,160,79); --rejete:rgb(200,40,40); --selection:#5B3FB8; --alerte:#B9720F;
  --e1:4px; --e2:8px; --e3:12px; --e4:16px; --e5:24px; --rayon:10px; --rayon-interne:8px;
}
*{box-sizing:border-box}
[hidden]{display:none!important}
html,body{height:100%}
body{margin:0;display:flex;flex-direction:column;background:var(--fond);color:var(--texte);
  font:14px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
:where(button,input,textarea,summary):focus-visible{outline:2px solid var(--selection);outline-offset:2px}

.bandeau{display:flex;align-items:center;justify-content:space-between;gap:var(--e4);flex-wrap:wrap;
  padding:var(--e3) var(--e4);background:var(--panneau);border-bottom:1px solid var(--bordure-douce)}
.identite{display:flex;align-items:baseline;gap:var(--e2)}
.identite strong{font-size:15px;letter-spacing:.2px}
.identite span{color:var(--second)}
.etats{display:flex;gap:var(--e2);flex-wrap:wrap}
.pastille{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;font-size:12px;
  background:var(--bloc);border:1px solid var(--bordure-douce);color:var(--second)}
.pastille i{width:7px;height:7px;border-radius:50%;background:var(--tertiaire)}
.pastille.ok i{background:var(--valide)} .pastille.ko i{background:var(--rejete)} .pastille.attention i{background:var(--alerte)}

.avis{margin:0;padding:var(--e2) var(--e4);font-size:12px;color:var(--second);text-align:center;
  background:var(--bloc);border-bottom:1px solid var(--bordure-douce)}
.avis b{color:var(--texte);font-weight:600}

.fil{flex:1;overflow-y:auto;padding:var(--e5) var(--e4)}
.colonne{max-width:760px;margin:0 auto;display:flex;flex-direction:column;gap:var(--e4)}

.accueil{padding:var(--e5) 0}
.accueil h1{font-size:20px;font-weight:600;margin:0 0 var(--e2)}
.accueil p{margin:0 0 var(--e4);color:var(--second);max-width:60ch}
.exemples{display:flex;flex-wrap:wrap;gap:var(--e2)}
.exemple{font:inherit;font-size:13px;text-align:left;padding:var(--e2) var(--e3);border-radius:var(--rayon-interne);
  border:1px solid var(--bordure);background:var(--panneau);color:var(--texte);cursor:pointer}
.exemple:hover{border-color:var(--selection)}

.question{align-self:flex-end;max-width:85%;padding:var(--e2) var(--e3);border-radius:var(--rayon);
  background:var(--creux);white-space:pre-wrap}
.question small{display:block;color:var(--tertiaire);font-size:11px}

.carte{background:var(--panneau);border:1px solid var(--bordure-douce);border-radius:var(--rayon);padding:var(--e4)}
.entete{display:flex;align-items:center;gap:var(--e2);flex-wrap:wrap;margin-bottom:var(--e3);font-size:12px;color:var(--second)}
.moteur{display:inline-flex;align-items:center;gap:6px;padding:2px 8px;border-radius:999px;font-weight:600}
.moteur.modele{background:rgba(91,63,184,.10);color:var(--selection)}
.moteur.secours{background:rgba(185,114,15,.12);color:var(--alerte)}
.moteur.silence{background:var(--creux);color:var(--second)}
.texte{font-size:15px;line-height:1.65}
.cite{font:inherit;font-size:11px;font-weight:600;vertical-align:1px;margin-left:2px;padding:0 6px;border-radius:6px;
  border:1px solid var(--bordure);background:var(--bloc);color:var(--selection);cursor:pointer}
.cite:hover{border-color:var(--selection)}

.pourquoi{margin-top:var(--e3);padding:var(--e2) var(--e3);border-radius:var(--rayon-interne);font-size:13px;
  background:rgba(185,114,15,.08);color:var(--texte)}
.pourquoi summary{cursor:pointer;color:var(--alerte);font-weight:600}
.pourquoi ul{margin:var(--e2) 0 0;padding-left:var(--e5)}
.pourquoi pre{white-space:pre-wrap;font:12px/1.5 ui-monospace,Consolas,monospace;background:var(--panneau);
  border:1px solid var(--bordure-douce);border-radius:6px;padding:var(--e2);margin:var(--e2) 0 0}

.sources{margin-top:var(--e4);border-top:1px solid var(--bordure-douce);padding-top:var(--e3)}
.sources h2{font-size:11px;font-weight:600;letter-spacing:.6px;text-transform:uppercase;color:var(--tertiaire);margin:0 0 var(--e2)}
.source{display:grid;grid-template-columns:auto 1fr;gap:var(--e3);padding:var(--e2);border-radius:var(--rayon-interne);
  transition:background-color .6s}
.source.eclaire{background:rgba(91,63,184,.10)}
.source .id{font-size:11px;font-weight:600;color:var(--selection);padding-top:2px}
.source .origine{display:block;font-size:12px;color:var(--tertiaire)}

.attente{display:flex;align-items:center;gap:var(--e3);color:var(--second)}
.points{display:inline-flex;gap:4px}
.points i{width:6px;height:6px;border-radius:50%;background:var(--selection);opacity:.25;animation:pulse 1.2s infinite}
.points i:nth-child(2){animation-delay:.2s} .points i:nth-child(3){animation-delay:.4s}
@keyframes pulse{50%{opacity:1}}
@media (prefers-reduced-motion:reduce){.points i{animation:none;opacity:.6}.source{transition:none}}
.erreur{color:var(--rejete)}
.retour{display:flex;align-items:center;gap:var(--e2);margin-top:var(--e3);font-size:12px;color:var(--tertiaire)}
.retour button{font:inherit;font-size:12px;padding:3px 10px;border:1px solid var(--bordure);border-radius:999px;background:var(--panneau);cursor:pointer}
.retour button:hover{border-color:var(--selection);color:var(--selection)}

.saisie{background:var(--panneau);border-top:1px solid var(--bordure-douce);padding:var(--e3) var(--e4) var(--e4)}
.saisie .colonne{gap:var(--e2)}
.champ{display:flex;gap:var(--e2);align-items:flex-end;padding:var(--e2);border:1px solid var(--bordure);
  border-radius:var(--rayon);background:var(--panneau)}
.champ:focus-within{border-color:var(--selection)}
textarea{flex:1;border:0;resize:none;font:inherit;font-size:15px;line-height:1.5;padding:6px;max-height:160px;background:transparent;color:inherit}
textarea:focus{outline:none}
.envoyer{font:inherit;font-weight:600;padding:8px 16px;border:0;border-radius:var(--rayon-interne);
  background:var(--selection);color:#fff;cursor:pointer}
.envoyer:disabled{opacity:.45;cursor:default}
.options{display:flex;justify-content:space-between;gap:var(--e3);flex-wrap:wrap;font-size:12px;color:var(--tertiaire)}
.options input{font:inherit;padding:3px 8px;border:1px solid var(--bordure);border-radius:6px;width:15rem;max-width:60vw}
</style></head><body>

<header class="bandeau">
  <div class="identite"><strong>Pathos Pro</strong><span>Copilote</span></div>
  <div class="etats">
    <span class="pastille" id="etat-modele"><i></i>Modèle : vérification…</span>
    <span class="pastille" id="etat-garde"><i></i>Garde-fous : vérification…</span>
  </div>
</header>
<p class="avis"><b>Vous échangez avec un système d'intelligence artificielle.</b> Chaque phrase cite sa source, sinon elle
est effacée. Ni diagnostic, ni stade, ni traitement : la décision appartient au pathologiste.</p>

<main class="fil" id="fil"><div class="colonne" id="colonne">
  <section class="accueil" id="accueil">
    <h1>Une question sur l'analyse ou les référentiels ?</h1>
    <p>Le copilote répond seulement à partir des faits numérotés du journal du logiciel et des référentiels.
    Sous chaque réponse, les sources sont recopiées mot pour mot.</p>
    <div class="exemples">
      <button class="exemple">Qu'est-ce qu'une micrométastase ?</button>
      <button class="exemple" data-lame="P1_HE">Combien de tuiles ont été examinées et combien ont été retenues ?</button>
      <button class="exemple" data-lame="P1_HE">Une cellule tumorale isolée a-t-elle pu échapper au balayage en deux passes ?</button>
      <button class="exemple">Le logiciel est-il validé sur les curages axillaires ?</button>
    </div>
  </section>
</div></main>

<form class="saisie" id="formulaire"><div class="colonne">
  <div class="champ">
    <textarea id="question" rows="1" placeholder="Votre question" aria-label="Votre question"></textarea>
    <button class="envoyer" id="envoyer" type="submit">Demander</button>
  </div>
  <div class="options">
    <label>Lame <input id="lame" placeholder="facultatif, par exemple lame_A_ganglion"></label>
    <span>Entrée pour envoyer, Maj+Entrée pour aller à la ligne</span>
  </div>
</div></form>

<script>
const $ = id => document.getElementById(id);
const echapper = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const NOMS = {site: 'Modèle local', cloud: 'Modèle hébergé (HDS)', extractif: 'Sans modèle', silence: 'Pas de réponse sourcée'};
let modeles = {};
let numero = 0;

async function etat() {
  try {
    const r = await fetch('sante'); const d = await r.json(); const s = r.ok ? d : d.detail;
    modeles = s.modeles || {};
    const garde = $('etat-garde'), m = s.autotest.mesures;
    const resume = Object.values(m).map(x => x.conformes + '/' + x.total).join(', ');
    garde.className = 'pastille ' + (s.autotest.reussi ? 'ok' : 'ko');
    garde.lastChild.textContent = s.autotest.reussi ? 'Garde-fous vérifiés au démarrage' : 'Garde-fous en échec : copilote bloqué';
    garde.title = 'Banc des garde-fous : ' + resume;
    const ext = Object.keys(s.serveurs_joignables), mod = $('etat-modele');
    if (!ext.length) { mod.className = 'pastille'; mod.lastChild.textContent = 'Sans modèle (choix de l’établissement)'; }
    else {
      const pret = ext.find(k => s.serveurs_joignables[k]);
      mod.className = 'pastille ' + (pret ? 'ok' : 'attention');
      mod.lastChild.textContent = pret ? NOMS[pret] + ' prêt · ' + (modeles[pret] || '') : 'Modèle injoignable : réponses sans modèle';
    }
  } catch (e) { $('etat-modele').lastChild.textContent = 'Service injoignable'; }
}

function avecCitations(texte, prefixe) {
  return echapper(texte).replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/\s*\[([A-Z][A-Z0-9.]*(?:\s*[,;]\s*[A-Z][A-Z0-9.]*)*)\]/g, (_, groupe) => groupe.split(/\s*[,;]\s*/)
      .map(id => '<button class="cite" data-cible="' + prefixe + id + '" title="Voir la source">' + id + '</button>').join(''));
}

function pourquoi(d) {
  const essais = d.tentatives.filter(t => t.mode !== 'extractif');
  if (!essais.length || d.moteur === 'site' || d.moteur === 'cloud') return '';
  const lignes = essais.map(t => {
    const nom = NOMS[t.mode] + (t.modele ? ' (' + t.modele + ')' : '');
    if (t.erreur) return '<li>' + echapper(nom) + ' : injoignable ou trop lent (' + echapper(t.erreur.split(':')[0]) + ', ' + t.secondes + ' s).</li>';
    return '<li>' + echapper(nom) + ' a répondu en ' + t.secondes + ' s, mais le validateur a refusé sa réponse : ' +
      echapper((t.motifs || []).join(' ; ')) + '<pre>' + echapper(t.reponse_brute) + '</pre></li>';
  }).join('');
  return '<details class="pourquoi"><summary>Pourquoi le modèle n’a pas répondu ?</summary><ul>' + lignes + '</ul></details>';
}

function carte(d) {
  const n = ++numero, p = 'r' + n + '-';
  const classe = d.moteur === 'site' || d.moteur === 'cloud' ? 'modele' : (d.moteur === 'extractif' ? 'secours' : 'silence');
  const nom = NOMS[d.moteur] + (modeles[d.moteur] ? ' · ' + modeles[d.moteur] : '');
  const sources = d.faits_cites.map(f => '<div class="source" id="' + p + echapper(f.id) + '"><span class="id">' + echapper(f.id) +
    '</span><div>' + echapper(f.texte) + (f.source ? '<span class="origine">' + echapper(f.source) + '</span>' : '') + '</div></div>').join('');
  return '<div class="entete"><span class="moteur ' + classe + '">' + echapper(nom) + '</span><span>' + d.secondes + ' s</span>' +
    (d.competences && d.competences.length ? '<span title="Compétences métier appliquées">' + echapper(d.competences.join(', ')) + '</span>' : '') +
    '</div>' +
    '<div class="texte">' + avecCitations(d.reponse, p) + '</div>' + pourquoi(d) +
    (sources ? '<div class="sources"><h2>Sources, mot pour mot</h2>' + sources + '</div>' : '') +
    (d.trace_id ? '<div class="retour" data-trace="' + echapper(d.trace_id) + '"><span>Cette réponse vous a-t-elle servi ?</span>' +
      '<button class="utile" data-utile="1">Oui</button><button class="utile" data-utile="0">Non</button></div>' : '');
}

async function demander(texte) {
  texte = texte.trim(); if (!texte) return;
  $('accueil').hidden = true;
  const lame = $('lame').value.trim() || null;
  const q = document.createElement('div'); q.className = 'question';
  q.innerHTML = echapper(texte) + (lame ? '<small>lame ' + echapper(lame) + '</small>' : '');
  const c = document.createElement('div'); c.className = 'carte';
  const debut = Date.now();
  c.innerHTML = '<div class="attente"><span class="points"><i></i><i></i><i></i></span><span id="minuteur">Recherche des faits, puis rédaction…</span></div>';
  $('colonne').append(q, c); c.scrollIntoView({behavior: 'smooth', block: 'end'});
  const minuteur = setInterval(() => { const m = c.querySelector('#minuteur'); if (m) m.textContent = 'Rédaction en cours · ' + Math.round((Date.now() - debut) / 1000) + ' s'; }, 1000);
  $('envoyer').disabled = true; $('question').value = ''; ajuster();
  try {
    const r = await fetch('question', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question: texte, lame, origine: 'page'})});
    const d = await r.json();
    c.innerHTML = r.ok ? carte(d) : '<p class="erreur">Le copilote a refusé de répondre : ' + echapper(JSON.stringify(d.detail)) + '</p>';
  } catch (e) {
    c.innerHTML = '<p class="erreur">Service injoignable. Vérifiez qu’il tourne, puis réessayez.</p>';
  } finally {
    clearInterval(minuteur); $('envoyer').disabled = false; $('question').focus();
    c.scrollIntoView({behavior: 'smooth', block: 'nearest'});
  }
}

function ajuster() { const t = $('question'); t.style.height = 'auto'; t.style.height = t.scrollHeight + 'px'; }

$('formulaire').addEventListener('submit', e => { e.preventDefault(); demander($('question').value); });
$('question').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); if (!$('envoyer').disabled) demander($('question').value); } });
$('question').addEventListener('input', ajuster);
// Une question sur « la lame » n'a de faits à citer que si une lame est désignée : l'exemple la renseigne.
document.querySelectorAll('.exemple').forEach(b => b.addEventListener('click', () => {
  if (b.dataset.lame) $('lame').value = b.dataset.lame;
  demander(b.textContent);
}));
$('colonne').addEventListener('click', async e => {
  const u = e.target.closest('.utile');
  if (u) {
    const bloc = u.closest('.retour');
    const commentaire = u.dataset.utile === '0' ? (prompt('Qu’est-ce qui manquait ou était faux ? (facultatif)') || null) : null;
    const r = await fetch('retour', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({trace_id: bloc.dataset.trace, utile: u.dataset.utile === '1', commentaire})});
    bloc.innerHTML = '<span>' + (r.ok ? 'Merci, retour enregistré.' : 'Retour non enregistré.') + '</span>';
    return;
  }
  const b = e.target.closest('.cite'); if (!b) return;
  const cible = document.getElementById(b.dataset.cible); if (!cible) return;
  cible.scrollIntoView({behavior: 'smooth', block: 'center'});
  cible.classList.add('eclaire'); setTimeout(() => cible.classList.remove('eclaire'), 1400);
});
etat(); $('question').focus();
</script></body></html>"""


@app.get('/', response_class=HTMLResponse)
def accueil():
    return PAGE
