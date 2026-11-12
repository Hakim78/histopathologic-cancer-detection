"""Gervis, le tableau de bord : sert la page et expose la base du collecteur.

    py -3.12 supervision/tableau.py              # http://127.0.0.1:8200

Trois routes : la page (avatar + zones), /api/etat (dernières mesures, séries, suggestions), /api/action
(bouton « Fais-le » : liste blanche du collecteur, journalisée), /api/vu (marque une suggestion comme vue).
Rien d'autre : le tableau ne calcule rien, il montre ce que le collecteur a mesuré, et quand.
"""
import datetime
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
import collecteur  # noqa: E402

application = FastAPI(title='Gervis')
application.mount('/web', StaticFiles(directory=str(ICI / 'web')), name='web')


def lire():
    base = sqlite3.connect(f'file:{collecteur.BASE}?mode=ro', uri=True)
    base.row_factory = sqlite3.Row
    return base


@application.get('/')
def page():
    return FileResponse(ICI / 'web' / 'index.html')


@application.get('/api/etat')
def etat():
    base = lire()
    dernieres = {}
    for ligne in base.execute("""select m.* from mesures m join (select source, cle, max(horodatage) h from mesures
                                 group by source, cle) d on d.source=m.source and d.cle=m.cle and d.h=m.horodatage"""):
        dernieres[f"{ligne['source']}.{ligne['cle']}"] = {
            'valeur': ligne['valeur'], 'texte': ligne['texte'], 'horodatage': ligne['horodatage'],
            'detail': json.loads(ligne['detail']) if ligne['detail'] else None}
    series = {}
    for cle in ('extraction.lames_faites', 'poste.disque_libre_go', 'copilote.questions_archivees'):
        source, nom = cle.split('.')
        series[cle] = [dict(l) for l in base.execute(
            'select horodatage, valeur from mesures where source=? and cle=? and valeur is not null order by horodatage',
            (source, nom))]
    banc = [dict(l) for l in base.execute("""select texte, max(case when cle='banc_fautives' then valeur end) fautives,
                   max(case when cle='banc_legitimes' then valeur end) legitimes,
                   min(coalesce(json_extract(detail, '$.debut'), 0)) debut from mesures where source='copilote'
                   and cle in ('banc_fautives','banc_legitimes') group by texte""")]
    # L'ordre des versions est celui du nom (v1 … v9), pas celui de l'import dans MLflow : la référence v1 a été
    # importée après coup et se classerait dernière par la date.
    banc.sort(key=lambda b: (int((re.search(r'\bv(\d+)', b['texte']) or [0, 0])[1]), b['debut']))
    suggestions = [dict(l) for l in base.execute(
        'select * from suggestions order by vue, gravite desc, horodatage desc')]
    actions = [dict(l) for l in base.execute('select * from journal_actions order by horodatage desc limit 20')]
    base.close()
    # Les notes de veille existantes (veille/AAAA-MM-JJ-sujet.md), en attendant l'agent qui écrira dans la base.
    veille = []
    for note in sorted((collecteur.RACINE / 'veille').glob('*.md'), reverse=True)[:8]:
        date, _, sujet = note.stem.partition('-')
        date = note.stem[:10] if note.stem[:4].isdigit() else ''
        titre = next((l[2:].strip() for l in note.read_text(encoding='utf-8', errors='replace').splitlines()
                      if l.startswith('# ')), note.stem[11:].replace('-', ' '))
        veille.append({'date': date, 'titre': titre[:90], 'fichier': note.name})
    return {'maintenant': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
            'mesures': dernieres, 'series': series, 'banc': banc, 'suggestions': suggestions, 'actions': actions,
            'actions_autorisees': sorted(collecteur.ACTIONS_AUTORISEES), 'veille': veille}


class Action(BaseModel):
    nom: str


@application.post('/api/action')
def action(demande: Action):
    return {'resultat': collecteur.executer_action(demande.nom)}


class Vue(BaseModel):
    id: int


@application.post('/api/vu')
def vu(demande: Vue):
    base = sqlite3.connect(collecteur.BASE)
    base.execute('update suggestions set vue=1 where id=?', (demande.id,))
    base.commit()
    base.close()
    return {'ok': True}


@application.post('/api/collecter')
def collecter_maintenant():
    collecteur.collecter()
    return JSONResponse({'ok': True})


if __name__ == '__main__':
    import uvicorn
    os.chdir(ICI)
    uvicorn.run(application, host='127.0.0.1', port=int(os.environ.get('GERVIS_PORT', '8200')))
