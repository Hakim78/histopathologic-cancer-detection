"""Ouverture et fermeture des lames : bascules rapides, lame illisible, liste
reconstruite pendant qu'une lame est ouverte, ouverture a la main depuis un disque.

Le serveur doit tourner : py -3.12 -m pathos.serveur --lames lames_demo --port 8000
Lancer :  py -3.12 tests/test_ouverture_lames.py
"""
import json
import os
import shutil
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SORTIE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'captures', 'ouverture')
os.makedirs(SORTIE, exist_ok=True)
BASE = 'http://127.0.0.1:8000'
DEMO = os.path.join(RACINE, 'lames_demo')
FABRICANTS = os.path.join(RACINE, 'lames_fabricants')
constats = []


def constat(ok, libelle, detail=''):
    constats.append(ok)
    print(f"  {'OK   ' if ok else 'ECHEC'} {libelle}" + (f"  [{detail}]" if detail else ''))


def api(chemin, corps=None, methode=None):
    donnees = json.dumps(corps).encode() if corps is not None else None
    requete = urllib.request.Request(BASE + chemin, data=donnees, method=methode,
                                     headers={'Content-Type': 'application/json'} if donnees else {})
    with urllib.request.urlopen(requete, timeout=120) as reponse:
        return json.load(reponse)


def etat_client(page):
    return page.evaluate('''({
      lame: etat.lame, index: etat.index, infosNom: etat.infos && etat.infos.nom,
      ariane: document.querySelector("#fil-ariane").innerText,
      chargement: document.querySelector("#chargement-lame").hidden,
      position: document.querySelector("#position-lame").innerText,
      actives: [...document.querySelectorAll("#liste-lames li.active")].map(e => e.dataset.position),
      alertes: document.querySelector("#alertes-qualite").innerText,
    })''')


with sync_playwright() as p:
    nav = p.chromium.launch()
    page = nav.new_page(viewport={'width': 1440, 'height': 900})
    erreurs = []
    page.on('pageerror', lambda e: erreurs.append(str(e)[:200]))
    page.goto(BASE, wait_until='networkidle')
    page.wait_for_timeout(1000)
    page.fill('#accueil-operateur', 'Hakim Djaalal')
    page.fill('#accueil-fonction', 'Interne en pathologie')
    page.click('#accueil-session button[type=submit]')
    page.wait_for_timeout(3000)

    print('\n=== 1. BASCULES RAPIDES ===')
    lignes = page.query_selector_all('#liste-lames li[data-position]')
    lignes[-1].click()
    page.wait_for_timeout(40)
    lignes[0].click()
    page.wait_for_timeout(3500)
    e = etat_client(page)
    constat(e['infosNom'] in e['lame'], "La derniere lame demandee gagne", f"{e['lame']} / infos {e['infosNom']}")
    constat(e['chargement'], "Le voile de chargement est leve")

    print('\n=== 2. LAME ILLISIBLE ===')
    illisible = os.path.join(DEMO, 'illisible_test.bif')
    shutil.copy(os.path.join(FABRICANTS, 'Ventana-1.bif'), illisible)
    page.evaluate('chargerListeLames().then(peuplerListeLames)')
    page.wait_for_timeout(3500)
    ligne = page.query_selector('#liste-lames li:has-text("illisible_test")')
    constat(ligne is not None, "La lame illisible est listee")
    constat(ligne is not None and 'illisible' in (ligne.get_attribute('class') or ''),
            "Sa ligne porte la marque illisible avant le clic")
    ligne.click()
    page.wait_for_timeout(2500)
    e = etat_client(page)
    constat(e['chargement'], "Le voile ne reste pas affiche apres le refus")
    constat('illisible' in e['ariane'].lower(), "Le fil d'ariane dit illisible", e['ariane'].replace('\n', ' · '))
    constat('LEFT' in e['alertes'] or 'ouvrir' in e['alertes'].lower(), "Le motif du lecteur est affiche", e['alertes'][:120])
    page.screenshot(path=os.path.join(SORTIE, '02_illisible.png'))
    page.set_viewport_size({'width': 1300, 'height': 850})     # redimensionner sans lame lisible
    page.wait_for_timeout(600)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.query_selector_all('#liste-lames li[data-position]')[0].click()
    page.wait_for_timeout(3000)
    e = etat_client(page)
    constat(e['infosNom'] in e['lame'] and e['chargement'] and 'illisible' not in e['ariane'].lower(),
            "Une lame saine se rouvre proprement apres le refus", e['ariane'].replace('\n', ' · '))
    os.remove(illisible)

    print('\n=== 3. LISTE RECONSTRUITE PENDANT UNE LAME OUVERTE ===')
    page.query_selector_all('#liste-lames li[data-position]')[2].click()
    page.wait_for_timeout(2500)
    avant = etat_client(page)
    ajout = os.path.join(DEMO, 'AAA_en_tete.svs')
    shutil.copy(os.path.join(FABRICANTS, 'CMU-1-Small-Region.svs'), ajout)
    page.evaluate('chargerListeLames().then(peuplerListeLames)')
    page.wait_for_timeout(3500)
    apres = etat_client(page)
    nom_a_index = page.evaluate('etat.lames[etat.index].nom')
    constat(apres['lame'] == avant['lame'] and nom_a_index == apres['lame'],
            "L'index suit la lame ouverte malgre une insertion en tete", f"{avant['index']} -> {apres['index']}")
    constat(apres['actives'] == [str(apres['index'])], "La ligne active est conservee", str(apres['actives']))
    constat(apres['position'].startswith(f"{apres['index'] + 1} /"), "La position est recalculee", apres['position'])
    os.remove(ajout)

    print('\n=== 4. OUVRIR UNE LAME A LA MAIN ===')
    for nom in list(api('/api/cas')['cas']):
        if nom.get('ouverte'):
            api('/api/ouvrir/' + urllib.request.quote(nom['libelle']), methode='DELETE')
    page.keyboard.press('Control+o')
    page.wait_for_timeout(1500)
    constat(page.evaluate('document.getElementById("dialogue-ouvrir").open'), "Ctrl+O ouvre le dialogue")
    page.fill('#ouvrir-saisie', FABRICANTS)
    page.click('#ouvrir-formulaire button[type=submit]')
    page.wait_for_timeout(1500)
    noms = page.evaluate('[...document.querySelectorAll("#ouvrir-entrees li .entree-nom")].map(e => e.innerText)')
    constat('CMU-1.ndpi' in noms and 'lame_native_dicom' in noms and 'CMU-1' not in noms,
            "Le dossier liste les lames et la serie DICOM, sans le dossier compagnon MIRAX", ', '.join(noms)[:160])
    page.screenshot(path=os.path.join(SORTIE, '04_dialogue.png'))
    page.click('#ouvrir-entrees li:has-text("CMU-1.ndpi")')
    constat(not page.evaluate('document.getElementById("ouvrir-valider").disabled'), "Choisir une lame arme le bouton Ouvrir")
    page.click('#ouvrir-valider')
    page.wait_for_timeout(4000)
    constat(not page.evaluate('document.getElementById("dialogue-ouvrir").open'), "Le dialogue se ferme")
    e = etat_client(page)
    constat(e['lame'] == 'ouvertes/CMU-1.ndpi' and e['infosNom'] == 'CMU-1' and e['chargement'],
            "La lame ouverte a la main est affichee", f"{e['lame']} / {e['infosNom']}")
    constat('CMU-1.ndpi' in e['ariane'] and 'ouvertes/' not in e['ariane'], "Le fil d'ariane la nomme sans prefixe", e['ariane'].replace('\n', ' · '))
    liste = page.inner_text('#liste-lames')
    constat('Ouvertes à la main' in liste and 'CMU-1.ndpi' in liste, "Elle figure dans le groupe Ouvertes a la main")
    page.screenshot(path=os.path.join(SORTIE, '04_ouverte.png'))

    print('\n=== 5. REFUS D UNE LAME ILLISIBLE A L OUVERTURE ===')
    page.click('#bouton-ouvrir')
    page.wait_for_timeout(1200)
    page.fill('#ouvrir-saisie', os.path.join(FABRICANTS, 'Ventana-1.bif'))
    page.click('#ouvrir-formulaire button[type=submit]')
    page.wait_for_timeout(1500)
    constat(page.evaluate('!!document.querySelector("#ouvrir-entrees li.choisie")'), "Un chemin de lame tape la designe dans son dossier")
    page.click('#ouvrir-valider')
    page.wait_for_timeout(2500)
    message = page.inner_text('#ouvrir-message')
    constat(page.evaluate('document.getElementById("dialogue-ouvrir").open') and 'LEFT' in message,
            "La lame refusee par le lecteur reste hors liste, avec le motif", message[:120])
    page.screenshot(path=os.path.join(SORTIE, '05_refus.png'))
    page.click('#ouvrir-annuler')
    page.wait_for_timeout(400)

    print('\n=== 6. PERSISTANCE ET RETRAIT ===')
    ouvertes = [c for c in api('/api/cas')['cas'] if c.get('ouverte')]
    constat(len(ouvertes) == 1 and ouvertes[0]['libelle'] == 'CMU-1.ndpi', "Le serveur memorise la lame ouverte", str([c['libelle'] for c in ouvertes]))
    registre = os.path.join(RACINE, 'journal', 'lames_ouvertes.json')
    constat(os.path.exists(registre) and 'CMU-1.ndpi' in open(registre, encoding='utf-8').read(),
            "Le registre des lames ouvertes est ecrit sur disque")
    recents = api('/api/parcourir?chemin=')['recents']
    constat(any(r['nom'] == 'CMU-1.ndpi' for r in recents), "Elle apparait dans les recentes")
    page.hover('#liste-lames li:has-text("CMU-1.ndpi")')
    page.click('#liste-lames li:has-text("CMU-1.ndpi") .retirer')
    page.wait_for_timeout(3000)
    liste = page.inner_text('#liste-lames')
    e = etat_client(page)
    constat('CMU-1.ndpi' not in liste, "Retirer l'enleve de la liste")
    constat(e['lame'] != 'ouvertes/CMU-1.ndpi' and e['infosNom'] and e['chargement'],
            "Une autre lame prend sa place", f"{e['lame']}")
    constat(not [c for c in api('/api/cas')['cas'] if c.get('ouverte')], "Le serveur l'a oubliee")

    print('\n=== BILAN ===')
    for err in erreurs[:8]:
        print('   ', err)
    constat(not erreurs, "Aucune erreur JavaScript")
    nav.close()

print(f"\n{sum(constats)}/{len(constats)} verifications reussies")
sys.exit(0 if all(constats) else 1)
