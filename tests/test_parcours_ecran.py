"""Parcours complet de Pathos Pro dans un navigateur reel, avec captures."""
import os
import sys

from playwright.sync_api import sync_playwright

SORTIE = (r'C:\Users\willi\AppData\Local\Temp\claude'
          r'\c--Users-willi-Documents-CNN-Cancer-classification'
          r'\147866b1-a499-44c3-a4bc-fcfa4c91febf\scratchpad\captures')
os.makedirs(SORTIE, exist_ok=True)

erreurs = []
constats = []


def constat(ok, libelle, detail=''):
    constats.append((ok, libelle, detail))
    print(f"  {'OK  ' if ok else 'ECHEC'} {libelle}" + (f"  [{detail}]" if detail else ''))


with sync_playwright() as p:
    navigateur = p.chromium.launch()
    page = navigateur.new_page(viewport={'width': 1600, 'height': 950},
                               device_scale_factor=2)
    page.on('console', lambda m: erreurs.append(f'{m.type}: {m.text}')
            if m.type == 'error' else None)
    page.on('pageerror', lambda e: erreurs.append(f'pageerror: {e}'))

    print('\n=== 1. ACCUEIL ===')
    page.goto('http://127.0.0.1:8000', wait_until='networkidle')
    page.wait_for_timeout(1200)
    page.screenshot(path=f'{SORTIE}\\01_accueil.png')

    constat(page.is_visible('#accueil'), "L'accueil s'affiche")
    constat(page.inner_text('#accueil-cas').strip() not in ('', '—'),
            "Le nombre de cas est renseigne", page.inner_text('#accueil-cas'))
    constat('parametres' in page.inner_text('#accueil-modele'),
            "L'empreinte du modele est affichee")
    constat(page.inner_text('#accueil-usage').strip() != '—',
            "La destination d'usage est affichee")

    print('\n=== 2. OUVERTURE DE SESSION ===')
    page.fill('#accueil-operateur', 'Hakim Djaalal')
    page.fill('#accueil-fonction', 'Interne en pathologie')
    page.click('#accueil-session button[type=submit]')
    page.wait_for_timeout(2500)
    page.screenshot(path=f'{SORTIE}\\02_interface.png')

    constat(page.is_hidden('#accueil'), "L'accueil disparait apres la session")
    constat(page.is_visible('#toile'), "La visionneuse est visible")

    print('\n=== 3. LISTE PAR CAS ===')
    entetes = page.query_selector_all('#liste-lames .entete-cas')
    feuilles = page.query_selector_all('#liste-lames li[data-position]')
    constat(len(entetes) >= 1, "Un en-tete de cas au moins", f'{len(entetes)} en-tete(s)')
    constat(len(feuilles) >= 5, "Les lames du cas sont listees",
            f'{len(feuilles)} lame(s)')
    incomplet = page.query_selector('#liste-lames .cas-compte.incomplet')
    constat(incomplet is not None, "Le cas incomplet est signale",
            incomplet.inner_text() if incomplet else 'aucun')

    print('\n=== 4. LIMITES AFFICHEES AVANT ANALYSE ===')
    limites = page.query_selector_all('#liste-limites .limite')
    constat(len(limites) == 4, "Quatre limites declarees", f'{len(limites)}')
    if limites:
        page.click('#liste-limites .limite-titre')
        page.wait_for_timeout(400)
        constat(page.is_visible('#liste-limites .limite-detail'),
                "Une limite se deplie")
        page.screenshot(path=f'{SORTIE}\\03_limites.png')

    print('\n=== 5. OUVERTURE D UNE LAME DE TUILES ===')
    positions = [f.get_attribute('data-position') for f in feuilles]
    noms = [f.query_selector('.nom').get_attribute('title') for f in feuilles]
    cible = next((i for i, n in enumerate(noms) if 'lame_A' in (n or '')), 0)
    feuilles[cible].click()
    page.wait_for_timeout(3000)
    constat('lame_A' in page.inner_text('#fil-ariane'),
            "Le fil d'ariane suit la lame", page.inner_text('#fil-ariane')[:48])

    print('\n=== 6. ANALYSE ET PROGRESSION ===')
    page.select_option('#impression-prealable', 'negatif')
    page.wait_for_timeout(300)
    constat(not page.is_disabled('#bouton-activer'),
            "Le bouton s'active apres l'impression prealable")
    page.click('#bouton-activer')
    page.wait_for_timeout(6000)
    libelle = page.inner_text('#bouton-activer')
    constat(libelle != 'Analyse en cours…',
            "La progression remplace le libelle fige", libelle[:52])
    page.screenshot(path=f'{SORTIE}\\04_progression.png')

    page.wait_for_function(
        "() => document.getElementById('bouton-activer').textContent"
        ".includes(\"Activer\")", timeout=600_000)
    page.wait_for_timeout(2500)
    page.screenshot(path=f'{SORTIE}\\05_assistance.png', full_page=False)

    print('\n=== 7. RESULTATS ===')
    constat(page.is_visible('#bloc-score'), "Le bloc conclusion apparait")
    constat(page.inner_text('#conclusion-titre').strip() != '—',
            "Une conclusion est formulee", page.inner_text('#conclusion-titre'))
    constat(page.is_visible('#bloc-confiance'), "La galerie de confiance apparait")
    groupes = page.query_selector_all('.groupe-confiance')
    vignettes = page.query_selector_all('.vignette-confiance')
    constat(len(groupes) >= 2, "Plusieurs degres d'affirmation",
            ' / '.join(g.query_selector('h3').inner_text().split('\n')[0]
                       for g in groupes[:4]))
    constat(len(vignettes) > 0, "Des tuiles sont montrees", f'{len(vignettes)}')
    constat(page.is_visible('#bloc-verdict'), "Le bloc verdict de lame apparait")
    constat(page.is_visible('#verdict-indisponible'),
            "Le verdict annonce l'absence de representations UNI")
    constat(page.is_visible('#bloc-decision'), "Le bloc decision apparait")

    print('\n=== 8. ZOOM ET ALIGNEMENT ===')
    boite = page.query_selector('#toile').bounding_box()
    centre = (boite['x'] + boite['width'] / 2, boite['y'] + boite['height'] / 2)
    page.mouse.move(*centre)
    for _ in range(6):
        page.mouse.wheel(0, -240)
        page.wait_for_timeout(450)
    page.wait_for_timeout(2500)
    page.screenshot(path=f'{SORTIE}\\06_zoom_avant.png')
    for _ in range(3):
        page.mouse.wheel(0, 240)
        page.wait_for_timeout(450)
    page.wait_for_timeout(2500)
    page.screenshot(path=f'{SORTIE}\\07_zoom_arriere.png')
    constat(True, "Zoom molette sans erreur de console")

    print('\n=== 9. DECISION ET COMPTE RENDU ===')
    page.fill('#commentaire', 'Relecture faite, aucune metastase retenue.')
    page.click('button[data-issue=confirmee]')
    page.wait_for_timeout(2000)
    etat_decision = page.inner_text('#etat-decision')
    constat('Aucune decision' not in etat_decision,
            "La decision est enregistree", etat_decision[:60])

    with page.expect_download(timeout=30_000) as telechargement:
        page.click('#bouton-compte-rendu')
    fichier = telechargement.value
    chemin = f'{SORTIE}\\compte_rendu.txt'
    fichier.save_as(chemin)
    texte = open(chemin, encoding='utf-8').read()
    constat('Hakim Djaalal' in texte or 'COMPTE RENDU' in texte,
            "Le compte rendu se telecharge", f'{len(texte)} caracteres')
    constat('LIMITES DECLAREES' in texte, "Le compte rendu porte les limites")
    page.screenshot(path=f'{SORTIE}\\08_decision.png')

    navigateur.close()

print('\n' + '=' * 66)
reussis = sum(1 for ok, _, _ in constats if ok)
print(f'  {reussis}/{len(constats)} verifications reussies')
if erreurs:
    print(f'\n  {len(erreurs)} ERREUR(S) DE CONSOLE :')
    for e in dict.fromkeys(erreurs):
        print(f'    - {e[:160]}')
else:
    print('  Aucune erreur de console.')
print('=' * 66)
sys.exit(0 if reussis == len(constats) and not erreurs else 1)
