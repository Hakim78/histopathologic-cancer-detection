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
    constat(page.inner_text('#accueil-cas').strip() not in ('', '-'),
            "Le nombre de cas est renseigne", page.inner_text('#accueil-cas'))
    constat('parametres' in page.inner_text('#accueil-modele'),
            "L'empreinte du modele est affichee")
    constat(page.inner_text('#accueil-usage').strip() != '-',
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
    # Cinq depuis le 15 septembre 2026 : la cinquieme porte sur les lecteurs de formats.
    constat(len(limites) == 5, "Cinq limites declarees", f'{len(limites)}')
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
    ariane = page.inner_text('#fil-ariane')
    constat('lame_A' in ariane, "Le fil d'ariane nomme le cas",
            ' '.join(ariane.split())[:56])
    constat(page.query_selector('.ariane-statut') is not None,
            "Le fil d'ariane porte un statut",
            page.inner_text('.ariane-statut') if page.query_selector('.ariane-statut') else '')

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
    constat(page.inner_text('#conclusion-titre').strip() != '-',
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
            "Le verdict annonce l'absence de representations H-optimus-0")
    constat(page.is_visible('#onglets'), "La barre d'onglets apparait")
    constat(page.is_hidden('#bloc-decision'),
            "La decision est rangee dans son onglet, pas empilee")

    print('\n=== 7bis. ONGLETS ===')
    page.click('#onglets button[data-onglet=explication]')
    page.wait_for_timeout(500)
    constat(page.is_visible('#bloc-gradcam'), "L'onglet Explication montre Grad-CAM")
    constat(page.is_hidden('#bloc-score'), "Il masque le resultat")
    page.click('#onglets button[data-onglet=decision]')
    page.wait_for_timeout(500)
    constat(page.is_visible('#bloc-decision'), "L'onglet Decision montre la decision")
    constat(page.is_visible('#bloc-limites'), "Il montre aussi les limites")
    page.screenshot(path=f'{SORTIE}\\09_onglets.png')

    print('\n=== 7ter. MESURE ===')
    page.click('#onglets button[data-onglet=resultat]')
    page.click('#outil-mesure')
    page.wait_for_timeout(300)
    boite_m = page.query_selector('#toile').bounding_box()
    page.mouse.move(boite_m['x'] + 400, boite_m['y'] + 300)
    page.mouse.down()
    page.mouse.move(boite_m['x'] + 620, boite_m['y'] + 430, steps=8)
    page.wait_for_timeout(400)
    mesure = page.inner_text('#mesure-valeur') if page.is_visible('#mesure-valeur') else ''
    page.mouse.up()
    constat(bool(mesure), "L'outil de mesure affiche une distance", mesure[:44])
    page.screenshot(path=f'{SORTIE}\\10_mesure.png')
    page.click('#outil-mesure')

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
    page.click('#onglets button[data-onglet=decision]')
    page.wait_for_timeout(400)
    page.fill('#commentaire', 'Relecture faite, aucune metastase retenue.')
    page.click('button[data-issue=confirmee]')
    page.wait_for_timeout(2000)
    etat_decision = page.inner_text('#etat-decision')
    constat('Aucune decision' not in etat_decision,
            "La decision est enregistree", etat_decision[:60])

    # Depuis le 12 nov. 2026, le bouton ouvre le compte rendu mis en page (A4, enregistrable en PDF) dans un
    # onglet ; le texte brut se telecharge depuis cet onglet.
    with page.context.expect_page(timeout=30_000) as onglet:
        page.click('#bouton-compte-rendu')
    compte_rendu = onglet.value
    compte_rendu.wait_for_load_state('networkidle')
    corps = compte_rendu.inner_text('body')
    constat('Compte rendu de second regard' in corps, "Le compte rendu mis en page s'ouvre", compte_rendu.url[-40:])
    constat('Proposition confirmée' in corps and 'NON VALIDÉ' not in corps,
            "Il porte la decision signee, sans filigrane")
    proposition = compte_rendu.inner_text('.proposition').lower()
    constat('pn1' not in corps.lower() and 'pn0' not in corps.lower() and 'métastase' not in proposition
            and 'isolées' not in proposition,
            "L'IA n'y pose aucune categorie pN ni classe de taille")
    compte_rendu.screenshot(path=f'{SORTIE}\\08b_compte_rendu.png', full_page=True)
    with compte_rendu.expect_download(timeout=30_000) as telechargement:
        compte_rendu.click('text=Texte brut (.txt)')
    chemin = f'{SORTIE}\\compte_rendu.txt'
    telechargement.value.save_as(chemin)
    texte = open(chemin, encoding='utf-8').read()
    constat('COMPTE RENDU' in texte, "Le texte brut se telecharge", f'{len(texte)} caracteres')
    constat('LIMITES DECLAREES' in texte, "Le compte rendu porte les limites")
    compte_rendu.close()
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
