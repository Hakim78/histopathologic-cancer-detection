"""
Verification de l'interface dans un navigateur reel.

Les trois premieres verifications sont BLOQUANTES : elles portent sur des exigences
reprises des notices FDA de Paige et d'Ibex, pas sur des preferences d'ergonomie.

Usage :  py -3.12 tests/test_interface.py [url]
         (le serveur doit tourner : py -3.12 -m pathos.serveur --lames lames_demo --port 8017)
"""
import os
import sys

from playwright.sync_api import sync_playwright

# La console Windows est en cp1252 : sans cela, le premier caractere hors table fait
# planter le test au lieu de rapporter son resultat.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

URL = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8017'
CAPTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'captures')

resultats = []


def verifier(nom, condition, detail='', bloquant=False):
    resultats.append({'nom': nom, 'ok': bool(condition),
                      'detail': detail, 'bloquant': bloquant})
    marque = 'OK  ' if condition else ('ECHEC BLOQUANT' if bloquant else 'ECHEC')
    print(f"  [{marque}] {nom}" + (f"  — {detail}" if detail else ''))
    return bool(condition)


def main():
    os.makedirs(CAPTURES, exist_ok=True)

    with sync_playwright() as pilote:
        navigateur = pilote.chromium.launch()
        page = navigateur.new_page(viewport={'width': 1600, 'height': 950})
        erreurs_console = []
        page.on('console', lambda m: erreurs_console.append(m.text)
                if m.type == 'error' else None)
        page.on('pageerror', lambda e: erreurs_console.append(str(e)))

        print("\n=== 1. Chargement ===")
        page.goto(URL, wait_until='networkidle')
        page.wait_for_timeout(1500)
        verifier("La page se charge", page.title() != '', page.title())
        verifier("Une lame s'ouvre automatiquement",
                 'aucune lame' not in page.inner_text('#fil-ariane'),
                 page.inner_text('#fil-ariane'))

        print("\n=== 2. Regles reglementaires (bloquantes) ===")

        # Regle 1 : l'IA ne s'affiche pas avant que le praticien se prononce.
        verifier("L'assistance n'est pas affichee a l'ouverture",
                 page.is_hidden('#bloc-score') and page.is_hidden('#bloc-affichage'),
                 "score et couches masques tant que l'assistance n'est pas activee",
                 bloquant=True)
        verifier("L'activation est bloquee sans impression prealable",
                 page.is_disabled('#bouton-activer'),
                 "le bouton reste inerte tant qu'aucune impression n'est saisie",
                 bloquant=True)
        page.screenshot(path=os.path.join(CAPTURES, '01_avant_activation.png'))

        # On pose l'impression prealable, puis on active.
        page.select_option('#impression-prealable', 'doute')
        verifier("L'activation se debloque une fois l'impression posee",
                 not page.is_disabled('#bouton-activer'), bloquant=True)

        print("\n  Analyse en cours (TTA x5 + MC Dropout x30)…")
        page.click('#bouton-activer')
        page.wait_for_selector('#bloc-score:not([hidden])', timeout=240_000)
        page.wait_for_timeout(1200)
        page.screenshot(path=os.path.join(CAPTURES, '02_apres_activation.png'))

        # Regle 2 : la legende nomme la couche active et son echelle.
        legende_visible = page.is_visible('#legende')
        titre_legende = page.inner_text('#legende-titre') if legende_visible else ''
        bornes = page.inner_text('.legende-bornes') if legende_visible else ''
        verifier("Une legende accompagne la carte de chaleur",
                 legende_visible and titre_legende.strip() != '',
                 f"« {titre_legende} », bornes {bornes.replace(chr(10), ' ')}",
                 bloquant=True)

        # Regle 3 : les couches disparaissent d'une touche.
        avant = page.evaluate("() => document.querySelector('#toile').toDataURL().length")
        page.keyboard.press('a')
        page.wait_for_timeout(400)
        apres = page.evaluate("() => document.querySelector('#toile').toDataURL().length")
        page.keyboard.press('a')
        page.wait_for_timeout(400)
        retabli = page.evaluate("() => document.querySelector('#toile').toDataURL().length")
        verifier("La touche « a » masque puis reaffiche les couches",
                 avant != apres and abs(retabli - avant) < max(1, avant * 0.01),
                 f"empreintes {avant} -> {apres} -> {retabli}",
                 bloquant=True)

        print("\n=== 3. Contenu et tri ===")
        score = page.inner_text('#score-valeur')
        verifier("Un score de lame est affiche", score not in ('—', ''), score)

        regions = page.query_selector_all('#liste-regions li')
        verifier("Les regions sont listees", len(regions) > 0, f"{len(regions)} region(s)")
        if regions:
            premiere = regions[0].inner_text().replace('\n', ' ')
            verifier("Les regions portent une categorie de stadification",
                     any(mot in premiere for mot in
                         ('metastase', 'cellules tumorales', 'echelle inconnue')),
                     premiere.strip()[:70])

        verifier("Les mesures sont renseignees",
                 page.inner_text('#m-tuiles') != '—',
                 f"tuiles {page.inner_text('#m-tuiles')}, "
                 f"a relire {page.inner_text('#m-relire')}, "
                 f"{page.inner_text('#m-duree')}")

        print("\n=== 4. Decision ===")
        verifier("Les trois issues sont proposees",
                 len(page.query_selector_all('.issue')) == 3,
                 ' / '.join(b.inner_text() for b in page.query_selector_all('.issue')))
        page.click('.issue.confirmer')
        page.wait_for_timeout(900)
        etat_decision = page.inner_text('#etat-decision')
        verifier("La decision est enregistree au journal",
                 'Decision #' in etat_decision, etat_decision.strip())
        page.screenshot(path=os.path.join(CAPTURES, '03_decision.png'))

        page.click('#bouton-audit')
        page.wait_for_timeout(700)
        audit = page.inner_text('#contenu-audit')
        verifier("La piste d'audit est consultable",
                 'analyse' in audit and 'decisions' in audit,
                 f"{len(audit)} caracteres")
        page.screenshot(path=os.path.join(CAPTURES, '04_audit.png'))
        page.keyboard.press('Escape')

        print("\n=== 5. Mise en page et navigation ===")
        largeurs = page.evaluate("""() => {
            const total = document.querySelector('main').clientWidth;
            return {
              gauche: document.querySelector('#colonne-gauche').clientWidth / total,
              image:  document.querySelector('#zone-image').clientWidth / total,
              droite: document.querySelector('#colonne-droite').clientWidth / total,
            };
        }""")
        verifier("La zone image occupe au moins la moitie de la largeur",
                 largeurs['image'] >= 0.50,
                 f"gauche {largeurs['gauche']:.1%}, image {largeurs['image']:.1%}, "
                 f"droite {largeurs['droite']:.1%}")
        verifier("La vignette de lame entiere est presente",
                 page.is_visible('#minimap') and page.is_visible('#minimap-cadre'))
        verifier("La barre d'echelle est presente",
                 page.is_visible('#echelle'), page.inner_text('#echelle-texte'))
        verifier("La mention de destination d'usage est visible",
                 'valide et signe' in page.inner_text('#destination-usage'))

        nombre_lames = page.inner_text('#position-lame')
        page.keyboard.press('ArrowRight')
        page.wait_for_timeout(1600)
        verifier("La navigation entre lames fonctionne",
                 page.inner_text('#position-lame') != nombre_lames,
                 f"{nombre_lames} -> {page.inner_text('#position-lame')}")
        verifier("L'assistance est remise a zero sur la lame suivante",
                 page.is_hidden('#bloc-score'),
                 "chaque lame exige une nouvelle activation", bloquant=True)

        print("\n=== 6. Console ===")
        verifier("Aucune erreur JavaScript", not erreurs_console,
                 '; '.join(erreurs_console[:3]) if erreurs_console else 'console propre')

        navigateur.close()

    bloquants = [r for r in resultats if not r['ok'] and r['bloquant']]
    echecs = [r for r in resultats if not r['ok']]
    print(f"\n{'=' * 62}")
    print(f"  {len(resultats) - len(echecs)} / {len(resultats)} verifications reussies")
    if bloquants:
        print(f"  {len(bloquants)} ECHEC(S) BLOQUANT(S) :")
        for r in bloquants:
            print(f"    - {r['nom']}")
    print(f"  captures : {CAPTURES}")
    return 1 if bloquants else 0


if __name__ == '__main__':
    raise SystemExit(main())
