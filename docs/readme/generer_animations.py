"""Génère les animations SVG des README, en anglais et en français.

    py -3.12 docs/readme/generer_animations.py

Une animation = un fichier SVG autonome, animé en CSS (et en SMIL pour les points qui suivent un chemin), lisible
dans une balise <img> sur GitHub : aucun script, aucune police externe. Chaque fichier porte son propre fond sombre,
aux couleurs de la visionneuse, pour rester lisible en thème clair comme en thème sombre. Sans animation
(prefers-reduced-motion), l'état affiché est l'état final.

Aucun chiffre n'est inventé ici : ils viennent de la skill pathos-chiffres, de MLflow (banc v9, recherche hybride)
et de pathos/lame_entiere.py (AUC_ENSEMBLE_CAMELYON16, AUC_ENSEMBLE_SLN).
"""
import math
import random
from pathlib import Path

ICI = Path(__file__).resolve().parent

# Couleurs de la visionneuse (pathos/web/style.css, thème C).
TEXTE, SECOND, TERTIAIRE = '#F4F4F6', '#BDBCC4', '#9998A2'
BORD, SURFACE = '#34323D', '#1F1E26'
ACCENT, ACCENT_CLAIR = '#6D4FD8', '#8E74F2'
VERT, ROUGE, AMBRE = '#5BCB86', '#FF7B72', '#F2B54A'
POLICE = "font-family:Inter,'Segoe UI',system-ui,-apple-system,'Helvetica Neue',Arial,sans-serif"
MONO = "font-family:'JetBrains Mono','SFMono-Regular',Consolas,'Liberation Mono',Menlo,monospace"

DEFS = f'''<linearGradient id="fond" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#14131A"/><stop offset="1" stop-color="#1E1A2E"/></linearGradient>
<linearGradient id="faisceau" x1="0" x2="1"><stop offset="0" stop-color="#B9A8FF" stop-opacity="0"/>
<stop offset=".7" stop-color="#C9BCFF" stop-opacity=".55"/><stop offset="1" stop-color="#FFFFFF" stop-opacity=".9"/></linearGradient>
<linearGradient id="balayage-v" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{ACCENT_CLAIR}" stop-opacity="0"/>
<stop offset="1" stop-color="{ACCENT_CLAIR}" stop-opacity=".45"/></linearGradient>
<radialGradient id="orbe" cx=".35" cy=".3" r=".8"><stop offset="0" stop-color="#E6DEFF"/>
<stop offset=".35" stop-color="{ACCENT_CLAIR}"/><stop offset="1" stop-color="#3B2A8C"/></radialGradient>
<pattern id="points" width="26" height="26" patternUnits="userSpaceOnUse">
<circle cx="2" cy="2" r="1" fill="#FFFFFF" fill-opacity=".045"/></pattern>
<pattern id="hachures" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
<rect width="3" height="6" fill="#6E6A78" fill-opacity=".75"/></pattern>
<filter id="lueur" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="5" result="f"/>
<feMerge><feMergeNode in="f"/><feMergeNode in="SourceGraphic"/></feMerge></filter>'''


def esc(texte):
    return texte.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def t(x, y, texte, taille=16, poids=400, couleur=TEXTE, ancre='start', classe='', extra=''):
    attr_classe = f' class="{classe}"' if classe else ''
    return (f'<text x="{x}" y="{y}" font-size="{taille}" font-weight="{poids}" fill="{couleur}" '
            f'text-anchor="{ancre}"{attr_classe} {extra}>{esc(texte)}</text>')


def document(largeur, hauteur, titre, css, corps, fond=True):
    cadre = (f'<rect width="{largeur}" height="{hauteur}" rx="22" fill="url(#fond)"/>'
             f'<rect width="{largeur}" height="{hauteur}" rx="22" fill="url(#points)"/>'
             f'<rect x=".5" y=".5" width="{largeur - 1}" height="{hauteur - 1}" rx="22" fill="none" stroke="{BORD}"/>'
             if fond else '')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {largeur} {hauteur}" width="{largeur}" height="{hauteur}" role="img" aria-label="{esc(titre)}">
<title>{esc(titre)}</title>
<defs>{DEFS}</defs>
<style>
text{{{POLICE}}}
.mono{{{MONO};letter-spacing:.06em}}
.tb{{transform-box:fill-box}}
{css}
@media (prefers-reduced-motion: reduce){{*{{animation:none!important}}}}
</style>
{cadre}
{corps}
</svg>
'''


def fenetre(nom, debut, fin, fondu=2.5, bas=0.0, haut=1.0):
    """Opacité `bas` hors de [debut, fin] (en % du cycle), `haut` dedans, avec un fondu."""
    d2 = min(debut + fondu, 100)
    f1 = max(fin - fondu, d2)
    lignes = [f'0%,{debut:.2f}%{{opacity:{bas}}}', f'{d2:.2f}%,{f1:.2f}%{{opacity:{haut}}}']
    if fin < 100:
        lignes.append(f'{fin:.2f}%,100%{{opacity:{bas}}}')
    return f'@keyframes {nom}{{{"".join(lignes)}}}'


def entete(x, y, etiquette, titre):
    return (t(x, y, etiquette.upper(), 14, 600, ACCENT_CLAIR, classe='mono') +
            t(x, y + 34, titre, 27, 700))


def bandeau(x, y, largeur, lignes):
    hauteur = 22 + 24 * len(lignes)
    corps = f'<rect x="{x}" y="{y}" width="{largeur}" height="{hauteur}" rx="12" fill="#FFFFFF" fill-opacity=".04" stroke="{BORD}"/>'
    for i, ligne in enumerate(lignes):
        corps += t(x + 20, y + 30 + 24 * i, ligne, 15, 500, SECOND)
    return corps


# --- Tissu stylisé : un ganglion lymphatique et un foyer tumoral -------------------------------------------------

def catmull(points):
    n = len(points)
    d = f'M{points[0][0]:.1f},{points[0][1]:.1f}'
    for i in range(n):
        p0, p1, p2, p3 = points[(i - 1) % n], points[i], points[(i + 1) % n], points[(i + 2) % n]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f'C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}'
    return d + 'Z'


class Tache:
    """Ellipse déformée : une région de tissu."""

    def __init__(self, cx, cy, rx, ry, graine, bruit=.13, n=16):
        hasard = random.Random(graine)
        self.cx, self.cy, self.rx, self.ry = cx, cy, rx, ry
        self.rayons = [1 + hasard.uniform(-bruit, bruit) for _ in range(n)]

    def chemin(self):
        n = len(self.rayons)
        return catmull([(self.cx + self.rx * k * math.cos(2 * math.pi * i / n),
                         self.cy + self.ry * k * math.sin(2 * math.pi * i / n)) for i, k in enumerate(self.rayons)])

    def contient(self, x, y, marge=.9):
        return ((x - self.cx) / self.rx) ** 2 + ((y - self.cy) / self.ry) ** 2 < marge ** 2


def tissu(graine=7, noyaux=650):
    """Ganglion stylisé dans un repère 560 × 320. Renvoie (svg, régions de tissu, foyer tumoral)."""
    hasard = random.Random(graine)
    noeud = Tache(300, 165, 160, 118, graine)
    medullaire = Tache(322, 186, 80, 54, graine + 1, bruit=.22)
    satellite = Tache(498, 98, 44, 56, graine + 2)
    petit = Tache(490, 240, 38, 34, graine + 3)
    tumeur = Tache(226, 126, 52, 40, graine + 4, bruit=.24)
    svg = (f'<path d="{noeud.chemin()}" fill="#A877C6" stroke="#7F4CA3" stroke-width="2.5" stroke-opacity=".7"/>'
           f'<path d="{medullaire.chemin()}" fill="#DDB2D4"/>'
           f'<path d="{satellite.chemin()}" fill="#C69AD8" stroke="#8D5BB0" stroke-width="2" stroke-opacity=".6"/>'
           f'<path d="{petit.chemin()}" fill="#E2BAD9"/>'
           f'<path d="{tumeur.chemin()}" fill="#EC9BC2"/>')
    points = []
    for _ in range(noyaux * 4):
        x, y = hasard.uniform(120, 548), hasard.uniform(30, 300)
        if len(points) >= noyaux:
            break
        if (noeud.contient(x, y, .95) or satellite.contient(x, y, .9)) and not tumeur.contient(x, y, 1.05) \
                and not medullaire.contient(x, y, .8):
            points.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{hasard.uniform(1, 1.7):.1f}" '
                          f'fill="#45196B" fill-opacity="{hasard.uniform(.3, .6):.2f}"/>')
    for _ in range(int(noyaux / 9)):
        a, r = hasard.uniform(0, 2 * math.pi), hasard.uniform(0, .85) ** .5
        x, y = tumeur.cx + tumeur.rx * r * math.cos(a), tumeur.cy + tumeur.ry * r * math.sin(a)
        points.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{hasard.uniform(2.2, 3.2):.1f}" '
                      f'fill="#5B2486" fill-opacity=".8"/>')
    return svg + ''.join(points), [noeud, satellite, petit], tumeur


def verre(largeur=560, hauteur=320, etiquette=True):
    """La lame de verre et son étiquette dépolie."""
    svg = (f'<rect width="{largeur}" height="{hauteur}" rx="12" fill="#F5F3F7"/>'
           f'<rect width="{largeur}" height="{hauteur}" rx="12" fill="none" stroke="#FFFFFF" stroke-opacity=".5"/>')
    if etiquette:
        svg += '<path d="M12,0H92V320H12A12,12 0 0 1 0,308V12A12,12 0 0 1 12,0Z" fill="#E1DCE8"/>'
        for i, epaisseur in enumerate([3, 1, 2, 1, 3, 2, 1, 1, 3, 1, 2]):
            svg += f'<rect x="{22 + i * 4.6:.1f}" y="40" width="{epaisseur}" height="46" fill="#3B3746" fill-opacity=".75"/>'
        svg += t(46, 200, 'H&E', 22, 800, '#5B5668', 'middle', extra='transform="rotate(-90 46 200)"')
    return svg


def tuiles(regions, tumeur, pas=26, x0=118, x1=548, y0=22, y1=304):
    """Grille de tuiles posée sur le tissu : [(x, y, colonne, niveau)] ; niveau 0 faible, 1 moyen, 2 fort."""
    resultat = []
    for colonne, x in enumerate(range(x0, x1 - pas + 1, pas)):
        for y in range(y0, y1 - pas + 1, pas):
            cx, cy = x + pas / 2, y + pas / 2
            if any(r.contient(cx, cy, .93) for r in regions):
                d = math.hypot((cx - tumeur.cx) / tumeur.rx, (cy - tumeur.cy) / tumeur.ry)
                resultat.append((x, y, colonne, 2 if d < 1.0 else 1 if d < 1.75 else 0))
    return resultat


COULEUR_NIVEAU = [(ACCENT_CLAIR, .16), (AMBRE, .5), (ROUGE, .68)]


# --- 1. Logo animé (sans texte, commun aux deux langues) ---------------------------------------------------------

def logo():
    svg_tissu, regions, tumeur = tissu(11, 520)
    grille = tuiles(regions, tumeur, pas=26)
    css = ['.anneau{transform-box:view-box;transform-origin:120px 120px;animation:tourne 18s linear infinite}',
           '.comete{transform-box:view-box;transform-origin:120px 120px;animation:tourne 5s linear infinite}',
           '.radar{transform-box:view-box;transform-origin:120px 120px;animation:tourne 7s linear infinite}',
           '@keyframes tourne{to{transform:rotate(360deg)}}',
           '@keyframes pouls{0%,100%{opacity:.15}50%{opacity:1}}']
    cases = ''
    for i, (x, y, colonne, niveau) in enumerate(grille):
        couleur, opacite = COULEUR_NIVEAU[niveau]
        retard = (colonne * .35) % 4
        anim = f'style="animation:pouls 4s ease-in-out {retard:.2f}s infinite"' if niveau else ''
        cases += (f'<rect x="{x}" y="{y}" width="26" height="26" fill="{couleur}" fill-opacity="{opacite}" '
                  f'stroke="#FFFFFF" stroke-opacity=".6" stroke-width="1.4" {anim}/>')
    corps = f'''<circle cx="120" cy="120" r="118" fill="url(#fond)" stroke="{BORD}" stroke-width="1.5"/>
<clipPath id="lentille"><circle cx="120" cy="120" r="92"/></clipPath>
<g clip-path="url(#lentille)"><g transform="translate(-48 34) scale(.56)">{verre(560, 320, False)}<rect x="-200" y="-200" width="960" height="720" fill="#F5F3F7"/>{svg_tissu}{cases}</g>
<path class="radar" d="M120,120 L120,20 A100,100 0 0 1 190.7,49.3 Z" fill="url(#balayage-v)" opacity=".55"/></g>
<circle cx="120" cy="120" r="92" fill="none" stroke="#FFFFFF" stroke-opacity=".18" stroke-width="2"/>
<circle class="anneau" cx="120" cy="120" r="104" fill="none" stroke="{ACCENT_CLAIR}" stroke-width="2" stroke-dasharray="3 9" stroke-linecap="round"/>
<circle class="comete" cx="120" cy="120" r="111" fill="none" stroke="{ACCENT_CLAIR}" stroke-width="3" stroke-dasharray="70 628" stroke-linecap="round" filter="url(#lueur)"/>'''
    return document(240, 240, 'Pathos Pro', '\n'.join(css), corps, fond=False)


# --- 2. Vue d'ensemble : du scanner au compte rendu signé ---------------------------------------------------------

TEXTES = {
    'en': {
        'apercu_etiquette': 'End to end',
        'apercu_titre': 'From the scanner to the signed report',
        'reseau': 'HOSPITAL NETWORK · SLIDES STAY ON SITE',
        'nuage': 'general questions only: Mistral API (EU)',
        'cartes': [
            ('1', 'Slide arrives', ['SVS · NDPI · MRXS', 'TIFF · DICOM WSI'], 'watched folder'),
            ('2', 'Vision', ['H-optimus-0 features', 'ABMIL attention'], '5-fold ensemble'),
            ('3', 'Human first', ['impression journaled', 'before any AI output'], 'anchoring-bias guard'),
            ('4', 'Sourced copilot', ['each sentence cites', 'a log or a reference'], 'or it is erased'),
            ('5', 'Signed decision', ['confirm · reject', 'request more work'], 'timestamped audit trail'),
        ],
        'impression': 'Doubt', 'journalise': 'journaled', 'signe': 'signed',
        'mlops': 'MLOps & supervision',
        'puces': ['Kaggle 2×T4', 'Hugging Face Hub', 'MLflow', 'Langfuse', 'Gervis'],
    },
    'fr': {
        'apercu_etiquette': 'De bout en bout',
        'apercu_titre': 'Du scanner au compte rendu signé',
        'reseau': "RÉSEAU DE L'HÔPITAL · LES LAMES RESTENT SUR PLACE",
        'nuage': 'questions générales seulement : API Mistral (UE)',
        'cartes': [
            ('1', 'La lame arrive', ['SVS · NDPI · MRXS', 'TIFF · DICOM WSI'], 'dossier surveillé'),
            ('2', 'Vision', ['H-optimus-0', 'attention ABMIL'], 'ensemble de 5 plis'),
            ('3', 'Avis humain d’abord', ['impression journalisée', 'avant tout résultat IA'], "contre l'ancrage"),
            ('4', 'Copilote sourcé', ['chaque phrase cite', 'journal ou référentiel'], 'sinon elle est effacée'),
            ('5', 'Décision signée', ['confirmer · rejeter', 'demander un complément'], "piste d'audit horodatée"),
        ],
        'impression': 'Doute', 'journalise': 'journalisé', 'signe': 'signé',
        'mlops': 'MLOps et supervision',
        'puces': ['Kaggle 2×T4', 'Hugging Face Hub', 'MLflow', 'Langfuse', 'Gervis'],
    },
}


def apercu(langue):
    T = TEXTES[langue]
    L, x0, largeur_carte, ecart, y0, h = 1200, 40, 195, 36, 150, 196
    css = []
    corps = entete(40, 52, T['apercu_etiquette'], T['apercu_titre'])
    # Le nuage, hors du réseau de l'hôpital, relié au copilote seulement.
    x4 = x0 + 3 * (largeur_carte + ecart) + largeur_carte / 2
    corps += (f'<rect x="{x4 - 175}" y="34" width="350" height="36" rx="18" fill="#FFFFFF" fill-opacity=".05" stroke="{BORD}"/>'
              f'<path d="M{x4 - 150},58 a8,8 0 0 1 4,-15 a11,11 0 0 1 21,2 a7,7 0 0 1 1,13 z" fill="none" stroke="{SECOND}" stroke-width="1.6"/>'
              + t(x4 - 118, 57, T['nuage'], 14, 500, SECOND) +
              f'<line x1="{x4}" y1="70" x2="{x4}" y2="{y0}" stroke="{SECOND}" stroke-opacity=".45" stroke-dasharray="3 5"/>')
    corps += (f'<rect x="24" y="96" width="{L - 48}" height="{h + 78}" rx="18" fill="none" stroke="{VERT}" '
              f'stroke-opacity=".5" stroke-dasharray="7 7"/>' + t(44, 126, T['reseau'], 13, 600, VERT, classe='mono'))
    cycle = 10
    for i, (numero, titre, lignes, pied) in enumerate(T['cartes']):
        x = x0 + i * (largeur_carte + ecart)
        debut, fin = 2 + i * 18, 2 + i * 18 + 20
        css.append(fenetre(f'halo{i}', debut, fin, 3))
        corps += (f'<rect x="{x}" y="{y0}" width="{largeur_carte}" height="{h}" rx="16" fill="{SURFACE}" stroke="{BORD}"/>'
                  f'<rect x="{x}" y="{y0}" width="{largeur_carte}" height="{h}" rx="16" fill="{ACCENT}" fill-opacity=".1" '
                  f'stroke="{ACCENT_CLAIR}" stroke-width="2" filter="url(#lueur)" style="animation:halo{i} {cycle}s infinite"/>'
                  f'<circle cx="{x + 26}" cy="{y0 + 30}" r="13" fill="{ACCENT}"/>' + t(x + 26, y0 + 35, numero, 14, 700, TEXTE, 'middle') +
                  t(x + 48, y0 + 36, titre, 17, 700))
        corps += illustration_carte(i, x, y0 + 52, largeur_carte, T, debut, cycle, css)
        corps += t(x + 18, y0 + 144, lignes[0], 14.5, 500, SECOND) + t(x + 18, y0 + 164, lignes[1], 14.5, 500, SECOND)
        corps += t(x + 18, y0 + 185, pied, 12.5, 500, TERTIAIRE, classe='mono')
        if i < 4:
            xg = x + largeur_carte + 7
            for k in range(3):
                nom = f'chev{i}{k}'
                css.append(fenetre(nom, fin - 4 + k * 1.2, fin + 4 + k * 1.2, 1.2, .15, 1))
                corps += (f'<path d="M{xg + k * 8},{y0 + h / 2 - 7} l6,7 l-6,7" fill="none" stroke="{ACCENT_CLAIR}" '
                          f'stroke-width="2.4" stroke-linecap="round" style="animation:{nom} {cycle}s infinite"/>')
    # Couche MLOps : traits de télémétrie vers le bandeau.
    yb = y0 + h + 90
    corps += (f'<rect x="40" y="{yb}" width="{L - 80}" height="112" rx="16" fill="#FFFFFF" fill-opacity=".035" stroke="{BORD}"/>'
              + t(62, yb + 32, T['mlops'].upper(), 13, 600, ACCENT_CLAIR, classe='mono'))
    largeur_puce = (L - 80 - 40 - 4 * 16) / 5
    for i, nom in enumerate(T['puces']):
        xp = 60 + i * (largeur_puce + 16)
        corps += (f'<rect x="{xp:.1f}" y="{yb + 50}" width="{largeur_puce:.1f}" height="44" rx="12" fill="{SURFACE}" stroke="{BORD}"/>'
                  f'<circle cx="{xp + 22:.1f}" cy="{yb + 72}" r="5" fill="{VERT}"><animate attributeName="opacity" values="1;.25;1" dur="{1.6 + i * .3:.1f}s" repeatCount="indefinite"/></circle>'
                  + t(round(xp + 38, 1), yb + 78, nom, 16, 600))
    for i in range(5):
        xc = x0 + i * (largeur_carte + ecart) + largeur_carte / 2
        corps += (f'<line x1="{xc}" y1="{y0 + h}" x2="{xc}" y2="{yb}" stroke="{ACCENT_CLAIR}" stroke-opacity=".35" stroke-dasharray="2 6"/>'
                  f'<circle r="3.5" fill="{ACCENT_CLAIR}" filter="url(#lueur)"><animateMotion dur="2.2s" begin="{i * .37:.2f}s" '
                  f'repeatCount="indefinite" path="M{xc},{y0 + h} V{yb}"/></circle>')
    return document(L, yb + 140, T['apercu_titre'], '\n'.join(css), corps)


def illustration_carte(i, x, y, largeur, T, debut, cycle, css):
    """Petit dessin animé dans chaque carte de la vue d'ensemble (zone largeur × 70)."""
    cx = x + largeur / 2
    if i == 0:  # une lame qui glisse dans le dossier surveillé
        css.append(f'@keyframes glisse{{0%,{debut}%{{transform:translateX(-26px);opacity:0}}{debut + 6}%,96%{{transform:translateX(0);opacity:1}}100%{{opacity:1}}}}')
        svg_tissu, _, _ = tissu(3, 160)
        return (f'<g style="animation:glisse {cycle}s infinite"><g transform="translate({cx - 59} {y + 2}) scale(.21)">'
                f'{verre()}{svg_tissu}</g></g>')
    if i == 1:  # des tuiles qui s'allument, chaude au centre
        corps = ''
        for r in range(3):
            for c in range(7):
                niveau = 2 if (r, c) in {(0, 2), (1, 2), (1, 3)} else 1 if (r, c) in {(0, 3), (2, 2), (1, 1), (0, 1)} else 0
                couleur, opacite = COULEUR_NIVEAU[niveau]
                nom = f'tv{r}{c}'
                css.append(fenetre(nom, debut + 2 + c * 1.6, 97, 1.5, .25, 1))
                corps += (f'<rect x="{x + 20 + c * 22}" y="{y + 4 + r * 22}" width="20" height="20" rx="3" fill="{couleur}" '
                          f'fill-opacity="{max(opacite, .22)}" style="animation:{nom} {cycle}s infinite"/>')
        return corps
    if i == 2:  # l'impression est posée et journalisée avant que l'IA ne s'ouvre
        css.append(f'@keyframes tampon{{0%,{debut + 3}%{{transform:scale(1.5);opacity:0}}{debut + 7}%,96%{{transform:scale(1);opacity:1}}100%{{opacity:1}}}}')
        css.append(fenetre('cadenas', debut + 12, 97, 2))
        return (f'<g class="tb" style="transform-origin:50% 50%;animation:tampon {cycle}s infinite">'
                f'<rect x="{x + 18}" y="{y + 8}" width="112" height="34" rx="17" fill="{AMBRE}" fill-opacity=".16" stroke="{AMBRE}"/>'
                + t(x + 74, y + 30, T['impression'] + ' ✓', 15, 700, AMBRE, 'middle') + '</g>'
                + t(x + 18, y + 62, T['journalise'] + ' 09:41:07', 12, 500, TERTIAIRE, classe='mono') +
                f'<g style="animation:cadenas {cycle}s infinite"><rect x="{x + 142}" y="{y + 10}" width="36" height="30" rx="8" fill="{ACCENT}"/>'
                + t(x + 160, y + 31, 'IA' if T is TEXTES['fr'] else 'AI', 14, 800, TEXTE, 'middle') + '</g>')
    if i == 3:  # une réponse et sa citation, une phrase sans source barrée
        css.append(fenetre('bulle', debut + 1, 97, 2))
        css.append(fenetre('cite', debut + 6, 97, 2))
        css.append(f'@keyframes barre{{0%,{debut + 10}%{{transform:scaleX(0)}}{debut + 13}%,97%{{transform:scaleX(1)}}100%{{transform:scaleX(0)}}}}')
        return (f'<g style="animation:bulle {cycle}s infinite"><rect x="{x + 16}" y="{y + 2}" width="{largeur - 32}" height="62" rx="12" fill="{ACCENT}" fill-opacity=".14" stroke="{ACCENT_CLAIR}" stroke-opacity=".6"/>'
                f'<rect x="{x + 28}" y="{y + 15}" width="88" height="7" rx="3.5" fill="{SECOND}"/>'
                f'<rect x="{x + 28}" y="{y + 42}" width="110" height="7" rx="3.5" fill="{SECOND}" fill-opacity=".45"/></g>'
                f'<g style="animation:cite {cycle}s infinite"><rect x="{x + 122}" y="{y + 10}" width="52" height="20" rx="10" fill="{VERT}" fill-opacity=".2" stroke="{VERT}"/>'
                + t(x + 148, y + 25, '[log]' if T is TEXTES['en'] else '[jrnl]', 12, 700, VERT, 'middle', classe='mono') + '</g>'
                f'<rect class="tb" x="{x + 24}" y="{y + 44}" width="126" height="3" fill="{ROUGE}" style="transform-origin:0 50%;animation:barre {cycle}s infinite"/>')
    # i == 4 : le sceau de signature se dessine
    css.append(f'@keyframes trace{{0%,{debut + 2}%{{stroke-dashoffset:190}}{debut + 10}%,97%{{stroke-dashoffset:0}}100%{{stroke-dashoffset:190}}}}')
    css.append(fenetre('signe', debut + 9, 97, 2))
    return (f'<circle cx="{x + 46}" cy="{y + 34}" r="27" fill="none" stroke="{VERT}" stroke-width="3" stroke-dasharray="190" style="animation:trace {cycle}s infinite"/>'
            f'<path d="M{x + 34},{y + 35} l9,9 l17,-19" fill="none" stroke="{VERT}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="190" style="animation:trace {cycle}s infinite"/>'
            f'<g style="animation:signe {cycle}s infinite">' + t(x + 86, y + 30, T['signe'], 16, 700, VERT) +
            t(x + 86, y + 50, '09:44:12', 11.5, 500, TERTIAIRE, classe='mono') + '</g>')


# --- 3. Vision : une lame, des milliers de tuiles, un verdict ------------------------------------------------------

TEXTES['en'].update({
    'vision_etiquette': 'Whole-slide vision',
    'vision_titre': 'One slide, thousands of tiles, one verdict',
    'etapes': [
        ('Tissue detection', 'Otsu threshold, background discarded'),
        ('Tiling', '224 px tiles at 112 µm · sharpness scored'),
        ('Foundation-model features', 'H-optimus-0 (ViT-g/14) · 1536-d per tile'),
        ('Gated attention pooling', 'ABMIL weighs every tile of the slide'),
        ('Slide verdict', 'mean of a 5-fold ensemble · tiles to review'),
    ],
    'flou': 'blurry', 'suspect': 'Suspect', 'relire': 'review the highlighted regions', 'plis': '5 folds',
    'vision_mesures': ['CAMELYON16 test, 129 slides · ensemble AUC 0.9949 · per fold 0.9893 ± 0.0051',
                       'SLN-Breast, another centre, 130 slides, no retraining · AUC 0.9566 [0.9019 ; 0.9964]'],
})
TEXTES['fr'].update({
    'vision_etiquette': 'Vision lame entière',
    'vision_titre': 'Une lame, des milliers de tuiles, un verdict',
    'etapes': [
        ('Détection du tissu', "seuil d'Otsu, le fond est écarté"),
        ('Tuilage', 'tuiles de 224 px à 112 µm · netteté mesurée'),
        ('Modèle de fondation', 'H-optimus-0 (ViT-g/14) · 1536 dim. par tuile'),
        ('Attention à portes', "l'ABMIL pondère chaque tuile de la lame"),
        ('Verdict de la lame', 'moyenne de 5 plis · tuiles à relire'),
    ],
    'flou': 'flou', 'suspect': 'Suspect', 'relire': 'relire les régions signalées', 'plis': '5 plis',
    'vision_mesures': ['CAMELYON16, test de 129 lames · ensemble AUC 0,9949 · par pli 0,9893 ± 0,0051',
                       'SLN-Breast, autre centre, 130 lames, sans réentraînement · AUC 0,9566 [0,9019 ; 0,9964]'],
})


def vision(langue):
    T = TEXTES[langue]
    cycle = 12
    svg_tissu, regions, tumeur = tissu(7, 650)
    grille = tuiles(regions, tumeur)
    colonnes = max(c for _, _, c, _ in grille) + 1
    css = ['.contour{fill:none;stroke:#FFFFFF;stroke-width:2.2;stroke-dasharray:7 6;opacity:0;animation:contour 12s linear infinite}',
           '@keyframes contour{0%,3%{opacity:0;stroke-dashoffset:0}6%,17%{opacity:1}21%,100%{opacity:0;stroke-dashoffset:-140}}',
           '.faisceau{opacity:0;animation:faisceau 12s linear infinite}',
           '@keyframes faisceau{0%,28%{transform:translateX(90px);opacity:0}29%{opacity:1}50%{transform:translateX(560px);opacity:1}52%,100%{transform:translateX(560px);opacity:0}}',
           '.eq{transform-box:fill-box;transform-origin:50% 100%;animation:eq 1.2s ease-in-out infinite alternate}',
           '@keyframes eq{from{transform:scaleY(.2)}to{transform:scaleY(1)}}',
           fenetre('flou', 24, 95, 2), fenetre('top', 55, 95, 2),
           '@keyframes verdict{0%,56%{opacity:0;transform:translateY(16px)}60%,95%{opacity:1;transform:translateY(0)}98%,100%{opacity:0}}']
    contours = ''.join(f'<path class="contour" d="{r.chemin()}"/>' for r in regions)
    lignes, chaleur, top, flous = '', '', '', ''
    par_colonne = {}
    for x, y, c, niveau in grille:
        par_colonne.setdefault(c, []).append((x, y, niveau))
    petits = [g for g in grille if regions[2].contient(g[0] + 13, g[1] + 13, .93)][:2]
    for c in range(colonnes):
        a = 12 + 13 * c / (colonnes - 1)
        b = 30 + 20 * c / (colonnes - 1)
        css.append(fenetre(f'g{c}', a, 95, 1.5))
        css.append(fenetre(f'h{c}', b, 95, 2))
        contour_col, chaleur_col = '', ''
        for x, y, niveau in par_colonne.get(c, []):
            couleur, opacite = COULEUR_NIVEAU[niveau]
            contour_col += f'<rect x="{x}" y="{y}" width="26" height="26"/>'
            chaleur_col += f'<rect x="{x}" y="{y}" width="26" height="26" fill="{couleur}" fill-opacity="{opacite}"/>'
            if niveau == 2:
                top += f'<rect x="{x + 1}" y="{y + 1}" width="24" height="24" rx="2"/>'
        lignes += (f'<g fill="none" stroke="#FFFFFF" stroke-opacity=".75" stroke-width="1" '
                   f'style="animation:g{c} {cycle}s infinite">{contour_col}</g>')
        chaleur += f'<g style="animation:h{c} {cycle}s infinite">{chaleur_col}</g>'
    for x, y, _, _ in petits:
        flous += f'<rect x="{x}" y="{y}" width="26" height="26" fill="url(#hachures)"/>'
    if petits:
        x, y = petits[0][0], petits[0][1]
        flous += t(x + 13, y + 46, T['flou'], 13, 700, '#4B4756', 'middle')
    # Carte du verdict, posée sur la lame en bas à droite ; cinq plis qui se rejoignent.
    plis = ''
    for k in range(5):
        dx = (k - 2) * 22
        css.append(f'@keyframes pli{k}{{0%,62%{{transform:translateX({dx}px)}}72%,100%{{transform:translateX(0)}}}}')
        plis += f'<circle cx="190" cy="66" r="6" fill="{ROUGE}" fill-opacity=".85" style="animation:pli{k} {cycle}s infinite"/>'
    verdict = (f'<g style="animation:verdict {cycle}s infinite"><rect x="0" y="0" width="246" height="92" rx="14" fill="#1B1A21" '
               f'fill-opacity=".95" stroke="{ROUGE}" stroke-width="1.5"/>' + t(18, 34, T['suspect'], 21, 800, ROUGE) +
               t(18, 58, T['relire'], 13.5, 500, SECOND) + t(18, 80, T['plis'], 12, 600, TERTIAIRE, classe='mono') + plis + '</g>')
    flous = f'<g style="animation:flou {cycle}s infinite">{flous}</g>'
    lame = (f'<g transform="translate(40 116)">{verre()}{svg_tissu}{chaleur}{lignes}{flous}{contours}'
            f'<g fill="none" stroke="#FFFFFF" stroke-width="2.2" style="animation:top {cycle}s infinite">{top}</g>'
            f'<clipPath id="verre"><rect width="560" height="320" rx="12"/></clipPath>'
            f'<g clip-path="url(#verre)"><rect class="faisceau" x="-90" y="0" width="90" height="320" fill="url(#faisceau)"/></g>'
            f'<g transform="translate(300 214)">{verdict}</g></g>')
    fenetres = [(3, 20), (12, 29), (28, 51), (33, 57), (56, 96)]
    etapes = ''
    for k, ((titre, detail), (a, b)) in enumerate(zip(T['etapes'], fenetres)):
        y = 122 + k * 64
        css.append(fenetre(f'e{k}', a, b, 2, .32, 1))
        css.append(fenetre(f'b{k}', a, b, 2))
        etapes += (f'<g style="animation:e{k} {cycle}s infinite"><circle cx="660" cy="{y + 20}" r="15" fill="none" stroke="{ACCENT_CLAIR}" stroke-width="1.6"/>'
                   + t(660, y + 25, str(k + 1), 14, 700, ACCENT_CLAIR, 'middle') + t(690, y + 18, titre, 18, 700) +
                   t(690, y + 41, detail, 14.5, 500, SECOND) + '</g>'
                   f'<rect x="636" y="{y - 2}" width="4" height="46" rx="2" fill="{ACCENT_CLAIR}" style="animation:b{k} {cycle}s infinite"/>')
        if k == 2:
            for j in range(16):
                hauteur = 10 + (j * 37 % 23)
                etapes += (f'<rect class="eq" x="{1062 + j * 6}" y="{y + 40 - hauteur}" width="4" height="{hauteur}" rx="1.5" '
                           f'fill="{ACCENT_CLAIR}" style="animation-duration:{.7 + (j * 13 % 9) / 10:.1f}s"/>')
    corps = entete(40, 54, T['vision_etiquette'], T['vision_titre']) + lame + etapes
    corps += bandeau(40, 462, 1120, T['vision_mesures'])
    return document(1200, 548, T['vision_titre'], '\n'.join(css), corps)


# --- 4. Copilote : sourcé ou silence -----------------------------------------------------------------------------

TEXTES['en'].update({
    'copilote_etiquette': 'Sourced copilot',
    'copilote_titre': 'Every sentence cites a source, or it is erased',
    'col': ['1 · Question', '2 · Retrieval', '3 · Validation'],
    'question': ['Could an isolated tumour cell', 'have escaped the two-pass scan?'],
    'route_site': 'slide question: answered on site', 'route_nuage': 'general question: Mistral API (EU)',
    'voies': ['BM25 · SQLite FTS5', 'Dense · bge-m3'], 'fusion': 'RRF fusion', 'reclasse': 'Reranker · bge-reranker-v2-m3',
    'passages': [('[slide log]', 'two-pass scan, tiles examined'), ('[reference]', 'ITC ≤ 0.2 mm, pN0(i+)')],
    'seuil': 'above the refusal threshold',
    'phrases': [('Every tissue tile was screened.', '[slide log]'),
                ('Cells under 0.2 mm can escape a tile.', '[reference]'),
                ('The risk here is negligible.', '')],
    'efface': 'erased: no source', 'devise': 'Sourced or silent',
    'copilote_mesures': ['Guardrail bench v9 · 21/26 faulty sentences blocked · 27/27 legitimate kept · 11/11 patient-care questions refused',
                         'Retrieval · recall@5 0.95 · 10/10 out-of-corpus questions refused'],
})
TEXTES['fr'].update({
    'copilote_etiquette': 'Copilote sourcé',
    'copilote_titre': 'Chaque phrase cite une source, sinon elle est effacée',
    'col': ['1 · Question', '2 · Recherche', '3 · Validation'],
    'question': ['Une cellule tumorale isolée', 'a-t-elle pu échapper au balayage ?'],
    'route_site': 'question sur la lame : traitée sur place', 'route_nuage': 'question générale : API Mistral (UE)',
    'voies': ['BM25 · SQLite FTS5', 'Dense · bge-m3'], 'fusion': 'Fusion RRF', 'reclasse': 'Reclassement · bge-reranker-v2-m3',
    'passages': [('[journal]', 'balayage en deux passes, tuiles vues'), ('[référentiel]', 'CTI ≤ 0,2 mm, pN0(i+)')],
    'seuil': 'au-dessus du seuil de refus',
    'phrases': [('Toutes les tuiles de tissu ont été vues.', '[journal]'),
                ('Moins de 0,2 mm peut échapper à une tuile.', '[référentiel]'),
                ('Le risque est ici négligeable.', '')],
    'efface': 'effacée : aucune source', 'devise': 'Sourcé ou silence',
    'copilote_mesures': ['Banc de garde-fous v9 · 21/26 phrases fautives bloquées · 27/27 légitimes gardées · 11/11 questions de soin refusées',
                         'Recherche · rappel@5 0,95 · 10/10 questions hors corpus refusées'],
})


def copilote(langue):
    T = TEXTES[langue]
    cycle = 12
    css = [fenetre('route', 14, 96, 2), fenetre('voie', 19, 96, 2), fenetre('fusion', 28, 96, 2),
           fenetre('reclasse', 33, 96, 2), fenetre('pass0', 38, 96, 2), fenetre('pass1', 41, 96, 2),
           fenetre('ph0', 44, 96, 2), fenetre('ph1', 48, 96, 2), fenetre('ph2', 52, 96, 2),
           fenetre('ok0', 61, 96, 2), fenetre('ok1', 66, 96, 2), fenetre('efface', 74, 96, 2),
           '@keyframes pale{0%,72%{opacity:1}75%,96%{opacity:.3}100%{opacity:1}}',
           '@keyframes rature{0%,71%{transform:scaleX(0)}74%,96%{transform:scaleX(1)}100%{transform:scaleX(0)}}',
           '@keyframes scan{0%,56%{transform:translateY(0);opacity:0}57%{opacity:1}75%{transform:translateY(170px);opacity:1}77%,100%{transform:translateY(170px);opacity:0}}',
           '@keyframes devise{0%,80%{opacity:0;transform:translateY(12px)}84%,96%{opacity:1;transform:translateY(0)}100%{opacity:0}}']
    corps = entete(40, 54, T['copilote_etiquette'], T['copilote_titre'])
    colonnes = [(40, 340), (414, 362), (810, 350)]
    for (x, _), titre in zip(colonnes, T['col']):
        corps += t(x, 128, titre.upper(), 13, 600, ACCENT_CLAIR, classe='mono')
    # Colonne 1 : la question se tape, puis la route est choisie.
    corps += f'<rect x="40" y="146" width="340" height="96" rx="18" fill="{ACCENT}" fill-opacity=".16" stroke="{ACCENT_CLAIR}" stroke-opacity=".7"/>'
    for k, ligne in enumerate(T['question']):
        a, b = 2 + k * 6, 7.5 + k * 6
        css.append(f'@keyframes frappe{k}{{0%,{a}%{{transform:scaleX(0)}}{b}%,96%{{transform:scaleX(1)}}100%{{transform:scaleX(0)}}}}')
        corps += (f'<clipPath id="q{k}"><rect class="tb" x="58" y="{166 + k * 30}" width="314" height="30" '
                  f'style="transform-origin:0 50%;animation:frappe{k} {cycle}s steps(28) infinite"/></clipPath>'
                  f'<g clip-path="url(#q{k})">' + t(60, 188 + k * 30, ligne, 16.5, 600) + '</g>')
    corps += (f'<g style="animation:route {cycle}s infinite"><rect x="40" y="262" width="340" height="40" rx="20" fill="{VERT}" fill-opacity=".14" stroke="{VERT}"/>'
              f'<rect x="58" y="279" width="12" height="10" rx="2" fill="{VERT}"/><path d="M60.5,279 v-3 a3.5,3.5 0 0 1 7,0 v3" fill="none" stroke="{VERT}" stroke-width="1.8"/>'
              + t(80, 288, T['route_site'], 14, 600, VERT) + '</g>'
              f'<rect x="40" y="314" width="340" height="40" rx="20" fill="none" stroke="{BORD}" stroke-dasharray="4 5"/>'
              + t(60, 340, T['route_nuage'], 14, 500, TERTIAIRE))
    # Colonne 2 : deux voies de recherche, fusion, reclassement, passages retenus.
    x2, y_fusion, y_reclasse, y_pass = 414, 240, 292, 362
    for k, voie in enumerate(T['voies']):
        y = 146 + k * 44
        chemin = f'M{x2 + 230},{y + 18} C{x2 + 290},{y + 18} {x2 + 300},{y + 18} {x2 + 300},{y_fusion}'
        corps += (f'<g style="animation:voie {cycle}s infinite"><rect x="{x2}" y="{y}" width="230" height="36" rx="10" fill="{SURFACE}" stroke="{BORD}"/>'
                  + t(x2 + 16, y + 24, voie, 14.5, 600) +
                  f'<path d="{chemin}" fill="none" stroke="{ACCENT_CLAIR}" stroke-opacity=".35"/>'
                  f'<circle r="4" fill="{ACCENT_CLAIR}" filter="url(#lueur)"><animateMotion dur="1.5s" begin="{k * .4}s" repeatCount="indefinite" path="{chemin}"/></circle></g>')
    for nom, y, texte, largeur in (('fusion', y_fusion, T['fusion'], 190), ('reclasse', y_reclasse, T['reclasse'], 362)):
        xa = x2 + 300 - largeur / 2 if nom == 'fusion' else x2
        corps += (f'<g style="animation:{nom} {cycle}s infinite"><rect x="{xa}" y="{y}" width="{largeur}" height="36" rx="10" '
                  f'fill="{ACCENT}" fill-opacity=".2" stroke="{ACCENT_CLAIR}"/>' + t(xa + largeur / 2, y + 24, texte, 14.5, 700, TEXTE, 'middle') + '</g>')
    corps += f'<line x1="{x2 + 300}" y1="{y_fusion + 36}" x2="{x2 + 300}" y2="{y_reclasse}" stroke="{ACCENT_CLAIR}" stroke-opacity=".5"/>'
    corps += t(x2, y_pass - 10, '✓ ' + T['seuil'], 12.5, 600, VERT, extra=f'style="animation:pass0 {cycle}s infinite"')
    for k, (source, extrait) in enumerate(T['passages']):
        y = y_pass + k * 36
        corps += (f'<g style="animation:pass{k} {cycle}s infinite"><rect x="{x2}" y="{y}" width="362" height="30" rx="8" fill="#FFFFFF" fill-opacity=".04" stroke="{BORD}"/>'
                  + t(x2 + 12, y + 20, source, 12.5, 700, VERT, classe='mono') + t(x2 + 138 if langue == 'fr' else x2 + 112, y + 20, extrait, 13.5, 500, SECOND) + '</g>')
    # Colonne 3 : brouillon, passage du validateur, phrase sans source effacée. La source va sur sa propre ligne.
    x3, pas_ligne = 810, 62
    for k, (phrase, source) in enumerate(T['phrases']):
        y = 146 + k * pas_ligne
        corps += f'<g style="animation:ph{k} {cycle}s infinite">'
        corps += f'<rect x="{x3}" y="{y}" width="350" height="54" rx="10" fill="{SURFACE}" stroke="{BORD}"/>'
        if source:
            corps += (t(x3 + 14, y + 23, phrase, 14.5, 500) +
                      f'<g style="animation:ok{k} {cycle}s infinite"><circle cx="{x3 + 332}" cy="{y + 27}" r="9" fill="{VERT}"/>'
                      f'<path d="M{x3 + 327.5},{y + 27} l3,3 l5.5,-6" fill="none" stroke="#14131A" stroke-width="2.2" stroke-linecap="round"/>'
                      + t(x3 + 14, y + 43, source, 12, 700, VERT, classe='mono') + '</g>')
        else:
            corps += (f'<g style="animation:pale {cycle}s infinite">' + t(x3 + 14, y + 23, phrase, 14.5, 500) + '</g>'
                      f'<rect class="tb" x="{x3 + 12}" y="{y + 18}" width="{len(phrase) * 7.4:.0f}" height="2.5" fill="{ROUGE}" '
                      f'style="transform-origin:0 50%;animation:rature {cycle}s infinite"/>'
                      f'<g style="animation:efface {cycle}s infinite">' + t(x3 + 14, y + 43, T['efface'], 12, 700, ROUGE, classe='mono') + '</g>')
        corps += '</g>'
    y_devise = 146 + 3 * pas_ligne + 8
    corps += (f'<rect x="{x3}" y="146" width="350" height="8" rx="4" fill="url(#balayage-v)" style="animation:scan {cycle}s infinite"/>'
              f'<g style="animation:devise {cycle}s infinite"><rect x="{x3}" y="{y_devise}" width="350" height="62" rx="16" fill="{VERT}" fill-opacity=".12" stroke="{VERT}"/>'
              + t(x3 + 175, y_devise + 40, T['devise'], 24, 800, VERT, 'middle') + '</g>')
    corps += bandeau(40, 446, 1120, T['copilote_mesures'])
    return document(1200, 536, T['copilote_titre'], '\n'.join(css), corps)


# --- 5. MLOps et supervision --------------------------------------------------------------------------------------

TEXTES['en'].update({
    'mlops_etiquette': 'MLOps & supervision',
    'mlops_titre': 'A pipeline that resumes, logs and watches itself',
    'noeuds': [('Kaggle 2×T4', ['one process', 'per GPU']), ('Manifests', ['CSV, resume', 'after a cut']),
               ('Hugging Face', ['features, weights,', 'archives']), ('MLflow', ['each metric linked', 'to its source file']),
               ('Langfuse', ['each question traced,', 'personal data masked']), ('Gervis', ['5 suggestions a day,', 'whitelisted actions'])],
    'boucle': 'automatic relaunch through the Kaggle API',
    'mlops_mesures': ['CAMELYON17 · 500/500 slides extracted · median 2 min 16 s per slide on a T4',
                      'The product extraction reproduces the training one: cosine similarity 1.0'],
})
TEXTES['fr'].update({
    'mlops_etiquette': 'MLOps et supervision',
    'mlops_titre': 'Une chaîne qui reprend, trace et se surveille',
    'noeuds': [('Kaggle 2×T4', ['un processus', 'par GPU']), ('Manifestes', ['CSV, reprise', 'après coupure']),
               ('Hugging Face', ['représentations,', 'poids, archives']), ('MLflow', ['chaque mesure liée', 'à son fichier source']),
               ('Langfuse', ['chaque question tracée,', 'données masquées']), ('Gervis', ['5 suggestions par jour,', 'liste blanche d’actions'])],
    'boucle': "relance automatique par l'API Kaggle",
    'mlops_mesures': ['CAMELYON17 · 500/500 lames extraites · médiane 2 min 16 s par lame sur T4',
                      "L'extraction du produit refait celle de l'entraînement : similarité cosinus 1,0"],
})


def mlops(langue):
    T = TEXTES[langue]
    css = ['.jauge{transform-box:fill-box;transform-origin:0 50%;animation:jauge 3.2s linear infinite}',
           '@keyframes jauge{from{transform:scaleX(0)}to{transform:scaleX(1)}}',
           '.monte{transform-box:fill-box;transform-origin:50% 100%;animation:monte 3s ease-out infinite}',
           '@keyframes monte{0%{transform:scaleY(0)}40%,85%{transform:scaleY(1)}100%{transform:scaleY(0)}}',
           '.trace{transform-box:fill-box;transform-origin:0 50%;animation:trace 3.4s ease-out infinite}',
           '@keyframes trace{0%{transform:scaleX(0)}45%,85%{transform:scaleX(1)}100%{transform:scaleX(0)}}',
           '.coche{animation:coche 4s steps(1) infinite}',
           '@keyframes coche{0%{opacity:0}25%,100%{opacity:1}}',
           '.anneau{transform-box:fill-box;transform-origin:50% 50%;animation:tourne 6s linear infinite}',
           '@keyframes tourne{to{transform:rotate(360deg)}}',
           '.respire{transform-box:fill-box;transform-origin:50% 50%;animation:respire 3s ease-in-out infinite}',
           '@keyframes respire{0%,100%{transform:scale(.94)}50%{transform:scale(1.04)}}',
           '.idee{animation:idee 5s infinite}',
           '@keyframes idee{0%{opacity:.15}20%,85%{opacity:1}100%{opacity:.15}}']
    corps = entete(40, 54, T['mlops_etiquette'], T['mlops_titre'])
    largeur, ecart, y0, h = 168, 22.4, 118, 196
    centres = []
    for i, (titre, lignes) in enumerate(T['noeuds']):
        x = 40 + i * (largeur + ecart)
        centres.append(x + largeur / 2)
        corps += (f'<rect x="{x:.1f}" y="{y0}" width="{largeur}" height="{h}" rx="16" fill="{SURFACE}" stroke="{BORD}"/>'
                  + t(round(x + 16, 1), y0 + 32, titre, 17, 700) + noeud_mlops(i, x + 16, y0 + 50) +
                  t(round(x + 16, 1), y0 + 156, lignes[0], 13.5, 500, SECOND) + t(round(x + 16, 1), y0 + 176, lignes[1], 13.5, 500, SECOND))
    yb, yr = y0 + h + 24, y0 + h + 70
    boucle = f'M{centres[0]:.1f},{yb} H{centres[-1]:.1f} V{yr} H{centres[0]:.1f} Z'
    corps += f'<path d="{boucle}" fill="none" stroke="{ACCENT_CLAIR}" stroke-opacity=".35" stroke-width="1.5" stroke-dasharray="3 6"/>'
    for c in centres:
        corps += f'<line x1="{c:.1f}" y1="{y0 + h}" x2="{c:.1f}" y2="{yb}" stroke="{ACCENT_CLAIR}" stroke-opacity=".35"/>'
    for k in range(5):
        corps += (f'<circle r="4.5" fill="{ACCENT_CLAIR}" filter="url(#lueur)"><animateMotion dur="9s" begin="{-k * 1.8:.1f}s" '
                  f'repeatCount="indefinite" path="{boucle}"/></circle>')
    corps += (f'<rect x="{(centres[0] + centres[-1]) / 2 - 210:.1f}" y="{yr - 15}" width="420" height="30" rx="15" fill="#1A1922" stroke="{BORD}"/>'
              + t(round((centres[0] + centres[-1]) / 2, 1), yr + 5, '↻ ' + T['boucle'], 14, 600, SECOND, 'middle'))
    corps += bandeau(40, yr + 34, 1120, T['mlops_mesures'])
    return document(1200, yr + 34 + 70 + 24, T['mlops_titre'], '\n'.join(css), corps)


def noeud_mlops(i, x, y):
    """Dessin animé de chaque maillon (zone 136 × 80)."""
    if i == 0:
        svg = ''
        for k in range(2):
            yy = y + 8 + k * 36
            svg += (t(x, yy + 4, f'GPU {k}', 12, 600, TERTIAIRE, classe='mono') +
                    f'<rect x="{x + 50}" y="{yy - 6}" width="86" height="12" rx="6" fill="#FFFFFF" fill-opacity=".07"/>'
                    f'<rect class="jauge" x="{x + 50}" y="{yy - 6}" width="86" height="12" rx="6" fill="{VERT}" style="animation-duration:{3.2 + k * .9:.1f}s"/>')
        return svg
    if i == 1:
        svg = ''
        for k, nom in enumerate(['patient_012_node_3', 'patient_013_node_0', 'patient_015_node_2', 'patient_017_node_4']):
            yy = y + 6 + k * 21
            svg += (t(x, yy + 4, nom, 10.5, 500, SECOND, classe='mono') +
                    f'<g class="coche" style="animation-delay:{k * .9:.1f}s">' + t(x + 136, yy + 5, '✓', 14, 800, VERT, 'end') + '</g>')
        return svg
    if i == 2:
        svg = ''
        for k in range(3):
            yy = y + 8 + k * 22
            svg += (f'<ellipse cx="{x + 40}" cy="{yy + 14}" rx="34" ry="7" fill="{AMBRE}" fill-opacity=".35"/>'
                    f'<rect x="{x + 6}" y="{yy}" width="68" height="14" fill="{AMBRE}" fill-opacity=".22"/>'
                    f'<ellipse cx="{x + 40}" cy="{yy}" rx="34" ry="7" fill="{AMBRE}" fill-opacity=".7"/>')
        for k, sens in enumerate((-1, 1)):
            xx = x + 100 + k * 22
            depart, arrivee = (y + 70, y + 8) if sens < 0 else (y + 8, y + 70)
            svg += (f'<line x1="{xx}" y1="{y + 8}" x2="{xx}" y2="{y + 70}" stroke="{AMBRE}" stroke-opacity=".3"/>'
                    f'<circle r="3.5" fill="{AMBRE}"><animateMotion dur="1.6s" begin="{k * .8}s" repeatCount="indefinite" '
                    f'path="M{xx},{depart} V{arrivee}"/></circle>')
        return svg
    if i == 3:
        svg = f'<line x1="{x}" y1="{y + 74}" x2="{x + 136}" y2="{y + 74}" stroke="{BORD}"/>'
        for k, hauteur in enumerate([26, 38, 34, 48, 52, 60, 66]):
            svg += (f'<rect class="monte" x="{x + 4 + k * 19}" y="{y + 74 - hauteur}" width="12" height="{hauteur}" rx="3" '
                    f'fill="{ACCENT_CLAIR}" fill-opacity="{.45 + k * .08:.2f}" style="animation-delay:{k * .12:.2f}s"/>')
        return svg
    if i == 4:
        svg = ''
        for k, (decalage, longueur) in enumerate([(0, 136), (10, 60), (30, 80), (74, 50)]):
            yy = y + 6 + k * 19
            svg += (f'<rect class="trace" x="{x + decalage}" y="{yy}" width="{longueur}" height="11" rx="5.5" '
                    f'fill="{VERT if k == 0 else ACCENT_CLAIR}" fill-opacity="{.85 if k == 0 else .6}" style="animation-delay:{k * .25:.2f}s"/>')
        return svg
    svg = (f'<g class="respire"><circle cx="{x + 30}" cy="{y + 38}" r="24" fill="url(#orbe)" filter="url(#lueur)"/></g>'
           f'<ellipse class="anneau" cx="{x + 30}" cy="{y + 38}" rx="33" ry="12" fill="none" stroke="{ACCENT_CLAIR}" stroke-width="1.6" stroke-dasharray="4 5"/>')
    for k in range(5):
        yy = y + 8 + k * 15
        svg += (f'<g class="idee" style="animation-delay:{k * .35:.2f}s"><circle cx="{x + 74}" cy="{yy}" r="3" fill="{VERT if k < 3 else AMBRE}"/>'
                f'<rect x="{x + 82}" y="{yy - 3}" width="{54 - (k * 7) % 20}" height="6" rx="3" fill="{SECOND}" fill-opacity=".55"/></g>')
    return svg


if __name__ == '__main__':
    (ICI / 'logo.svg').write_text(logo(), encoding='utf-8')
    for langue in ('en', 'fr'):
        for nom, fabrique in (('apercu', apercu), ('vision', vision), ('copilote', copilote), ('mlops', mlops)):
            chemin = ICI / f'{nom}_{langue}.svg'
            chemin.write_text(fabrique(langue), encoding='utf-8')
            print(f'{chemin.name:18s} {chemin.stat().st_size / 1024:6.1f} Ko')
