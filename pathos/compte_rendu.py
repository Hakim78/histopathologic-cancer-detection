"""Compte rendu de second regard assisté par IA : une page HTML au format A4, enregistrée en PDF par le navigateur.

Gabarit établi le 12 novembre 2026 à partir de :
- le parcours de lecture validé par la FDA pour Paige Prostate (DEN200080) et Ibex (K241232) : impression du
  pathologiste, puis assistance, puis décision confirmer / infirmer / complément ;
- les champs ganglionnaires de l'ICCR, du protocole du CAP et des données minimales de l'INCa ;
- ISO 15189 : les identifiants du document sur chaque page ;
- le règlement européen sur l'IA (art. 13, 14 et 26) et le code de la santé publique (art. L4001-3).

Trois règles tiennent tout le document :
- la proposition de l'IA est un encadré secondaire ; la décision du pathologiste porte le poids visuel ;
- l'IA ne pose jamais de catégorie pN ni de classe macro, micro ou cellules isolées : l'étendue qu'elle mesure
  est une estimation logicielle, et les données ganglionnaires sont laissées vides pour le pathologiste ;
- sans décision enregistrée, chaque page porte « NON VALIDÉ » en filigrane.

Le texte brut (.txt) reste la version canonique, comparable par diff : son SHA-256 figure en traçabilité.
Le PDF est produit par le navigateur du poste (Enregistrer en PDF) : aucune donnée ne sort de la machine et le
serveur n'embarque aucune bibliothèque de plus.
"""
from html import escape

LIBELLES_ISSUE = {
    'confirmee': 'Proposition confirmée',
    'rejetee': 'Proposition infirmée',
    'complements_requis': 'Complément demandé',
}
LIBELLES_IMPRESSION = {'negatif': 'Négatif', 'positif': 'Positif', 'doute': 'Doute'}

MENTIONS = [
    ("Document établi avec l'assistance d'un logiciel d'intelligence artificielle de recherche, non marqué CE. "
     "Les signalements de l'IA sont une aide à la relecture : ils ne constituent pas un diagnostic, ne permettent "
     "pas d'exclure une métastase, en particulier des cellules tumorales isolées, et ne dispensent pas de l'examen "
     "complet des lames. Le diagnostic et la classification pN relèvent du seul pathologiste signataire."),
    ("Le pathologiste peut écarter, corriger ou infirmer la proposition du système à tout moment "
     "(règlement (UE) 2024/1689, art. 14). Les journaux de l'analyse sont conservés par l'établissement (art. 26)."),
    ("Information du patient : le recours à un traitement algorithmique doit être porté à sa connaissance "
     "(code de la santé publique, art. L4001-3)."),
]

STYLE = """
:root { --encre:#17161C; --gris:#5C5A64; --gris-clair:#8C8A94; --filet:#DAD8DF; --encart:#F6F5F8;
        --accent:#5B3FC4; --accent-fond:#F3F0FC; --alerte:#8A5300; --alerte-fond:#FFF6E6; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; color: var(--encre); font: 8.8pt/1.38 "Segoe UI", Inter, "Helvetica Neue", Arial, sans-serif;
       font-variant-numeric: tabular-nums; -webkit-font-smoothing: antialiased; }
h1 { font-size: 14.5pt; line-height: 1.2; margin: 0; letter-spacing: -.015em; font-weight: 700; text-wrap: balance; }
h2 { font-size: 7.4pt; letter-spacing: .1em; text-transform: uppercase; color: var(--gris); font-weight: 700;
     margin: 0 0 2mm; padding-bottom: 1.1mm; border-bottom: .6pt solid var(--filet); }
p { margin: 0; }
.mono { font-family: Consolas, "JetBrains Mono", "SFMono-Regular", monospace; font-size: 8.2pt; letter-spacing: 0; }
section.bloc { margin-top: 4mm; break-inside: avoid; }

/* Bandeau réglementaire, répété en tête de chaque page. */
.bandeau { display: flex; gap: 2.4mm; align-items: center; padding: 2mm 3mm; border-radius: 1.6mm;
           background: var(--encre); color: #FFFFFF; font-size: 8pt; font-weight: 600; }
.bandeau b { display: inline-grid; place-items: center; width: 4.2mm; height: 4.2mm; border-radius: 50%;
             border: .8pt solid #FFFFFF; font-size: 7pt; flex: none; }

/* En-tête : identité de la structure à gauche, références du document à droite. */
.entete { display: grid; grid-template-columns: 1fr auto; gap: 6mm; margin-top: 4mm; align-items: start; }
.structure { display: flex; gap: 3mm; align-items: center; }
.marque { width: 9mm; height: 9mm; border-radius: 50%; flex: none;
          background: radial-gradient(circle at 35% 32%, #9C86F5, var(--accent) 62%, #3A2690); }
.structure strong { display: block; font-size: 10.5pt; }
.structure span { color: var(--gris); font-size: 8pt; }
.references { display: grid; grid-template-columns: auto auto; gap: .6mm 4mm; font-size: 8pt; text-align: right; }
.references dt { color: var(--gris); }
.references dd { margin: 0; font-weight: 700; }
.titre { margin-top: 4.4mm; padding-bottom: 2.8mm; border-bottom: 1.4pt solid var(--encre); }
.titre p { margin-top: 1.2mm; color: var(--gris); font-size: 8.8pt; }
.demo { display: inline-block; margin-top: 2mm; padding: .6mm 2.2mm; border-radius: 1mm;
        background: var(--alerte-fond); color: var(--alerte); font-size: 7.6pt; font-weight: 700; }

/* Couples libellé : valeur, à la manière des comptes rendus synoptiques du CAP. */
.deux { display: grid; grid-template-columns: 1fr 1fr; gap: 0 8mm; }
dl.synoptique { display: grid; grid-template-columns: 35mm 1fr; gap: .7mm 3mm; margin: 0; }
dl.synoptique dt { color: var(--gris); }
dl.synoptique dd { margin: 0; font-weight: 600; }

table { width: 100%; border-collapse: collapse; font-size: 8.6pt; }
th { text-align: left; font-size: 7pt; letter-spacing: .08em; text-transform: uppercase; color: var(--gris);
     font-weight: 700; padding: 1.4mm 2mm; border-bottom: .8pt solid var(--encre); }
td { padding: 1.4mm 2mm; border-bottom: .5pt solid var(--filet); vertical-align: top; }
td.nombre, th.nombre { text-align: right; }

/* Chronologie de lecture : l'ordre impression, assistance, relecture, décision se lit d'un coup d'oeil. */
.chronologie { display: grid; grid-template-columns: repeat(4, 1fr); position: relative; margin-top: 1mm; }
.chronologie::before { content: ''; position: absolute; left: 3mm; right: 3mm; top: 2.6mm; border-top: .8pt solid var(--filet); }
.etape { position: relative; padding-right: 3mm; }
.etape i { display: grid; place-items: center; width: 5.2mm; height: 5.2mm; border-radius: 50%; font-style: normal;
           font-size: 7.4pt; font-weight: 700; background: #FFFFFF; border: .8pt solid var(--encre); position: relative; }
.etape.faite i { background: var(--encre); color: #FFFFFF; }
.etape strong { display: block; margin-top: 1.2mm; font-size: 7.6pt; text-transform: uppercase; letter-spacing: .06em; color: var(--gris); }
.etape span { display: block; font-weight: 700; }
.etape small { display: block; color: var(--gris); font-size: 7.8pt; }

/* La proposition de l'IA : encadré secondaire, filet gris. */
.proposition { border: .7pt solid var(--filet); background: var(--encart); border-radius: 2mm; padding: 2.8mm 3.6mm; }
.proposition h2 { border-bottom-color: #E6E4EA; }
.proposition .resultat { font-size: 10.5pt; font-weight: 700; margin-bottom: 1.4mm; }
.proposition .rappel { margin-top: 1.8mm; color: var(--gris); font-size: 7.8pt; }

/* La décision du pathologiste : le poids visuel de la page. */
.decision { border: 1pt solid var(--accent); border-left-width: 4pt; background: var(--accent-fond); border-radius: 2mm;
            padding: 3.2mm 4mm; }
.decision h2 { color: var(--accent); border-bottom-color: #D9D0F7; }
.decision .issue { font-size: 13pt; font-weight: 800; letter-spacing: -.01em; margin-bottom: 1.8mm; }
.decision.absente { border-color: #C0392B; background: #FDF1EF; }
.decision.absente h2, .decision.absente .issue { color: #A93226; }
.signature { display: grid; grid-template-columns: 1fr 1fr; gap: 6mm; margin-top: 2.8mm; padding-top: 2.4mm; border-top: .6pt solid #D9D0F7; }
.signature .trait { border-bottom: .8pt solid var(--encre); height: 6mm; }
.signature small { display: block; color: var(--gris); font-size: 7.4pt; margin-top: 1mm; }

/* Données ganglionnaires : champs vides, remplis par le pathologiste, jamais par le logiciel. */
.champs { display: grid; grid-template-columns: 1fr; gap: 1.5mm; }
.champ { display: flex; gap: 2.4mm; align-items: baseline; }
.champ .ligne { flex: 1; border-bottom: .7pt dotted #9A98A3; min-height: 4.4mm; }
.champ .unite { color: var(--gris); }
.cases { display: flex; gap: 5mm; }
.cases span::before { content: ''; display: inline-block; width: 3mm; height: 3mm; border: .8pt solid var(--encre);
                      border-radius: .5mm; margin-right: 1.4mm; vertical-align: -.4mm; }
.fixe { margin-top: 2mm; padding: 2mm 3mm; border-left: 2.4pt solid var(--encre); background: var(--encart); font-weight: 600; }

.alertes li { margin-bottom: 1mm; }
ul { margin: 0; padding-left: 4mm; }
.limites li { margin-bottom: .6mm; }
.limites em { color: var(--gris); font-size: 7.8pt; }
.mentions p { color: var(--gris); font-size: 7pt; line-height: 1.38; margin-bottom: 1mm; }

.filigrane { position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%) rotate(-30deg); z-index: 5;
             font-size: 92pt; font-weight: 800; letter-spacing: .06em; color: rgba(192, 57, 43, .11);
             white-space: nowrap; pointer-events: none; }

/* À l'écran : deux feuilles A4 sur un fond gris, une barre pour enregistrer. */
@media screen {
  body { background: #E9E8EC; padding: 18mm 0 12mm; }
  .feuille { width: 210mm; min-height: 297mm; margin: 0 auto 8mm; background: #FFFFFF; padding: 14mm 15mm 18mm;
             box-shadow: 0 1px 2px rgba(0,0,0,.08), 0 8px 28px rgba(0,0,0,.10); position: relative; }
  .pied-ecran { position: absolute; left: 15mm; right: 15mm; bottom: 8mm; display: flex; justify-content: space-between;
                color: var(--gris-clair); font-size: 7.2pt; border-top: .5pt solid var(--filet); padding-top: 1.6mm; }
  .barre { position: fixed; top: 0; left: 0; right: 0; z-index: 10; display: flex; gap: 10px; align-items: center;
           justify-content: center; padding: 10px; background: rgba(23, 22, 28, .92); color: #FFFFFF;
           font: 600 13px "Segoe UI", Inter, Arial, sans-serif; backdrop-filter: blur(6px); }
  .barre button, .barre a { font: inherit; padding: 7px 14px; border-radius: 6px; border: 0; cursor: pointer;
                            text-decoration: none; transition: transform 160ms cubic-bezier(.23, 1, .32, 1), background-color 150ms ease; }
  .barre button { background: #6D4FD8; color: #FFFFFF; }
  .barre a { background: #34323D; color: #FFFFFF; }
  .barre button:active, .barre a:active { transform: scale(.97); }
}
@media print {
  .barre, .pied-ecran { display: none !important; }
  .feuille + .feuille { break-before: page; }
}
"""


def _e(valeur):
    return escape('' if valeur is None else str(valeur))


def _synoptique(couples):
    return '<dl class="synoptique">' + ''.join(
        f'<dt>{_e(libelle)}</dt><dd{" class=mono" if mono else ""}>{_e(valeur)}</dd>'
        for libelle, valeur, mono in couples) + '</dl>'


def _chaine_css(texte):
    """Une chaîne sûre dans un `content: "..."` de CSS."""
    return '"' + str(texte).replace('\\', '\\\\').replace('"', '\\"').replace('\n', ' ') + '"'


def rendre(c):
    """HTML complet du compte rendu à partir du contexte préparé par le serveur."""
    decision = c.get('decision')
    references = ''.join(f'<dt>{_e(a)}</dt><dd>{_e(b)}</dd>' for a, b in (
        ('N° de rapport', c['numero']), ('Version', c['version']), ('Émis le', c['emis_le'])))
    structure = c.get('laboratoire') or "Structure d'anatomie et cytologie pathologiques"
    sous_structure = 'Service émetteur' if c.get('laboratoire') else 'Nom à renseigner dans Réglages, profil du laboratoire'
    if c.get('demo'):
        # Une lame fictive ne porte jamais le nom d'un établissement réel, même si le profil en contient un.
        structure, sous_structure = 'Laboratoire de démonstration', 'Aucune structure réelle : lame fictive'
    bandeau = ('<div class="bandeau"><b>i</b>Prototype de recherche, non marqué CE. '
               'Ne doit pas servir de base unique à un diagnostic.</div>')

    cas = c.get('cas') or {}
    identification = '<div class="deux">' + _synoptique([
        ('Examen', cas.get('accession') or 'non renseigné', False),
        ('Prélèvement', cas.get('prelevement') or 'non renseigné', False),
        ('Tissu', cas.get('tissu') or 'non renseigné', False),
    ]) + _synoptique([
        ('Patient', "identité non transmise au logiciel", False),
        ('Pathologiste', (decision or {}).get('operateur') or c.get('operateur') or 'non renseigné', False),
        ('Analyse', f"n° {c['analyse_id']}, {c['analyse_le']}", False),
    ]) + '</div>'

    lame = c['lame']
    tableau_lames = ('<table><thead><tr><th>Lame</th><th>Bloc</th><th>Coloration</th>'
                     '<th class="nombre">Couverture tissulaire</th><th class="nombre">Tuiles floues</th><th>Statut</th>'
                     '</tr></thead><tbody><tr>'
                     f'<td><b>{_e(lame["nom"])}</b><br><span class="mono">{_e(lame["fichier"])}</span></td>'
                     f'<td>{_e(lame["bloc"])}</td><td>{_e(lame["coloration"])}</td>'
                     f'<td class="nombre">{_e(lame["couverture"])}</td><td class="nombre">{_e(lame["floues"])}</td>'
                     f'<td>{_e(lame["statut"])}</td></tr></tbody></table>')

    etapes = ''.join(
        f'<div class="etape{" faite" if faite else ""}"><i>{i + 1}</i><strong>{_e(titre)}</strong>'
        f'<span>{_e(valeur)}</span><small>{_e(detail)}</small></div>'
        for i, (titre, valeur, detail, faite) in enumerate(c['chronologie']))

    p = c['proposition']
    proposition = (f'<div class="proposition"><h2>Proposition du système</h2><p class="resultat">{_e(p["resultat"])}</p>'
                   + _synoptique([('Régions signalées', p['regions'], False),
                                  ('Plus grande étendue', p['etendue'], False),
                                  ('Tuiles à relire', p['signalees'], False)])
                   + '<p class="rappel">Les signalements sont une recommandation de relecture. Ils ne constituent '
                     "pas un diagnostic. L'étendue est une estimation logicielle, non utilisable pour la "
                     'classification.</p></div>')

    if decision:
        bloc_decision = (
            f'<div class="decision"><h2>Décision du pathologiste</h2><p class="issue">{_e(decision["libelle"])}</p>'
            + _synoptique([('Commentaire', decision.get('commentaire') or 'aucun', False),
                           ('Assistance active', 'oui' if decision.get('assistance') else 'non', False),
                           ('Durée de lecture', decision.get('duree') or 'non mesurée', False)])
            + '<div class="signature"><div>'
              f'<strong>{_e(decision["operateur"])}</strong><small>Validé le {_e(decision["horodatage"])}</small></div>'
              '<div><div class="trait"></div><small>Validation électronique Pathos Pro, non équivalente à une '
              'signature électronique qualifiée.</small></div></div></div>')
    else:
        bloc_decision = ('<div class="decision absente"><h2>Décision du pathologiste</h2>'
                         '<p class="issue">Aucune décision enregistrée</p>'
                         "<p>Ce document n'est pas valide. Il ne peut pas circuler comme un compte rendu.</p></div>")

    champs = ''.join(f'<div class="champ"><span>{_e(libelle)}</span><span class="ligne"></span>'
                     f'<span class="unite">{_e(unite)}</span></div>' for libelle, unite in (
        ('Ganglions sentinelles examinés', ''),
        ('dont avec macrométastase, plus de 2 mm', ''),
        ('dont avec micrométastase, plus de 0,2 mm à 2 mm ou plus de 200 cellules', ''),
        ('dont avec cellules tumorales isolées seules', ''),
        ('Taille de la plus grande métastase, mesurée par le pathologiste', 'mm'),
    ))
    champs += ('<div class="champ"><span>Extension extraganglionnaire</span><span class="cases">'
               '<span>non vue</span><span>présente</span><span>non évaluable</span></span></div>'
               '<div class="champ"><span>Techniques</span><span class="cases"><span>HES</span>'
               '<span>immunohistochimie, cytokératine</span></span></div>')

    alertes = ''
    if c.get('alertes'):
        alertes = ('<section class="bloc alertes"><h2>Alertes de l\'analyse</h2><ul>'
                   + ''.join(f'<li>{_e(a)}</li>' for a in c['alertes']) + '</ul></section>')
    limites = '<ul class="limites">' + ''.join(
        f'<li>{_e(titre)} <em>{_e(source)}</em></li>' for titre, source in c['limites']) + '</ul>'
    mentions = ''.join(f'<p>{_e(m)}</p>' for m in MENTIONS + [c['destination']])

    pied = c['pied']
    pied_ecran = lambda page: f'<div class="pied-ecran"><span>{_e(pied)}</span><span>Page {page} / 2</span></div>'
    filigrane = '' if decision else '<div class="filigrane">NON VALIDÉ</div>'
    demo = '<span class="demo">Exemple : lame de démonstration, données fictives</span>' if c.get('demo') else ''
    entete = (f'{bandeau}<div class="entete"><div class="structure"><span class="marque"></span><div>'
              f'<strong>{_e(structure)}</strong><span>{_e(sous_structure)}</span></div></div>'
              f'<dl class="references">{references}</dl></div>')

    return f'''<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Compte rendu {_e(c["numero"])} · {_e(lame["nom"])}</title>
<style>{STYLE}
@page {{ size: A4; margin: 14mm 15mm 16mm;
  @bottom-left {{ content: {_chaine_css(pied)}; font: 7.2pt "Segoe UI", Arial, sans-serif; color: #8C8A94; }}
  @bottom-right {{ content: "Page " counter(page) " / " counter(pages); font: 7.2pt "Segoe UI", Arial, sans-serif; color: #8C8A94; }} }}
</style></head>
<body>
<div class="barre"><span>Compte rendu {_e(c["numero"])}</span>
<button type="button" onclick="window.print()">Enregistrer en PDF</button>
<a href="{_e(c["lien_texte"])}">Texte brut (.txt)</a></div>
{filigrane}
<section class="feuille">
{entete}
<div class="titre"><h1>Compte rendu de second regard assisté par IA</h1>
<p>Annexe au compte rendu anatomopathologique. Ne le remplace pas.</p>{demo}</div>
<section class="bloc"><h2>Identification</h2>{identification}</section>
<section class="bloc"><h2>Lame examinée</h2>{tableau_lames}</section>
<section class="bloc"><h2>Chronologie de lecture</h2><div class="chronologie">{etapes}</div></section>
<section class="bloc">{proposition}</section>
<section class="bloc">{bloc_decision}</section>
{pied_ecran(1)}
</section>
<section class="feuille">
{bandeau}
<section class="bloc"><h2>Données ganglionnaires, à compléter par le pathologiste</h2><div class="champs">{champs}</div>
<p class="fixe">Classification pN : établie par le pathologiste dans le compte rendu anatomopathologique
(UICC, édition à préciser).</p></section>
<section class="bloc"><h2>Traçabilité technique</h2>{_synoptique(c["tracabilite"])}</section>
{alertes}
<section class="bloc"><h2>Limites connues du système</h2>{limites}</section>
<section class="bloc mentions"><h2>Mentions</h2>{mentions}</section>
{pied_ecran(2)}
</section>
<script>if (new URLSearchParams(location.search).has('imprimer')) addEventListener('load', () => setTimeout(() => print(), 300));</script>
</body></html>
'''
