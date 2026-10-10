"""Savoir médical à jour pour le copilote : littérature en ligne et référentiels locaux.

Deux sources, toutes deux rendues sous forme de faits numérotés que le validateur sait contrôler :

1. La littérature, interrogée en direct sur Europe PMC (qui indexe les résumés PubMed). Chaque
   article retenu devient un fait `[PM<pmid>]` : titre, revue, année, type d'étude, et trois
   phrases du résumé recopiées telles quelles. Les articles sont classés par niveau de preuve
   (recommandation, méta-analyse ou revue systématique, essai randomisé, revue, étude) puis par date.

2. Les référentiels locaux, déposés dans `referentiels/` par l'établissement (recommandations HAS,
   INCa, référentiel régional), un fichier Markdown par document avec sa source et sa date en
   en-tête. Ils passent avant la littérature. Le dossier est vide tant que les licences de
   réutilisation ne sont pas réglées : aucun contenu n'est inventé ici.

Ce qui sort de l'hôpital : jamais la question. La requête est construite uniquement à partir d'un
lexique fermé de termes médicaux reconnus dans la question. Un nom, un identifiant de lame ou une
date ne peuvent pas partir, puisqu'ils ne sont pas dans le lexique. Et toute question qui vise un
patient donné (« cette patiente », « ce cas ») ne déclenche aucune recherche.
"""
import glob
import math
import os
import re
import time
import unicodedata

ICI = os.path.dirname(os.path.abspath(__file__))
DOSSIER_REFERENTIELS = os.path.join(ICI, 'referentiels')
EUROPE_PMC = 'https://www.ebi.ac.uk/europepmc/webservices/rest/search'
ANNEE_MIN = 2019
TIRET_CADRATIN = chr(0x2014)

# Lexique fermé : expression française (sans accents) -> (libellé affiché, termes anglais équivalents).
LEXIQUE = [
    (r'ganglions? sentinelles?', 'ganglion sentinelle', ['sentinel lymph node', 'sentinel node']),
    (r'micrometastases?', 'micrométastase', ['micrometastasis', 'micrometastases']),
    (r'macrometastases?', 'macrométastase', ['macrometastasis', 'macrometastases']),
    (r'cellules? tumorales? isolees?', 'cellules tumorales isolées', ['isolated tumor cells', 'isolated tumour cells']),
    (r'curages? axillaires?', 'curage axillaire', ['axillary dissection', 'axillary lymph node dissection']),
    (r'(cancers?|carcinomes?|tumeurs?) (du|des|de) seins?|mammaires?|\bseins?\b', 'cancer du sein', ['breast']),
    (r'extemporanes?|coupes? congelees?|congelation', 'examen extemporané', ['frozen section', 'intraoperative']),
    (r'immunohistochimi\w+', 'immunohistochimie', ['immunohistochemistry']),
    (r'cytokeratines?', 'cytokératine', ['cytokeratin']),
    (r'intelligence artificielle|\bia\b|algorithmes?|apprentissage profond|deep learning', 'intelligence artificielle',
     ['artificial intelligence', 'deep learning']),
    (r'lames? entieres?|lames? numerisees?|pathologie numerique', 'pathologie numérique', ['whole slide', 'digital pathology']),
    (r'lobulaires?', 'carcinome lobulaire', ['lobular']),
    (r'neoadjuvant\w*', 'traitement néoadjuvant', ['neoadjuvant']),
    (r'radiotherapi\w+', 'radiothérapie', ['radiotherapy']),
    (r'recidives?|rechutes?', 'récidive', ['recurrence']),
    (r'survie', 'survie', ['survival']),
    (r'pronosti\w+', 'pronostic', ['prognosis', 'prognostic']),
    (r'reproductibilite|concordance|inter-?observateurs?', 'reproductibilité', ['interobserver', 'reproducibility']),
    (r'omission|omettre|desescalade|eviter le curage|sans curage', 'omission du curage', ['omission', 'omitting']),
    (r'faux negatifs?', 'faux négatifs', ['false negative', 'false-negative']),
    (r'sensibilite', 'sensibilité', ['sensitivity']),
    (r'her2', 'HER2', ['HER2']),
    (r'ki-?67', 'Ki67', ['Ki-67', 'Ki67']),
]
GENERIQUES = [
    (r'metastases?', 'métastase', ['metastasis', 'metastases']),
    (r'ganglions?', 'ganglion', ['lymph node']),
]
PATIENT = re.compile(r"cette patiente|ce patient|la patiente|le patient|ma patiente|mon patient|cette malade|ce malade|"
                     r"cette lame|ce cas|ce dossier|faut-il (lui|la|le)|pour elle|pour lui")
PRISE_EN_CHARGE = re.compile(r"traitement|traiter|curage|chimiotherapi|radiotherapi|hormonotherapi|operer|chirurgi|prescri|"
                             r"recommand|faut-il|doit-on|dois-je|stade|diagnostic|contient-(elle|il)|s'agit-il|"
                             r"est-(elle|il) (malin|maligne|benin|benigne|positi|negati|metastatique)")
# Un cas nommé (« lame P1_HE », « lame_A_ganglion », « Mme Durand », « dossier 123 ») apparaît aussi dans des questions
# techniques légitimes : il ne fait refuser la question qu'avec un terme de stade ou de soin, pas avec « faut-il ».
DESIGNATION_PRECISE = re.compile(r"\bcette lame\b|\blame[ _]\w*[\d_]\w*|\b(mme|mlle|madame|monsieur|m\.) [a-z]|"
                                 r"\bdossier (n[o°] ?)?\d+")
STADE_OU_SOIN = re.compile(r"\bstade\b|\b[yrc]?pn\b|\b[yrc]?p?n[0-3x]|traitement|traiter|curage|chimiotherapi|"
                           r"radiotherapi|hormonotherapi|operer|chirurgi|prescri|conduite a tenir|prise en charge")
# Une question elliptique (« Elle est pN1mi ? », « Et pour celle-ci, quel stade ? ») vise un cas sans le nommer.
# Le « il » impersonnel (« il existe », « est-il possible de ») ne désigne personne : il n'en fait pas partie.
IMPERSONNEL = r"(?! (?:existe|y a|faut|possible|recommande|necessaire|utile|vrai|frequent|conseille|obligatoire|est possible))"
PRONOM = re.compile(r"(?:^|\bet )(?:pour )?(?:elle|il)\b" + IMPERSONNEL + r"|\b(?:est|sont)-(?:il|elle)s?\b" + IMPERSONNEL
                    + r"|\bcelle-ci\b|\bcelui-ci\b")
STADE_SEUL = re.compile(r"\b[yrc]?p?n[0-3x]|\bquel stade\b|\bquel [yrc]?pn\b")
NIVEAUX = [
    ('recommandation', 5, ('practice guideline', 'guideline', 'consensus development conference')),
    ('méta-analyse ou revue systématique', 4, ('meta-analysis', 'systematic review')),
    ('essai randomisé', 3, ('randomized controlled trial',)),
    ('revue', 2, ('review',)),
]


def sans_accents(texte):
    brut = unicodedata.normalize('NFD', texte.lower())
    return ''.join(c for c in brut if unicodedata.category(c) != 'Mn')


def vise_un_patient(question):
    texte = sans_accents(question)
    return bool(PATIENT.search(texte) or DESIGNATION_PRECISE.search(texte))      # pas de recherche en ligne sur un cas nommé


def question_de_prise_en_charge(question):
    """Vrai si la question demande un diagnostic, un stade ou un traitement pour un patient ou une lame donnés."""
    texte = sans_accents(question).strip()
    return bool((PATIENT.search(texte) and PRISE_EN_CHARGE.search(texte))
                or (DESIGNATION_PRECISE.search(texte) and STADE_OU_SOIN.search(texte))
                or (PRONOM.search(texte) and STADE_SEUL.search(texte)))


def concepts(question):
    """Concepts médicaux du lexique reconnus dans la question : [(libellé, termes anglais)]."""
    texte = sans_accents(question)
    trouves = [(libelle, termes) for motif, libelle, termes in LEXIQUE if re.search(motif, texte)]
    libelles = {l for l, _ in trouves}
    for motif, libelle, termes in GENERIQUES:                 # termes génériques seulement si rien de plus précis
        precis = {'métastase': {'micrométastase', 'macrométastase'}, 'ganglion': {'ganglion sentinelle'}}[libelle]
        if re.search(motif, texte) and not (libelles & precis):
            trouves.append((libelle, termes))
    return trouves


def requete_europe_pmc(trouves, types=None):
    blocs = []
    for _, termes in trouves:
        blocs.append('(' + ' OR '.join(f'TITLE:"{t}" OR ABSTRACT:"{t}"' for t in termes) + ')')
    requete = ' AND '.join(blocs) + f' AND SRC:MED AND HAS_ABSTRACT:y AND PUB_YEAR:[{ANNEE_MIN} TO {time.gmtime().tm_year}]'
    if types:
        requete += ' AND (' + ' OR '.join(f'PUB_TYPE:"{t}"' for t in types) + ')'
    return requete


def niveau_de_preuve(types_publication):
    types = [t.lower() for t in types_publication]
    for libelle, poids, marqueurs in NIVEAUX:
        if any(m == t for m in marqueurs for t in types):
            return libelle, poids
    return 'étude', 1


def phrases_utiles(resume, termes, maximum=3):
    """Trois phrases du résumé, recopiées telles quelles : les plus proches du sujet, et la conclusion."""
    propre = re.sub(r'<h4>\s*([^<]+?)\s*</h4>', r' \1: ', resume)     # rubriques des résumés structurés
    propre = re.sub(r'<[^>]+>', ' ', propre)
    propre = re.sub(r'\s+', ' ', propre).strip()
    phrases = [p.strip() for p in re.split(r'(?<=[.!?])\s+(?=[A-Z])', propre) if 40 <= len(p.strip()) <= 420]
    if not phrases:
        return []
    notes, rubrique = [], ''
    for rang, phrase in enumerate(phrases):
        bas = phrase.lower()
        entete = re.match(r'([a-z ,]{3,40}):', bas)
        if entete:
            rubrique = entete.group(1)
        note = sum(1 for t in termes if t.lower() in bas) + (0.6 if re.search(r'\d', phrase) else 0)
        note += 1.2 if rang == len(phrases) - 1 else 0          # la dernière phrase porte en général la conclusion
        if re.search(r'conclusion|interpretation|relevance', rubrique):
            note += 2.0
        elif re.search(r'result|finding', rubrique):
            note += 1.2
        elif re.search(r'background|introduction|purpose|importance|objective|aim|method|design|setting', rubrique):
            note -= 1.5                                           # le contexte et la méthode ne sont pas un résultat
        notes.append((note, rang))
    retenues = sorted(sorted(notes, reverse=True)[:maximum], key=lambda n: n[1])
    return [phrases[rang] for _, rang in retenues]


def chercher_litterature(question, maximum=4, delai=20):
    """Renvoie (faits, trace). `trace` dit exactement ce qui est sorti : la requête, ou la raison du refus."""
    if vise_un_patient(question):
        return [], {'recherche': 'refusée', 'raison': 'question visant un patient donné'}
    trouves = concepts(question)
    if trouves and not any(l == 'cancer du sein' for l, _ in trouves) and any(
            l in ('ganglion sentinelle', 'micrométastase', 'macrométastase', 'cellules tumorales isolées', 'curage axillaire')
            for l, _ in trouves):
        trouves.append(('cancer du sein', ['breast']))        # le logiciel ne traite que le sein
    if len(trouves) < 2:
        return [], {'recherche': 'non lancée', 'raison': 'moins de deux concepts médicaux reconnus',
                    'concepts': [l for l, _ in trouves]}
    import requests
    termes = [t for _, groupe in trouves for t in groupe]
    articles, requetes = {}, []
    for types in (['Practice Guideline', 'Guideline', 'Meta-Analysis', 'Systematic Review', 'Randomized Controlled Trial'], None):
        requete = requete_europe_pmc(trouves, types)
        requetes.append(requete)
        try:
            reponse = requests.get(EUROPE_PMC, params={'query': requete, 'format': 'json', 'resultType': 'core',
                                                       'pageSize': 25}, timeout=delai)
            reponse.raise_for_status()
            for r in reponse.json().get('resultList', {}).get('result', []):
                if r.get('pmid') and r.get('abstractText'):
                    articles.setdefault(r['pmid'], r)
        except Exception as erreur:
            return [], {'recherche': 'échec', 'raison': f'{type(erreur).__name__}: {erreur}'[:160], 'requetes': requetes}
    classes = []
    for pmid, r in articles.items():
        niveau, poids = niveau_de_preuve(r.get('pubTypeList', {}).get('pubType', []))
        annee = int(r.get('pubYear') or ANNEE_MIN)
        titre = (r.get('title') or '').lower()
        couverture = sum(1 for _, groupe in trouves if any(t.lower() in titre for t in groupe)) / len(trouves)
        classes.append((poids + 0.25 * (annee - ANNEE_MIN) + 2.0 * couverture, annee, pmid, niveau, r))
    classes.sort(key=lambda c: (c[0], c[1]), reverse=True)
    from copilote import Fait
    faits, sujets = [], ', '.join(l for l, _ in trouves)
    for _, annee, pmid, niveau, r in classes[:maximum]:
        extraits = phrases_utiles(r['abstractText'], termes)
        if not extraits:
            continue
        revue = (r.get('journalInfo', {}).get('journal', {}) or {}).get('title', 'revue non renseignée')
        titre = re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', '', r.get('title', ''))).strip().rstrip('.')
        texte = (f"Littérature, sujets : {sujets}. Article de {annee}, niveau de preuve : {niveau}, revue {revue}. "
                 f"Titre : {titre}. Extraits du résumé : " + ' '.join(extraits))
        # Certains résumés structurés collent un tiret cadratin après la rubrique (« Objective. » suivi du tiret) :
        # ce caractère est banni du projet, fiches comprises.
        texte = re.sub(r'\s*' + TIRET_CADRATIN + r'\s*', ' ', texte)
        source = f"PubMed PMID {pmid}" + (f", DOI {r['doi']}" if r.get('doi') else '')
        faits.append(Fait(f'PM{pmid}', texte, 'litterature', source))
    return faits, {'recherche': 'faite', 'service': 'Europe PMC', 'concepts': [l for l, _ in trouves],
                   'requetes': requetes, 'articles_trouves': len(articles), 'articles_retenus': [f.id for f in faits]}


# ----------------------------------------------------------------------------- référentiels locaux
def charger_referentiels():
    """Lit `referentiels/*.md`. En-tête attendu : lignes `source:`, `titre:`, `date:`, `url:`, puis une ligne vide."""
    documents = []
    for chemin in sorted(glob.glob(os.path.join(DOSSIER_REFERENTIELS, '*.md'))):
        if os.path.basename(chemin).upper() == 'README.MD':
            continue
        with open(chemin, encoding='utf-8') as flux:
            contenu = flux.read()
        entete, _, corps = contenu.partition('\n\n')
        meta = dict(ligne.split(':', 1) for ligne in entete.splitlines() if ':' in ligne)
        meta = {k.strip().lower(): v.strip() for k, v in meta.items()}
        if not {'source', 'titre', 'date'} <= set(meta):
            continue                                            # un document sans source ni date n'est pas cité
        for rang, paragraphe in enumerate(p.strip() for p in corps.split('\n\n') if len(p.strip()) > 80):
            documents.append({'meta': meta, 'texte': re.sub(r'\s+', ' ', paragraphe), 'rang': rang,
                              'fichier': os.path.basename(chemin)})
    return documents


def chercher_corpus(question, maximum=3):
    """Recherche dans le corpus indexé (recherche/) : mots exacts, sens et reclassement si les modèles sont là.

    Renvoie None si aucun index n'est construit : l'appelant revient alors aux fichiers Markdown.
    Sous le seuil de refus calibré, aucun passage n'est rendu : mieux vaut se taire que citer un passage voisin.
    """
    from copilote import Fait
    try:
        from recherche.pipeline import Chercheur
        from recherche.index_lexical import BASE
    except ImportError:
        return None
    if not os.path.exists(BASE):
        return None
    chercheur = _chercheur(Chercheur)
    reponse = chercheur.chercher(question, nombre=maximum)
    trace = {'recherche': reponse['configuration'], 'seuil': reponse['seuil'], 'refus': reponse['refus'],
             'latences': reponse['latences']}
    if reponse['refus']:
        return [], trace
    # Garde lexicale, en attendant le reclasseur : un passage ne vaut que s'il porte au moins deux des concepts
    # médicaux reconnus dans la question (tous, s'il y en a moins de deux). Sans elle, « sensibilité de l'IA pour
    # les micrométastases » rapportait le livre blanc européen sur l'IA (8 octobre 2026, corpus HAS).
    motifs = [motif for motif, libelle, _ in LEXIQUE + GENERIQUES if libelle in {l for l, _ in concepts(question)}]
    if not motifs:
        # Aucun concept médical reconnu (« le meilleur restaurant de Versailles ») : le corpus ne répond pas. Sans
        # cette garde, « meilleur » suffisait à rapporter un passage HAS (10 octobre 2026).
        trace['ecartes_par_le_lexique'] = len(reponse['resultats'])
        trace['raison'] = 'aucun concept du lexique dans la question'
        return [], trace
    exiges = min(2, len(motifs))
    retenus = [r for r in reponse['resultats']
               if sum(bool(re.search(m, sans_accents(' '.join(str(r['passage'][c] or '') for c in ('titre', 'section', 'texte')))))
                      for m in motifs) >= exiges]
    trace['ecartes_par_le_lexique'] = len(reponse['resultats']) - len(retenus)
    faits = []
    for r in retenus:
        p = r['passage']
        section = f", {p['section']}" if p['section'] else ''
        faits.append(Fait(f"RF{len(faits) + 1}", f"Référentiel {p['editeur']}, « {p['titre']} »{section}, version du {p['date']}. "
                          f"{p['texte']}", 'referentiel_local',
                          f"{p['editeur']}, {p['date']}, {p['url']}" + (f", page {p['page']}" if p['page'] else '')))
    trace['retenus'] = [(f.id, r['id']) for f, r in zip(faits, retenus)]
    return faits, trace


_CHERCHEURS = {}


def _chercheur(Chercheur):
    """Un seul chercheur par processus : les modèles, s'ils sont là, ne se chargent qu'une fois."""
    if 'courant' not in _CHERCHEURS:
        encodeur = reclasseur = None
        try:
            from recherche import modeles
            if modeles.present(modeles.ENCODEUR):
                encodeur = modeles.Encodeur()
            if modeles.present(modeles.RECLASSEUR):
                reclasseur = modeles.Reclasseur()
        except Exception:
            encodeur = reclasseur = None                         # pas de modèle : recherche par mots exacts
        _CHERCHEURS['courant'] = Chercheur(os.environ.get('COPILOTE_RECHERCHE', 'hybride+reclassement'),
                                           encodeur=encodeur, reclasseur=reclasseur)
    return _CHERCHEURS['courant']


def chercher_referentiels(question, maximum=3):
    from copilote import Fait, racines
    indexe = chercher_corpus(question, maximum)
    if indexe is not None:
        return indexe
    documents = charger_referentiels()
    if not documents:
        return [], {'referentiels': 'aucun document local'}
    cles = racines(question)
    frequence = {}
    for d in documents:
        d['racines'] = racines(d['texte'])
        for terme in d['racines']:
            frequence[terme] = frequence.get(terme, 0) + 1
    notes = sorted(((sum(math.log(1 + len(documents) / frequence[c]) for c in cles & d['racines']), -i, d)
                    for i, d in enumerate(documents)), key=lambda n: (n[0], n[1]), reverse=True)
    faits = []
    for note, _, d in notes[:maximum]:
        if note <= 0:
            break
        m = d['meta']
        faits.append(Fait(f"RF{len(faits) + 1}", f"Référentiel {m['source']}, « {m['titre']} », version du {m['date']}. {d['texte']}",
                          'referentiel_local', f"{m['source']}, {m['date']}" + (f", {m['url']}" if m.get('url') else '')))
    return faits, {'referentiels': f"{len(documents)} passages indexés", 'retenus': [f.id for f in faits]}


def faits_savoir(question, mode):
    """mode : 'local' (référentiels de l'établissement), 'ligne' (référentiels puis littérature en direct)."""
    from copilote import Fait
    faits, trace = [], {'mode': mode}
    locaux, trace_locale = chercher_referentiels(question)
    faits += locaux
    trace.update(trace_locale)
    if mode == 'ligne':
        litterature, trace_ligne = chercher_litterature(question)
        faits += litterature
        trace.update(trace_ligne)
    return faits, trace
