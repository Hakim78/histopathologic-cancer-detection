"""Découpage des documents en passages citables.

  py -3.12 -m recherche.decoupage       écrit corpus/index/passages.jsonl à partir de corpus/brut/

Un passage fait environ 250 mots (au plus 330), coupé entre deux phrases, jamais au milieu. Il porte le
titre du document et le chemin de sa section : « Recommandation X › 3. Ganglion sentinelle › 3.2 Examen
extemporané ». Ce préfixe sert deux fois : la recherche le lit (un passage qui dit « elle » sait de quoi il
parle), et le copilote le cite (le pathologiste sait où vérifier).

Lecteurs :
  pdf      PyMuPDF : titres repérés par la taille de police ou le gras, en-têtes et pieds de page retirés
           (une ligne présente sur au moins 2 pages et plus de 30 % d'entre elles), lignes de sommaire retirées (« ..... 12 »)
  html     BeautifulSoup : h1 à h4, paragraphes, éléments de liste, cellules de tableau
  tableau  fichier tabulé (BDPM, ADICAP) décrit dans sources.json : séparateur, encodage, colonnes, gabarit
           d'une ligne, regroupement, filtre
"""
import collections
import json
import os
import re
import unicodedata

from recherche.corpus import BRUT, PROTOTYPE, charger_sources, chemin_brut, lire_manifeste

INDEX = os.path.join(PROTOTYPE, 'corpus', 'index')
PASSAGES = os.path.join(INDEX, 'passages.jsonl')
CIBLE_MOTS = 250
MAX_MOTS = 330
SEPARATEUR_SECTION = ' › '
FIN_DE_PHRASE = re.compile(r'(?<=[.!?;])\s+(?=[A-ZÀ-Ü0-9«•])')
LIGNE_DE_SOMMAIRE = re.compile(r'\.{4,}\s*\d+\s*$')
NUMERO_DE_PAGE = re.compile(r'^\s*(page\s*)?\d+\s*(/\s*\d+)?\s*$', re.I)


def normaliser(texte):
    brut = unicodedata.normalize('NFD', texte.lower())
    return ''.join(c for c in brut if unicodedata.category(c) != 'Mn')


def propre(texte):
    """Espaces normalisés, tirets conditionnels retirés. Les césures de fin de ligne sont gardées : les recoller
    à l'aveugle fusionnerait aussi les vrais traits d'union (« pN0(i+)-négatif »)."""
    texte = texte.replace('­', '').replace(' ', ' ')
    return re.sub(r'\s+', ' ', texte).strip()


# ----------------------------------------------------------------------------- PDF
def lignes_pdf(chemin):
    """(page, taille de police, gras, texte) pour chaque ligne du document."""
    import fitz
    lignes = []
    with fitz.open(chemin) as document:
        for numero, page in enumerate(document, 1):
            for bloc in page.get_text('dict')['blocks']:
                for ligne in bloc.get('lines', []):
                    morceaux = [s for s in ligne['spans'] if s['text'].strip()]
                    if not morceaux:
                        continue
                    texte = propre(''.join(s['text'] for s in morceaux))
                    taille = round(max(s['size'] for s in morceaux), 1)
                    gras = all(s['flags'] & 16 for s in morceaux)
                    lignes.append((numero, taille, gras, texte))
    return lignes


def sections_pdf(chemin):
    """Liste de (chemin de section, page, paragraphes) reconstruite depuis la mise en page."""
    lignes = lignes_pdf(chemin)
    if not lignes:
        return []
    pages = max(l[0] for l in lignes)
    # En-têtes et pieds de page : la même ligne (chiffres retirés) sur au moins 2 pages et plus de 30 % d'entre elles.
    pages_de_la_ligne = collections.defaultdict(set)
    for page, _, _, texte in lignes:
        pages_de_la_ligne[re.sub(r'\d+', '#', texte)].add(page)
    bruit = {t for t, vues in pages_de_la_ligne.items() if len(vues) >= 2 and len(vues) > 0.3 * pages}
    # Taille du corps de texte : la plus fréquente, pondérée par le nombre de caractères.
    tailles = collections.Counter()
    for _, taille, _, texte in lignes:
        tailles[taille] += len(texte)
    corps = tailles.most_common(1)[0][0]
    niveaux = sorted({t for _, t, _, _ in lignes if t >= corps + 1.0}, reverse=True)

    def est_titre(taille, gras, texte):
        if len(texte) > 140 or texte.endswith((',', ';')):
            return False
        return taille >= corps + 1.0 or (gras and len(texte) < 110 and not texte.endswith('.'))

    sections, chemin_section, courant, page_debut = [], [], [], 1
    for page, taille, gras, texte in lignes:
        if re.sub(r'\d+', '#', texte) in bruit or LIGNE_DE_SOMMAIRE.search(texte) or NUMERO_DE_PAGE.match(texte):
            continue
        if est_titre(taille, gras, texte):
            if courant:
                sections.append((list(chemin_section), page_debut, courant))
                courant = []
            niveau = niveaux.index(taille) if taille in niveaux else len(niveaux)
            chemin_section = chemin_section[:niveau] + [texte]
            chemin_section = chemin_section[-2:]                     # deux niveaux suffisent pour se repérer
            page_debut = page
            continue
        if not courant:
            page_debut = page
        courant.append(texte)
    if courant:
        sections.append((list(chemin_section), page_debut, courant))
    # Les lignes d'un même paragraphe sont recollées : la mise en page coupe les phrases.
    return [(chemin, page, [' '.join(lignes_section)]) for chemin, page, lignes_section in sections]


# ----------------------------------------------------------------------------- HTML
def sections_html(chemin):
    from bs4 import BeautifulSoup
    with open(chemin, 'rb') as flux:
        soupe = BeautifulSoup(flux.read(), 'lxml')
    for inutile in soupe(['script', 'style', 'nav', 'header', 'footer', 'aside', 'form']):
        inutile.decompose()
    sections, chemin_section, courant = [], [], []
    for element in soupe.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'li', 'td']):
        texte = propre(element.get_text(' '))
        if not texte:
            continue
        if element.name in ('h1', 'h2', 'h3', 'h4'):
            if courant:
                sections.append((list(chemin_section), None, courant))
                courant = []
            niveau = int(element.name[1]) - 1
            chemin_section = (chemin_section[:niveau] + [texte])[-2:]
        elif len(texte) > 20:
            courant.append(texte)
    if courant:
        sections.append((list(chemin_section), None, courant))
    return sections


# ----------------------------------------------------------------------------- fichiers tabulés
def sections_tableau(chemin, regles):
    """Un fichier tabulé devient des passages : chaque ligne passe par le gabarit, puis les lignes sont
    regroupées (par la colonne `regrouper_par`, ou par paquets de `par_passage`)."""
    import csv
    with open(chemin, encoding=regles.get('encodage', 'utf-8'), errors='replace', newline='') as flux:
        lecteur = csv.reader(flux, delimiter=regles.get('separateur', '\t'))
        colonnes = regles['colonnes']
        groupes = collections.OrderedDict()
        for valeurs in lecteur:
            if len(valeurs) < len(colonnes):
                valeurs = valeurs + [''] * (len(colonnes) - len(valeurs))
            ligne = {c: propre(v) for c, v in zip(colonnes, valeurs)}
            filtre = regles.get('filtre')
            if filtre and not re.search(filtre['motif'], normaliser(ligne.get(filtre['colonne'], ''))):
                continue
            cle = ligne.get(regles['regrouper_par'], '') if regles.get('regrouper_par') else ''
            groupes.setdefault(cle, []).append(regles['gabarit'].format(**ligne))
    sections = []
    taille = regles.get('par_passage', 20)
    for cle, phrases in groupes.items():
        for debut in range(0, len(phrases), taille):
            sections.append(([cle] if cle else [], None, [' '.join(phrases[debut:debut + taille])]))
    return sections


# ----------------------------------------------------------------------------- passages
def phrases_de(paragraphes):
    for paragraphe in paragraphes:
        for phrase in FIN_DE_PHRASE.split(paragraphe):
            if phrase.strip():
                yield phrase.strip()


def passages_de_section(phrases):
    """Regroupe les phrases en passages de CIBLE_MOTS à MAX_MOTS mots, avec une phrase de recouvrement."""
    passage, mots = [], 0
    for phrase in phrases:
        n = len(phrase.split())
        if passage and mots + n > MAX_MOTS:
            yield ' '.join(passage)
            dernier = passage[-1]
            passage, mots = ([dernier], len(dernier.split())) if len(dernier.split()) < 40 else ([], 0)
        passage.append(phrase)
        mots += n
        if mots >= CIBLE_MOTS:
            yield ' '.join(passage)
            passage, mots = [], 0
    if passage and mots >= 8:                         # une fin de section courte peut porter l'essentiel
        yield ' '.join(passage)


def decouper(source, chemin):
    lecteur = source.get('lecteur', source['format'])
    if lecteur == 'pdf':
        sections = sections_pdf(chemin)
    elif lecteur == 'html':
        sections = sections_html(chemin)
    elif lecteur == 'tableau':
        sections = sections_tableau(chemin, source['tableau'])
    else:
        raise ValueError(f"{source['id']} : lecteur inconnu {lecteur}")
    resultats = []
    for chemin_section, page, paragraphes in sections:
        for texte in passages_de_section(phrases_de(paragraphes)):
            resultats.append({
                'id': f"{source['id']}-{len(resultats) + 1:04d}", 'source_id': source['id'], 'titre': source['titre'],
                'section': SEPARATEUR_SECTION.join(chemin_section), 'page': page, 'texte': texte,
                'editeur': source['editeur'], 'licence': source['licence'], 'url': source['url'], 'date': source['date']})
    return resultats


def main():
    manifeste = lire_manifeste()
    os.makedirs(INDEX, exist_ok=True)
    total = []
    for source in charger_sources():
        chemin = chemin_brut(source)
        if not source['indexer'] or source['id'] not in manifeste or not os.path.exists(chemin):
            continue
        passages = decouper(source, chemin)
        mots = [len(p['texte'].split()) for p in passages]
        print(f"  {source['id']:28} {len(passages):5} passages, {sum(mots) // max(len(mots), 1):4} mots en moyenne")
        total += passages
    with open(PASSAGES, 'w', encoding='utf-8') as flux:
        for p in total:
            flux.write(json.dumps(p, ensure_ascii=False) + '\n')
    print(f"{len(total)} passages écrits dans {os.path.relpath(PASSAGES, PROTOTYPE)} (brut : {os.path.relpath(BRUT, PROTOTYPE)})")


if __name__ == '__main__':
    main()
