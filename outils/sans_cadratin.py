"""Remplace le tiret cadratin (U+2014), banni du projet, selon son contexte : deux-points, virgule, parenthèses.

  py -3.12 outils/sans_cadratin.py fichier...            # montre les remplacements, sans écrire
  py -3.12 outils/sans_cadratin.py --ecrire fichier...   # écrit

Relire le résultat : la règle choisie dépend du contexte et se trompe parfois sur la ponctuation.
"""
import re
import sys

EM = chr(0x2014)
FILET = chr(0x2500)
T = '(?:' + EM + r'|\\u2014)'           # le caractère, ou sa forme échappée (JSON, source Python)
MOTS_FR = re.compile(r"[éèêàùçâôîû]|\b(le|la|les|des|du|est|une|un|et|pour|sur|dans|pas|qui|que|au|aux|ce|cette)\b|\b[ldqs]'", re.I)
MOTS_EN = re.compile(r"\b(the|of|and|is|to|with|for|on|in|are|this|that|from|by|was)\b", re.I)
LANGUE = {'fr': True}
DEBUT = r'''^(\s*(?:["']|\w+\([^"]*["'])?)'''      # début de ligne, ou début d'une chaîne de code


def francais(texte):
    return len(MOTS_FR.findall(texte)) >= len(MOTS_EN.findall(texte))


def deux_points():
    return ' : ' if LANGUE['fr'] else ': '


def remplacer(ligne):
    if not re.search(T, ligne):
        return ligne
    # 0. filet d'échelle dessiné avec deux tirets (maquette d'interface)
    ligne = ligne.replace(EM + EM, FILET + FILET).replace('\\u2014\\u2014', '\\u2500\\u2500')
    # 1. case vide de tableau, ou valeur seule dans une chaîne de code ou une cellule HTML
    ligne = re.sub(r'(\|\s*)' + T + r'(\s*)(?=\|)', r'\1-\2', ligne)
    ligne = re.sub(r'''(['"])''' + T + r'\1', r'\1-\1', ligne)
    ligne = re.sub(r'(>\s*)' + T + r'(\s*<)', r'\1-\2', ligne)
    # 2. citation entre guillemets : on garde sa structure, avec un trait d'union espacé
    ligne = re.sub(r'«[^»]*»', lambda m: re.sub(r'\s*' + T + r'\s*', ' - ', m.group(0)), ligne)
    # 3. incise encadrée par deux tirets sur la même ligne, hors tableau : parenthèses
    ligne = re.sub(r'(^|\s|["\'])' + T + r'\s+([^|\\' + EM + r']{1,160}?)\s+' + T + r'(?=\s|$|[,.;:])',
                   lambda m: f'{m.group(1)}({m.group(2).strip()})', ligne)
    # 4. tiret en tête de ligne ou de chaîne : la phrase précédente continue
    ligne = re.sub(DEBUT + T + r'\s+', lambda m: m.group(1) + ': ', ligne)
    # 5. tiret en fin de ligne : la phrase continue sur la ligne suivante
    ligne = re.sub(r'\s+' + T + r'\s*$', deux_points().rstrip(), ligne)
    # 6. ligne de tableau : le tiret relie une valeur à sa précision, une virgule suffit
    if ligne.lstrip().startswith('|'):
        ligne = re.sub(r'\s+' + T + r'\s+', ', ', ligne)

    # 7. tiret simple entre deux mots : deux-points ; virgule si la phrase a déjà des deux-points
    #    (avant ou après) ou si la suite commence par une conjonction ; deux-points dans un titre
    def simple(m, texte=ligne):
        avant = re.split(r'[.!?]\s', texte[:m.start()])[-1]
        apres = re.split(r'[.!?](\s|$)', texte[m.end():])[0]
        if re.match(r'\s*(<p><em>|Figure|Fig\.|Table|Tableau|Annexe)', avant):
            return deux_points()
        if re.match(r'\s*#', avant):
            return ', ' if ':' in apres else deux_points()
        if re.match(r"(et|mais|ou|donc|puis|and|but|or|so)\b", apres, re.I):
            return ', '
        if ':' in avant.replace('://', '') or ':' in apres.replace('://', ''):
            return ', '
        return deux_points()
    ligne = re.sub(r'\s+' + T + r'\s+', simple, ligne)
    # 8. tiret collé entre deux caractères : trait d'union
    ligne = re.sub(r'(?<=\S)' + T + r'(?=\S)', '-', ligne)
    return ligne


if __name__ == '__main__':
    ecrire = '--ecrire' in sys.argv
    total, restes = 0, []
    for chemin in [a for a in sys.argv[1:] if a != '--ecrire']:
        brut = open(chemin, encoding='utf-8', newline='').read()
        LANGUE['fr'] = francais(brut)
        lignes = brut.split('\n')
        # en-tête YAML (skills, agents) : un « : » ajouté casserait la lecture, on n'y met qu'une virgule
        fin_entete = next((i for i in range(1, len(lignes)) if lignes[i].strip() == '---'), 0) if lignes[0].strip() == '---' else 0
        nouvelles = [re.sub(r'\s*' + T + r'\s*', ', ', l) if i < fin_entete else remplacer(l) for i, l in enumerate(lignes)]
        total += sum(len(re.findall(T, l)) for l in lignes)
        restes += [f'{chemin}:{i + 1}: {l.strip()[:140]}' for i, l in enumerate(nouvelles) if re.search(T, l)]
        if ecrire:
            open(chemin, 'w', encoding='utf-8', newline='').write('\n'.join(nouvelles))
        else:
            for a, b in zip(lignes, nouvelles):
                if a != b:
                    print(f'--- {chemin}\n  - {a.strip()[:170]}\n  + {b.strip()[:170]}')
    print(f'\n{total} tirets traités ; restants : {len(restes)}')
    for r in restes:
        print('  RESTE', r)
