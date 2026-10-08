"""Index plein texte des passages : SQLite FTS5, classement BM25, accents ignorés.

  py -3.12 -m recherche.index_lexical    construit corpus/index/passages.sqlite depuis passages.jsonl

Pourquoi un index par mots en plus de la recherche par le sens : un mot exact décide souvent de la réponse
(« pN1mi », « micrométastase » contre « macrométastase », un code ADICAP). Les représentations denses les
rapprochent ; BM25 les distingue. Le titre et la section pèsent deux fois plus que le texte.
"""
import json
import os
import re
import sqlite3

from recherche.decoupage import INDEX, PASSAGES, normaliser

BASE = os.path.join(INDEX, 'passages.sqlite')
COLONNES = ('id', 'source_id', 'titre', 'section', 'page', 'texte', 'editeur', 'licence', 'url', 'date')
MOTS_VIDES = set("""le la les un une des de du d l et ou au aux en est sont ce cet cette ces que qui quoi quel quelle
quels quelles pour par sur dans avec sans pas plus moins se sa son ses leur leurs il elle ils elles on y a
comment pourquoi combien quand faut doit peut etre avoir fait faire tres bien selon chez entre vers lors""".split())


def construire(passages=PASSAGES, base=BASE):
    if os.path.exists(base):
        os.remove(base)
    connexion = sqlite3.connect(base)
    connexion.executescript(f"""
        CREATE TABLE passages (rang INTEGER PRIMARY KEY, {', '.join(c + ' TEXT' for c in COLONNES)});
        CREATE VIRTUAL TABLE plein_texte USING fts5(titre, section, texte, content='passages', content_rowid='rang',
                                                    tokenize='unicode61 remove_diacritics 2');
    """)
    with open(passages, encoding='utf-8') as flux:
        lignes = [json.loads(l) for l in flux if l.strip()]
    connexion.executemany(f"INSERT INTO passages ({', '.join(COLONNES)}) VALUES ({', '.join('?' * len(COLONNES))})",
                          [tuple(str(p.get(c, '') if p.get(c) is not None else '') for c in COLONNES) for p in lignes])
    connexion.execute("INSERT INTO plein_texte (rowid, titre, section, texte) SELECT rang, titre, section, texte FROM passages")
    connexion.commit()
    connexion.close()
    return len(lignes)


def requete_fts(question):
    """Termes utiles de la question, en préfixe (« metastas* » trouve métastase et métastatique), reliés par OU."""
    termes = [t for t in re.findall(r'[a-z0-9]+', normaliser(question)) if len(t) >= 3 and t not in MOTS_VIDES]
    vus = []
    for t in termes:
        racine = t[:7] if len(t) > 7 else t
        if racine not in vus:
            vus.append(racine)
    return ' OR '.join(f'"{r}"*' for r in vus)


class IndexLexical:
    def __init__(self, base=BASE):
        if not os.path.exists(base):
            raise FileNotFoundError(f"index absent : {base} (lancer py -3.12 -m recherche.index_lexical)")
        self.connexion = sqlite3.connect(f'file:{base}?mode=ro', uri=True, check_same_thread=False)
        self.connexion.row_factory = sqlite3.Row

    def passage(self, identifiant):
        ligne = self.connexion.execute('SELECT * FROM passages WHERE id = ?', (identifiant,)).fetchone()
        return dict(ligne) if ligne else None

    def tous(self):
        return [dict(l) for l in self.connexion.execute('SELECT * FROM passages ORDER BY rang')]

    def chercher(self, question, nombre=50):
        """[(id, score BM25)], du plus pertinent au moins pertinent (score positif, plus grand = meilleur)."""
        requete = requete_fts(question)
        if not requete:
            return []
        lignes = self.connexion.execute(
            "SELECT p.id, bm25(plein_texte, 2.0, 2.0, 1.0) AS s FROM plein_texte JOIN passages p ON p.rang = plein_texte.rowid "
            "WHERE plein_texte MATCH ? ORDER BY s LIMIT ?", (requete, nombre)).fetchall()
        return [(l['id'], -l['s']) for l in lignes]


if __name__ == '__main__':
    print(f"{construire()} passages indexés dans {BASE}")
