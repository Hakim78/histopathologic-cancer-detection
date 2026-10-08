"""Recherche documentaire du copilote : retrouver le bon passage d'un référentiel, ou se taire.

Chaîne, du document à la citation :

  sources.json      registre des documents : éditeur, adresse, date, licence lue sur la page de l'éditeur
  corpus.py         téléchargement dans corpus/brut/, empreinte SHA-256, refus si le disque est trop plein
  decoupage.py      PDF, HTML, textes tabulés -> passages d'environ 250 mots, chacun préfixé de son titre
                    et de sa section (« Document › Section »), pour que le passage se comprenne seul
  index_lexical.py  index plein texte SQLite FTS5 (BM25), sans accents : retrouve un mot exact (« pN1mi »,
                    un code ADICAP) que la recherche par le sens rate
  modeles.py        bge-m3 (recherche par le sens, MIT) et bge-reranker-v2-m3 (reclassement, Apache 2.0),
                    chargés seulement si présents : sur un poste sans GPU, la recherche reste lexicale
  pipeline.py       BM25 et recherche par le sens, fusion RRF (k = 60), reclassement, seuil de refus
  evaluer_recherche.py  rappel@k, MRR, nDCG@10 et latence par configuration, calibrage du seuil, MLflow

Pourquoi ce choix (veille du 7 et du 8 octobre 2026) : le principal concurrent cherche par le sens seulement,
en deux sous-requêtes de cinq passages, sans reclassement. La combinaison mots exacts plus sens, puis un
reclasseur qui relit chaque passage face à la question, est la pratique mesurée la plus sûre pour un texte
médical où un seul mot (micro- ou macro-) change la réponse.
"""
