# Référentiels locaux du copilote

Un fichier Markdown par document, déposé par l'établissement. En-tête obligatoire, puis une ligne
vide, puis le texte :

    source: HAS
    titre: Titre exact du document
    date: 2024-03-12
    url: https://...

    Premier paragraphe du document...

Un document sans `source`, `titre` et `date` n'est pas indexé : le copilote ne cite rien qu'il ne
puisse dater. Chaque paragraphe devient un passage interrogeable, cité avec sa source et sa date.

Le dossier est livré vide, exprès. Conditions de réutilisation lues le 5 octobre 2026 :

- HAS : réutilisation libre, à condition de citer la source et la date de mise à jour et de ne pas
  altérer le sens.
- INCa : demande écrite au service juridique avant tout dépôt ; le texte de leur licence n'a pas
  encore été lu.
- Référentiels régionaux (SENORIF, ONCORIF) : aucune licence affichée, à demander aux réseaux.
- ESMO, classification OMS, protocoles du CAP : non réutilisables dans un logiciel sans licence ;
  le copilote peut y renvoyer, pas les indexer.
