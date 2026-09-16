# Rapport de salle blanche, pipeline v2

Objectif : prouver que `src/pathos/` ne reprend aucun code de CORAL ni de TRIDENT (tous
deux CC BY-NC-ND 4.0, lecture seule), conformément à la procédure en trois temps de
`docs/DESIGN.md`.

## Procédure suivie

1. Lecture (17 septembre 2026, 00:30 à 00:35) : clonage en profondeur 1 de CORAL
   (`a73af75ce3adcbbfe6601ae1399ce4cd958a0cb3`) et réutilisation du clone de TRIDENT
   (`e4c98b2280d5b905fe83b00f01afac0f76755880`), lecture des README, des modules d'état,
   de statut, de verrous, de device et d'entrées-sorties, rédaction de `docs/DESIGN.md`
   en langage naturel, sans extrait de code.
2. Coupure (00:35) : `third_party/CORAL`, `TRIDENT`, `CLAM`, `UNI`, `CHIEF`, `TransMIL`,
   `GAS` et `releases` déplacés vers `/tmp/third_party_readonly/` avant la première ligne
   de `src/pathos/` ; jamais rouverts pendant l'implémentation. Seul
   `third_party/AI-FFPE` (BSD, importé par une autre branche) est resté en place.
3. Preuve : détection de clones par jscpd 5.2.1 (via `npx`), seuil 30 jetons et 3 lignes,
   format Python, entre `src/pathos/`, `/tmp/third_party_readonly/CORAL/src/coral` et
   `/tmp/third_party_readonly/TRIDENT/trident`.

## Commande

```
npx --yes jscpd --min-tokens 30 --min-lines 3 --format python --reporters json,console \
  --output experiments/pipeline_v2/jscpd \
  src/pathos /tmp/third_party_readonly/CORAL/src/coral /tmp/third_party_readonly/TRIDENT/trident
```

Rapport brut : `experiments/pipeline_v2/jscpd/jscpd-report.json`. Dépouillement par un
script Python qui classe chaque paire de clones selon que ses deux fichiers sont dans
`src/pathos`, dans un dépôt tiers, ou un de chaque.

## Résultat

| Mesure | Valeur |
|---|---|
| Fichiers analysés | 162 |
| Lignes analysées | 38 521 |
| Clones trouvés au total | 305 |
| Lignes dupliquées au total | 2 147 (5,57 %) |
| Clones entre `src/pathos` et CORAL ou TRIDENT | **0** |
| Clones internes à `src/pathos` | 0 |
| Clones internes aux dépôts tiers (entre eux ou en leur sein) | 305 |

Aucun doublon n'implique `src/pathos`. Les 305 clones détectés sont tous internes à CORAL
et à TRIDENT (par exemple leurs classes d'encodeurs répétitives) et ne concernent pas ce
projet. Aucun bloc n'a donc eu à être réécrit.

## Limites de la preuve

- jscpd détecte des séquences de jetons identiques ; il ne détecte pas une traduction
  ligne à ligne avec renommage systématique. La garantie complémentaire est la procédure
  elle-même : conception en langage naturel, coupure avant l'implémentation, et aucune
  réouverture des dépôts. Les concepts repris sont listés dans `docs/DESIGN.md`,
  section 7.
- Le code de notre propre application (`pathos/` à la racine, par exemple la
  normalisation de Macenko) a été réutilisé dans `src/pathos/normalize.py` : c'est notre
  code, hors du périmètre de la salle blanche.
- CLAM (GPLv3) n'a pas été inclus dans la détection parce qu'il n'a jamais été ouvert
  pendant cette session (il l'avait été la veille pour un audit, sans reprise de code).
  Un contrôle jscpd contre `/tmp/third_party_readonly/CLAM` est à ajouter à la première
  occasion ; il est prévu dans les prochaines actions du rapport.

## Deuxième passage, seuil abaissé, CLAM inclus

Commande identique avec `--min-tokens 20 --min-lines 2`, en ajoutant
`/tmp/third_party_readonly/CLAM` (GPLv3) aux dépôts comparés. Rapport :
`experiments/pipeline_v2/jscpd20/jscpd-report.json`.

| Mesure | Valeur |
|---|---|
| Clones trouvés au total (seuil 20 jetons) | 951 |
| Clones entre `src/pathos` et CORAL, TRIDENT ou CLAM | **0** |

À un seuil deux fois plus bas et avec CLAM, aucune séquence de vingt jetons de
`src/pathos` ne se retrouve dans les trois dépôts. Nombre de blocs réécrits : 0.
