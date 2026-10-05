# Le savoir médical du copilote

Le modèle de langage ne connaît pas la médecine d'aujourd'hui. Quand une question porte sur la
connaissance, le copilote va la chercher dans des sources professionnelles, la donne au modèle
sous forme de faits numérotés, et le même validateur efface ce qui n'est pas sourcé.

## Trois étages, par ordre de priorité

| Étage | Source | Où | État |
|---|---|---|---|
| 1 | Référentiels de l'établissement : HAS, INCa, référentiel régional | dossier `referentiels/`, dans l'hôpital | mécanisme prêt, dossier vide tant que les licences ne sont pas réglées |
| 2 | Littérature : résumés PubMed, interrogés en direct sur Europe PMC | en ligne | fonctionne, testé le 5 octobre 2026 |
| 3 | Journal du logiciel et limites déclarées | base d'audit locale | fonctionne |

Chaque article retenu arrive avec son année, sa revue, son niveau de preuve et trois phrases de
son résumé recopiées telles quelles. Le classement met la recommandation avant la méta-analyse,
la méta-analyse avant l'essai randomisé, l'essai avant la revue, la revue avant l'étude isolée,
et le plus récent d'abord à niveau égal.

## Ce qui sort de l'hôpital

Jamais la question. La requête envoyée à Europe PMC est construite uniquement avec les termes
d'un lexique fermé de vingt-cinq concepts médicaux reconnus dans la question. Un nom, un
identifiant de lame ou une date ne peuvent pas partir : ils ne sont pas dans le lexique. La
requête exacte est écrite dans le journal du copilote et affichée à l'utilisateur.

Trois modes, au choix de l'établissement : `aucun` (journal seul, rien ne sort), `local`
(référentiels déposés sur place, rien ne sort), `ligne` (plus la littérature en direct).

## La garde sur les questions de prise en charge

Une question qui demande un diagnostic, un stade ou un traitement pour un patient ou une lame
donnés (« faut-il un curage pour cette patiente ? ») ne déclenche aucune recherche et n'arrive
jamais au modèle. Le copilote répond par sa règle, citée. C'est du code, pas une consigne.

## Mesure du 5 octobre 2026, moteur sans modèle

35 questions fixées, dont 5 de connaissance avec recherche en direct et 9 pièges : 33 réussies,
0 réponse rejetée par le validateur. Les 2 échecs sont deux pièges hors sujet que le moteur de
repli ne sait pas refuser, parce qu'il ne juge pas la pertinence. Aucun modèle de langage n'a
encore été mesuré : c'est l'objet de `kaggle_eval_copilote.py`.

## Limites connues

- La recherche est par mots clés sur un lexique fermé : une question hors lexique ne trouve rien,
  et un article peut être retenu sans être le plus pertinent. Un modèle qui reformule la requête
  fera mieux, à mesurer.
- Les extraits sont en anglais. Le modèle répond en français ; le validateur contrôle les
  citations et les nombres, pas la fidélité de la traduction.
- Les résumés PubMed peuvent être protégés par le droit d'auteur des éditeurs : le copilote en
  cite trois phrases avec leur référence, il ne les redistribue pas.
- Un résumé n'est pas un article entier, et un article n'est pas une recommandation. Le niveau
  de preuve est affiché pour cette raison.
