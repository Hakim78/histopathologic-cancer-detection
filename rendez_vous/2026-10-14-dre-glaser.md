# Rendez-vous avec la Dre Glaser : dossier

Deux parties. La première est pour elle (à imprimer ou à lui envoyer), sans vocabulaire technique et
sans nom de produit. La seconde est pour Hakim : le déroulé de la démonstration de 10 minutes.

---

## Partie 1 : Lames de ganglion sentinelle, ce dont j'ai besoin

Je vous demande 30 à 50 lames de ganglion sentinelle du sein, déjà numérisées et anonymisées, positives et
négatives, pour tester sur vos lames un logiciel d'aide à la détection des métastases.

### Ce que fait le logiciel

Il lit la lame numérisée d'un ganglion sentinelle et indique si elle contient probablement une métastase, en
montrant les zones qui ont décidé de sa réponse. Le pathologiste donne d'abord son impression ; le logiciel ne
montre son résultat qu'ensuite, et chaque décision reste celle du médecin. Il s'installe sur un serveur de
l'hôpital et n'envoie aucune donnée à l'extérieur.

### Ce qui est déjà vérifié

Le logiciel n'a jamais vu de lame française : c'est ce qui manque.

| Jeu de lames | Origine | Lames | Métastases trouvées | Fausses alertes |
| --- | --- | --- | --- | --- |
| CAMELYON16, lames de test | deux hôpitaux néerlandais (ceux de l'entraînement) | 129 | 46 sur 49 | 0 sur 80 |
| SLN-Breast, sans aucune adaptation | Memorial Sloan Kettering, États-Unis, autre scanner | 130 | 33 sur 36 | 7 sur 94 |

La baisse sur des lames d'un autre hôpital est attendue : coloration et scanner changent. C'est pour mesurer
et corriger cet écart sur vos lames que je vous les demande.

### Ce dont j'ai besoin

| Quoi | Précisément |
| --- | --- |
| Lames | 30 à 50 ganglions sentinelles du sein, dont environ un tiers positifs, micrométastases comprises |
| Format | les fichiers de votre scanner tels quels (.svs ou DICOM), sans conversion |
| Anonymisation | nom, numéro et image de l'étiquette retirés ; un simple numéro d'ordre suffit |
| Diagnostic de référence | pour chaque lame : positive ou négative, et si possible la taille de la plus grande métastase |
| Transmission | celle que vous jugez adaptée : disque chiffré remis en main propre, ou dépôt sécurisé de l'hôpital |
| Cadre | celui que vous préconisez ; je m'y conforme |

### Ce que vous recevez en retour

Un rapport lame par lame, remis avant toute communication : verdict du logiciel, zones qui l'ont décidé,
erreurs commentées. Le calcul prend environ 2 à 3 minutes par lame sur une carte graphique, soit une
demi-journée pour 50 lames. Aucune lame n'est publiée ni transmise à un tiers.

---

## Partie 2 : la démonstration de 10 minutes (pour Hakim)

Avant d'entrer : `py -3.12 lancer_pathos.py`, puis ouvrir http://127.0.0.1:8000 ; vérifier que l'onglet
Questions répond (« Qu'est-ce qu'une micrométastase ? »). Avoir les planches d'erreurs SLN-Breast ouvertes
dans un autre onglet.

| Minute | Ce que tu montres | Ce que tu dis |
| --- | --- | --- |
| 0 à 1 | la liste des cas | « Le pathologiste commence par sa liste, comme dans votre logiciel actuel. » |
| 1 à 3 | ouvrir lame_A_ganglion, zoomer, mesurer | « Il lit d'abord seul. Le logiciel ne montre rien tant qu'il n'a pas donné son impression. » |
| 3 à 5 | choisir « Négatif », activer l'assistance | « Ensuite seulement, les zones suspectes ressortent ; le reste s'atténue. » |
| 5 à 6 | cliquer une tuile décisive | « Chaque résultat se justifie : on voit où le modèle a regardé. » |
| 6 à 7 | onglet Questions : « Quel est le seuil entre micrométastase et macrométastase ? » | « Chaque phrase cite sa source, sinon elle est effacée. » |
| 7 à 8 | onglet Décision : Confirmer, exporter le compte rendu | « La décision est signée, horodatée, et le compte rendu se colle dans votre système. » |
| 8 à 10 | les planches d'erreurs SLN-Breast | « Voici où il se trompe sur des lames étrangères. C'est pour ça que j'ai besoin des vôtres. » |

Questions qu'elle risque de poser, et la réponse honnête :

- **« C'est certifié ? »** Non. C'est un outil de recherche, pas un dispositif médical marqué CE ; l'étude
  sur vos lames est justement une étape vers ce marquage.
- **« Où partent nos données ? »** Nulle part : le logiciel tourne sur un serveur de l'hôpital, sans accès
  Internet.
- **« Il vous faut quel matériel ? »** Une carte graphique, environ 2 à 3 minutes par lame. Sans carte
  graphique, plusieurs heures par lame.
- **« Et les cellules tumorales isolées ? »** Elles sont mal détectées, c'est écrit dans les limites du
  logiciel ; c'est aussi une difficulté connue entre pathologistes.
