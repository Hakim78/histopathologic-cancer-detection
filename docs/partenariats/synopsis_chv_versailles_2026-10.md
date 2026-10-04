# Synopsis d'étude — version du 2 octobre 2026

**Évaluation rétrospective d'un outil d'aide à la détection des métastases ganglionnaires sur lames HES de ganglions sentinelles du sein**

Porteur : Hakim Djaalal, [structure porteuse à compléter] · hakim.djaalalom@gmail.com · 07 67 83 47 13
Service pressenti : Anatomie et cytologie pathologiques, Centre Hospitalier de Versailles (Dre Claire Glaser)

## 1. Question posée

Un modèle de détection des métastases ganglionnaires, entraîné et évalué sur des lames H&E publiques (CAMELYON16, Pays-Bas), conserve-t-il ses performances sur des lames HES de ganglions sentinelles du sein numérisées en routine au CH de Versailles ?

Le modèle n'a jamais été confronté à une coloration HES, à un scanner Leica ni à une pratique française. C'est précisément ce que l'étude mesure.

## 2. Outil évalué

Pathos Pro, logiciel d'aide à la lecture développé dans le cadre d'un mémoire de Mastère (IPSSI, 2026). Deux niveaux : un classifieur de tuiles (ConvNeXt-Tiny) et un classifieur de lame par apprentissage multi-instances à attention. Performances sur le jeu de test public CAMELYON16 (129 lames, validation croisée 5 plis) :

| Grandeur | Valeur |
|---|---|
| AUC par lame | 0,9954 ± 0,0039 |
| Sensibilité au seuil 0,50 | 97,6 % ± 0,9 |
| Spécificité au seuil 0,50 | 99,5 % ± 0,7 |

Ces chiffres sont ceux d'un jeu public et ne préjugent pas du résultat sur des lames françaises. L'outil n'est pas un dispositif médical marqué CE et n'est utilisé ici à aucune fin de soin.

## 3. Type d'étude

Rétrospective, non interventionnelle, sur données déjà produites par le soin. Aucune modification de la prise en charge, aucun résultat de l'outil transmis aux cliniciens, aucun contact avec les patients.

## 4. Données demandées

- Lames HES de ganglions sentinelles du sein numérisées (format natif du scanner, .svs ou DICOM), une lame par bloc.
- Pour chaque lame, le statut issu du compte rendu : négatif, cellules tumorales isolées, micrométastase, macrométastase ; la taille de la lésion si elle figure au compte rendu.
- Effectif cible : 100 à 200 lames, dont au moins 30 positives, consécutives sur une période définie avec le service. Un effectif plus modeste reste exploitable, avec un intervalle de confiance plus large.
- Pseudonymisation par le service avant transfert : identifiant d'étude, table de correspondance conservée au CHV, aucune donnée directement identifiante.

## 5. Critères de jugement

- **Principal** : AUC par lame de l'outil contre le statut du compte rendu, avec intervalle de confiance à 95 % par bootstrap.
- **Secondaires** : sensibilité et spécificité au seuil verrouillé de 0,50, puis après recalibrage du seuil ; sensibilité par catégorie de taille (macrométastase, micrométastase, cellules isolées) ; temps de traitement par lame ; concordance entre les zones mises en évidence par l'outil et la localisation de la métastase, relue par un pathologiste sur un sous-échantillon de 20 lames positives.

## 6. Déroulement

1. Convention de mise à disposition entre le CHV et la structure porteuse.
2. Sélection et pseudonymisation des lames par le service.
3. Transfert chiffré vers un poste dédié, hors réseau, ou, si le CHV le préfère, analyse sur une machine fournie par le CHV sans sortie de données.
4. Analyse par l'outil en aveugle du statut.
5. Levée d'aveugle et analyse statistique.
6. Restitution au service, rapport écrit, publication co-signée si le service le souhaite, quels que soient les résultats.

Durée : trois mois à compter de la réception des lames.

## 7. Cadre réglementaire

- Responsable de traitement : [structure porteuse]. Engagement de conformité à la méthodologie de référence MR-004 de la CNIL, inscription au répertoire public du Health Data Hub, analyse d'impact relative à la protection des données réalisée avec l'outil PIA de la CNIL.
- Information des patients : par les procédures de non-opposition déjà en place au CHV et son portail de transparence.
- Hébergement : poste dédié, disque chiffré, aucun cloud, aucun service tiers, aucune API externe. Journal des accès conservé.
- Conservation : suppression des lames à la fin de l'étude, délai à fixer dans la convention ; conservation des seuls résultats agrégés.
- Aucune utilisation commerciale des données. Aucun entraînement de modèle sur les données dans cette phase : évaluation seule. Une phase 2 d'adaptation locale ferait l'objet d'un avenant.

## 8. Ce que le CHV y gagne

- Une évaluation indépendante, sur sa propre pratique, d'un outil d'aide à la lecture du ganglion sentinelle, première brique concrète du volet « intelligence artificielle » de Digipath78.
- Aucun coût, aucune charge pour la DSI, aucune installation dans le service.
- Co-signature du service sur le rapport et sur toute publication.
- Les résultats, favorables ou non, sont restitués intégralement au service.
