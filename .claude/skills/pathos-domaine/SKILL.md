---
name: pathos-domaine
description: Connaissances métier de l'anatomo-cytopathologie pour le projet Pathos Pro, protocole du ganglion sentinelle, seuils de stadification pN, journée réelle du pathologiste, scénarios cliniques, dangers documentés de l'assistance IA, cadre réglementaire français. À charger avant toute décision de conception produit, d'ergonomie, de priorisation ou de rédaction destinée à un public médical.
---

# Domaine métier : anatomo-cytopathologie

Ce qui suit est vérifié et sourcé. Ne rien y ajouter sans source.

## La hiérarchie qui commande tout

Sur ganglion sentinelle mammaire, trois catégories, définies par la **taille** du dépôt
métastatique. C'est la seule chose qui compte.

| Catégorie | Taille | Code pN | Conséquence thérapeutique |
|---|---|---|---|
| Cellules tumorales isolées | ≤ 0,2 mm ou < 200 cellules | **pN0(i+)** | **aucune**, classé ganglion négatif |
| Micrométastase | 0,2 à 2 mm | **pN1mi** | pas de curage, mais change le stade |
| Macrométastase | > 2 mm | pN1a+ | curage possible selon critères |

**Règle de conception : un outil qui optimise la sensibilité aux cellules tumorales isolées
optimise le mauvais critère.** Détecter une CTI manquée ne change rien pour la patiente.
Détecter une macrométastase manquée change tout.

Corollaire d'interface : les régions détectées se trient par **taille et catégorie**, jamais
par score. « 3,1 mm, sous-capsulaire, macrométastase » dit tout à un pathologiste ; « 0,97 »
ne lui dit rien.

Base de preuve pour les conséquences : ACOSOG Z0011, IBCSG 23-01, AMAROS.

## Le protocole d'examen

Recommandations françaises : inclusion en totalité après découpe en tranches sériées de
**2 mm**, et **trois niveaux de coupe** en coloration standard. Deux points explicites :
« l'examen immunohistochimique n'est pas réalisé de façon systématique » et « il n'y a pas
d'indication de principe à réaliser un examen extemporané du ganglion sentinelle ».

Pourquoi 2 mm : garantit qu'une macrométastase tombe dans un plan de coupe.
Pourquoi 3 niveaux : tous les 200 à 250 µm, détecte la majorité des micrométastases.

Exception documentée : l'IHC cytokératine reste conseillée pour les **carcinomes lobulaires**,
où des métastases occultes sont retrouvées dans jusqu'à 40 % des cas.

Histoire à connaître : la profession est passée d'un examen minimaliste à l'ultrastadification
puis **est revenue à un examen quasi conventionnel**, parce que la détection des CTI ne modifie
pas la prise en charge.

## Le budget temps

Steiner et al., *Am J Surg Pathol* 2018, 70 lames numérisées, 6 pathologistes :

| | Sans assistance | Avec assistance |
|---|---|---|
| Lame à micrométastase | 116 s | **61 s** (p = 0,002) |
| Lame négative | 137 s | 111 s (p = 0,018) |
| Sensibilité micrométastase | 83,3 % | **91,2 %** (p = 0,023) |

**Une lame de ganglion se lit en une à deux minutes.** Toute interaction qui coûte plus de
quelques secondes annule le bénéfice. Aucun gain mesuré sur les négatives ni sur les
macrométastases : l'assistance ne paie que sur le cas limite.

## Les scénarios quotidiens

**Lame franchement négative : 70 à 80 % des cas.** Balayage rapide. L'enjeu n'est pas de
trouver, c'est de ne pas s'endormir sur le quarantième ganglion normal. Le pré-screening sert
à confirmer vite et libérer l'attention.

**Macrométastase évidente.** Diagnostic en secondes. Aucune valeur ajoutée. L'écran ne doit
pas ralentir ce cas.

**Micrométastase ou cas limite.** Rare, décisif, seul segment où l'assistance a montré un gain.

**Demande d'IHC complémentaire.** Non systématique en France. Essai CONFIDENT-B : l'assistance
IA a réduit le recours à l'IHC (risque relatif ajusté 0,680), temps de lecture HES
6 min 04 → 3 min 41.

**Faux positifs typiques de l'algorithme**, observés dans CONFIDENT-B : vaisseaux sanguins,
histiocytes, centres folliculaires, nerfs. Immédiatement reconnus comme bénins par un
pathologiste expérimenté.

**Pièges humains, différents et plus vicieux** : inclusions épithéliales bénignes, nævus
capsulaire, épithélium déplacé après macrobiopsie.

**Lame de mauvaise qualité.** Tissu manquant dans 2 à 19 % des WSI selon les séries. Taux
d'échec de scan 1,19 % en laboratoire mûr, **20 % en début de déploiement**. Erreurs de flou
0 à 30,1 % selon les scanners.
→ L'outil doit savoir dire « image inexploitable, rescan demandé », **avant** que le
pathologiste ait ouvert la lame. C'est une fonctionnalité, pas un échec.

## Les trois dangers, à traiter comme des contraintes de conception

**L'assistance erronée fait chuter le praticien.** Kiani et al., *npj Digital Medicine* 2020 :
modèle juste, cotes de diagnostic correct × 4,289 ; **modèle faux, cotes × 0,253**. Sur
tumeurs peu différenciées, exactitude **76 % → 31 %**. L'assistance ne change pas l'exactitude
moyenne du groupe (p = 0,184).

**Le désapprentissage est prouvé en conditions réelles.** Essai ACCEPT, 19 endoscopistes
expérimentés : détection d'adénomes en coloscopie **non assistée** 28,4 % → **22,4 %** après
exposition à l'IA, soit −20 % en relatif.

**Le précédent du CAD mammographique.** Lehman et al., *JAMA Intern Med* 2015, 495 818
mammographies, 271 radiologues : sensibilité **85,3 % avec CAD contre 87,3 % sans**. Chez les
radiologues ayant lu avec et sans, la baisse est significative (OR 0,53 ; IC 95 % 0,29–0,97).
⚠️ Beaucoup de résumés citent « 91,7 % vs 91,4 % » : ce sont les **spécificités**.

**Biais d'automatisation mesuré en pathologie** : 28 experts, **7 % de jugements initialement
corrects renversés** par un conseil IA erroné. La pression temporelle en aggrave la sévérité.

**Alert fatigue** : dans les systèmes d'aide à la prescription, taux de contournement d'alerte
de 46,2 % à 96,2 %.

### Les règles qui en découlent

1. **Second regard, jamais première lecture.** Chez Ibex, 75 % des alertes ne changent rien :
   et le système survit parce qu'il tourne hors du chemin critique.
2. **L'IA ne s'affiche pas avant que le pathologiste ait posé son diagnostic.** Paige impose
   une activation explicite ; Ibex n'analyse que des cas déjà signés.
3. **L'overlay doit disparaître d'une touche.** Exigence réglementaire chez les deux :
   « to allow unobstructed re-examination ».

## Qui est l'utilisateur

**Le pathologiste médecin senior, en CHU ou CLCC.**

Il signe. RBPACP v2 (AFAQAP) : le compte rendu est « rédigé et validé par un pathologiste
qualifié », « ne peut être communiqué qu'après validation par la signature ». La maquette du
DES emploie **« cosigner »** pour l'interne, jamais « signer seul ». Le technicien « participe
à la réalisation technique sous la responsabilité d'un médecin spécialiste qualifié en ACP »
(L.4352-1 CSP). Aucun texte ne lui ouvre la lecture diagnostique.

Démographie (CNOM, 1ᵉʳ janvier 2026) : **1 573 pathologistes** en activité régulière, densité
**1,72 pour 100 000 habitants**, 61,5 % de salariés, 61,9 % de femmes. L'effectif national est
**quasi stationnaire** (+0,8 % sur un an) et le DES **remplit 100 % de ses postes**.
Ce qui s'effondre, c'est la répartition : douze départements à **zéro pathologiste**, pendant
que Paris reste à 8,5 pour 100 000.

L'argument juste n'est donc pas « il n'y a plus de pathologistes », c'est **« ils sont
concentrés dans les métropoles et la charge par praticien augmente »**.

Volumétrie (rapport ministériel, novembre 2024) : **223 structures**, **1 581 pathologistes**,
**28,9 millions de lames par an**, **une dizaine de structures** numérisées en mai 2024.

## Le second avis, tel qu'il se pratique

**Il n'existe aucune recommandation de double lecture systématique du ganglion sentinelle
mammaire en France.** L'outil se place sur un besoin non couvert par une obligation : c'est
une opportunité et une objection de jury à préparer.

Le modèle organisationnel existe : le groupe **PATH-SEIN**, créé fin 2020, réunit mensuellement
les pathologistes mammaires d'Île-de-France, en microscope multi-têtes ou en salle Teams
hébergée HDS. Le format de leur second avis est la maquette d'écran à reprendre : **une lame,
un contexte clinique, une question explicite, une conclusion tracée avec les noms des
participants**.

Rendement de la relecture, Lymphopath (*JCO* 2017, 42 145 échantillons) : **19,7 %** de
changement de diagnostic, **17,4 %** d'impact sur la prise en charge, mais **3,7 %** quand le
diagnostic initial est ferme contre **37,8 %** quand il est provisoire. **C'est le tri en amont
qui détermine la valeur ajoutée, pas la relecture en elle-même.**

## Le cadre réglementaire

**Marquage CE.** Un système d'IA à finalité médicale peut être utilisé sans marquage CE
uniquement dans les cadres de **l'article 5.5 du règlement (UE) 2017/745** (guide HAS-CNIL,
document de travail, février 2026). La destination d'usage doit être écrite et respectée.

**Garantie humaine.** Article **L.4001-3 CSP**, loi bioéthique du 2 août 2021 : information du
patient, information des autres professionnels, et « les concepteurs s'assurent de
l'explicabilité du fonctionnement pour les utilisateurs ». **L'arrêté d'application n'est
toujours pas publié** ; le guide HAS-CNIL invite à l'anticiper.

**Hébergement.** Article **L.1111-8 CSP** : toute donnée de santé hébergée pour le compte d'un
tiers doit l'être chez un hébergeur certifié HDS. **Si le logiciel tourne sur site, aucune
donnée ne transite chez un tiers et l'obligation ne s'applique pas.**

**Responsabilité.** Guide HAS-CNIL : « le professionnel de santé reste entièrement responsable,
même lorsque l'acte est accompli avec l'assistance d'un SIA », y compris du **degré d'autonomie**
accordé à l'outil.

**Anonymisation, pas pseudonymisation.** Retrait des métadonnées identifiantes, et vigilance sur
les annotations manuscrites et artefacts de scanner propres à un établissement.

## Vocabulaire

On ne dit **jamais** « souche » pour une tumeur : c'est un terme de microbiologie. On dit
**type histologique** (canalaire, lobulaire), **grade** (Scarff-Bloom-Richardson modifié
Elston-Ellis), ou **sous-type moléculaire** (Luminal A/B, HER2-enrichi, basal-like).

CAMELYON17 ne fournit **aucun** typage : uniquement des catégories de taille de métastase,
agrégées en stade pN par patient. Et ses « patients » sont **artificiels**, assemblés a
posteriori pour couvrir les stades.
