# Veille technique — H-Optimus-1 peut-il remplacer UNI dans le pipeline ABMIL de Hakim ?
## 31 août 2026 — Requête distincte : question d'ingénierie/licence, pas suivi concurrentiel

Cette note répond à une question posée par Hakim Djaalal : remplacer l'encodeur UNI (gelé,
licence CC-BY-NC selon son propre brief, non revérifiée en primaire aujourd'hui) par
H-Optimus-1 (Bioptimus) dans son pipeline ABMIL (361 346 paramètres) de détection de
métastases ganglionnaires sur CAMELYON16, sur machine locale **sans GPU**.

**Avertissement méthodologique** : deux fetches automatisés de la même page GitHub
Bioptimus (`bioptimus/releases`) ont renvoyé des chiffres différents pour apparemment la
même comparaison CAMELYON16. Cette divergence est documentée telle quelle plus bas, sans
arbitrage de ma part — je n'ai pas pu ouvrir cette page moi-même dans un navigateur pour
trancher.

---

## CONCLUSION EN PREMIER

**Non, H-Optimus-1 ne devrait pas remplacer UNI dans l'état actuel des informations
disponibles. H-Optimus-0 est le candidat sérieux, mais son gain de performance sur la
tâche précise du ganglion sentinelle n'est pas démontré de façon indépendante.**

1. **Licence** : H-Optimus-1 est en **CC-BY-NC-ND 4.0** — non seulement non-commercial
   comme UNI, mais la clause ND interdit explicitement « toute utilisation commerciale...
   des dérivés, qui incluent les modèles entraînés sur les sorties de H-Optimus-1 ». Un
   ABMIL entraîné sur des représentations H-Optimus-1 serait donc lui-même couvert par
   cette interdiction. **H-Optimus-0 est en Apache-2.0**, confirmé deux fois — usage
   commercial autorisé. Sur le seul critère licence, H-Optimus-0 résout un problème que ni
   UNI ni H-Optimus-1 ne résolvent ; H-Optimus-1 n'apporte rien et durcit même la situation
   par la clause ND explicite sur les dérivés.
2. **Faisabilité locale** : H-Optimus-0 et H-Optimus-1 ont la **même taille** (1,1 Md de
   paramètres, dimension 1536) — aucune différence de coût de calcul entre eux. Les deux
   pèsent environ 3,6× plus de paramètres que UNI (307 M). Rien dans les sources consultées
   n'indique une dépendance matérielle bloquante (flash-attention, GPU obligatoire) pour la
   simple extraction de représentations (passe avant, poids gelés) — mais rien ne le confirme
   non plus explicitement. Aucun débit CPU chiffré n'a été trouvé pour aucun des deux modèles.
3. **Gain attendu** : aucune preuve indépendante que H-Optimus-1 batte H-Optimus-0 — ni
   même UNI — spécifiquement sur la détection de métastases ganglionnaires. Le seul chiffre
   CAMELYON16 trouvé favorise même légèrement H-Optimus-0 sur H-Optimus-1, mais il est
   **auto-rapporté par Bioptimus**, pas indépendant, et obtenu avec deux valeurs
   discordantes selon la tentative de lecture (voir section 3).

**Recommandation pratique implicite, pas une décision produit** : si Hakim veut tester un
encodeur Bioptimus, H-Optimus-0 est le seul qui ne dégrade pas sa situation de licence par
rapport à UNI — et qui, contrairement à UNI et H-Optimus-1, autorise explicitly un usage
commercial futur. Mais ceci ne repose sur aucun gain de performance vérifié sur le ganglion
sentinelle : c'est un choix de prudence juridique, pas un choix de performance démontrée.

---

## 1. Licence — lu sur les fiches HuggingFace elles-mêmes

### H-Optimus-1 (huggingface.co/bioptimus/H-optimus-1)

Tentative de lecture du fichier brut `README.md` (avec la licence en YAML) :
**échec, HTTP 401 Unauthorized** — modèle gated, non accessible sans jeton
d'authentification par cet outil. Les informations ci-dessous proviennent donc de la
page HTML rendue (fetch réussi) et d'une recherche web dont le résumé cite le même texte
mot pour mot deux fois — convergence, mais aucune des deux n'est une lecture du fichier
légal brut par moi-même.

- **Licence : CC-BY-NC-ND 4.0.** Citation reprise par la recherche web : *« The H-optimus-1
  model and associated code are released under the CC-BY-NC-ND 4.0 license and may only be
  used for non-commercial, academic research purposes with proper attribution »* et
  *« Any commercial use, sale, or other monetization of the H-optimus-1 model and its
  derivatives, which include models trained on outputs from the H-optimus-1 model or
  datasets created from the H-optimus-1 model, is prohibited and requires prior approval »*.
- **Accès gated** : inscription HuggingFace avec email institutionnel correspondant au
  compte, acceptation des conditions, connexion requise pour télécharger.
- **Contact commercial** : hello@bioptimus.com pour discuter d'une licence commerciale —
  donc une voie existe, mais c'est une négociation, pas un droit acquis par défaut.
- **Architecture** : ViT, **1,1 milliard de paramètres**, dimension d'embedding
  **1 536**, entrée 224×224 px à 0,5 µm/px.
- **Entraînement** : auto-supervisé, données propriétaires, plus d'1 million de lames,
  plus de 800 000 patients, plus de 4 000 centres cliniques, 3 types de scanners
  (chiffres repris identiquement par la page produit et l'annonce de lancement).
- **Publication** : résumé AACR Annual Meeting 2026, abstract LB174, DOI
  **10.1158/1538-7445.AM2026-LB174**, publié dans le supplément *Cancer Research* le
  15 avril 2026. **C'est un abstract de conférence (« late-breaking »), pas un article de
  revue à comité de lecture au sens de Nature Medicine/Nature Biomedical Engineering** — à
  ne pas présenter avec le même poids qu'une publication princeps.

Sources : [bioptimus/H-optimus-1, HuggingFace](https://huggingface.co/bioptimus/H-optimus-1) ;
[Abstract LB174, AACR/Cancer Research](https://aacrjournals.org/cancerres/article/86/8_Supplement/LB174/783174/Abstract-LB174-H-optimus-1-A-foundation-model-for) ;
[Bioptimus launches H-optimus-1](https://www.bioptimus.com/news/bioptimus-launches-h-optimus-1).

### H-Optimus-0 (huggingface.co/bioptimus/H-optimus-0) — confirmé Apache 2.0

Deux fetches indépendants et concordants :

- **Licence : Apache-2.0**, confirmée sur la fiche HuggingFace elle-même et une seconde
  fois sur le dépôt GitHub `bioptimus/releases/tree/main/models/h-optimus/v0`. **Usage
  commercial autorisé.**
- **Accès gated** malgré tout — *« You need to agree to share your contact information to
  access this model »* : c'est une porte de collecte de contact, pas une restriction
  légale supplémentaire par rapport aux termes Apache-2.0 déclarés.
- Clause standard *« provided as-is without warranties »* et absence d'approbation
  réglementaire — disclaimer habituel, ne restreint pas l'usage commercial en soi.
- **Mêmes specs que H-Optimus-1** : ViT, 1,1 milliard de paramètres, embedding 1 536,
  entrée 224×224 px à 0,5 µm/px.
- Entraînement : données propriétaires, plus de 500 000 lames H&E.
- Publication : juillet 2024 (déjà noté dans la note du 6 août 2026 de ce dossier).

Sources : [bioptimus/H-optimus-0, HuggingFace](https://huggingface.co/bioptimus/H-optimus-0) ;
[bioptimus/releases, GitHub](https://github.com/bioptimus/releases/tree/main/models/h-optimus/v0).

**Confirmation demandée par Hakim : oui, Apache 2.0 est correct pour H-Optimus-0.**

### H0-mini (huggingface.co/bioptimus/H0-mini) — trouvé en cours de recherche, pertinent pour la contrainte « sans GPU »

Non demandé explicitement mais directement pertinent pour l'axe faisabilité locale :

- **Licence : CC-BY-NC-ND 4.0**, mêmes termes restrictifs que H-Optimus-1 (« usage
  commercial... prohibé, nécessite une approbation préalable »).
- **85,7 millions de paramètres** — plus petit que UNI (307 M) et 13× plus petit que
  H-Optimus-0/1. **Dimension d'embedding 768** (token CLS).
- **ViT-B/14, distillé de H-Optimus-0 (ViT-g/14) par la méthode DINOv2**. La page
  revendique une performance « comparable aux modèles de fondation actuels à coût
  d'inférence significativement réduit », **sans chiffre sur la page elle-même** — renvoie
  à arXiv 2501.16239, **non ouvert aujourd'hui, donc non vérifié**.
- Le meilleur profil « sans GPU » des trois modèles Bioptimus — mais porte la même licence
  bloquante que H-Optimus-1 pour tout usage commercial futur.

Source : [bioptimus/H0-mini, HuggingFace](https://huggingface.co/bioptimus/H0-mini).

### Rappel de taille pour UNI et UNI2-h (déjà en partie dans la note du 6 août 2026)

- **UNI** : ViT-L/16, **≈ 307 millions de paramètres** (Mahmood Lab), dimension
  d'embedding **1024** (connu du projet). Publication évaluée par les pairs : Chen et al.,
  *Nature Medicine* 2024, DOI 10.1038/s41591-024-02857-3.
  Source : synthèse de recherche croisant plusieurs pages, dont
  [MahmoodLab/UNI, HuggingFace](https://huggingface.co/MahmoodLab/UNI) — **non ouverte
  directement aujourd'hui pour le chiffre exact de paramètres, à considérer comme
  provenant d'un résumé de recherche, pas d'une lecture de la fiche elle-même.**
- **UNI2-h**, distinct de UNI : ViT-H/14, dimension d'embedding **1536**, entraîné sur plus
  de 200 millions de tuiles (déjà noté le 6 août 2026). **C'est UNI2-h, pas UNI, qui
  apparaît dans les tableaux comparatifs Bioptimus** (voir section 3) — ne pas confondre
  les deux quand on lit un classement où « UNI » figure à côté de H-Optimus.
  Source : [MahmoodLab/UNI2-h, HuggingFace](https://huggingface.co/MahmoodLab/UNI2-h).

---

## 2. Taille, coût, faisabilité sans GPU, représentations pré-extraites

**Rapport de taille** : H-Optimus (0 ou 1) ≈ 3,6× plus de paramètres que UNI
(1,1 Md / 307 M). Mêmes dimensions d'entrée (224×224 px, 0,5 µm/px) que UNI — pas de
retuilage supplémentaire nécessaire au-delà de ce que Hakim fait déjà.

**Dépendances matérielles** : sur la fiche HuggingFace de H-Optimus-1, l'exemple de code
fourni utilise CUDA et l'autocast float16 — mais c'est un exemple de démonstration, pas une
déclaration d'exigence stricte. **Aucune mention de flash-attention ou d'une dépendance
GPU obligatoire n'a été trouvée** sur les pages consultées (HF, GitHub `bioptimus/releases`).
Le seul repère matériel trouvé dans une source primaire — *« We performed our training on
pods of 8 x A100 GPUs with 80Gb of memory »* — concerne l'entraînement de **50 agrégateurs
ABMIL différents** pour la validation du modèle par Bioptimus, **pas** l'extraction des
représentations gelées elle-même (une simple passe avant, sans rétropropagation). Cette
distinction n'est pas explicitement confirmée dans la source — c'est ma lecture du contexte,
signalée comme telle.

**Estimation de faisabilité — raisonnement explicite, pas un chiffre sourcé.** Si
l'extraction UNI (307 M paramètres) tourne déjà sur la machine sans GPU de Hakim pour son
pipeline actuel, l'extraction H-Optimus (1,1 Md, ×3,6) reste qualitativement du même ordre
d'opération (passe avant, poids gelés, pas de gradient stocké) mais sera plus lente —
grossièrement de l'ordre de 3 à 4 fois, sans tenir compte d'éventuels effets non linéaires
liés au nombre de têtes d'attention. **Aucun débit CPU mesuré n'a été trouvé pour UNI ni
pour H-Optimus dans les sources consultées aujourd'hui.** Recommandation méthodologique
(pas produit) : chronométrer l'extraction sur une poignée de tuiles avant de lancer les
399 lames.

**Représentations pré-extraites publiques de CAMELYON16** :

- **Aucune n'a été trouvée pour H-Optimus-0 ou H-Optimus-1** aujourd'hui.
- Existent en revanche, avec d'autres encodeurs : `kaczmarj/camelyon16-conch` (features
  CONCH, 399 lames) et `owkin/camelyon16-features` (features Phikon) sur HuggingFace ;
  `torchmil/Camelyon16_MIL` (encodeur non identifié dans le README consulté).
  Sources : [kaczmarj/camelyon16-conch](https://huggingface.co/datasets/kaczmarj/camelyon16-conch) ;
  [owkin/camelyon16-features](https://huggingface.co/datasets/owkin/camelyon16-features) ;
  [torchmil/Camelyon16_MIL](https://huggingface.co/datasets/torchmil/Camelyon16_MIL).
- **Camelyon+** (ScienceDB, DOI 10.57760/sciencedb.16442, déjà documenté dans la note du
  26 août 2026 de ce dossier) fournit des `.pt` pour ResNet-50, ViT-S, PLIP, CONCH,
  CONCH-V1.5, CTransPath, **UNI**, GigaPath, Virchow, Chief, Prism, Titan — **et
  explicitement pas H-Optimus**, d'après la liste déjà vérifiée le 26 août.
- **HEST / HEST-Benchmark** (MahmoodLab) évalue H-Optimus-0 parmi d'autres encodeurs, mais
  sur ses propres tâches de régression d'expression génique spatiale — **pas** un dépôt de
  représentations CAMELYON16 pour la détection de métastases. **Je n'ai pas ouvert la page
  du jeu de données HEST directement aujourd'hui** ; cette description vient d'un résumé de
  recherche, pas d'une lecture de la page elle-même — à vérifier avant de s'y fier.

**Conclusion de cette section : si Hakim veut des représentations H-Optimus sur
CAMELYON16, il devra les calculer lui-même — aucun raccourci public trouvé, contrairement à
UNI qui bénéficie de Camelyon+.**

---

## 3. Performance — PathBench, indépendance, et le seul chiffre ganglionnaire trouvé

### PathBench : qui l'édite, est-il indépendant de Bioptimus ?

- **Papier** : « PathBench: A comprehensive comparison benchmark for pathology foundation
  models towards precision oncology », arXiv 2505.20202, mai 2025. Premier auteur Jiabo Ma
  et 25 co-auteurs. **Statut de publication (revue/conférence) non re-vérifié
  aujourd'hui** — la note du 6 août 2026 le disait déjà « préprint, statut non confirmé » ;
  je n'ai pas retenté aujourd'hui.
- **Affiliations** : au moins une partie des auteurs rattachée au Department of Computer
  Science and Engineering, Hong Kong University of Science and Technology (HKUST) — liste
  d'affiliations complète **non obtenue** aujourd'hui malgré plusieurs tentatives (le corps
  du PDF n'a pas été ouvert intégralement).
- **Dépôt de code** : `github.com/birkhoffkiki/PathBench`, **licence MIT**, application
  publique sur GitHub Pages (`birkhoffkiki.github.io/PathBench`). **Aucune mention de
  financement, sponsor ou affiliation Bioptimus trouvée** dans ce qui a été consulté (page
  GitHub, résumés de recherche) — **absence de preuve, pas preuve d'absence** : je n'ai pas
  pu lire une section « acknowledgments »/financement complète.
- **Tâche ganglion sentinelle / CAMELYON** : **non confirmée** dans la liste des 64 tâches
  (poumon, sein, gastrique, colorectal, cerveau) telle que décrite dans l'abstract — liste
  détaillée des 64 tâches non obtenue. PathBench ne fournit donc **probablement pas** de
  chiffre spécifique à la détection de métastase ganglionnaire, seulement des scores
  agrégés multi-tâches.

**Verdict sur l'indépendance** : les éléments trouvés (équipe académique HKUST, licence
MIT, absence de mention Bioptimus) sont **cohérents avec une indépendance réelle**, mais je
n'ai pas de preuve complète et positive (pas de déclaration de financement lue en entier).
C'est une indépendance plausible, pas confirmée à 100 %.

### Ce que dit littéralement bioptimus.com sur « independent benchmarks »

Citations exactes récupérées de `bioptimus.com/h-optimus` : *« For public benchmarks like
HEST, we evaluate our models using the exact, established procedures defined by external
researchers »* et *« External Cohort Validation: We rigorously test our models against
independent, external validation cohorts... »*. Autrement dit, Bioptimus fonde sa
revendication d'indépendance sur le fait d'utiliser des protocoles et cohortes externes —
pas nécessairement sur le fait qu'un tiers ait produit tous les chiffres qu'ils affichent.

**Deux jeux de chiffres PathBench trouvés à deux dates différentes, non réconciliés :**

| Date de lecture | Métrique | H-Optimus-1 | H-Optimus-0 | UNI / UNI2 | Autres | Source |
|---|---|---|---|---|---|---|
| 6 août 2026 | « score moyen » ± écart-type | non listé | 0,702 ± 0,11 | UNI 0,70 ± 0,10 | Virchow2 0,706 ± 0,10 (1er), Prov-GigaPath 0,702 ± 0,10 | arXiv 2505.20202 |
| 31 août 2026 | classement/score type rang | **6,06** (1er) | 6,86 | **UNI2** 7,10 | Virchow2 6,34, mSTAR 7,65 | bioptimus.com/h-optimus |

**Ces deux tableaux ne se réconcilient pas mécaniquement** — échelles différentes (0,70 vs
6,06), et le second cite UNI2 (pas UNI) et inclut H-Optimus-1 (absent du premier, cohérent
avec une sortie plus tardive du modèle). Hypothèse non vérifiée : le site Bioptimus affiche
un classement du leaderboard **vivant** (mis à jour en continu, GitHub Pages), différent du
tableau figé du PDF de mai 2025. **À vérifier en ouvrant le leaderboard PathBench
directement avant toute citation dans un travail académique.** Autre écart non réconcilié :
Bioptimus revendique « 229 tâches », le papier PathBench lui-même en revendique **64** —
écart non expliqué, signalé tel quel.

**Dans les deux cas, aucun de ces chiffres n'isole une performance de détection de
métastase ganglionnaire : ce sont des agrégats multi-tâches.**

### Le seul chiffre trouvé spécifique à CAMELYON16 — auto-rapporté, et incohérent entre deux lectures

Deux fetches automatisés de `github.com/bioptimus/releases` (modèle H-Optimus-0, section
consacrée à leur validation), à quelques minutes d'intervalle, ont renvoyé des chiffres
différents pour la même tâche apparente :

- **Premier fetch** (URL `tree/main/...v0`) : *« H-Optimus-0 : 0,989 (± 0,003) AUC-ROC,
  UNI : 0,956 (± 0,013) AUC-ROC »*, sans préciser explicitement le jeu de test.
- **Second fetch** (URL `blob/main/.../README.md`) : table intitulée « META-BC CAMELYON16
  Test » donnant *« H-optimus-1 : 0,996 (0,001) / H-optimus-0 : 0,998 (0,001) / UNI2-h :
  0,996 (0,003) / UNI : 0,981 (0,006) »*.

**Je ne tranche pas entre ces deux lectures — je n'ai pas ouvert la page moi-même dans un
navigateur.** Ce que les deux versions ont en commun : (a) le protocole décrit ailleurs sur
la même page est **entraînement sur les 270 lames du train CAMELYON16, test sur les 129
lames du test CAMELYON16** — donc potentiellement le **même découpage que celui déjà
utilisé par Hakim** (mémoire, ABMIL+UNI, 129/130 lames test) ; (b) agrégateur **ABMIL**,
moyenne sur **50 entraînements**, optimiseur Adam, taux d'apprentissage constant 0,001 ; (c)
dans les deux lectures, **H-Optimus (0 ou 1) est rapporté au-dessus de UNI**, jamais
l'inverse. Ce que je ne peux pas confirmer : le chiffre exact, et si les deux tables
correspondent à deux jeux de test différents (par ex. CAMELYON16 test vs SLN-Breast, un jeu
externe de 130 lames du Memorial Sloan Kettering mentionné dans une des recherches
d'aujourd'hui) plutôt qu'à une véritable divergence.

**Ce chiffre est auto-rapporté par Bioptimus, sur son propre GitHub, pas par un tiers
indépendant — même provenant apparemment du même split que celui de Hakim. Il ne doit pas
être cité comme une preuve de supériorité de H-Optimus sur UNI sans vérification directe de
la page et, idéalement, une réplication indépendante.**

**Point notable et non anodin pour Hakim** : le chiffre UNI auto-rapporté par Bioptimus
(0,981 ± 0,006, ou 0,956 ± 0,013 selon la lecture) est **inférieur** à son propre résultat
mesuré (AUC test 0,9954 ± 0,0039, 5 plis, 129/130 lames, cf. `wsi-step2-result.md`). Cela ne
prouve rien dans un sens ou dans l'autre — les protocoles de tuilage, de normalisation de
coloration et d'échantillonnage de patches ne sont presque certainement pas identiques —
**mais ça interdit d'utiliser le chiffre Bioptimus comme référence absolue de ce que « UNI »
vaut sur cette tâche**, y compris pour situer H-Optimus par comparaison.

---

## 4. Le cas d'usage pronostic — récidive du cancer du sein, pas détection de métastase

Page lue : `bioptimus.com/case-studies/breast-cancer-recurrence-risk-prediction-with-h-optimus-1-and-stamp`.

**Tâche exacte : prédiction du risque de récidive**, pas détection de métastase
ganglionnaire. Le système classe les patientes ROR-High vs ROR-Not-High, une catégorisation
dérivée du score **PAM50 Risk of Recurrence** (un test d'expression génique, pas une lecture
morphologique directe). **C'est un pronostic par corrélation morphologie/signature
moléculaire, à ne jamais présenter comme équivalent à une tâche de détection.**

**Cohortes** : entraînement MDX, **n = 575** (246 ROR-High, 329 ROR-Not-High) ; validation
externe TCGA-BRCA, **n = 448** (173 ROR-High, 275 ROR-Not-High). Cancer du sein stade
I-IIIa, RE+/HER2-.

**Protocole** : validation croisée à 5 plis (cohorte non précisée avec certitude dans ce
que j'ai lu — probablement MDX, **à vérifier**) ; métriques AUROC, courbes de Kaplan-Meier,
hazard ratios, C-index, tests du log-rank ; suivi jusqu'à 120 mois de survie sans
progression.

**Chiffres rapportés** : H-Optimus-1, **AUROC = 0,85** (jeu de validation — MDX ou
TCGA-BRCA non désambiguïsé dans ma lecture, **à vérifier avant citation**) ; hazard ratio
**1,98** pour le modèle H-Optimus-1 contre **2,19** pour PAM50 lui-même. Le résumé de
recherche associé mentionne une **comparaison avec 11 autres modèles de fondation** — je
n'ai pas obtenu la liste de ces 11 modèles ni confirmé si UNI en fait partie ; la page du
cas d'usage elle-même, telle que je l'ai lue, **ne mentionne aucune comparaison nommée avec
UNI**.

**STAMP** : « Solid Tumor Associative Modeling in Pathology », dépôt
`github.com/KatherLab/STAMP` — **licence MIT**, confirmée aussi pour le dépôt dérivé
`KatherLab/STAMP-Benchmark` (« inherits the licence of STAMP »). C'est un pipeline
standardisé (extraction de features par un modèle de fondation au choix + modèle aval de
prédiction au niveau lame), **agnostique à l'encodeur** — donc la licence MIT de STAMP
n'efface pas la licence propre de l'encodeur utilisé à l'intérieur. Si Hakim utilisait STAMP
avec H-Optimus-1, la restriction CC-BY-NC-ND de H-Optimus-1 continuerait de s'appliquer à
tout ce qui en découle. **Je n'ai pas ouvert directement le README ou la publication
d'origine de STAMP aujourd'hui** — l'attribution au laboratoire Kather n'est pas
revérifiée en primaire dans cette session, seulement via un résultat de recherche.

Source : [Bioptimus, case study — Breast Cancer Recurrence Risk Prediction with H-Optimus-1 and STAMP](https://www.bioptimus.com/case-studies/breast-cancer-recurrence-risk-prediction-with-h-optimus-1-and-stamp) ;
[KatherLab/STAMP, GitHub](https://github.com/KatherLab/STAMP).

---

## Chiffres nouveaux — tableau de synthèse avec statut de vérification

| Chiffre | n / protocole | Source | Statut |
|---|---|---|---|
| H-Optimus-1 : CC-BY-NC-ND 4.0, dérivés inclus dans l'interdiction commerciale | Fiche modèle | HuggingFace bioptimus/H-optimus-1 | **Confirmé par 2 lectures convergentes (page + recherche), pas par le fichier brut (401)** |
| H-Optimus-0 : Apache-2.0 | Fiche modèle + GitHub | HuggingFace + `bioptimus/releases` | **Confirmé par 2 fetches indépendants et concordants** |
| H0-mini : CC-BY-NC-ND 4.0, 85,7 M paramètres, dim. 768, distillé de H-Optimus-0 | Fiche modèle | HuggingFace bioptimus/H0-mini | **Confirmé par lecture directe de la page** |
| H-Optimus-0/1 : 1,1 Md paramètres, dim. 1536, entrée 224×224 @ 0,5 µm/px | Fiche modèle | HuggingFace (les deux pages) | **Confirmé, cohérent entre les deux fiches** |
| UNI ≈ 307 M paramètres, ViT-L/16 | — | Résumé de recherche croisant plusieurs pages, dont HuggingFace MahmoodLab/UNI | **Non lu directement sur la fiche aujourd'hui — à confirmer** |
| PathBench « score moyen » 0,70–0,706 (6 août) vs classement 6,06–7,65 (31 août) | 64 tâches / « 229 tâches » selon la source | arXiv 2505.20202 vs bioptimus.com/h-optimus | **Deux sources concordent sur le classement relatif, pas sur l'échelle ni le nombre de tâches — non réconcilié** |
| CAMELYON16 (270 train/129 test) : H-Optimus-0 0,989–0,998, H-Optimus-1 0,996, UNI2-h 0,996, UNI 0,956–0,981 | ABMIL, 50 entraînements, Adam lr=0,001 | GitHub `bioptimus/releases` (deux fetches divergents) | **Auto-rapporté par Bioptimus, non indépendant, ET deux lectures automatisées discordantes — ne pas citer sans vérification manuelle directe de la page** |
| Cas d'usage récidive : AUROC 0,85 (H-Optimus-1), HR 1,98 vs 2,19 (PAM50) | MDX n=575 train, TCGA-BRCA n=448 validation externe, 5 plis | bioptimus.com, case study | **Confirmé par lecture directe de la page — mais jeu de validation exact pour l'AUROC 0,85 ambigu, tâche = pronostic de récidive, pas détection de métastase** |
| STAMP : licence MIT | Dépôt GitHub | `KatherLab/STAMP` + `STAMP-Benchmark` | **Confirmé par recherche, README non ouvert directement** |

---

## Ce que je n'ai pas pu vérifier

- Le texte légal brut de la licence H-Optimus-1 (fichier `README.md` gated, HTTP 401) — je
  me suis appuyé sur la page rendue et un résumé de recherche, tous deux convergents mais
  aucun n'est le fichier source lui-même.
- La divergence entre les deux chiffres CAMELYON16 lus sur la même page GitHub Bioptimus
  (0,989/0,956 contre 0,998/0,996/0,996/0,981) — je n'ai pas pu ouvrir cette page dans un
  navigateur pour trancher entre deux tables possiblement distinctes (CAMELYON16 test vs
  SLN-Breast externe, par exemple).
- L'existence d'une dépendance matérielle bloquante (flash-attention, GPU strictement
  requis) pour l'extraction de représentations H-Optimus en local — non confirmée ni
  infirmée dans les sources consultées.
- Tout débit CPU mesuré (patches/seconde, ou temps total pour 399 lames) pour UNI ou pour
  H-Optimus — aucune source trouvée aujourd'hui.
- La liste complète des 64 tâches de PathBench, en particulier si l'une porte sur le
  ganglion sentinelle ou CAMELYON — abstract lu, détail non obtenu.
- L'écart entre « 64 tâches » (papier PathBench) et « 229 tâches » (site Bioptimus) — non
  expliqué, signalé sans arbitrage.
- Les affiliations institutionnelles complètes et la section financement/conflits
  d'intérêts des 26 auteurs de PathBench — partiellement obtenues (HKUST pour une partie),
  pas la déclaration de financement en entier.
- Le statut de publication actuel de PathBench (toujours préprint, ou accepté depuis mai
  2025 ?) — non re-vérifié aujourd'hui.
- Le contenu du jeu de données HEST/HEST-Benchmark vis-à-vis de CAMELYON16 — décrit
  uniquement via un résumé de recherche, page non ouverte directement.
- arXiv 2501.16239, cité par H0-mini pour ses chiffres de performance — non ouvert.
- Le jeu exact (MDX ou TCGA-BRCA) sur lequel l'AUROC de 0,85 de H-Optimus-1 est mesuré dans
  le cas d'usage récidive, et la liste des 11 autres modèles de fondation comparés — non
  obtenus.
- Le README ou la publication d'origine de STAMP (au-delà de la licence et du nom du
  dépôt) — non ouverts directement aujourd'hui.
- La licence CC-BY-NC de UNI, telle que rapportée par Hakim dans sa question — non
  revérifiée en primaire par moi aujourd'hui (je n'ai pas rouvert la fiche MahmoodLab/UNI).

---

## Recommandation

**Une recommandation méthodologique, pas une décision produit.** Avant tout calcul :
(1) ouvrir manuellement `github.com/bioptimus/releases/blob/main/models/h-optimus/v0/README.md`
dans un navigateur pour lire au mot près la ou les tables CAMELYON16 et résoudre la
divergence documentée en section 3 ; (2) si Hakim envisage sérieusement H-Optimus-0,
chronométrer l'extraction de représentations sur un petit échantillon de tuiles (par
exemple 100) sur sa machine avant de lancer les 399 lames, pour obtenir un chiffre de débit
CPU qui n'existe dans aucune source publique aujourd'hui ; (3) ne retenir H-Optimus-1 que si
un besoin précis justifie sa seule vraie différence confirmée avec H-Optimus-0 — à ce jour,
aucune n'a été trouvée sur la tâche du ganglion sentinelle.
