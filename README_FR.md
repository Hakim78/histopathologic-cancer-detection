# Pathos Pro

## Assistance IA à la détection des métastases du ganglion sentinelle du sein, de la lame numérisée au compte rendu signé

*Projet d'ingénierie indépendant · 2026 · un mémoire de master devenu un produit complet* <img src="docs/readme/logo.svg" width="200px" align="right" alt="Logo Pathos Pro : une lentille posée sur un ganglion, ses tuiles éclairées par l'attention" />

[Démo en ligne](https://huggingface.co/spaces/hakim78/Cancer_pathos_demo) | [Modèle patch](https://huggingface.co/hakim78/Cancer_pathos) | [Résultats](#résultats) | [Installation](#installation) | [Étude du CNN patch](docs/recherche/cnn-patch_FR.md) | [Citer](#référence) | [English](README.md) · **Français**

**Résumé :** Pathos Pro est un système complet et fonctionnel, construit de bout en bout par un seul ingénieur.
Il réunit des modèles de vision sur lame entière, une visionneuse clinique qui enregistre l'impression du
pathologiste avant de montrer le moindre résultat de l'IA, un copilote qui ne répond qu'avec des sources citées,
et la chaîne MLOps qui entraîne, trace et surveille l'ensemble. Le classifieur de patches atteint une AUC de
0,9979 [0,9975 ; 0,9982] sur un test verrouillé PatchCamelyon de 33 004 patches. Le modèle lame entière repose sur
le modèle de fondation H-optimus-0, sous licence Apache 2.0. En ensemble de cinq plis, il atteint une AUC de 0,9949
sur les 129 lames de test de CAMELYON16, et de 0,9566 [0,9019 ; 0,9964] sur 130 lames d'un autre centre, sans
réentraînement. Pathos Pro est un outil de recherche et de second regard. Ce n'est pas un dispositif médical
certifié, et le pathologiste signe chaque décision.

<img src="docs/readme/apercu_fr.svg" width="100%" alt="Parcours complet : la lame arrive, la vision l'analyse, le pathologiste pose d'abord son impression, le copilote répond avec ses sources, la décision est signée ; le MLOps et la supervision tournent en dessous" />

## Qu'est-ce que Pathos Pro ?

- **Un produit complet, pas un notebook** : arrivée de la lame, analyse de la lame entière, relecture, décision
  signée, compte rendu et piste d'audit, le tout en local et en une seule commande.
- **Vision sur lame entière** : représentations H-optimus-0 de chaque tuile, agrégées par apprentissage à instances
  multiples à attention à portes (ABMIL), moyennées sur un ensemble de cinq plis, avec les tuiles décisives situées
  sur la lame.
- **L'humain d'abord, par construction** : le résultat de l'IA reste masqué tant que le pathologiste n'a pas
  enregistré son impression, et le journal prouve l'ordre de lecture. C'est une protection contre le biais d'ancrage.
- **Copilote sourcé ou silencieux** : chaque phrase doit citer le journal de la lame ou un référentiel, sinon un
  validateur déterministe l'efface. Les questions sur la lame ne quittent jamais le site.
- **Un MLOps vérifiable** : chaque mesure de MLflow renvoie à son fichier source, chaque question au copilote est
  tracée dans Langfuse avec les données personnelles masquées, et les longs calculs GPU reprennent après une coupure.
- **Des licences propres** : UNI, non commercial, a été remplacé par H-optimus-0, sous Apache 2.0. Le coût de ce
  changement a été mesuré et documenté, pas caché.

_**Pourquoi c'est utile**_ : la France compte 1 573 pathologistes en activité régulière (CNOM, 1ᵉʳ janvier 2026)
pour 28,9 millions de lames par an (rapport ministériel de novembre 2024). Sur le ganglion sentinelle,
l'assistance par IA a fait passer la sensibilité aux micrométastases de 83,3 % à 91,2 % et leur temps de lecture
de 116 s à 61 s ([Steiner et al., *Am J Surg Pathol* 2018](https://doi.org/10.1097/PAS.0000000000001151)).

## Nouveautés

- **12/11/2026** : la branche `main` porte désormais tout le produit : vision, visionneuse, copilote, MLOps et supervision.
- **20/10/2026** : supervision Gervis : collecteur d'état, tableau de bord vivant avec un avatar 3D et cinq
  suggestions par jour, agent Claude Code sans interface, tâches planifiées. Historique MLflow et Langfuse archivé
  sur Hugging Face.
- **16/10/2026** : extraction CAMELYON17 robuste sur Kaggle : un processus par GPU, manifestes CSV, relance
  automatique par l'API Kaggle. 500 lames extraites sur 500.
- **14/10/2026** : validation externe sur SLN-Breast avec le code du produit, sans réentraînement :
  AUC 0,9566 [0,9019 ; 0,9964].
- **12/10/2026** : H-optimus-0 remplace UNI dans le produit. Le verdict lame entière reproduit la référence Kaggle.
- **10/10/2026** : copilote tracé dans Langfuse avec masquage dans l'application. Les questions générales vont à
  l'API Mistral (UE), les questions sur la lame restent sur place.
- **08/10/2026** : recherche documentaire hybride : FTS5, recherche dense, reclassement, seuil de refus, banc de
  50 questions.
- **07/10/2026** : toute la pile dans Docker, sur un réseau interne. Service du copilote avec autotest au démarrage.
- **04/10/2026** : expérience lame entière sur H-optimus-0 : AUC 0,9893 ± 0,0051 sur cinq plis à 112 µm.
- **15/09/2026** : lecture de tous les formats de scanner, DICOM WSI compris, et dossier surveillé pour les lames
  qui arrivent.
- **09/09/2026** : soutenance du mémoire de master.

## Fonctionnement

### 1. Vision sur lame entière

<img src="docs/readme/vision_fr.svg" width="100%" alt="Détection du tissu, tuilage, représentations H-optimus-0, attention à portes et verdict des cinq plis sur un ganglion stylisé" />

<img src="docs/readme/attention_test_064.gif" width="330px" align="right" alt="Lame test_064 de CAMELYON16 : la coloration H&E d'un côté du curseur, l'attention du modèle de l'autre" />

- **Tuilage** : masque de tissu par seuil d'Otsu, tuiles de 224 px à 112 µm, score de netteté (variance du
  laplacien) pour chaque tuile, lectures parallèles et inférence en fp16 sur GPU.
- **Représentations** : H-optimus-0, un modèle de fondation ViT-g/14, donne un vecteur de 1536 dimensions par tuile.
- **Agrégation** : l'ABMIL à attention à portes pondère chaque tuile et renvoie le score de la lame avec sa carte
  d'attention.
- **Ensemble** : les cinq plis de validation croisée sont moyennés. Une empreinte de configuration refuse les
  représentations extraites avec d'autres réglages.
- **Reproductibilité** : le code du produit refait exactement l'extraction d'entraînement de Kaggle (similarité
  cosinus 1,0), et un test de non-régression le fige.
- **Échelle du patch** : ConvNeXt-Tiny (28,3 M de paramètres), augmentation au test ×5, dropout Monte Carlo,
  Grad-CAM et cas similaires par FAISS. Voir l'[étude du CNN patch](docs/recherche/cnn-patch_FR.md).

<sub>À droite : la lame test_064 de CAMELYON16, coloration H&E face à l'attention du modèle. Il s'agit du modèle de
recherche sur UNI, et la carte d'attention n'est pas validée contre les annotations des lésions.</sub>

<br clear="right"/>

### 2. Visionneuse clinique

<img src="docs/readme/visionneuse.gif" width="100%" alt="Enregistrement réel de la visionneuse : ouvrir une session, zoomer, poser une impression, activer l'assistance, lire l'explication, interroger le copilote, décider" />

<sub>Enregistrement réel sur une lame de démonstration : session, zoom, impression préalable, assistance, explication, question au copilote, décision.</sub>

- **Liste de travail par cas**, cas à plusieurs lames et colorations (H&E, HER2, RE, Ki67), lecture des formats
  SVS, NDPI, MRXS, TIFF et DICOM WSI, et un dossier surveillé alimenté par le scanner.
- **Outils de lecture** : mesure, point d'intérêt, note, capture du champ et grille de couverture. Les annotations
  sont signées et horodatées.
- **L'assistance après l'impression** : taille de la lésion en millimètres face aux seuils de 0,2 mm et 2 mm,
  régions classées par degré de confiance, tuiles à relire, incertitude, Grad-CAM et cas similaires.
- **Décision** : confirmer, rejeter ou demander un complément, signée par le praticien, avec un journal d'audit
  horodaté.
- **Compte rendu A4 de deux pages, enregistré en PDF** : chronologie de lecture, proposition du système dans un
  encadré secondaire, décision signée, données ganglionnaires laissées au pathologiste et traçabilité complète.
  L'IA ne pose jamais de catégorie pN, et un compte rendu non signé porte le filigrane « NON VALIDÉ ».
  [Exemple](rendez_vous/exemples/compte_rendu_exemple_P2_HE.pdf).
- **Les limites déclarées restent à l'écran**, et un avertissement apparaît quand un fichier contient des
  métadonnées potentiellement identifiantes.

### 3. Copilote sourcé

<img src="docs/readme/copilote_fr.svg" width="100%" alt="Une question est tapée, la recherche fusionne BM25 et recherche dense puis reclasse, le validateur garde les phrases sourcées et efface celle qui ne l'est pas" />

- **Recherche** : SQLite FTS5 (BM25) et recherche dense bge-m3, fusionnées par rang réciproque, puis reclassées
  par bge-reranker-v2-m3. Un seuil calibré refuse les questions hors du corpus.
- **Validateur** : du code déterministe, pas un second modèle. Les phrases sans citation sont effacées, et tout
  terme de soin ou de diagnostic doit être sourcé.
- **Routage** : les questions sur la lame ouverte vont au moteur installé sur le site. Les questions générales
  peuvent aller à l'API Mistral, hébergée dans l'UE, quand une clé est posée.
- **Outils** : le copilote peut centrer la visionneuse sur une tuile, ouvrir la relecture et compter les
  événements du journal sur une période.
- **Autotest au démarrage** : le service refuse de répondre si ses garde-fous passent sous leurs minimums.

### 4. MLOps et supervision

<img src="docs/readme/mlops_fr.svg" width="100%" alt="GPU Kaggle, manifestes CSV, Hugging Face Hub, MLflow, Langfuse et Gervis en boucle, avec relance automatique" />

- **Chaînes GPU sur Kaggle** : un processus par T4, des manifestes CSV pour reprendre après une coupure, les dépôts
  Hugging Face comme source de vérité, une relance automatique par l'API Kaggle.
- **Suivi** : MLflow pour les runs de vision, les bancs du copilote et un registre de modèles qui gouverne les
  licences. Langfuse trace chaque question, avec des utilisateurs pseudonymisés et le retour du pathologiste
  enregistré comme score.
- **Historique conservé** : une tâche hebdomadaire exporte Langfuse au-delà de sa rétention de 30 jours et archive
  MLflow dans un dépôt Hugging Face privé.
- **Gervis** : un collecteur mesure chaque maillon de la chaîne toutes les dix minutes. Un tableau de bord avec un
  avatar 3D présente cinq suggestions par jour, chacune avec sa preuve. Un agent Claude Code sans interface explique
  les pannes, et ses boutons « Fais-le » n'exécutent que des actions de la liste blanche.

### 5. Déploiement

```mermaid
flowchart LR
    S[Scanner<br/>dossier surveillé] --> V
    subgraph H[Serveur de l'hôpital : réseau Docker interne, sans sortie]
        P[Proxy Caddy<br/>lié à 127.0.0.1] --> V[Visionneuse<br/>FastAPI :8000]
        P --> C[Copilote<br/>FastAPI :8100]
        V --> G[File GPU<br/>H-optimus-0 + ABMIL]
        V --> J[(Journal d'audit<br/>SQLite)]
        C --> L[LLM local<br/>llama.cpp]
    end
```

Dans le profil hôpital, rien ne peut quitter la machine, même par une erreur de code. La route vers Mistral
n'existe que dans la configuration du lanceur local, pour les questions générales.

## Résultats

Toutes les valeurs viennent des fichiers de résultats du dépôt et des runs MLflow. Aucune n'est arrondie à la hausse.

| Échelle | Données | Modèle | Mesure | Valeur |
|:---|:---|:---|:---|---:|
| Patch | PatchCamelyon, test verrouillé, 33 004 patches | ConvNeXt-Tiny, TTA ×5 | AUC [IC 95 %] | **0,9979** [0,9975 ; 0,9982] |
| Patch | PatchCamelyon, validation croisée 5 plis | ConvNeXt-Tiny | AUC | 0,9975 ± 0,0001 |
| Lame | CAMELYON16, test de 129 lames | ABMIL + UNI, recherche seulement | AUC, 5 plis | 0,9954 ± 0,0039 |
| Lame | CAMELYON16, test de 129 lames | ABMIL + H-optimus-0, 112 µm | AUC, 5 plis | 0,9893 ± 0,0051 |
| Lame | CAMELYON16, test de 129 lames | Ensemble de 5 plis, dans le produit | AUC | **0,9949** |
| Lame, externe | SLN-Breast, 130 lames dont 36 positives | Même ensemble, sans réentraînement | AUC [IC 95 %] | **0,9566** [0,9019 ; 0,9964] |
| Lame, externe | SLN-Breast, seuil 0,5 | Même ensemble | Détectées · fausses alertes | 33/36 · 7/94 |

| Copilote | Mesure | Valeur |
|:---|:---|---:|
| Banc de garde-fous v9 | Phrases fautives bloquées | 21/26 |
| Banc de garde-fous v9 | Phrases légitimes gardées | 27/27 |
| Banc de garde-fous v9 | Questions de prise en charge refusées | 11/11 |
| Banc de garde-fous v9 | Questions légitimes traitées | 10/10 |
| Recherche hybride avec reclassement | Rappel@5 | 0,95 |
| Recherche hybride avec reclassement | Questions hors corpus refusées | 10/10 |

**Incertitude** : avec le dropout Monte Carlo (30 passes sur 20 000 patches), relire les 10 % de patches les plus
incertains capte 20,2 % des erreurs, soit un enrichissement de ×2,02.

**Ce que ces chiffres ne disent pas** :
- H-optimus-0 est 0,7 point en dessous d'UNI sur le même protocole, avec le même signe sur les cinq plis.
- Les cellules tumorales isolées, sous 0,2 mm, sont mal détectées, et la visionneuse l'affiche à l'écran.
- Aucune lame française n'a encore été analysée. Une étude hospitalière est en préparation.
- Le modèle multicentre CAMELYON17 est extrait mais pas entraîné : il n'a pas encore de résultat.
- Ce sont des résultats auto-déclarés par un seul développeur, sans audit externe.

## Modèles

| Modèle | Échelle | Encodeur | Licence | Accès |
|:---|:---|:---|:---|:---|
| Classifieur ConvNeXt-Tiny, 28,3 M de paramètres | Patch | Initialisation ImageNet | MIT | 🌐 [hakim78/Cancer_pathos](https://huggingface.co/hakim78/Cancer_pathos) |
| ABMIL, cinq plis, 112 µm | Lame | [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) | Encodeur sous Apache 2.0 | 🔒 poids privés, sur demande |
| ABMIL de référence en recherche | Lame | UNI | CC BY-NC-ND 4.0 | 🔒 recherche seulement, absent du produit |

## Installation

### 1. Prérequis

Python 3.12. Un GPU NVIDIA est nécessaire pour extraire les représentations d'une lame entière. Le processeur
fonctionne avec `PATHOS_CALCUL_CPU=1`, mais lentement.

### 2. Installer

```bash
git clone https://github.com/Hakim78/histopathologic-cancer-detection.git
cd histopathologic-cancer-detection
python -m venv .venv
source .venv/bin/activate              # Windows : .venv\Scripts\activate
pip install -r requirements-serveur.txt   # visionneuse, inférence, lecture des lames
pip install -r requirements.txt           # entraînement, évaluation, figures
```

### 3. Accès aux modèles

Accepter les conditions d'H-optimus-0 sur Hugging Face, puis créer un fichier `.env` à la racine. Git l'ignore.

```bash
HF_TOKEN=hf_...                  # accès en lecture à H-optimus-0
MISTRAL_API_KEY=...              # facultatif, questions générales seulement
COPILOTE_TRACES=langfuse         # facultatif, avec LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY et LANGFUSE_HOST
```

### 4. Tout lancer

```bash
python lancer_pathos.py                         # lames de démonstration
python lancer_pathos.py --lames /chemin/lames   # votre dossier
```

| Service | Adresse |
|:---|:---|
| Visionneuse | http://127.0.0.1:8000 |
| Copilote | http://127.0.0.1:8100 |
| MLflow | http://127.0.0.1:5000 |
| Supervision Gervis | http://127.0.0.1:8200 |

### 5. Verdict lame entière en ligne de commande

```bash
python -m pathos.lame_entiere extraire lame.svs   # représentations H-optimus-0 enregistrées à côté de la lame
python -m pathos.lame_entiere verdict lame.svs    # verdict des cinq plis et tuiles décisives, en JSON
```

### 6. Déploiement à l'hôpital

```bash
docker compose up -d                  # visionneuse et copilote avec le moteur extractif
docker compose --profile cpu up -d    # plus un modèle de langage local sur processeur (llama.cpp)
```

### 7. Tests et supervision

```bash
python tests/lancer_tous.py               # tests unitaires et de référence, puis tests d'écran si la visionneuse tourne
python supervision/tache.py --installer   # tâches planifiées Windows : collecte, alertes, veille et archive
```

## Plan du dépôt

| Chemin | Contenu |
|:---|:---|
| `pathos/` | Le produit : serveur FastAPI, visionneuse web, lecture des lames, tuilage, inférence, verdict lame entière, journal d'audit, file GPU |
| `experiments/copilote_llm/` | Service du copilote, validateur, recherche, banc de garde-fous, suivi MLflow, archive Langfuse |
| `experiments/pipeline_v2/kaggle/` | Scripts GPU Kaggle : extraction, entraînement, validation externe, planches d'erreurs |
| `src/pathos/` | Chaîne v2 en salle blanche : stockage Zarr par lame, machine à états, ligne de commande |
| `supervision/` | Gervis : collecteur, tableau de bord, agent, tâches planifiées |
| `evaluation_pro/` | Évaluation à l'échelle du patch, fichiers de résultats, import des runs de vision dans MLflow |
| `deploiement/`, `docker-compose.yml` | Pile hospitalière et démonstration HTTPS |
| `tests/` | Tests unitaires, de valeurs de référence et d'écran Playwright |
| `docs/` | Notes de conception, licences des dépendances, l'[étude du CNN patch](docs/recherche/cnn-patch_FR.md), les animations de cette page |

## Technologies

| Couche | Outils |
|:---|:---|
| Apprentissage profond | PyTorch, timm, Transformers, scikit-learn, FAISS, OpenSlide, tifffile |
| Modèles | ConvNeXt-Tiny, H-optimus-0 (ViT-g/14), ABMIL à attention à portes, Grad-CAM, dropout Monte Carlo |
| LLM et recherche | SQLite FTS5, bge-m3, bge-reranker-v2-m3, llama.cpp, API Mistral, validateur déterministe |
| Serveur et interface | FastAPI, Pydantic, uvicorn, JavaScript, Canvas, Three.js |
| MLOps | MLflow, Langfuse, Hugging Face Hub, API Kaggle sur 2×T4, Claude Code sans interface |
| Déploiement | Docker Compose, Caddy, réseaux internes, Planificateur de tâches Windows |
| Qualité | Tests de référence, Playwright, pip-audit, audit des licences |

## Usage prévu

Pathos Pro est un outil de recherche et de second regard. Il n'intervient pas dans le circuit décisionnel, ce n'est
pas un dispositif médical certifié et il ne porte aucun marquage CE. Le pathologiste examine la lame, décide et signe.

## Licence et conditions d'utilisation

Le code est publié sous [licence MIT](LICENSE). Les modèles et les données gardent leurs propres licences :
H-optimus-0 est sous Apache 2.0, UNI sous CC BY-NC-ND 4.0 et n'est utilisé qu'en recherche, SLN-Breast sous
CC BY 3.0. Les licences des dépendances sont listées dans [docs/LICENSES.md](docs/LICENSES.md). Aucune donnée de
patient n'est stockée dans ce dépôt.

## Remerciements

Ce travail s'appuie sur les challenges CAMELYON16 et CAMELYON17, PatchCamelyon
([Veeling et al., 2018](https://github.com/basveeling/pcam)), la collection SLN-Breast de The Cancer Imaging
Archive, [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) de Bioptimus, l'apprentissage à instances
multiples par attention ([Ilse et al., 2018](https://arxiv.org/abs/1802.04712)), et les travaux UNI et CLAM du
[Mahmood Lab](https://github.com/mahmoodlab), dont cette page suit les conventions de présentation.

## Référence

```bibtex
@software{djaalal2026pathos,
  author = {Djaalal, Hakim},
  title  = {Pathos Pro: AI assistance for breast sentinel lymph node metastasis detection},
  year   = {2026},
  url    = {https://github.com/Hakim78/histopathologic-cancer-detection}
}
```

<p align="center"><img src="docs/readme/logo.svg" width="72px" alt="Pathos Pro" /></p>
