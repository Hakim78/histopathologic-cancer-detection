# Rapport de la session « télé-extemporané », 16 septembre 2026

Question de la nuit : le pipeline FFPE de Pathos Pro tient-il sur des lames congelées une
fois converties en style FFPE par AI-FFPE, et que faut-il reprendre ou améliorer dans les
dépôts de référence pour construire cette brique ?

Rappel avant toute lecture des chiffres : les lames utilisées sont des tumeurs mammaires
primitives TCGA-BRCA (congelées et FFPE) et des tissus normaux congelés, **pas des ganglions
sentinelles**. Elles servent de proxy de domaine congelé.

## 1. Résumé en dix lignes

(Provisoire, lot en cours ; sera remplacé par le résumé final.)

1. Sans GPU ni jeton Hugging Face sur ce poste, UNI et H-optimus-0 (tous deux « gated »)
   sont inaccessibles : l'ABMIL verrouillé ne peut pas être appliqué, l'expérience B est
   impossible cette nuit.
2. L'expérience A a donc été menée avec la branche fragment verrouillée de Pathos Pro
   (ConvNeXt-Tiny PCam, TTA, MC Dropout 30 passes, Macenko), qui est bien un pipeline FFPE.
3. AI-FFPE est importable (BSD), ses poids existent pour le cerveau et le poumon seulement,
   le générateur charge et tourne sur ce poste à 1 s par tuile de 192 px sur CPU.
4. Premiers chiffres (essai sur 3 lames) : sur une lame congelée brute, 90 % des tuiles sont
   marquées « à relire » contre 24 % sur la lame FFPE du même type ; après conversion, 52 %.
5. Les licences des dépôts du Mahmood Lab (CLAM GPLv3, TRIDENT et UNI CC BY-NC-ND) et de
   CHIEF (AGPLv3) interdisent tout import ; TransMIL n'a pas de licence.
6. à 10. : à compléter avec les AUC, le décalage de domaine et les temps du lot complet.

## 2. Résultats

### Expérience A (branche fragment verrouillée, 100 tuiles par lame, CPU 4 fils)

Lot en cours d'exécution (`resultats/experience_a.log`). Les tableaux seront copiés depuis
`resultats/analyse_a.md` produit par `src/pathos/extempo/analyse_a.py`.

Essai sur trois lames (16 h 31 à 16 h 38) :

| Lame | Condition | Score top 10 | Score moyen | Tuiles à relire | Conversion | Inférence TTA + MC |
|---|---|---|---|---|---|---|
| TCGA-A7-A13G DX (FFPE) | dx | 0,999 | 0,878 | 24 % | 0 s | 62,8 s |
| TCGA-A7-A4SF TSA (congelée) | brut | 0,808 | 0,399 | 90 % | 0 s | 105,8 s |
| TCGA-A7-A4SF TSA (congelée) | converti poumon | 0,998 | 0,702 | 52 % | 97,2 s | 73,5 s |

### Expérience B (H-optimus-0)

Non faisable : poids gated sans jeton, aucun GPU, lames Camelyon16 absentes du poste (seule
`test_064.tif` est présente). Seuls les faits d'audit sont rapportés (normalisation, dimension
1536, licence Apache 2.0, résultats publiés par Bioptimus).

## 3. Matrice de licences

| Dépôt | Licence (fichier) | Importable | Effectivement repris |
|---|---|---|---|
| AI-FFPE | BSD (LICENSE, licence de CUT) | oui, avec mention | `models/networks.py` importé par chemin (define_G, ResnetGenerator, SpatialAttention) ; conventions d'entrée et sortie réécrites |
| bioptimus/releases (H-optimus-0) | Apache 2.0 (models/h-optimus/v0/LICENSE.md) | oui | constantes de normalisation et appel timm (fiche), aucun code à importer |
| CLAM | GPLv3 (LICENSE.md) | non | rien ; relu pour comparaison |
| TRIDENT | CC BY-NC-ND 4.0 (LICENSE) | non | rien ; relu pour comparaison |
| UNI | CC BY-NC-ND 4.0 (LICENSE) | non | rien |
| TransMIL | aucune licence | non | rien |
| CHIEF | AGPLv3 (LICENSE) | non | rien |

## 4. Ce qu'on a repris de chaque dépôt

- AI-FFPE, https://github.com/DeepMIALab/AI-FFPE, `6aca67a39283948b107b9bd00158baf6356d4df6` :
  `models/networks.py` (import par chemin depuis `third_party/AI-FFPE`, sans copie) dans
  `src/pathos/extempo/conversion.py` ; poids `Lung/FrozGAN/wAtt_wLoss/5_net_G.pth` de
  l'archive Dropbox du README.
- Aucun autre dépôt n'a fourni de code.

## 5. Améliorations proposées

Une par ligne, avec le constat qui la justifie (détails dans `audits/AUDIT_*.md`).

- AI-FFPE, perte perceptuelle : `cut_model.py:222` (`calculate_SR_loss`) compare entrée et
  sortie hors de tout espace histologique. Remplacer par une distance de features H-optimus-0
  (Apache 2.0) pour préserver la morphologie nucléaire. Effort 2 jours, GPU, réentraînement
  non apparié.
- AI-FFPE, contrôle qualité : le dépôt n'a aucun score de qualité (`test.py:54-69` écrit
  toutes les sorties). Ajouter un module d'évaluation façon « Assessment » de GAS
  (`third_party/GAS/2.Quality/`, bâti sur UNI, donc à refaire avec H-optimus-0) : distance à la
  distribution FFPE, rejet ou marquage avant inférence. Effort 3 jours.
- AI-FFPE, incertitude : conversion déterministe. Propager le MC Dropout de Pathos Pro après
  conversion (fait dans l'expérience A : part de tuiles à relire par condition).
- AI-FFPE, artefacts de congélation : `Data_preprocess/create_patches.py:64` ne filtre que la
  saturation. Rejeter glace, replis et zones épaisses avant conversion. Effort 1 jour.
- AI-FFPE, coût : 1 045 ms par tuile de 192 px sur CPU. Export TorchScript ou ONNX, fp16 sur
  GPU, tuiles de 512 px (celles de l'entraînement), lots. Effort 1 jour.
- TRIDENT et CLAM, normalisation de couleur : aucune occurrence de « macenko » ni « reinhard »
  dans les deux dépôts. Notre Macenko par lame existe ; ajouter des vecteurs de référence HES
  (safran) pour les lames françaises. Effort 2 jours avec lames HES.
- TRIDENT et CLAM, artefacts : CLAM ne filtre que trous et aire des contours
  (`create_patches_fp.py:52`) ; TRIDENT a un segmenteur d'artefacts (`segmentation_models/
  load.py:167`, GrandQC) mais sous licence CC BY-NC-ND. Réimplémenter un rejet des artefacts
  de congélation avant extraction, avec le modèle GrandQC d'origine si sa licence le permet.
  Effort 1 à 2 jours.
- TRIDENT, magnification discrète : `run_single_slide.py:39` impose {5, 10, 20, 40}. Notre
  facteur de lecture continu en µm/px (`pathos/tuilage.py:54-78`) est à conserver.
- CLAM, segmentation : seuil de saturation fixe 8 (`create_patches_fp.py:279`) ; sur coupe
  congelée pâle, Otsu global (le nôtre) est préférable ; vérifier la couverture tissulaire
  congelé vs FFPE dans `resumes.jsonl`.
- ABMIL de Pathos Pro (`pathos/lame_entiere.py:60-108`) : sortie de la taille en mm du plus
  grand foyer d'attention à partir de la carte d'attention et des µm/px, sans catégorie pN.
  Effort 2 jours. CLAM (`model_clam.py`) ne le fait pas non plus.
- ABMIL, perte d'instance : CLAM ajoute un clustering d'instances supervisé (`model_clam.py:71-79`,
  `k_sample` 8). À tester sur nos features, réécrit d'après l'article (GPLv3). Effort 1 jour.
- Encodeur : remplacer UNI (CC BY-NC-ND) par H-optimus-0 (Apache 2.0, 1536-d, normalisation
  `(0.707223, 0.578729, 0.703617)` / `(0.211883, 0.230117, 0.177517)`), ABMIL neuf, pipeline
  verrouillé intact. Bloqué cette nuit par l'absence de jeton et de GPU.

## 6. Ce qui n'a pas marché

- Agents d'audit délégués : interrompus par une limite de session de l'API (HTTP 429,
  « resets 4:30am »), à 00:45 ; la session entière est restée bloquée jusqu'à 15:20.
- `curl https://huggingface.co/bioptimus/H-optimus-0/resolve/main/model.safetensors` :
  HTTP 401 (gated, sans jeton). Même situation pour MahmoodLab/UNI.
- Téléchargement GDC : 3 fichiers sur 60 renvoient 0 octet à chaque tentative
  (`api.gdc.cancer.gov/data/<file_id>` : TCGA-A7-A13G-01B-03-BS3, TCGA-A7-A3IZ-01A-01-TSA,
  TCGA-E2-A1IF-11A-01-TSA) ; le journal de la première boucle marquait « INCOMPLET » à tort
  à cause d'un retour chariot Windows dans la liste.
- Pages nature.com (GAS, CONFIDENT-B) : redirection vers une page de cookies ; PMC : reCAPTCHA ;
  ScienceDirect : HTTP 403. Contournements : PMC pour CONFIDENT-B (réussi), Europe PMC pour GAS.
- Classificateur de sécurité des outils : deux expirations transitoires (16 h 30 et 16 h 45),
  commandes rejouées.

## 7. Trois prochaines actions

À écrire en fin de session.
