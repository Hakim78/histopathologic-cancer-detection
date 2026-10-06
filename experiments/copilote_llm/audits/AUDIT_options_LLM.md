# Audit des options LLM pour le copilote Pathos Pro : 4 octobre 2026

Trois voies examinées : (A) un modèle spécialisé déjà entraîné, (B) entraîner le nôtre sur des
jeux publics, (C) un modèle généraliste hébergé (Claude, Mistral) derrière un RAG et une
anonymisation. Critères : licence compatible avec un produit, données de santé qui ne sortent
pas ou sortent dans un cadre HDS, souveraineté « full french » demandée par Hakim, coût et
calendrier. Les licences sont celles lues le 4 octobre 2026 ; à revérifier avant tout usage.

## A. Modèles spécialisés disponibles

### Vision-langage de pathologie (parlent de l'image)

| Modèle | Architecture | Licence | Verdict produit |
|---|---|---|---|
| PathChat / PathChat 2 (Mahmood Lab, Modella AI) | UNI + MLP + Llama 2 13B | poids jamais publiés, « research use only » | inaccessible, voir AUDIT_PathChat.md |
| SlideChat (CVPR 2025, Nature Cancer 2026) | CONCH patch + encodeur lame + Qwen2.5-7B ou InternLM2 7B | code et poids Apache 2.0, **mais CONCH est CC BY-NC-ND** | non : l'encodeur bloque |
| Quilt-LLaVA | CLIP/QuiltNet + Vicuna 7B | CC BY-NC 3.0 + accord d'usage, « usage clinique interdit » | non |
| PA-LLaVA, WSI-LLaVA, Patho-R1, PathReasoner-R1 | variantes LLaVA, 2025-2026 | licences non vérifiées une à une | à auditer seulement si la voie vision est retenue |
| MedGemma 1.5 (Google) | multimodal, description de lame entière ROUGE 2,2 → 49,4 selon Google | conditions Health AI Developer Foundations, poids ouverts mais pas Apache | possible en recherche ; conditions à lire pour un produit |

Constat : au 4 octobre 2026, **aucun modèle vision-langage de pathologie n'est utilisable dans
un produit commercial sans clause bloquante**, soit par le LLM, soit par l'encodeur, soit par
les données. La voie vision est une voie de recherche, pas de produit, pour 2026-2027.

### Texte seul, médical ou généraliste (lisent le journal, pas l'image)

| Modèle | Taille | Licence | Remarque |
|---|---|---|---|
| Qwen3.5-9B-Instruct | 9B | Apache 2.0 | généraliste, bon en français, tourne en 4 bits sur 8 Go |
| Mistral 7B Instruct / Ministral | 7-8B | Apache 2.0 | français natif, éditeur français |
| BioMistral 7B | 7B | Apache 2.0 | médical, MedQA ≈ 60 %, base Mistral 7B, vieillissant |
| OpenBioLLM 8B / 70B | 8B, 70B | annoncé Apache 2.0, **base Llama 3 : licence Llama à vérifier** | MedQA ≈ 73 % |

Constat : pour l'usage 1 (expliquer le journal) et l'usage 2 (structurer un compte rendu,
coder en ADICAP), un **généraliste 7-9B Apache 2.0 suffit** : la connaissance vient du RAG,
pas du modèle. Le médical spécialisé n'apporte rien tant que le modèle ne regarde pas l'image.

## B. Entraîner notre propre modèle : les jeux de données

| Jeu | Contenu | Licence | Verdict |
|---|---|---|---|
| PathVQA | 32 799 questions-réponses sur 4 998 images de manuels | MIT | utilisable, mais petit et ancien (2020) |
| PathGen-1.6M | 1,6 M de paires image-légende synthétiques (TCGA) | CC BY 4.0 **avec clause « recherche seulement, pas d'usage commercial ou clinique »** sur la page HF | contradiction à lever avec les auteurs avant tout usage |
| Quilt-1M / Quilt-Instruct | 723 k paires, 107 k instructions (YouTube) | CC BY-NC + accord, clinique interdit | recherche seulement |
| PathMMU | 24 067 images, 33 428 QA | évaluation | benchmark, pas entraînement |
| PathQABench-Public | 23 cas TCGA | partagé | benchmark |
| PubMed Central Open Access | figures et légendes brutes | ouvert (licences CC par article) | le seul gisement propre ; à filtrer soi-même comme CONCH l'a fait |
| Notre journal `pathos_audit.db` | 83 analyses, 8 569 prédictions, 29 décisions | nôtre | base du RAG, pas d'entraînement nécessaire |

Constat : **entraîner un modèle vision-langage propre n'est pas réaliste en 2026** : pas de jeu
d'instruction ouvert et commercial, et 8 × A100 chez PathChat. Entraîner un modèle texte n'est
pas nécessaire : le RAG sur le journal et les référentiels publics (TNM, seuils 0,2 et 2 mm,
recommandations INCa, nomenclature ADICAP) donne la connaissance sans toucher aux poids.

## C. Modèle hébergé + RAG + anonymisation

### Où tourne l'inférence, et avec quel statut

| Fournisseur | Lieu d'inférence | HDS | Souveraineté | Verdict |
|---|---|---|---|---|
| API Anthropic directe | États-Unis, pas de résidence UE | non | non | **exclu pour toute donnée de santé**, même pseudonymisée |
| Claude via AWS Bedrock, région Paris (eu-west-3) | Paris, données non partagées avec Anthropic | AWS HDS v2 couvre Paris (périmètre = services ISO 27001, à vérifier pour Bedrock) | fournisseur américain, Cloud Act ; SecNumCloud 4.0 ferme cette voie pour l'État | techniquement possible, politiquement faible auprès d'un hôpital public |
| Mistral, La Plateforme | France | pas de certification HDS trouvée ; contrats « zéro rétention » existent (exemple PulseLife) | française | pour des données anonymes seulement, tant que l'HDS manque |
| Scaleway Generative APIs / Managed Inference | Paris | **HDS depuis juillet 2024**, SecNumCloud en cours | française | **la seule option hébergée « full french » conforme** pour des données pseudonymisées, avec contrat de sous-traitance |
| Modèle local sur le poste ou le serveur de l'hôpital | sur place | sans objet (pas d'hébergement tiers) | totale | **option par défaut** |

### Anonymisation : ce que la CNIL dit

Pseudonymisé reste personnel ; seul l'anonyme sort du RGPD. La CNIL recommande d'anonymiser
avant de confier des données à un modèle d'IA (fiches IA de juillet 2025). Dans notre cas :

- Le journal contient des identifiants de lame pseudonymisés, des scores et des coordonnées.
  Pour l'hôpital, qui détient la table de correspondance, c'est une donnée de santé
  pseudonymisée. Pour un prestataire sans la table, c'est au mieux pseudonymisé, jamais
  anonyme au sens strict : une lame unique reste réidentifiable par recoupement.
- Donc : **tout envoi du journal à un modèle hébergé est un transfert de données de santé**,
  et exige HDS plus contrat de sous-traitance. Pas d'exception « c'est juste des scores ».
- Ce qui peut sortir sans cadre HDS : les référentiels publics, les lames publiques
  (Camelyon, TCGA), nos propres résultats agrégés, et les jeux d'évaluation synthétiques.

### Où Claude a sa place, légitimement

1. **Construire le jeu d'évaluation** : générer les questions types, les réponses attendues
   et les pièges sur des données publiques ou de démonstration. Aucune donnée de patient.
2. **Juge d'évaluation** : noter les réponses du modèle local sur ce jeu, « faux si une
   partie est hallucinée », comme PathQABench. Aucune donnée de patient.
3. **Pas en production** sur le journal d'un hôpital, sauf accord explicite de l'hôpital pour
   AWS Paris, ce que je ne recommande pas de proposer en premier.

## Décision proposée

| Phase | Modèle | Où | Données | Outillage |
|---|---|---|---|---|
| 1, prototype, octobre | Qwen3.5-9B ou Mistral 7B, 4 bits | poste local, CPU puis GPU | journal de démo + référentiels publics | un appel, une réponse, citation obligatoire ; pas de LangGraph |
| 1 bis, évaluation | Claude Opus 5.5 via API, données publiques seulement | États-Unis, sans donnée personnelle | jeu de 50 questions générées puis relues par Hakim | juge automatique + relecture |
| 2, hôpital pilote | même modèle local sur une machine de l'hôpital | sur place | journal réel | aucune API |
| 3, option hébergée | Mistral ou Qwen sur Scaleway Managed Inference | Paris, HDS | journal pseudonymisé sous contrat | seulement si un hôpital le demande |

LangGraph : non. La chaîne est question → recherche dans le journal et les référentiels →
une réponse avec citations → journalisation. Pas de boucle, pas d'agent, pas d'état
partagé. Une bibliothèque de plus serait une dépendance de plus à auditer pour un dispositif
médical, sans gain. À reconsidérer seulement si le copilote doit un jour enchaîner des outils.

## Sources

- Anthropic, résidence des données : sonomos.ai/blog/claude-eu-data-residency-2026 ;
  AWS HDS v2 et région Paris : aws.amazon.com/blogs/security/aws-achieves-hds-certification-to-three-additional-regions ;
  Claude sur Bedrock : platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock.
- Scaleway HDS : scaleway.com/en/security-and-compliance/hds ; registre des hébergeurs HDS :
  esante.gouv.fr/ens/offre/hds ; Qovery, liste HDS 2026.
- Mistral et zéro rétention : pulselife.com (IA médicale souveraine).
- CNIL, recommandations IA (juillet 2025) : cnil.fr/fr/developpement-des-systemes-dia-les-recommandations-de-la-cnil-pour-respecter-le-rgpd.
- SlideChat : github.com/uni-medical/SlideChat ; Quilt-LLaVA : github.com/aldraus/quilt-llava ;
  PathVQA : huggingface.co/datasets/flaviagiammarino/path-vqa ; PathGen : huggingface.co/datasets/jamessyx/PathGen.
- Modèles médicaux ouverts 2026 : micheledpierri.com/2026/07/14/open-weight-medical-llms ;
  nirmitee.io, paysage des LLM santé 2026.
