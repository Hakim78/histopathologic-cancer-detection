# Audit PathChat (Mahmood Lab) — architecture et conception, pour ne pas réinventer la roue

Rédigé le 4 octobre 2026. Sources : Lu et al., « A multimodal generative AI copilot for human
pathology », arXiv 2312.07814 (texte intégral lu, 47 pages, version préprint) et Nature 634
(2024) ; page du laboratoire comp-path.bwh.harvard.edu/pathchat ; Modella AI (modella.ai/pathchat).
Le dépôt github.com/mahmoodlab/PathChat renvoie 404 au 4 octobre 2026.

## Licence et disponibilité

- **Aucun poids publié.** Le papier dit : « Code to train PathChat will be made available for
  non-commercial academic use once the article is published ». Au 4 octobre 2026, ni code ni
  poids ne sont accessibles publiquement. Le modèle est commercialisé par Modella AI (startup
  issue du laboratoire, Boston) : PathChat 2 « for research and education use », images
  multiples entrelacées avec le texte, visionneuse de lames intégrée, résumé et rédaction de
  comptes rendus « from your microscope, slide viewer, or smartphone » ; PathChat DX avec
  désignation FDA Breakthrough Device (28 janvier 2025), non commercialisé.
- **Modella AI a été acquise par AstraZeneca le 13 janvier 2026** (modella.ai, lu le
  4 octobre 2026), après un accord de développement clinique en juillet 2025. Partenaires
  cités : Techcyte, illumiSonics. Aucune mention de marquage CE ni d'Europe. Lecture : comme
  Owkin, PathChat part vers la R&D pharmaceutique ; ce n'est pas un produit qu'un service
  d'anatomopathologie français pourra acheter en 2027.
- Les données d'instruction (plus de 250 000 instructions, extraites en partie de manuels
  sous droits d'auteur) « will not be made available ». Seul PathQABench-Public (cas TCGA)
  est partagé.
- **Conséquence pour Pathos Pro : rien à reprendre en code ni en poids.** Ce qui se reprend,
  c'est la recette, qui est entièrement publiée et repose sur des briques ouvertes.

## Architecture (telle que publiée)

| Bloc | Choix de PathChat | Brique ouverte équivalente |
|---|---|---|
| Encodeur visuel | UNI (ViT-L, 100 M d'images), puis pré-entraînement vision-langage « à la CONCH » sur 1,18 M de paires image-légende, avec un module d'attention pooling ; résultat nommé CONCH-Large | H-optimus-0 (Apache 2.0) sans l'étape vision-langage ; CONCH (CC BY-NC-ND) exclu |
| Projecteur multimodal | MLP à une couche cachée, activation GeLU, « follows the design used in LLaVA 1.5 », sortie 5 120-d | identique, quelques lignes de PyTorch |
| LLM | Llama 2 13B (40 couches, 40 têtes, dimension 5 120) | Qwen2.5-7B-Instruct ou Mistral 7B (Apache 2.0) |
| Entrée image | padding au carré puis 448 × 448 px, même préprocesseur à toutes les étapes | identique |
| Décodage | greedy à l'évaluation | identique |

Recette d'entraînement, « We follow the MLLM training recipe of LLaVA 1.5 », deux étapes :

1. **Pré-entraînement du projecteur** : LLM gelé, seul le projecteur apprend sur des paires
   image-légende.
2. **Instruction tuning** : encodeur, projecteur et LLM entraînés ensemble sur plus de
   250 000 instructions « disease agnostic » (la version Nature annonce 456 916 instructions et
   999 202 tours de question-réponse ; chiffre non vérifié ici, la version lue est le préprint).

Matériel : 8 × A100 80 Go pour l'entraînement (DeepSpeed ZeRO 3, BF16), **inférence sur une
RTX 3090 24 Go**. Bibliothèques : timm 0.9.2, PyTorch 2.0.1, Flash Attention 2.3.3,
DeepSpeed 0.9.5, **Gradio 3.35.2 pour la démo**.

## Interface (celle des captures)

Deux panneaux Gradio : à gauche l'image (une région d'intérêt, pas la lame entière) et un
volet « Parameters » replié ; à droite le fil de conversation, un champ de saisie, trois
boutons Send, Regenerate, Clear. Trois usages montrés dans la démo :

- question ouverte sur une ROI avec contexte clinique en texte libre (« female patient »,
  « prior cervical lesion ») ;
- question à choix multiples, dix propositions A à J ;
- enchaînement de questions sur la même image (diagnostics plausibles, comment les distinguer).

Points de conception à retenir : l'image est une **ROI choisie par un humain**, jamais la
lame ; le **contexte clinique est saisi par l'utilisateur**, pas lu dans un dossier ; le
modèle ne voit aucun autre signal que l'image et le texte ; aucune citation de source.

## Évaluation (PathQABench)

Benchmark construit par un pathologiste certifié : une ROI saillante par lame, un résumé
clinique inventé, une question à choix multiples et des questions ouvertes. Sous-ensemble
PathQABench-Public de 23 cas TCGA, seul sous-ensemble où GPT-4V a pu être comparé, parce que
les cas privés ne pouvaient pas sortir de l'hôpital. Exactitude en choix multiples avec
contexte clinique : 87 % sur les cas publics ; le contexte apporte +4,4 points sur le public
et +16 sur le privé. Sur les questions « Clinical » et « Ancillary testing », GPT-4V reste
préféré dans 65,4 % et 60 % des cas. Réponse ouverte comptée fausse « if any portion of the
response was hallucinated ».

## Limites déclarées par les auteurs

Pas d'alignement par renforcement, garde-fous « limited », réponses « unexpected, erroneous »
sur des requêtes hors pathologie, pas de connaissance des recommandations propres à chaque
établissement. Rien n'est dit de la lame entière : PathChat 1 raisonne sur une image de 448 px.

## Ce qu'on reprend, réécrit, améliore

**Reprend (recette publique, briques ouvertes)** : l'architecture encodeur + MLP + LLM en deux
étapes LLaVA 1.5 ; 448 px ; greedy ; la disposition d'interface à deux panneaux et les trois
usages ; le format d'évaluation de PathQABench (ROI, contexte, QCM, ouvert, « faux si une
partie est hallucinée »), qui est le bon protocole pour nous aussi.

**Réécrit** : tout le code, qui n'existe pas publiquement ; l'encodeur (H-optimus-0 à la place
d'UNI, sans l'étape CONCH que nous ne pouvons pas refaire sans 1,18 M de paires) ; le LLM
(7B Apache 2.0, pour tenir en 4 bits sur une carte de 8 à 16 Go, en local).

**Améliore, et c'est là que se joue la différence** :

- la ROI vient du logiciel, pas de l'utilisateur : patch de plus forte attention de l'ABMIL,
  ou tuile signalée « à relire » dans le journal, avec ses coordonnées et son score ;
- chaque réponse cite sa source : ligne du journal, score, seuil, référentiel ; sinon silence.
  PathChat ne cite rien ;
- jamais de stade pN, jamais avant la décision du praticien, tout journalisé dans la base
  d'audit du logiciel ;
- fonctionnement local, sans API, par construction.

## Ce que ça coûte réellement

Le goulot n'est pas le code, c'est la **donnée d'instruction**. Sans paires image-texte de
pathologie, l'étape 1 n'a rien pour apprendre et l'étape 2 non plus. Options ouvertes au
4 octobre 2026 :

| Ressource | Contenu | Licence | Verdict |
|---|---|---|---|
| Quilt-1M / Quilt-Instruct (Quilt-LLaVA) | 723 k paires, 107 k instructions, vidéos YouTube | CC BY-NC 3.0 + DUA, usage clinique interdit | recherche seulement |
| SlideChat (CVPR 2025, Nature Cancer 2026) | assistant lame entière, code et poids | Apache 2.0, mais encodeur CONCH en CC BY-NC-ND | produit impossible tant que CONCH est dedans |
| PathQABench-Public | 23 cas TCGA annotés | partagé | sert à l'évaluation, pas à l'entraînement |
| PubMed Central Open Access | figures et légendes brutes | ouvert | à filtrer soi-même, c'est ce que CONCH a fait |

Chemin réaliste pour Pathos Pro, par ordre :

1. **Usage 1 sans vision** : LLM 7B local + RAG sur le journal et les référentiels, réponse
   sourcée ou silence. Aucune donnée d'instruction à produire, mesurable en une journée.
2. **Usage 2** : pré-remplissage du compte rendu structuré et codage ADICAP à partir du
   journal, sans pN. Se branche sur les outils de compte rendu existants (axe 2 d'InnoPath-Fr).
3. **Usage 3, vision** : recette PathChat avec H-optimus-0 et un LLM 7B, entraînée sur PubMed
   Central OA filtré. Entraînement hors de portée du poste actuel (8 × A100 chez eux) ;
   faisable en location GPU sur quelques jours pour un modèle 7B. C'est un dispositif
   médical : pas avant un cadre CE, et jamais sans une évaluation à la PathQABench.

## Risques

- Confondre démo et produit : PathChat DX, avec 8 × A100 et le Mahmood Lab, est encore
  « research use only » deux ans après Nature.
- Hallucination comptée au mot près par leurs propres évaluateurs : notre règle « sourcé ou
  silence » n'est pas un luxe, c'est le minimum pour un outil lu par un pathologiste.
- Licence : toute brique CC BY-NC-ND (UNI, CONCH, Quilt) dans la chaîne interdit le produit.
