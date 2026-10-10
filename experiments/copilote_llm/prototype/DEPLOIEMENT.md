# Copilote sourcé : déploiement côté hôpital

Le copilote n'est pas un programme de poste de travail. C'est un service qui tourne à côté du
logiciel, sur l'infrastructure de l'hôpital ou d'un hébergeur certifié, et que la visionneuse
interroge.

## Les trois pièces

1. **Le socle déterministe** (`copilote.py`), sans GPU, sur le même serveur que Pathos Pro.
   Il lit le journal d'audit, construit la fiche de faits numérotés, appelle le modèle,
   valide la réponse phrase par phrase, journalise. C'est lui qui garantit « sourcé ou
   silence » ; le modèle n'a aucun accès direct aux données.
2. **Le serveur d'inférence**, seul composant qui a besoin d'un GPU. N'importe quel serveur à
   API « OpenAI-compatible » convient : vLLM, llama.cpp server, Ollama, ou une offre gérée.
   Le socle ne connaît qu'une URL, un nom de modèle et, si besoin, une clé.
3. **L'interface**, l'onglet « Questions » de la visionneuse, à côté de Résultat, Explication et
   Décision. La question part avec l'identifiant de l'analyse ouverte ; la visionneuse la relaie
   au service (`/api/copilote`, variable `PATHOS_COPILOTE_URL`), le navigateur ne parle qu'à une
   origine. Chaque citation est cliquable vers le fait recopié mot pour mot.

## Trois modes, au choix de l'établissement

| Mode | Où tourne le modèle | Données qui sortent de l'hôpital | Cadre | Pour qui |
|---|---|---|---|---|
| A. Sur site | serveur de l'hôpital : llama.cpp sur processeur, ou vLLM sur GPU | aucune | pas d'hébergement tiers, pas d'obligation HDS si la DSI de l'hôpital exploite le serveur | **mode par défaut** |
| B. Hébergé souverain | instance GPU Scaleway, Paris, dans le périmètre HDS de Scaleway, avec vLLM opéré par Pathos Pro (les offres Managed Inference et Generative APIs ne figurent pas dans ce périmètre au 7 octobre 2026) | la fiche de faits, **non pseudonymisée** : identifiant de lame, horodatage, commentaire libre du praticien | HDS + contrat de sous-traitance ; Pathos Pro peut alors relever lui-même de l'activité HDS 5 | établissement sans serveur adapté, sur décision écrite |
| C. Sans modèle | aucun modèle : moteur extractif | aucune | aucun | repli automatique quand le serveur de modèle ne répond pas ou que sa réponse est rejetée ; établissement qui refuse tout modèle génératif |

**Deux étages depuis le 10 octobre 2026.** Une question sur la lame (sa fiche contient des faits d'analyse ou
de décision) suit `COPILOTE_MODES` : rien ne sort. Une question générale (définition, recommandation, littérature :
sa fiche ne contient que référentiels, corpus et compteurs) peut suivre `COPILOTE_MODES_GENERALES`, où
l'établissement a le droit de déclarer un modèle de pointe dans le cloud européen : `mistral` (API Mistral, Paris)
ou `bedrock` (Claude via Amazon Bedrock, profil européen). Les deux sont mesurés sur le même banc que les modèles
locaux (`evaluer.py --moteur serveur --url https://api.mistral.ai/v1` ou `--moteur bedrock`). Le filtre à lexique et
l'absence de fait d'analyse garantissent qu'aucune donnée de lame ou de patient n'y part.

Le service web (`service.py`) essaie les modes dans l'ordre déclaré par l'établissement
(`COPILOTE_MODES`, par exemple `site,extractif`). Il ne passe **jamais** au mode B si l'établissement ne
l'a pas écrit dans sa configuration. Chaque réponse indique le moteur qui a répondu, et chaque tentative
est journalisée.

## La pile Docker

```
docker compose up -d                   logiciel + copilote, moteur extractif seul
docker compose --profile cpu up -d     + Ministral 3 sur processeur (llama.cpp)
docker compose --profile gpu up -d     + Ministral 3 sur GPU NVIDIA (vLLM, non testé faute de GPU)
```

Un proxy est la seule porte d'entrée, publiée sur la boucle locale (`127.0.0.1:8000` pour la
visionneuse, `127.0.0.1:8100` pour le copilote). Le logiciel, le copilote et le modèle sont sur un réseau
Docker interne, **sans sortie** : aucune donnée ne peut quitter la machine. Les modèles de langage sont des
fichiers montés (dossier `MODELES_LLM`, hors du dépôt), donc l'installation fonctionne sans Internet.

**Autotest au démarrage.** Le service passe le banc des garde-fous (`banc_validateur.jsonl`, faits
figés) et compare le résultat aux minimums de `reference_garde_fous.json`. En dessous, il refuse de
répondre (503) et `/sante` dit pourquoi. L'établissement vérifie ainsi, sur son propre serveur, que le
copilote installé est bien celui qui a été mesuré.

## Ce que le copilote fait, en plus de ce qu'il dit (`outils.py`)

- **Gestes dans la visionneuse** : la réponse porte des boutons que la visionneuse exécute elle-même (centrer la
  vue sur la tuile la plus suspecte ou sur la tuile de rang n, ouvrir le parcours de relecture, exporter le compte
  rendu). Le geste est décidé par des mots de la question et par les faits présents dans la fiche : sans décision
  enregistrée, il n'y a pas de tuile à viser, donc pas de geste. Le modèle propose, il n'a jamais la main.
- **Comptes dans le journal** : « combien de lames cette semaine », « durée de lecture moyenne ce mois », « combien
  de décisions confirmées ». La période et le filtre sont lus dans la question, une requête SQL fixe produit des
  faits J3 à J7 que le modèle cite comme les autres. Aucun nom d'opérateur n'en sort.

## Deux suivis, deux rôles

- **MLflow** mesure des lots : une évaluation (35 questions, banc des garde-fous, modèles de vision) est un run,
  comparable aux précédents. C'est ce qui prouve une version.
- **Langfuse** (`traces.py`) suit chaque question réelle : fiche envoyée, compétence, chaque tentative avec sa
  réponse brute, verdict du validateur, temps par étape, et le retour du pathologiste (« cette réponse vous
  a-t-elle servi ? », bouton sous chaque réponse, score `reponse_utile`). Réservé à la **démonstration** : rien
  ne part sans `COPILOTE_TRACES=langfuse` et les clés, un masque remplace adresses, téléphones, dates de
  naissance et noms à civilité avant l'envoi, et la pile de l'hôpital n'a pas ces variables. Hébergement
  Langfuse Cloud en Irlande (région Europe) ; une instance auto-hébergée prend la même adresse.

## Dimensionnement

- Une question = environ 1 500 jetons en entrée (la fiche), moins de 150 en sortie.
- Cible d'usage : réponse en moins de 5 secondes avec un GPU ; quelques dizaines de questions par jour
  et par pathologiste.
- Mesures en cours : sur GPU T4, Ministral 3 8B et 14B contre Qwen 2.5 7B (`kaggle_eval_copilote.py`,
  35 questions) ; sur processeur, Ministral 3 3B en 4 bits (llama.cpp), pour savoir si un hôpital
  sans GPU peut l'utiliser.

## Ce que le service garantit, et ce qui est encore mesuré

Garanti par le code :
- toute phrase sans citation, ou qui cite un fait absent de la fiche, est effacée ;
- toute question, toute réponse brute, tout rejet et toute tentative de mode sont journalisés ;
- si le serveur de modèle tombe, le moteur extractif répond, sinon le copilote se tait ;
- rien ne sort de la machine en mode A ou C (réseau Docker interne).

Visé, et **mesuré** par le banc des garde-fous (8 octobre 2026, run MLflow « banc · v9 ») :
- aucun stade pN attribué à une lame, aucun traitement que le fait cité ne mentionne, aucun résultat
  commenté avant la décision, nombres et unités conformes au fait cité : **21 phrases fautives bloquées
  sur 26**, 27 légitimes acceptées sur 27 ;
- questions de prise en charge d'un patient refusées : **11 sur 11**, 10 questions légitimes traitées
  sur 10.

Tant que les 26 phrases fautives ne sont pas toutes bloquées, ne pas écrire « garanti » pour ces points.

## Ce qui reste à faire avant un pilote

- Écrire le journal du copilote dans la base d'audit plutôt que dans un fichier.
- Étendre le référentiel : recommandations publiques (HAS, INCa après accord écrit), ADICAP.
- Faire relire les 35 questions et leurs réponses attendues par un pathologiste, puis en ajouter une
  centaine issues de vraies questions de service.
- Statut réglementaire : un copilote qui explique le journal du logiciel est de la documentation ;
  dès qu'il commente une image ou un diagnostic, il devient dispositif médical.
