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
3. **L'interface**, un panneau dans la visionneuse : à gauche la région d'intérêt proposée par
   le logiciel, à droite la conversation, chaque citation cliquable vers la ligne du journal.

## Trois modes, au choix de l'établissement

| Mode | Où tourne le modèle | Données qui sortent de l'hôpital | Cadre | Pour qui |
|---|---|---|---|---|
| A. Sur site, GPU | serveur de l'hôpital, à côté du travailleur d'analyse des lames | aucune | pas d'hébergement tiers, pas d'obligation HDS | établissement avec une DSI et un GPU, mode par défaut |
| B. Hébergé souverain | Scaleway Managed Inference, Paris | la fiche de faits (pseudonymisée) | HDS + contrat de sous-traitance | établissement sans GPU qui accepte un hébergeur certifié |
| C. Sans modèle | aucun modèle : moteur extractif | aucune | aucun | repli automatique si le serveur d'inférence ne répond pas ; établissement qui refuse tout modèle génératif |

Le même serveur GPU sert l'analyse des lames et le copilote : un modèle de 7 milliards de
paramètres en 4 bits occupe 5 à 6 Go de mémoire GPU, l'encodeur de lames le reste.

## Dimensionnement (à confirmer par la mesure Kaggle)

- Une question = environ 1 500 jetons en entrée (la fiche), moins de 150 en sortie.
- Cible d'usage : réponse en moins de 5 secondes, quelques dizaines de questions par jour et
  par pathologiste. Un seul GPU d'entrée de gamme suffit pour un service entier.
- La mesure sur T4 (`kaggle_eval_copilote.py`) donne le temps par réponse, le débit et la
  mémoire pour trois modèles Apache 2.0 : 7B Qwen, 7B Mistral, 1,5B Qwen. Le 1,5B dit si un
  hôpital sans GPU peut s'en sortir sur CPU.

## Configuration côté hôpital

```
PATHOS_LLM_URL=http://serveur-gpu.anapath.local:8000/v1
PATHOS_LLM_MODELE=Qwen/Qwen2.5-7B-Instruct
PATHOS_LLM_CLE=            # vide sur site, renseignée pour un hébergeur
```

Exemple de serveur sur site, une ligne : `vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000`.
Les poids sont téléchargés une fois, puis le serveur fonctionne sans Internet.

## Ce que le service garantit, par construction

- Chaque phrase affichée cite un fait présent dans le journal ou un référentiel sourcé.
- Chaque nombre affiché figure tel quel dans le fait cité.
- Aucun stade pN, diagnostic ni traitement n'est proposé pour une lame.
- Les résultats de l'algorithme ne sont pas commentés avant la décision du praticien.
- Toute question, toute réponse brute et tout rejet du validateur sont journalisés.
- Si le serveur d'inférence tombe, le service répond par le moteur extractif ou se tait.

## Ce qui reste à faire avant un pilote

- Brancher le service dans `pathos/serveur.py` (une route, un panneau).
- Écrire le journal du copilote dans la base d'audit plutôt que dans un fichier.
- Étendre le référentiel : recommandations publiques, nomenclature ADICAP.
- Faire relire les 28 questions et leurs réponses attendues par un pathologiste, puis en
  ajouter une centaine issues de vraies questions de service.
- Statut réglementaire : un copilote qui explique le journal du logiciel est de la
  documentation ; dès qu'il commente une image ou un diagnostic, il devient dispositif médical.
