# Serveur de démonstration, consultable depuis un téléphone

Un petit serveur loué en Europe fait tourner la pile complète (visionneuse, copilote, MLflow) derrière un mot
de passe et en HTTPS. Les traces du copilote partent vers Langfuse, où elles se lisent question par question.

**Données de démonstration seulement.** Aucune lame ni journal d'un établissement ne va sur ce serveur : il est
sur Internet, et Langfuse est un service tiers (hébergé en Irlande, région Europe). La pile de l'hôpital, elle,
reste sans Internet et sans traces externes (`docker-compose.yml` seul).

## 1. Louer le serveur (10 minutes)

Hetzner ou Scaleway, en Europe. Par exemple Hetzner Cloud, serveur CX22 (2 processeurs, 4 Go, environ 4 € par
mois), image Ubuntu 24.04, à Falkenstein ou Nuremberg. Ajouter sa clé SSH à la création. Noter l'adresse IP.

Nom de domaine : facultatif. Sans domaine, l'adresse `<ip avec des tirets>.sslip.io` marche (par exemple
`51-15-0-1.sslip.io` pour 51.15.0.1) et obtient un vrai certificat HTTPS.

## 2. Préparer le serveur (une fois)

```bash
ssh root@<ip>
apt update && apt install -y docker.io docker-compose-v2 git
git clone https://github.com/Hakim78/histopathologic-cancer-detection.git pathos && cd pathos
git checkout feat/frozen-extempo
```

Le dépôt est privé : GitHub demandera un jeton (Settings, Developer settings, Personal access tokens, droit
`repo` en lecture).

## 3. Mettre les fichiers lourds (sauvegarde Hugging Face)

```bash
pip install -U huggingface_hub && hf auth login
hf download hakim78/pathos-sauvegarde --repo-type dataset --local-dir sauvegarde --include "kaggle_v2/*" "lames_demo/*" "mlflow/*" "journal/*"
mv sauvegarde/kaggle_v2 kaggle_v2 && mv sauvegarde/lames_demo lames_demo && mv sauvegarde/journal journal
mkdir -p experiments/copilote_llm/prototype && mv sauvegarde/mlflow experiments/copilote_llm/prototype/mlflow
hf download hakim78/pathos-corpus --repo-type dataset --local-dir experiments/copilote_llm/prototype
```

## 4. Les réglages (.env à la racine du dépôt)

```
DOMAINE=51-15-0-1.sslip.io
MOT_DE_PASSE_HACHE=<sortie de la commande ci-dessous>
COPILOTE_TRACES=langfuse
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

Le mot de passe haché : `docker run --rm caddy:2.8-alpine caddy hash-password --plaintext 'votre mot de passe'`.
Le résultat commence par `$2a$14$`. Dans le fichier .env, doubler chaque `$` (`$$2a$$14$$...`), sinon Docker
les prend pour des variables.

Les clés Langfuse : compte sur cloud.langfuse.com, région **EU**, projet « pathos-demo », puis Settings, API
Keys, Create. La clé secrète ne s'affiche qu'une fois.

## 5. Lancer

```bash
docker compose -f docker-compose.yml -f deploiement/demo/docker-compose.demo.yml up -d --build
docker compose -f docker-compose.yml -f deploiement/demo/docker-compose.demo.yml logs -f proxy
```

Quand les journaux du proxy disent « certificate obtained successfully », ouvrir sur le téléphone :

| Adresse | Quoi |
|---|---|
| https://DOMAINE/copilote/ | le copilote (page pensée pour le téléphone) |
| https://DOMAINE/mlflow/ | MLflow, en lecture |
| https://DOMAINE | la visionneuse (faite pour un écran large, utilisable sur tablette) |
| https://cloud.langfuse.com | les traces, question par question, avec tri par date, lame, moteur, score |

Identifiant `hakim`, le mot de passe choisi à l'étape 4.

## 6. Ce qui ne marche pas encore, dit franchement

- Le modèle de langage n'est pas sur ce serveur (pas de GPU) : le copilote répond avec le moteur sans modèle,
  ou avec un serveur GPU déclaré par `COPILOTE_URL_CLOUD` (RunPod, Scaleway) quand il tourne.
- MLflow affiche les runs et leurs mesures ; les fichiers joints (figures, code archivé) pointent vers des
  chemins du PC d'origine et ne s'ouvrent pas depuis le serveur.
- Un seul compte, un seul mot de passe : c'est une démonstration, pas un service.

## 7. Éteindre

```bash
docker compose -f docker-compose.yml -f deploiement/demo/docker-compose.demo.yml down
```

Le serveur loué continue d'être facturé tant qu'il existe : le supprimer dans la console de l'hébergeur quand
la démonstration est finie.
