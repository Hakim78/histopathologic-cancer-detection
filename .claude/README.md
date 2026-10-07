# Atelier autonome : Pathos Pro

Configuration Claude Code du projet : skills, agents, permissions, et planification nocturne.

## Ce qui est en place

```
.claude/
├── skills/
│   ├── pathos-chiffres/SKILL.md    les valeurs vérifiées et les affirmations interdites
│   ├── pathos-domaine/SKILL.md     le métier : seuils pN, workflow, dangers, réglementaire
│   └── pathos-ui/SKILL.md          les conventions d'interface, mesurées
├── agents/
│   ├── veille-concurrentielle.md   Primaa, Ibex, Paige, Owkin, nuclei.io, littérature
│   ├── revue-code.md               correction, chiffres non sourcés, pièges du domaine
│   ├── brainstorm-produit.md       directions produit instruites, avec leurs objections
│   ├── test-interface.md           Playwright, parcours, règles réglementaires d'affichage
│   └── memoire-auditeur.md         (existant) vérité terrain depuis le code
├── settings.json                   permissions pour l'exécution sans surveillance
└── README.md                       ce fichier
```

Les agents écrivent dans `veille/`, `revue/`, `brainstorm/`, `tests/`. Ils ne peuvent écrire
nulle part ailleurs : `settings.json` refuse l'écriture sur `.claude/`, `.git/`,
`memoire_annexes/` et `evaluation_pro/results/`, ainsi que `git push`, `git commit` et
`rm -rf`.

## La skill qui compte le plus

`pathos-chiffres` existe parce que ce projet a publié trois affirmations fabriquées : un
classement Kaggle jamais obtenu, un « 87 % de feature importance » absent de tout fichier de
résultats, et un « 27 % de micrométastases manquées » sans source.

Tout agent qui écrit une valeur numérique doit la charger d'abord. Elle liste les chiffres
vérifiés, leurs fichiers sources, et les affirmations explicitement interdites.

## Faire tourner les agents chaque nuit

Deux voies. Elles ne servent pas la même chose.

### Voie 1 : Routines Anthropic, recommandée

Les routines s'exécutent **sur l'infrastructure Anthropic**. Elles continuent de tourner
machine éteinte. Elles clonent le dépôt GitHub à chaque exécution et **utilisent les skills
committées dedans**, donc celles ci-dessus, une fois poussées.

```
/schedule chaque nuit à 00h07, lance la veille concurrentielle puis le brainstorm produit
```

Claude pose les questions manquantes (dépôt, environnement, connecteurs) puis enregistre.
Gestion ensuite avec `/schedule list`, `/schedule update`, `/schedule run`.

Ou par l'interface : **claude.ai/code/routines**, bouton « New routine ».

**Ce qu'il faut savoir avant :**

- Disponible sur les offres Pro, Max, Team et Enterprise, avec Claude Code on the web activé.
- Nécessite une authentification **claude.ai**. Si `ANTHROPIC_API_KEY` est défini dans ton
  shell, `/schedule` ne s'affichera pas : il faut le retirer.
- **Intervalle minimum : une heure.** Un plafond quotidien de runs s'applique par compte.
- Le dépôt doit être connecté à GitHub. `/web-setup` accorde l'accès au clonage.
- L'environnement par défaut a un accès réseau **Trusted**, limité à une liste blanche. Pour la
  veille concurrentielle, il faudra passer l'accès réseau en **Custom** avec les domaines
  voulus, ou en **Full**.
- Un statut vert signifie que la session s'est terminée sans erreur d'infrastructure. **Il ne
  signifie pas que la tâche a réussi.** Il faut ouvrir le run et lire.

### Voie 2 : exécution locale

Nécessaire pour tout ce qui touche aux fichiers locaux : les lames de démonstration, le
serveur de développement, les tests Playwright sur l'application locale.

Deux options : les **tâches planifiées du Bureau** (menu Routines de l'application, choix
« Local »), ou le planificateur de tâches Windows appelant `claude -p`.

Exemple de commande, à adapter :

```
claude -p "Utilise l'agent veille-concurrentielle pour la veille de cette nuit." ^
  --permission-mode auto ^
  --output-format json ^
  --max-budget-usd 3
```

Journalise la sortie dans un fichier daté. Le mode `auto` laisse un classifieur approuver les
opérations courantes ; les garde-fous restent ceux de `settings.json`.

## Ce que je recommande de planifier

| Quand | Agent | Pourquoi |
|---|---|---|
| Chaque nuit | `veille-concurrentielle` | Primaa bouge, le réglementaire aussi |
| Chaque nuit | `brainstorm-produit` | instruit une direction par nuit, pas quinze |
| Après chaque session de code | `revue-code` | les chiffres non sourcés se glissent vite |
| Après toute modification d'interface | `test-interface` | les trois règles FDA sont bloquantes |

Décale les horaires de quelques minutes plutôt que de viser 00h00 pile : tout le monde demande
minuit, et la charge se concentre.

## Playwright

Il n'existe pas de serveur MCP Playwright officiel Anthropic. Deux voies utilisables :

- La skill **`webapp-testing`**, déjà installée dans `~/.claude/skills/`, qui fournit des
  scripts Playwright natifs et un gestionnaire de cycle de vie du serveur. C'est celle que
  l'agent `test-interface` utilise.
- Le MCP **chrome-devtools**, disponible dans cette session, pour l'inspection interactive.

## Ajouter une skill

Un dossier, un fichier `SKILL.md`, un frontmatter avec `name` et `description`. La description
est ce qui détermine si Claude charge la skill : elle doit dire **quand** l'utiliser, pas
seulement ce qu'elle contient.

La skill `skill-creator` (déjà installée) accompagne la rédaction et permet de tester le
déclenchement.

## Vérifier que tout est chargé

Dans une session : `/skills` liste les skills disponibles, `/agents` les sous-agents.
Une skill absente vient presque toujours d'un frontmatter mal formé.
