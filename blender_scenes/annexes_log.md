# Journal de production — 7 scènes 3D (Blender 4.5.1 LTS)

## Contexte technique : bascule blender-mcp → rendu headless

**Ce qui était prévu :** piloter Blender via le serveur MCP `blender-mcp`.

**Ce qui a été fait pour l'installer (réussi) :**
- `uv`/`uvx` 0.11.32 installés ; paquet `blender-mcp` en cache (import OK).
- Addon « Blender MCP » v1.2 déposé et **activé** dans Blender ; socket **ouvert** (port 9876, vérifié `TcpTestSucceeded = True`).
- Serveur MCP `blender` enregistré dans Claude Code (`√ Connected` au niveau CLI, `claude mcp get blender`).

**Ce qui a échoué (et pourquoi) :** malgré le serveur « Connected » au CLI, **les outils `mcp__blender__*` ne se sont jamais exposés dans la session Claude Code** (vérifié par recherche large et par sélection directe de noms d'outils : aucun résultat). C'est un blocage au niveau du process Claude Code (le serveur ajouté n'a pas été surfacé comme outils appelables), non contournable depuis la session.

**Solution retenue (réussie, autonome et vérifiable) :** piloter Blender **en headless** via le shell local :
`blender --background --factory-startup --python scene.py`. Chaque scène est construite, sauvegardée
(`.blend`), rendue en PNG de contrôle (frame 1) puis en MP4 (300 frames). Chaque sortie est vérifiée
(existence du fichier + relecture visuelle du PNG). Cette voie ne dépend pas du canal MCP.

- Test de lancement headless : OK (`HELLO_HEADLESS`).
- Test de rendu EEVEE Next headless : OK (`SMOKE_OK`, PNG généré). Un premier essai avait « calé » à
  cause d'une recherche récursive de fichiers dans la même commande, pas du rendu.

## Statut par scène

| Scène | Construction | .blend | PNG de contrôle | Vérif visuelle | MP4 |
|-------|-------------|--------|-----------------|----------------|-----|
| 1 Pipeline global | OK | OK | OK | OK (cadrage élargi après 1re passe) | OK |
| 2 Backbone ConvNeXt | OK | OK | OK | OK | OK |
| 3 Tête MLP résiduelle | OK | OK | OK | OK | OK |
| 4 TTA ×5 | OK | OK | OK | OK | OK |
| 5 MC Dropout | OK | OK | OK | OK | OK |
| 6 FAISS + t-SNE | OK | OK | OK | OK (titre abaissé + glow réduit après 1re passe) | OK |
| 7 MIL / lame entière | OK | OK | OK | OK | OK |

**Aucune erreur d'exécution** sur les 7 scripts. Deux scènes ont demandé une 2ᵉ passe de rendu pour un
ajustement esthétique (cadrage scène 1, position de titre + exposition scène 6) ; corrigées.

## Rendu des MP4 — TERMINÉ (7/7)

Rendu en arrière-plan (7 × 300 frames, 1920×1080, EEVEE Next 64 échantillons + ray tracing, H264),
de 00:53 à 02:41 (~15 min/scène). **Les 7 MP4 sont valides** : scene_01 1,61 Mo · scene_02 2,10 Mo ·
scene_03 1,75 Mo · scene_04 1,82 Mo · scene_05 2,18 Mo · scene_06 3,28 Mo · scene_07 2,90 Mo.
Chaque `scene_0X.mp4` est écrit après un rebuild propre de la scène avec la variable
d'environnement `DO_MP4=1`. En cas d'échec d'un MP4, le `.blend` et le PNG restent valides et le MP4 peut
être relancé isolément :
`set DO_MP4=1 && blender --background --factory-startup --python s0X_*.py`.

## Règles de survie appliquées

- Vérification après chaque opération (existence fichier + relecture PNG).
- Réinitialisation propre au début de chaque scène (`read_factory_settings(use_empty=True)` ; chaque scène
  est de toute façon un process Blender indépendant).
- Aucune valeur d'architecture inventée : toutes reprises de la spécification (voir `README.md`).
- Timeouts bornés sur chaque rendu ; en cas de blocage, on passe à la suite (aucun blocage n'est survenu
  sur les rendus de scène).
