---
name: craft-interaction
description: Principes d'interaction design distillés de « Invisible Details of Interaction Design » de Rauno Freiberg (Vercel), adaptés à la visionneuse Pathos Pro. À charger avant de concevoir ou modifier une interaction, zoom, déplacement de lame, survol de tuile, transition d'onglet, animation, geste, pour que l'interface atteigne le niveau de finition des meilleurs produits actuels.
---

# Craft d'interaction : d'après Rauno Freiberg

Source : *Invisible Details of Interaction Design*, rauno.me/craft/interaction-design,
2023. Les principes sont paraphrasés et adaptés au contexte de Pathos Pro : une
visionneuse de lames manipulée à la souris et au trackpad, des heures par jour, par un
praticien qui ne regarde pas l'interface mais le tissu. Compléter par `pathos-ui` pour
les conventions du métier et `ui-ux-pro-max` pour les règles générales.

## Les principes, appliqués à une visionneuse de lames

**1. Interruptibilité.** Toute animation doit pouvoir être interrompue par l'action
suivante. Un zoom en cours n'attend jamais sa fin pour accepter la molette suivante ;
un recentrage sur région ne bloque pas le déplacement. Si une transition force
l'attente, elle est trop longue ou ne devrait pas exister.

**2. Momentum.** Un déplacement de lame lâché en mouvement conserve sa vitesse et
décélère, comme une lame de verre poussée sur une platine. Un arrêt net au relâchement
casse la sensation d'objet physique.

**3. Réactivité immédiate.** La réponse commence au premier pixel de geste, pas après
un seuil. Le survol d'une tuile s'allume à l'entrée du pointeur, sans délai ; le zoom
suit la molette dès le premier cran.

**4. Seuils selon la gravité.** Une action légère se déclenche pendant le geste, une
action lourde seulement au relâchement. Afficher un aperçu de tuile : pendant.Rendre
une décision, supprimer une annotation : au relâchement, jamais au survol.

**5. Fréquence contre nouveauté.** Ce qui est utilisé cent fois par jour ne s'anime
pas. Le changement d'onglet Résultat, Explication, Décision doit être instantané ;
l'animation se réserve aux événements rares : première conclusion, alerte d'échelle.
macOS n'anime pas ses menus contextuels, précisément pour cela.

**6. Cohérence spatiale.** Une transition montre d'où vient l'élément et où il va.
La galerie qui s'ouvre depuis une tuile doit partir de cette tuile ; un panneau qui
apparaît de nulle part désoriente.

**7. Loi de Fitts.** Les cibles fréquentes sont grandes ou en bord d'écran. Les
commandes de la visionneuse collées au bord gagnent une cible quasi infinie ; une
icône de 20 px au centre de l'écran est une faute pour un outil utilisé des heures.

**8. Visibilité sous le pointeur.** Ne jamais cacher ce que l'utilisateur manipule.
La mesure d'une lésion doit rester lisible pendant le tracé, décalée du curseur comme
la loupe d'iOS décale le texte du doigt.

**9. Contexte comme entrée.** L'état courant prédit l'intention : après une analyse,
le premier foyer signalé est l'endroit où le praticien veut aller ; le proposer sans
clic supplémentaire vaut mieux qu'un menu.

**10. Métaphores physiques.** Le zoom vers le curseur, le glisser qui suit exactement
le pointeur : chaque écart à la physique attendue se paie en fatigue. La lame virtuelle
se comporte comme la lame de verre qu'elle remplace.

## Garde-fous

- `prefers-reduced-motion` respecté partout : tout principe ci-dessus dégrade vers
  l'instantané, jamais vers une animation plus longue.
- Aucune animation au-delà de 200 ms sur un chemin fréquent ; les transitions rares
  restent sous 400 ms.
- Chaque interaction nouvelle se teste au clavier avant d'être considérée finie.
- En cas de conflit avec `pathos-ui` (conventions cliniques, notices FDA), c'est
  `pathos-ui` qui gagne : la finition ne prime jamais sur la convention métier.
