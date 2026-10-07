---
name: pathos-ui
description: Conventions d'interface des logiciels de pathologie numérique, mesurées sur QuPath, ASAP, HistomicsUI et Cytomine, et tirées des notices FDA de Paige et Ibex. À charger avant de concevoir, coder ou modifier un écran, un composant, une palette ou une interaction de Pathos Pro.
---

# Conventions d'interface : pathologie numérique

Tout ce qui suit a été mesuré sur des captures réelles ou lu dans le code source. Les
éléments issus de notices écrites, sans capture, sont signalés.

## Proportions

**L'image ne descend jamais sous 74 % de la largeur.** Mesuré par analyse de saturation
colonne par colonne :

| Outil | Panneau latéral | Zone image |
|---|---|---|
| QuPath | 25,8 % | 74,2 % |
| ASAP | 25,0 % | 75,0 % |
| HistomicsUI | 19,1 % | 80,9 % |

Bandeau supérieur : 5 à 6 % de la hauteur.

## Les douze éléments présents partout

Retrouvés dans au moins trois interfaces :

1. **Trois colonnes** : liste, grande image, panneau contextuel
2. **Vignette de lame entière avec rectangle de champ de vue, cliquable** : 6 outils sur 6
3. **Barre d'échelle en bas à gauche**, recalculée au zoom
4. **Position du curseur en bas à droite**, en µm
5. **Grossissement affiché en permanence**
6. **Bascule on/off des overlays + opacité 0 à 1**
7. **Liste de classes** : pastille de couleur, nom, œil de visibilité
8. **Barre d'outils de dessin** : rectangle, ellipse, polygone, main levée, point, mesure
9. **Worklist tabulaire** avec vignette et tri
10. **Navigation lame précédente / suivante** dans le cas
11. **Sélection = mise en évidence + poignées aux sommets**
12. **Raccourci `a`** pour afficher/masquer les annotations : QuPath et HistomicsUI, par convergence

Paliers de zoom observés chez HistomicsUI : **Fit · 2,5 · 5 · 10 · 20 · 40 · 80**.
La liste **s'adapte à la lame** : sur une lame moins résolue, Fit · 1 · 2,5 · 5 · 10 · 20 · 40.

## Trois règles réglementaires, pas des choix de goût

**L'overlay doit pouvoir disparaître d'une touche.** Formulation quasi identique dans les
notices FDA de Paige et d'Ibex : « to allow unobstructed re-examination ».

**Toute heatmap s'accompagne d'une légende qui nomme la couche active et énonce l'échelle.**
Exigence de la notice Ibex. Raison : chez eux la même palette encode tantôt une probabilité,
tantôt une classe (bleu = DCIS bas grade, rouge = DCIS haut grade).

**L'IA ne s'affiche pas avant que le pathologiste ait posé son diagnostic.** Paige impose une
activation explicite après examen complet ; Ibex n'analyse que des cas déjà signés bénins.
Une maquette qui affiche la heatmap à l'ouverture contredit les deux seuls workflows autorisés
par la FDA.

## Le bloc décision

Trois issues, reprises de la notice Ibex : **confirmer** le résultat, **rejeter** le résultat,
**juger que des informations complémentaires sont nécessaires**. Verbe d'interface attesté :
« resolve alerts ».

Code couleur du mode validation de Cytomine, lu dans le code :

| État | Couleur | Trait |
|---|---|---|
| Validée | vert `[51,160,79]` | 3 px |
| Rejetée | rouge `[200,40,40]` | 3 px |
| Sélectionnée | bleu `[0,153,255]` | 2 px + halo blanc 4 px |

Règle interne élégante : `isRejected = reviewMode && !isReviewed`. **En mode validation, tout
ce qui n'est pas encore accepté s'affiche en rouge.** Le pathologiste voit son travail restant,
pas ses erreurs.

Parcours : « Commencer la validation » → validation individuelle **ou** « Tout valider » /
« Tout rejeter » en lot → « Valider l'image ». Avec « Continuer plus tard » et « Annuler ».

## Opacité

**Modèle multiplicatif à deux étages**, repris de Cytomine : opacité du **calque** (0,5 par
défaut) × opacité de la **classe** (1,0 par défaut). Une annotation est donc peinte à **50 %
d'opacité effective** au départ.

Pourquoi c'est juste : le pathologiste règle globalement « je veux voir le tissu à travers »,
puis ajuste finement classe par classe. Un curseur unique ne permet pas ça.

**Le contour reste noir opaque 2 px** quelle que soit l'opacité du remplissage. Le tissu
transparaît, la frontière reste nette.

## Couleurs

Pas de convention formelle entre éditeurs, mais trois régularités vérifiées :

1. **Rouge = tumeur ou vraisemblance élevée** (QuPath Tumor `200,0,0` ; annotation par défaut ;
   extrémité chaude d'Ibex)
2. **Jaune = sélection ou objet actif** (QuPath `255,255,0` ; ASAP couleur de dessin `#F4FA58`)
3. **Overlay = remplissage translucide + contour opaque fin de 2 à 3 px, remplissage désactivé
   par défaut** (QuPath `fill*=false` ; ASAP `_fill(false)`, alpha 0,3)

Classes QuPath, valeurs exactes : Tumor `200,0,0` · Stroma `150,200,150` ·
Immune cells `160,90,160` · Necrosis `50,50,50` · Other `255,200,0` · Ignore `180,180,180`.

## Deux fonctions à reprendre

**La carte de couverture d'ASAP.** La lame s'ouvre **assombrie** par un voile noir
`QColor(0,0,0,50)` et s'éclaircit à mesure du parcours, avec une couleur par niveau de
grossissement. Philips a l'équivalent, le « viewing trail » : gris 1×, brun 2×, rose 5×,
jaune 10×, vert 20×, bleu 40×.

Pertinent ici : le scénario dominant est la lame négative où l'enjeu est de ne pas s'endormir.

**La barre d'échelle rouge en zoom numérique.** Cytomine passe toute la barre en rouge quand
on dépasse le grossissement optique de la lame. Une ligne de CSS, information immédiate.

## Ce qui n'existe nulle part

**Aucune interface examinée, libre ou commerciale, n'affiche d'incertitude.** QuPath montre une
probabilité de classe, Ibex un score continu, Paige n'affiche même pas de score.

Le MC Dropout de ce projet : 20,2 % des erreurs captées dans 10 % des patches, enrichissement
× 2,02 : n'a aucun équivalent. **À présenter comme un apport propre, jamais comme un standard
existant.**

De même, **aucun écran de rédaction ou de signature de compte rendu n'a pu être observé**, ni
libre ni commercial. Personne ne les publie.

## Correction fréquente

**Cytomine n'utilise pas OpenSeadragon**, mais OpenLayers 5. Et OpenSeadragon n'est pas la
brique universelle : sur cinq visionneuses web vérifiées dans leurs manifestes, une seule
l'emploie (caMicroscope). Cytomine et OMERO.iviewer utilisent OpenLayers 5, Slim OpenLayers 10,
HistomicsUI GeoJS.

## Ce qu'on ne prétend pas

Aucune interface commerciale n'a été vue : ni Paige, ni Ibex, ni Philips, ni Sectra, ni
Proscia. Tout ce qui les concerne vient de notices FDA et de manuels d'utilisation, en texte.
Si un écran est présenté comme « inspiré de » l'un d'eux, c'est une reconstruction à partir de
texte, et il faut l'écrire.
