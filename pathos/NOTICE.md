# Pathos Pro — Notice d'utilisation

**Version 0.1.0** · Document du 7 août 2026 · Hakim Djaalal

---

## Avertissement, à lire en premier

**Pathos Pro n'est pas un dispositif médical certifié.**

Il ne porte pas de marquage CE, n'a fait l'objet d'aucune évaluation par un
organisme notifié, et n'est inscrit à aucune nomenclature de remboursement. Il ne
doit pas être utilisé pour poser, confirmer ou infirmer un diagnostic.

Ce document est rédigé sur le modèle d'une notice de dispositif de diagnostic in
vitro parce que cette structure oblige à déclarer ce qu'un outil ne sait pas
faire. Il n'en a ni la valeur juridique ni la portée.

Dans une mise sur le marché, ce logiciel relèverait de la **classe C** au titre du
règlement (UE) 2017/746, annexe VIII, règle 3 h). Il ne l'est pas.

---

## 1. Identification

| | |
|---|---|
| Nom | Pathos Pro |
| Version | 0.1.0 |
| Nature | Logiciel d'aide à la lecture de lames numérisées |
| Concepteur | Hakim Djaalal |
| Exécution | Poste local, hors ligne |
| Code source | github.com/Hakim78/histopathologic-cancer-detection |

Chaque analyse enregistre l'**empreinte du modèle** et l'**empreinte du profil de
laboratoire** qui l'ont produite. Deux comptes rendus portant des empreintes
différentes ne sont pas comparables.

---

## 2. Destination d'usage

> Outil de recherche et de second regard non contraignant. N'intervient pas dans
> le circuit décisionnel. Ne constitue pas un dispositif médical certifié. Le
> pathologiste valide et signe.

Cette phrase est affichée en permanence au bas de chaque écran et reproduite dans
chaque compte rendu exporté. Elle n'est ni masquable ni configurable.

**Tissu visé** : ganglion lymphatique, coloration hématoxyline-éosine.
**Question posée** : présence ou absence de tissu métastatique.
**Ce qui est rendu** : des zones désignées, une catégorie de taille, un degré
d'affirmation, et la mention des cas où le modèle ne conclut pas.

---

## 3. Ce que Pathos Pro ne fait pas

Cette section est aussi importante que la précédente.

**Il ne pose pas de diagnostic de cancer.** Le diagnostic est établi sur la biopsie
mammaire, en amont. Pathos Pro n'examine que la dissémination.

**Il n'attribue pas de stade pN.** Il rapporte une taille mesurée et rappelle la
conséquence connue de cette taille. Attribuer un stade est un acte médical.

**Il ne remplace aucune étape du protocole.** Ni les coupes sériées, ni
l'immunohistochimie, ni la relecture.

**Il ne décide rien.** Aucune de ses sorties ne s'impose au praticien, et aucune
n'est transmise à un tiers.

---

## 4. Utilisateur prévu

Médecin pathologiste, ou interne en anatomie et cytologie pathologiques sous
supervision.

Le praticien **déclare son identité à l'ouverture de session**. Cette déclaration
n'est pas un contrôle d'accès : tout s'exécute en local et il n'y a rien à protéger
d'un intrus. Elle existe parce qu'un poste de laboratoire est partagé, et qu'un
journal qui enregistrerait le compte du système attribuerait à une seule personne
les décisions de trois.

---

## 5. Principe de fonctionnement

La lame est découpée en fragments. Le tissu est distingué du verre par sa
saturation colorimétrique, avec un seuil calculé une seule fois sur la vue
d'ensemble de la lame.

Un premier balayage échantillonne la lame entière pour repérer les zones à
examiner, puis un second couvre densément ces zones seules. **Le pas du premier
balayage n'est pas un réglage** : il se déduit de l'échelle physique de la lame et
de la plus petite lésion que le système s'engage à croiser, soit 0,2 mm. Sans
échelle physique connue, aucun engagement n'est pris et le logiciel le déclare.

Chaque fragment est lu au grossissement auquel le modèle a été entraîné, soit
0,972 micron par pixel (PatchCamelyon, objectif 10×). Le facteur de réduction se
déduit de l'échelle inscrite dans le fichier : une lame numérisée à 0,25 micron par
pixel est lue par blocs de 384 pixels ramenés à 96. Cette lecture n'est pas un
détail : sur du ganglion réel, lire au niveau natif du scanner a produit 65,9 % de
fausses alertes contre 1,4 % au grossissement d'entraînement, sans changement
distinguable de sensibilité. Sans échelle physique, le fragment est lu au niveau
natif et le logiciel le déclare.

Chaque fragment reçoit une probabilité et, dans la zone où cette mesure est
exploitable, une estimation de la dispersion de cette probabilité. Les fragments
voisins retenus sont regroupés en régions, et la plus étendue détermine la
catégorie rapportée.

---

## 6. Performances déclarées

Toutes les valeurs ci-dessous ont été mesurées sur des jeux de données publics,
jamais sur des lames de laboratoire.

### À l'échelle du fragment

| Grandeur | Valeur |
|---|---|
| AUC-ROC | **0,9979**, IC 95 % [0,9975 ; 0,9982] |
| Exactitude | 98,47 % |
| Sensibilité | 97,94 % |
| Spécificité | 98,82 % |
| Score de Brier | 0,0172 |

Conditions : 33 004 fragments d'un jeu de test verrouillé, ouvert une seule fois.
Validation croisée à cinq plis : AUC 0,9975 ± 0,0001.

### À l'échelle de la lame

AUC **0,9954 ± 0,0039**, validation croisée à cinq plis, sur 129 lames de
CAMELYON16. La 130ᵉ, `test_049`, est un doublon signalé par les organisateurs
eux-mêmes et écartée à ce titre.

### Généralisation

Le modèle a été évalué en transfert direct, sans réentraînement, sur des lames
provenant d'un centre hospitalier absent de l'entraînement.

### Une réserve que le concepteur déclare de lui-même

Les étiquettes du jeu de test de CAMELYON16 sont publiquement téléchargeables et
son classement officiel est fermé depuis novembre 2016. **Les performances
ci-dessus sont auto-déclarées**, comme le sont toutes celles publiées sur ce jeu
depuis dix ans. Aucune vérification indépendante n'est possible.

---

## 7. Comportement en cas d'incertitude

**Pathos Pro ne rend pas systématiquement une conclusion.**

Chaque fragment est traduit en un degré d'affirmation nommé, de « le modèle en
jurerait » à « indécis ». Les fragments indécis ne sont pas tranchés : ils sont
signalés au praticien.

Justification mesurée : relire les 10 % de fragments les plus incertains capte
**20,2 % des erreurs**, soit un enrichissement de **×2,02**. Le seuil qui définit
ces 10 % n'a pas été choisi ; c'est le 90ᵉ percentile mesuré sur le jeu de test
verrouillé.

**Quand la proportion de fragments signalés dépasse largement les 10 % attendus,
le logiciel le dit et en donne l'interprétation** : un tel débordement indique que
la lame s'écarte du domaine sur lequel le modèle a été étalonné. Il faut alors le
lire comme une alerte de décalage, pas comme un tri exploitable.

---

## 8. Limites

Chacune est affichée à l'écran, avant toute analyse, avec sa source.

### 8.1 Validé sur ganglion sentinelle, pas sur curage axillaire

Un même modèle passe d'un FROC de 0,838 sur CAMELYON16 à 0,744 sur des ganglions
sentinelles réels, puis à 0,503 sur des curages axillaires, pendant que l'AUC de
lame ne perd que 4 à 7 points. Sur les curages, 9 088 fausses alertes ont été
relevées sur 259 lames négatives, soit environ 35 par lame, dues à des remaniements
post-opératoires absents du jeu d'entraînement.

*Jarkman et al., Cancers 2022;14(21):5424*

### 8.2 Les cellules tumorales isolées sont mal détectées

Le seul essai prospectif publié sur ganglion sentinelle mammaire donne, pour
l'algorithme seul, 100 % de détection sur les macrométastases, 95,8 % sur les
micrométastases, et **44,4 % sur les cellules tumorales isolées**. Sur CAMELYON17,
tous les participants restaient sous 40 % sur cette classe.

À lire avec sa contrepartie : l'accord entre pathologistes experts sur cette même
classe n'est que de **kappa 0,39 à 0,62**. Il n'existe pas de référence stable
contre laquelle mesurer une machine sur ces lésions.

Cliniquement, une cellule tumorale isolée classe pN0(i+) et ne modifie pas la prise
en charge. Le risque n'est donc pas thérapeutique, il est méthodologique.

*van Dooijeweert et al., Nature Cancer 2024;5:1195-1205 · Cserni et al., EWGBSP*

### 8.3 La performance publiée est auto-déclarée

Voir section 6.

### 8.4 L'assistance n'est pas la somme des performances

Quand le modèle a raison, l'assistance améliore la performance du lecteur, rapport
de cotes 4,289. Quand il a tort, **elle la dégrade**, rapport de cotes 0,253. Dans
l'essai CONFIDENT-B, le pathologiste assisté fait moins bien que l'algorithme seul
sur les micrométastases : 80,0 % contre 95,8 %.

*Kiani et al., npj Digital Medicine 2020;3:23*

### 8.5 Limites d'entrée

**Dossier de tuiles** : la disposition affichée ne restitue pas la topographie réelle
de la lame. Toute carte produite sur cette base décrit l'ordre du dossier, pas la
lame. Le logiciel l'affiche en permanence dans ce mode.

**Échelle physique absente** : sans résolution déclarée dans le fichier, aucune
mesure en micromètres n'est possible, donc aucune catégorie de stadification. Le
logiciel refuse de conclure plutôt que d'inventer une taille.

**Balayage en deux passes** : une cellule tumorale isolée peut n'être vue par aucun
fragment de repérage. Pour cette question précise, demander une analyse exhaustive.

**Colorations autres que l'hématoxyline-éosine** : non évaluées.

---

## 9. Mises en garde

**Examinez la lame et arrêtez votre diagnostic avant d'activer l'assistance.**
Le logiciel impose la saisie d'une impression préalable. L'ordre inverse expose au
biais d'ancrage, dont l'effet est mesuré en section 8.4.

**Un débordement de fragments signalés est une alerte, pas un tri.** Voir section 7.

**Une couverture partielle est déclarée.** Si un plafond a tronqué l'analyse, une
alerte l'indique et le compte rendu la reproduit.

**Un compte rendu sans décision enregistrée n'est pas valide.** Le document exporté
le mentionne explicitement dans ce cas.

**L'étiquette de la lame peut porter des mentions manuscrites identifiantes.** Elle
est affichée sur demande et n'est jamais incluse dans un export.

---

## 10. Données et confidentialité

Tout s'exécute sur le poste. Le serveur n'écoute que la boucle locale. **Aucune
donnée ne quitte la machine.**

Sans hébergement pour le compte d'un tiers, l'obligation de certification prévue à
l'article L.1111-8 du code de la santé publique ne s'applique pas. Ouvrir le serveur
sur le réseau d'un établissement changerait la nature du traitement et demanderait
une décision explicite.

Le logiciel relève les champs potentiellement identifiants présents dans un fichier
de lame et les signale à l'opérateur. Il ne les recopie dans aucun export.

---

## 11. Traçabilité

Trois registres séparés, dans une base locale.

**La proposition du modèle** — horodatée, avec l'empreinte du modèle, l'empreinte du
profil, la version du logiciel et les paramètres d'analyse.

**La décision du praticien** — dans une table distincte, avec son identité déclarée,
son issue et son commentaire. La séparation est délibérée : on ne doit jamais pouvoir
confondre ce que la machine a proposé et ce que le médecin a décidé.

**Les annotations** — chaque marque porte son auteur et son horodatage. Un retrait
n'efface rien : il est daté et signé. Dans un registre destiné à l'audit, pouvoir
faire disparaître une trace est précisément ce qu'il ne faut pas pouvoir faire.

---

## 12. Calibration par le laboratoire

Un profil local décrit le site : laboratoire, scanner, coloration de routine.

**Sont calibrables** — ce qui décrit le matériel : seuil de netteté, proportion de
tissu minimale, couverture minimale d'une lame, seuil de repérage. Chacun porte des
bornes hors desquelles le comportement du système n'a jamais été observé.

Le seuil de netteté **doit être réétalonné pour chaque scanner**. La littérature
donne des taux de flou de 0 à 30,1 % selon les appareils : un seuil hérité d'un autre
scanner signale n'importe quoi.

**Ne sont pas modifiables** — le seuil de décision, le seuil d'incertitude, la bande
de mesure et le diamètre garanti. Ce sont les valeurs auxquelles les performances de
la section 6 ont été mesurées. Un logiciel qui laisserait régler son seuil de
décision dans un écran de préférences transformerait chaque laboratoire en
fabricant sans qu'il le sache.

Toute calibration change l'empreinte du profil, et cette empreinte figure dans les
comptes rendus produits ensuite.

---

## 13. Installation et exécution

Python 3.12, avec PyTorch, FastAPI et OpenSlide. Le modèle et ses poids sont fournis
séparément du code.

Lancement :

```
python -m pathos.serveur --lames <dossier> --port 8000
```

Le serveur n'écoute que sur `127.0.0.1` par défaut.

Formats de lame acceptés : `.svs`, `.tif`, `.tiff`, `.ndpi`, `.mrxs`, `.scn`,
`.vms`, `.bif`, plus un repli sur dossier de tuiles pour les structures non
équipées d'un scanner.

Au démarrage, le logiciel vérifie que le modèle chargé correspond aux valeurs
publiées et affiche le résultat de cette vérification. En cas d'écart, il l'indique
au lieu de démarrer silencieusement.

---

## 14. Ce qui n'a pas été fait

**Aucune lame de laboratoire français n'a été évaluée.** Toutes les mesures
proviennent de jeux publics néerlandais.

**Aucun pathologiste n'a utilisé ce logiciel en conditions réelles.**

**Aucune analyse de risque au sens de la norme ISO 14971 n'a été conduite.**

**Aucune documentation technique au sens de l'annexe II du règlement IVDR n'a été
constituée.**

Ces quatre absences sont énoncées ici parce qu'une notice qui les tairait donnerait
au lecteur l'impression contraire.

---

*Ce document accompagne la version 0.1.0. Toute modification du modèle ou des
paramètres verrouillés en rend nécessaire une nouvelle édition.*
