"""
Balayage en deux passes : reperer d'abord, examiner ensuite.

Le probleme
-----------
Une lame de scanner de 100 000 x 80 000 pixels retient environ 208 000 tuiles porteuses
de tissu. A 50 ms par tuile, l'analyse exhaustive demande pres de trois heures, et
davantage avec augmentation au test et passes de Monte Carlo. Ce n'est pas utilisable.

Ce que fait un pathologiste
---------------------------
Il ne commence pas au fort grossissement. Il balaie la lame a l'objectif faible pour
reperer ce qui merite un examen, puis il ne descend que sur ces zones. Ce module fait
la meme chose.

Pourquoi un ECHANTILLONNAGE et non un plus faible grossissement
---------------------------------------------------------------
La tentation serait de lire la lame a un niveau de resolution inferieur. Elle est
mauvaise : le reseau a ete entraine a un grossissement donne, et lui presenter des
tuiles d'un autre grossissement change la distribution de ses entrees. Les performances
publiees ne s'y appliqueraient plus.

La premiere passe echantillonne donc la lame AU MEME GROSSISSEMENT, en sautant des
tuiles. Le modele voit exactement ce qu'il a appris a voir ; il en voit simplement
moins.

La contrainte qui fixe le pas — et elle n'est pas negociable
------------------------------------------------------------
Sauter des tuiles, c'est accepter qu'une lesion tombe entre deux prelevements. Le pas
n'est donc pas un reglage de confort : il se DEDUIT de la plus petite lesion qu'on
s'engage a ne pas manquer.

Une micrometastase mesure au moins 0,2 mm (seuil pN1mi). Pour qu'une lesion de diametre
D soit certaine de croiser au moins une tuile echantillonnee, le pas doit verifier
pas <= D + cote. On calcule donc le pas a partir de l'echelle physique de la lame, et
non l'inverse.

Et ce que ce module NE PEUT PAS garantir, il le dit : une cellule tumorale isolee, par
definition inferieure a 0,2 mm et souvent reduite a quelques cellules, peut passer entre
les mailles. C'est deja la classe que la litterature donne detectee a 44,4 % en analyse
exhaustive (CONFIDENT-B, Nature Cancer 2024). Le balayage en deux passes ne doit pas
aggraver ce chiffre en silence.
"""
from dataclasses import dataclass, field

from pathos import tuilage

# Diametre de la plus petite lesion que la premiere passe s'engage a croiser, en
# millimetres. C'est le seuil de la micrometastase : en dessous, on est dans les
# cellules tumorales isolees, qui classent pN0(i+) et n'ont pas de consequence
# therapeutique documentee.
DIAMETRE_GARANTI_MM = 0.2

# Seuil de reperage de la premiere passe. Deliberement bas : cette passe ne conclut
# rien, elle decide seulement ou regarder de pres. Un faux positif coute une seconde
# passe locale ; un faux negatif coute une lesion manquee.
SEUIL_REPERAGE = 0.15

# Rayon de la seconde passe autour d'une tuile reperee, en nombre de tuiles. Une lesion
# deborde presque toujours la tuile qui l'a signalee.
RAYON_EXAMEN = 2

# Bornes du facteur d'echantillonnage. En dessous de 2, la premiere passe ne fait rien
# gagner ; au-dela de 16, elle devient trop lacunaire meme pour une macrometastase.
FACTEUR_MIN, FACTEUR_MAX = 2, 16


@dataclass
class RapportBalayage:
    """Ce que le balayage a couvert, et ce qu'il a laisse de cote."""
    tuiles_reperage: int = 0
    tuiles_signalees: int = 0
    tuiles_examen: int = 0
    tuiles_exhaustif: int = 0
    facteur: int = 1
    pas_reperage: int = 0
    diametre_garanti_px: float = 0.0
    garantie: str = ''
    facteur_lecture: int = 1
    mpp_lecture: float = None
    alertes: list = field(default_factory=list)

    @property
    def economie(self):
        """Fraction des tuiles evitees par rapport a une analyse exhaustive."""
        if not self.tuiles_exhaustif:
            return 0.0
        faites = self.tuiles_reperage + self.tuiles_examen
        return max(0.0, 1.0 - faites / self.tuiles_exhaustif)

    def resume(self):
        return {
            'tuiles_reperage': self.tuiles_reperage,
            'tuiles_signalees': self.tuiles_signalees,
            'tuiles_examen': self.tuiles_examen,
            'tuiles_exhaustif': self.tuiles_exhaustif,
            'tuiles_inferees': self.tuiles_reperage + self.tuiles_examen,
            'facteur': self.facteur,
            'pas_reperage': self.pas_reperage,
            'diametre_garanti_px': round(self.diametre_garanti_px, 1),
            'economie': round(self.economie, 4),
            'garantie': self.garantie,
            'facteur_lecture': self.facteur_lecture,
            'mpp_lecture': self.mpp_lecture,
            'alertes': list(self.alertes),
        }


def facteur_admissible(microns_par_pixel, cote, diametre_mm=DIAMETRE_GARANTI_MM):
    """Plus grand facteur d'echantillonnage compatible avec la lesion garantie.

    Retourne (facteur, diametre garanti en pixels, phrase de garantie).

    Sans echelle physique connue, aucun engagement n'est possible : on reste au
    facteur minimal plutot que de promettre ce qu'on ne peut pas verifier.
    """
    if not microns_par_pixel:
        return (FACTEUR_MIN, 0.0,
                "Échelle physique inconnue : le pas de repérage ne peut pas être "
                "rattache à une taille de lésion. Facteur minimal appliqué.")

    diametre_px = (diametre_mm * 1000.0) / microns_par_pixel
    # pas <= D + cote garantit qu'une lesion de diametre D croise une tuile prelevee.
    facteur = int((diametre_px + cote) // cote)
    facteur = max(FACTEUR_MIN, min(facteur, FACTEUR_MAX))
    return (facteur, diametre_px,
            f"Toute lésion d'au moins {diametre_mm} mm ({diametre_px:.0f} px) croise "
            f"au moins une tuile de repérage.")


def _voisinage(tuiles_signalees, cote, largeur, hauteur, rayon=RAYON_EXAMEN):
    """Positions a examiner densement autour des tuiles signalees, sans doublon."""
    positions = set()
    for tuile in tuiles_signalees:
        for dy in range(-rayon, rayon + 1):
            for dx in range(-rayon, rayon + 1):
                x = tuile.x + dx * cote
                y = tuile.y + dy * cote
                if 0 <= x <= largeur - cote and 0 <= y <= hauteur - cote:
                    positions.add((x, y))
    return sorted(positions, key=lambda p: (p[1], p[0]))


def balayer(source, moteur, cote=96, seuil=SEUIL_REPERAGE, rayon=RAYON_EXAMEN,
            tta=False, incertitude=False, rappel=None, reference=None,
            diametre_mm=DIAMETRE_GARANTI_MM):
    """Analyse une lame en deux passes. Retourne (tuiles, predictions, rapport).

    Passe 1, reperage : echantillonnage regulier de toute la lame, sans TTA ni Monte
    Carlo — cette passe ne conclut rien, elle oriente. Lui faire payer cinq inferences
    par tuile serait du calcul jete.

    Passe 2, examen : couverture dense autour de chaque tuile signalee, avec les
    reglages demandes. Seules ces tuiles-la produisent un resultat rapporte.
    """
    rapport = RapportBalayage()

    # Le cote demande est celui du modele. Sur la lame, chaque tuile est lue plus grande
    # d'un facteur qui ramene son champ au grossissement d'entrainement (tuilage.lire).
    # Tout ce qui se mesure en pixels de lame, pas, voisinage, garantie, se calcule donc
    # sur le cote au niveau 0. `tuiler` applique le meme facteur de son cote : on lui
    # passe toujours des cotes et des pas en unite du modele.
    facteur_lect, _ = tuilage.facteur_lecture(source)
    cote_modele = cote
    cote = cote * facteur_lect
    rapport.facteur_lecture = facteur_lect
    rapport.mpp_lecture = (round(source.microns_par_pixel * facteur_lect, 4)
                           if source.microns_par_pixel else None)

    facteur, diametre_px, garantie = facteur_admissible(
        source.microns_par_pixel, cote, diametre_mm)
    rapport.facteur = facteur
    rapport.pas_reperage = facteur * cote
    rapport.diametre_garanti_px = diametre_px
    rapport.garantie = garantie

    # Une echelle refusee n'est pas une echelle absente : le fichier en declarait une,
    # et l'operateur doit savoir laquelle et pourquoi elle a ete ecartee. Sans ce
    # message, le repli sur le facteur minimal ressemblerait a une decision arbitraire.
    refus = getattr(source, 'echelle_refusee', None)
    if refus:
        rapport.alertes.append(
            f"{refus} Le pas de repérage retombe au facteur minimal et aucune "
            f"garantie de taille de lésion n'est donnée.")

    # Reference exhaustive, calculee sans inference : elle sert a chiffrer l'economie
    # et a ne pas la surestimer.
    _, rapport_exhaustif = tuilage.tuiler(source, cote=cote_modele, pas=cote_modele,
                                          controler_flou=False)
    rapport.tuiles_exhaustif = rapport_exhaustif.tuiles_retenues
    rapport.alertes.extend(rapport_exhaustif.alertes)

    # ---- Passe 1 : reperage
    grossieres, _ = tuilage.tuiler(source, cote=cote_modele, pas=facteur * cote_modele,
                                   controler_flou=False)
    rapport.tuiles_reperage = len(grossieres)
    if not grossieres:
        rapport.alertes.append("Aucune tuile de repérage : lame inexploitable.")
        return [], [], rapport

    from pathos import inference
    predictions_grossieres, _ = inference.analyser_lame(
        source, grossieres, moteur, reference=reference, tta=False, incertitude=False,
        rappel=(lambda f, t: rappel('reperage', f, t)) if rappel else None)

    signalees = [tuile for tuile, prediction in zip(grossieres, predictions_grossieres)
                 if prediction.probabilite >= seuil]
    rapport.tuiles_signalees = len(signalees)

    if not signalees:
        # Aucune zone suspecte. On rapporte les tuiles de reperage : elles constituent
        # la preuve que la lame a bien ete parcourue, pas un resultat vide.
        rapport.alertes.append(
            f"Aucune zone au-dessus de {seuil:.2f} lors du repérage. La seconde passe "
            "n'a pas eu lieu ; seul l'échantillonnage a été lu.")
        return grossieres, predictions_grossieres, rapport

    # ---- Passe 2 : examen dense du voisinage
    positions = _voisinage(signalees, cote, source.largeur, source.hauteur, rayon)
    masque, _ = tuilage.masque_tissu(source.vignette(2048))
    fx = masque.shape[1] / source.largeur
    fy = masque.shape[0] / source.hauteur

    fines = []
    for x, y in positions:
        fenetre = masque[int(y * fy):max(int(y * fy) + 1, int((y + cote) * fy)),
                         int(x * fx):max(int(x * fx) + 1, int((x + cote) * fx))]
        part = float(fenetre.mean()) if fenetre.size else 0.0
        if part >= tuilage.PART_TISSU_MIN:
            fines.append(tuilage.Tuile(x=x, y=y, cote=cote, part_tissu=part,
                                       facteur=facteur_lect))

    rapport.tuiles_examen = len(fines)
    if not fines:
        return grossieres, predictions_grossieres, rapport

    predictions_fines, _ = inference.analyser_lame(
        source, fines, moteur, reference=reference, tta=tta, incertitude=incertitude,
        rappel=(lambda f, t: rappel('examen', f, t)) if rappel else None)

    # Les tuiles de reperage non reprises dans la passe dense sont conservees : elles
    # documentent la couverture. Les doublons sont ecartes au profit de la mesure fine,
    # qui porte le TTA et l'incertitude.
    examinees = {(t.x, t.y) for t in fines}
    tuiles = list(fines)
    predictions = list(predictions_fines)
    for tuile, prediction in zip(grossieres, predictions_grossieres):
        if (tuile.x, tuile.y) not in examinees:
            tuiles.append(tuile)
            predictions.append(prediction)

    if diametre_px:
        # L'economie n'est pas une propriete du logiciel, c'est une consequence du taux
        # de signalement de la premiere passe : plus elle signale, plus la seconde
        # s'etend, jusqu'a couvrir la lame entiere. Annoncer le pourcentage sans son
        # moteur laisserait croire a un gain constant. Mesures du 26 aout 2026 sur des
        # lames de scanner reelles : 69 % sur une region, 12 % et 6 % sur deux lames
        # entieres ou le modele signalait plus de la moitie des tuiles de reperage.
        part_signalee = (rapport.tuiles_signalees / rapport.tuiles_reperage
                         if rapport.tuiles_reperage else 0.0)
        rapport.alertes.append(
            f"Balayage en deux passes : {rapport.economie:.0%} des tuiles évitées, "
            f"parce que {part_signalee:.0%} des tuiles de repérage ont été signalées. "
            f"Cette proportion dépend de la lame : elle n'est pas garantie. "
            f"{garantie} En revanche, une cellule tumorale isolee (< {diametre_mm} mm) "
            "peut n'avoir été vue par aucune tuile de repérage. Pour cette question "
            "précise, demander une analyse exhaustive.")

    return tuiles, predictions, rapport
