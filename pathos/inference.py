"""
Adaptateur d'inference : local ou distant, meme interface.

Repond a l'engagement 4 de la section 3.3.1 du memoire : l'architecture doit
« s'interfacer indifferemment avec l'une ou l'autre [infrastructure], selon les capacites
de l'etablissement partenaire, plutot que d'imposer un modele unique susceptible
d'exclure les laboratoires les moins equipes ».

Le back-end local est celui qui doit fonctionner pour une demonstration : aucune donnee
ne quitte la machine, donc pas d'hebergement pour le compte d'un tiers, donc pas
d'obligation HDS au titre de l'article L.1111-8 du code de la sante publique.

Explicabilite
-------------
Le TTA et le Monte Carlo Dropout ne sont pas des raffinements optionnels. La section
3.3.1 les qualifie de « composante structurante », au titre de la supervision humaine
exigee par le reglement europeen et de l'explicabilite exigee par l'article L.4001-3
du code de la sante publique.
"""
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch

MOYENNE_IMAGENET = np.array([0.485, 0.456, 0.406], dtype=np.float32)
ECART_TYPE_IMAGENET = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Nombre de passes stochastiques du Monte Carlo Dropout. Identique au protocole evalue
# dans le memoire : toute autre valeur mesurerait une incertitude non comparable aux
# chiffres publies.
PASSES_MC = 30

# 90e percentile de l'ecart-type mesure sur le test verrouille. Correspond au tri decrit
# dans le memoire : relire les 10 % de patches les plus incertains capte 20,2 % des
# erreurs, avec un enrichissement d'un facteur 2,02.
#
# Reserve : cette valeur provient du run sur 2 000 patches, le seul ou le percentile ait
# ete conserve. Le run a 20 000 n'a sauvegarde que les statistiques derivees. La valeur
# est du bon ordre mais n'est pas certifiee au millieme.
SEUIL_INCERTITUDE = 0.017

# En dessous de cette confiance, le cas est signale quelle que soit son incertitude.
SEUIL_CONFIANCE = 0.85

# Bande de probabilite dans laquelle le Monte Carlo Dropout est calcule. Hors de cette
# bande, le modele est confiant et son ecart-type est negligeable : mesure sur ce modele,
# 0,0084 sous 0,1 et 0,0091 au-dela de 0,9, contre 0,0165 a 0,0202 au centre. Restreindre
# le calcul divise le cout par plusieurs sans perdre le signal utile, puisque les erreurs
# se concentrent precisement dans la bande centrale.
# Mettre a None pour mesurer toutes les tuiles, au prix du temps.
BANDE_INCERTITUDE = (0.05, 0.95)


@dataclass
class Prediction:
    """Resultat d'une inference sur une tuile, avec ce qui permet de le contester."""
    probabilite: float
    incertitude: float = 0.0
    incertitude_mesuree: bool = True
    stabilite_tta: float = 0.0
    a_relire: bool = False
    motif_relecture: str = ''
    normalisation_appliquee: bool = True
    duree_ms: float = 0.0

    @property
    def confiance(self):
        return max(self.probabilite, 1.0 - self.probabilite)

    def resume(self):
        return {
            'probabilite': round(self.probabilite, 6),
            'incertitude': round(self.incertitude, 6),
            'incertitude_mesuree': self.incertitude_mesuree,
            'stabilite_tta': round(self.stabilite_tta, 6),
            'confiance': round(self.confiance, 6),
            'a_relire': self.a_relire,
            'motif_relecture': self.motif_relecture,
            'normalisation_appliquee': self.normalisation_appliquee,
            'duree_ms': round(self.duree_ms, 2),
        }


@dataclass
class RapportInference:
    tuiles: int = 0
    duree_totale_s: float = 0.0
    a_relire: int = 0
    incertitude_mesuree: int = 0
    non_normalisees: int = 0
    parametres: dict = field(default_factory=dict)

    def resume(self):
        return {
            'tuiles': self.tuiles,
            'duree_totale_s': round(self.duree_totale_s, 2),
            'ms_par_tuile': (round(1000 * self.duree_totale_s / self.tuiles, 1)
                             if self.tuiles else 0.0),
            'a_relire': self.a_relire,
            'incertitude_mesuree': self.incertitude_mesuree,
            'non_normalisees': self.non_normalisees,
            'parametres': dict(self.parametres),
        }


def _en_tenseur(images):
    """Empile des images RGB uint8 en un lot normalise ImageNet, forme (N, 3, H, W)."""
    lot = np.stack(images).astype(np.float32) / 255.0
    lot = (lot - MOYENNE_IMAGENET) / ECART_TYPE_IMAGENET
    return torch.from_numpy(lot.transpose(0, 3, 1, 2))


def _vues_tta(tenseur):
    """Les cinq vues du protocole TTA : originale, deux miroirs, deux rotations.

    Identiques a celles d'`evaluate.py`. Un jeu de vues different produirait un gain
    different de celui publie (DeLong z = 6,62, p = 3,5e-11), qui ne serait plus
    comparable.
    """
    return (tenseur,
            torch.flip(tenseur, dims=[3]),
            torch.flip(tenseur, dims=[2]),
            torch.rot90(tenseur, 1, dims=[2, 3]),
            torch.rot90(tenseur, 3, dims=[2, 3]))


class MoteurLocal:
    """Inference sur la machine. Aucune donnee ne sort.

    Cout mesure sur ce poste (8 coeurs logiques, ConvNeXt-Tiny, tuiles 96 px) :
    27,8 ms par tuile et par passe avant a 8 threads, contre 33,5 a 4 threads — le
    reglage par defaut de torch n'utilise que la moitie des coeurs.

    Une analyse complete demande 35 passes par tuile : 5 pour le TTA, 30 pour le Monte
    Carlo Dropout. C'est le Monte Carlo qui domine, et son nombre de passes n'est pas
    negociable : le reduire produirait une incertitude non comparable aux chiffres
    publies dans le memoire. La seule voie est donc de ne le calculer que la ou il
    apporte quelque chose — voir `BANDE_INCERTITUDE`.
    """

    distant = False

    def __init__(self, modele, appareil='cpu', lot=32, threads=None):
        self.modele = modele
        self.appareil = appareil
        self.lot = lot
        if appareil == 'cpu':
            torch.set_num_threads(threads or os.cpu_count() or 4)

    @torch.no_grad()
    def _probabilites(self, tenseur, tta):
        tenseur = tenseur.to(self.appareil)
        if not tta:
            logits = self.modele(tenseur).squeeze(1)
            return torch.sigmoid(logits).cpu().numpy(), None
        par_vue = [torch.sigmoid(self.modele(vue).squeeze(1)).cpu().numpy()
                   for vue in _vues_tta(tenseur)]
        empile = np.stack(par_vue)
        return empile.mean(axis=0), empile.std(axis=0)

    @torch.no_grad()
    def _incertitude(self, tenseur, passes):
        """Ecart-type des probabilites sur `passes` passes stochastiques.

        On reactive les seules couches Dropout, puis on restaure le mode deterministe :
        laisser le modele en mode entrainement fausserait toute inference ulterieure.
        """
        from pathos.modele import activer_dropout_seul
        activer_dropout_seul(self.modele)
        tenseur = tenseur.to(self.appareil)
        try:
            tirages = np.stack([
                torch.sigmoid(self.modele(tenseur).squeeze(1)).cpu().numpy()
                for _ in range(passes)
            ])
        finally:
            self.modele.eval()
        return tirages.std(axis=0)

    def predire(self, images, tta=True, incertitude=True, passes=PASSES_MC,
                bande=BANDE_INCERTITUDE):
        """Infere sur une liste d'images RGB uint8. Retourne une liste de Prediction.

        Le Monte Carlo Dropout n'est calcule que sur les tuiles dont la probabilite
        tombe dans `bande`. Justification mesuree sur ce modele : l'ecart-type moyen
        vaut 0,0084 sous 0,1 et 0,0091 au-dela de 0,9, contre 0,0165 a 0,0202 dans la
        bande centrale. Les extremes confiants ne portent donc aucune incertitude
        exploitable, et ils representaient l'essentiel du cout — 30 passes chacun.

        Les tuiles hors bande sont marquees `incertitude_mesuree = False` plutot que de
        recevoir une valeur inventee : un zero par defaut se serait mele aux mesures
        reelles dans toute statistique ulterieure.
        """
        resultats = []
        for debut in range(0, len(images), self.lot):
            morceau = images[debut:debut + self.lot]
            tenseur = _en_tenseur(morceau)

            t0 = time.perf_counter()
            probabilites, stabilite = self._probabilites(tenseur, tta)

            ecarts = np.zeros(len(morceau))
            mesuree = np.zeros(len(morceau), bool)
            if incertitude:
                if bande is None:
                    ecarts = self._incertitude(tenseur, passes)
                    mesuree[:] = True
                else:
                    dans_bande = np.flatnonzero(
                        (probabilites > bande[0]) & (probabilites < bande[1]))
                    if dans_bande.size:
                        indices = torch.from_numpy(dans_bande)
                        ecarts[dans_bande] = self._incertitude(
                            tenseur.index_select(0, indices), passes)
                        mesuree[dans_bande] = True
            duree_ms = 1000 * (time.perf_counter() - t0) / max(1, len(morceau))

            for indice in range(len(morceau)):
                prediction = Prediction(
                    probabilite=float(probabilites[indice]),
                    incertitude=float(ecarts[indice]),
                    incertitude_mesuree=bool(mesuree[indice]),
                    stabilite_tta=float(stabilite[indice]) if stabilite is not None else 0.0,
                    duree_ms=duree_ms,
                )
                _marquer_relecture(prediction)
                resultats.append(prediction)
        return resultats


def _marquer_relecture(prediction):
    """Applique la regle de tri, et dit POURQUOI un cas est signale.

    Un signalement sans motif est inutilisable : le praticien ne sait pas ce qu'il doit
    regarder. Les deux criteres sont distincts et cumulables.
    """
    motifs = []
    if prediction.incertitude_mesuree and prediction.incertitude > SEUIL_INCERTITUDE:
        motifs.append(f"incertitude {prediction.incertitude:.4f} "
                      f"au-dela du 90e percentile ({SEUIL_INCERTITUDE})")
    if prediction.confiance < SEUIL_CONFIANCE:
        motifs.append(f"confiance {prediction.confiance:.1%} "
                      f"sous le seuil de {SEUIL_CONFIANCE:.0%}")
    prediction.a_relire = bool(motifs)
    prediction.motif_relecture = ' ; '.join(motifs)
    return prediction


def analyser_lame(source, tuiles, moteur, reference=None,
                  tta=True, incertitude=True, lot_images=64, rappel=None):
    """Chaine complete sur une lame : extraction, normalisation, inference.

    `reference` est le couple (he, max_c) estime UNE FOIS pour cette lame. S'il est
    absent, aucune normalisation n'est appliquee et chaque prediction le signale — un
    resultat non normalise reste exploitable, mais l'operateur doit le savoir.

    `rappel(traitees, total)` est appele apres chaque lot. Une analyse de plusieurs
    minutes sans aucun signe de vie se lit comme un blocage : l'operateur relance, et
    deux analyses concurrentes partent sur la meme lame.

    Retourne (liste de Prediction, RapportInference).
    """
    from pathos import coloration

    rapport = RapportInference(parametres={
        'tta': tta, 'incertitude': incertitude,
        'passes_mc': PASSES_MC if incertitude else 0,
        'bande_incertitude': list(BANDE_INCERTITUDE) if BANDE_INCERTITUDE else None,
        'normalisation': 'macenko' if reference else 'aucune',
        'seuil_incertitude': SEUIL_INCERTITUDE,
        'seuil_confiance': SEUIL_CONFIANCE,
        'moteur': type(moteur).__name__,
    })

    predictions = []
    depart = time.perf_counter()

    for debut in range(0, len(tuiles), lot_images):
        images, normalisees = [], []
        for tuile in tuiles[debut:debut + lot_images]:
            image = source.region(tuile.x, tuile.y, tuile.cote, tuile.cote)
            if reference is not None:
                he, max_c = reference
                image, applique = coloration.normaliser(image, he, max_c)
            else:
                applique = False
            images.append(image)
            normalisees.append(applique)

        for prediction, applique in zip(moteur.predire(images, tta, incertitude),
                                        normalisees):
            prediction.normalisation_appliquee = applique
            if not applique:
                rapport.non_normalisees += 1
            if prediction.a_relire:
                rapport.a_relire += 1
            if prediction.incertitude_mesuree:
                rapport.incertitude_mesuree += 1
            predictions.append(prediction)

        if rappel is not None:
            rappel(len(predictions), len(tuiles))

    rapport.tuiles = len(predictions)
    rapport.duree_totale_s = time.perf_counter() - depart
    return predictions, rapport
