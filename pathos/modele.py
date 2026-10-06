"""
Construction du modele et chargement des poids v2.

Repond a l'engagement 5 de la section 3.3.1 du memoire : ConvNeXt-Tiny et la tete
residuelle sont CONSERVES tels quels. Leur legerete n'est pas une preference technique,
c'est une condition d'adoption dans un paysage ou une part significative des laboratoires
ne dispose d'aucune capacite de calcul dediee.

Ce module ne redefinit pas l'architecture : il reutilise `model.py` a la racine du depot,
qui est le fichier ayant servi a l'entrainement. Toute divergence entre les deux
introduirait un ecart silencieux entre les poids et le graphe qui les accueille.
"""
import os
import sys

import torch

_RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _RACINE not in sys.path:
    sys.path.insert(0, _RACINE)

from model import CancerClassifier                                  # noqa: E402

# Comptes de reference, verifies sur le checkpoint v2.
# Le memoire annonce 460 801 pour la tete : c'est le nombre de parametres ENTRAINABLES.
# L'ecart de 1 026 avec le total ci-dessous vient des tampons de BatchNorm1d
# (running_mean, running_var, num_batches_tracked), qui sont des etats, pas des poids.
PARAMS_BACKBONE = 27_820_128
PARAMS_TETE_ENTRAINABLES = 460_801
TENSEURS_ATTENDUS = 198

CHEMINS_POIDS = (
    'kaggle_v2/evaluation_pro/results/final_model.pth',
    'kaggle_v2/results/final_model.pth',
    'best_model.pth',
)


class PoidsIntrouvables(FileNotFoundError):
    """Aucun checkpoint v2 n'a ete trouve aux emplacements connus."""


def trouver_poids(racine=_RACINE):
    """Retourne le premier checkpoint v2 present, ou leve PoidsIntrouvables."""
    for relatif in CHEMINS_POIDS:
        chemin = os.path.join(racine, relatif)
        if os.path.exists(chemin):
            return chemin
    raise PoidsIntrouvables(
        "Aucun checkpoint trouve parmi : " + ', '.join(CHEMINS_POIDS)
    )


def _extraire_state_dict(objet):
    """Accepte les deux formats produits par le projet.

    Certains checkpoints sont un state_dict nu, d'autres l'encapsulent avec l'epoque et
    les metriques. On accepte les deux plutot que de supposer l'un des deux.
    """
    if isinstance(objet, dict) and 'state_dict' in objet:
        return objet['state_dict'], {k: v for k, v in objet.items() if k != 'state_dict'}
    if isinstance(objet, dict) and 'model_state_dict' in objet:
        return objet['model_state_dict'], {k: v for k, v in objet.items()
                                           if k != 'model_state_dict'}
    return objet, {}


def charger(chemin=None, appareil='cpu', dropout=0.3, verifier=True):
    """Construit le modele et y charge les poids v2.

    Le backbone est cree SANS poids ImageNet : ils seraient integralement ecrases par le
    checkpoint, et leur telechargement ferait echouer un demarrage hors ligne : ce que la
    demonstration devant jury ne peut pas se permettre.

    Retourne (modele en mode eval, informations).
    """
    chemin = chemin or trouver_poids()
    brut = torch.load(chemin, map_location='cpu', weights_only=True)
    state_dict, metadonnees = _extraire_state_dict(brut)

    modele = CancerClassifier(pretrained=False, dropout=dropout)
    manquantes, inattendues = modele.load_state_dict(state_dict, strict=False)

    if manquantes or inattendues:
        raise RuntimeError(
            f"Le checkpoint ne correspond pas a l'architecture. "
            f"Cles manquantes : {list(manquantes)[:5]}. "
            f"Cles inattendues : {list(inattendues)[:5]}."
        )

    modele.to(appareil).eval()

    infos = {
        'chemin': chemin,
        'tenseurs': len(state_dict),
        'parametres_total': sum(p.numel() for p in modele.parameters()),
        'parametres_backbone': sum(p.numel() for p in modele.backbone.parameters()),
        'parametres_tete': sum(p.numel() for p in modele.head.parameters()),
        'appareil': str(appareil),
        'metadonnees': metadonnees,
    }

    if verifier:
        infos['coherence'] = _verifier(infos)

    return modele, infos


def _verifier(infos):
    """Confronte les comptes obtenus aux valeurs de reference du memoire.

    On n'echoue pas sur un ecart : on le RAPPORTE. Un checkpoint different peut etre
    legitime (autre run, autre variante), mais il ne doit jamais passer inapercu.
    """
    ecarts = []
    if infos['tenseurs'] != TENSEURS_ATTENDUS:
        ecarts.append(f"{infos['tenseurs']} tenseurs au lieu de {TENSEURS_ATTENDUS}")
    if infos['parametres_backbone'] != PARAMS_BACKBONE:
        ecarts.append(f"backbone {infos['parametres_backbone']:,} "
                      f"au lieu de {PARAMS_BACKBONE:,}")
    if infos['parametres_tete'] != PARAMS_TETE_ENTRAINABLES:
        ecarts.append(f"tete {infos['parametres_tete']:,} "
                      f"au lieu de {PARAMS_TETE_ENTRAINABLES:,}")
    return {'conforme': not ecarts, 'ecarts': ecarts}


def activer_dropout_seul(modele):
    """Bascule en mode inference PUIS reactive les seules couches Dropout.

    Sans cette precaution, les normalisations (BatchNorm, LayerNorm) recalculeraient
    leurs statistiques sur le lot courant, et la variabilite observee viendrait de la
    normalisation plutot que de l'echantillonnage du dropout. L'incertitude mesuree ne
    voudrait alors rien dire.
    """
    modele.eval()
    for couche in modele.modules():
        if isinstance(couche, torch.nn.Dropout):
            couche.train()
    return modele
