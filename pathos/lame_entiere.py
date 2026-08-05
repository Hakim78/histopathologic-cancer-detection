"""
Verdict a l'echelle de la LAME, par apprentissage a instances multiples.

Pourquoi ce module existe
-------------------------
Jusqu'ici le verdict de lame etait deduit d'un seuil de 0,5 applique tuile par tuile,
puis d'un regroupement des voisines positives. C'est une heuristique : elle suppose
qu'une lame est positive des qu'une tuile depasse le seuil, ce qui revient a decider
d'une lame entiere sur son pixel le plus suspect.

Le modele entraine, lui, apprend a PONDERER les tuiles. Une lame de ganglion contient
des milliers de tuiles dont au plus quelques-unes portent la metastase ; l'attention
apprend a les trouver sans qu'on lui ait jamais dit ou elles etaient. Seule l'etiquette
de la lame a servi a l'entrainement.

Architecture : ABMIL a attention porte (Ilse et al., ICML 2018) sur des representations
UNI gelees de dimension 1024. Chiffres verifies : AUC test 0,9954 +/- 0,0039 sur cinq
plis, 129 lames de test sur 130 — la lame `test_049` est un doublon signale par les
organisateurs de CAMELYON16 eux-memes, et absente du jeu de representations.

La dependance a UNI, dite franchement
-------------------------------------
Le verdict exige des representations UNI. UNI est un modele sous licence, non
redistribuable, absent d'une installation par defaut. Quand il manque, ce module ne
devine pas et ne se rabat pas silencieusement sur l'heuristique : il dit ce qui manque
et ce qu'il faut faire. Un outil qui degrade sa methode sans le signaler donne un
resultat qu'on croit etre l'autre.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHEMINS_POIDS = (
    'evaluation_pro/wsi_step2_cv/abmil_uni_fold0.pt',
    'kaggle_v2/evaluation_pro/wsi_step2_cv/abmil_uni_fold0.pt',
)

DIMENSION_UNI = 1024
DIMENSION_CACHEE = 256

# Depot des representations UNI. Sous licence CC-BY-NC-SA 4.0 : usage non commercial.
DEPOT_UNI = 'MahmoodLab/UNI'

# Au-dela de ce nombre de tuiles, le sac est echantillonne. L'attention etant une
# moyenne ponderee, un sous-echantillon aleatoire reste un estimateur non biaise, mais
# il augmente la variance : le fait doit apparaitre dans le resultat.
TUILES_MAX_SAC = 20_000


class RepresentationsIndisponibles(RuntimeError):
    """Les representations UNI ne peuvent pas etre produites sur cette machine."""


class AttentionPortee(nn.Module):
    """Attention a porte : une branche decrit, l'autre filtre.

    La branche Tanh encode ce que la tuile contient, la branche Sigmoid decide de son
    poids. Le produit des deux laisse le reseau annuler une tuile bien decrite mais
    hors sujet, ce qu'une attention simple ne sait pas faire.
    """

    def __init__(self, dimension_entree, dimension_cachee, dropout=0.25):
        super().__init__()
        self.attention_V = nn.Sequential(
            nn.Linear(dimension_entree, dimension_cachee), nn.Tanh())
        self.attention_U = nn.Sequential(
            nn.Linear(dimension_entree, dimension_cachee), nn.Sigmoid())
        self.attention_w = nn.Linear(dimension_cachee, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, entree):
        porte = self.dropout(self.attention_V(entree) * self.attention_U(entree))
        return F.softmax(self.attention_w(porte), dim=0), porte


class ABMIL(nn.Module):
    """Le sac de tuiles produit un logit unique, et un poids par tuile.

    Les noms de couches reproduisent exactement ceux du script d'entrainement : le
    `state_dict` publie ne se chargerait pas autrement.
    """

    def __init__(self, dimension_entree=DIMENSION_UNI, dimension_cachee=DIMENSION_CACHEE,
                 classes=1, dropout=0.25):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(dimension_entree, dimension_cachee), nn.ReLU(), nn.Dropout(dropout))
        self.attention = AttentionPortee(dimension_cachee, dimension_cachee // 2, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(dimension_cachee, dimension_cachee // 2), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dimension_cachee // 2, classes))

    def forward(self, sac, retourner_attention=False):
        represente = self.feature_extractor(sac)
        attention, _ = self.attention(represente)
        logits = self.classifier(torch.sum(attention * represente, dim=0))
        if retourner_attention:
            return logits, attention
        return logits


def _trouver_poids(chemin=None):
    if chemin:
        return os.path.abspath(chemin)
    for relatif in CHEMINS_POIDS:
        candidat = os.path.join(RACINE, relatif)
        if os.path.exists(candidat):
            return candidat
    raise FileNotFoundError(
        "Aucun checkpoint ABMIL trouve parmi : " + ', '.join(CHEMINS_POIDS))


class VerdictLame:
    """Charge le reseau ABMIL entraine et produit un verdict a partir d'un sac."""

    def __init__(self, chemin=None, appareil='cpu'):
        self.chemin = _trouver_poids(chemin)
        self.appareil = appareil
        enveloppe = torch.load(self.chemin, map_location=appareil, weights_only=False)

        configuration = enveloppe.get('config', {})
        self.reseau = ABMIL(
            configuration.get('embed_dim', DIMENSION_UNI),
            configuration.get('hidden_dim', DIMENSION_CACHEE),
            configuration.get('n_classes', 1),
            configuration.get('dropout', 0.25),
        ).to(appareil)
        self.reseau.load_state_dict(enveloppe['state_dict'])
        self.reseau.eval()

        # Les performances publiees voyagent AVEC le modele. Un verdict affiche sans
        # la performance du modele qui l'a produit n'est pas interpretable.
        self.performances = {
            'auc_validation_croisee': enveloppe.get('cv_test_auc_mean'),
            'ecart_type': enveloppe.get('cv_test_auc_std'),
            'auc_pli_0': enveloppe.get('fold0_test_auc'),
            'graine': enveloppe.get('seed'),
            'lames_test': 129,
            'lames_entrainement': 270,
            'jeu': 'CAMELYON16',
            'note': ("La lame test_049 est un doublon signale par les organisateurs "
                     "de CAMELYON16 et absente du jeu de representations."),
        }
        self.parametres = sum(p.numel() for p in self.reseau.parameters())

    @torch.no_grad()
    def predire(self, representations, graine=42):
        """Retourne le verdict de lame et le poids d'attention de chaque tuile.

        `representations` : tableau (nombre de tuiles, 1024) de representations UNI.
        """
        representations = np.asarray(representations, dtype=np.float32)
        if representations.ndim != 2 or representations.shape[1] != DIMENSION_UNI:
            raise ValueError(
                f"Sac de forme {representations.shape} : attendu (N, {DIMENSION_UNI}).")
        if len(representations) == 0:
            raise ValueError("Sac vide : aucune tuile porteuse de tissu.")

        indices = np.arange(len(representations))
        echantillonne = len(representations) > TUILES_MAX_SAC
        if echantillonne:
            generateur = np.random.default_rng(graine)
            indices = np.sort(generateur.choice(len(representations),
                                                TUILES_MAX_SAC, replace=False))
            representations = representations[indices]

        sac = torch.from_numpy(representations).to(self.appareil)
        logits, attention = self.reseau(sac, retourner_attention=True)
        probabilite = float(torch.sigmoid(logits).squeeze().item())
        poids = attention.squeeze(-1).cpu().numpy()

        return {
            'probabilite': probabilite,
            'positive': probabilite >= 0.5,
            'tuiles': int(len(representations)),
            'indices': indices.tolist() if echantillonne else None,
            'attention': poids.tolist(),
            'attention_max': float(poids.max()),
            'echantillonne': echantillonne,
            'methode': 'ABMIL a attention portee sur representations UNI gelees',
            'performances': self.performances,
        }

    def tuiles_decisives(self, resultat, nombre=10):
        """Les tuiles qui ont porte la decision, de la plus lourde a la moins lourde.

        C'est la seule justification verifiable d'un verdict de lame : sans elle, le
        pathologiste doit croire un nombre.
        """
        poids = np.asarray(resultat['attention'])
        ordre = np.argsort(poids)[::-1][:nombre]
        indices = resultat['indices']
        return [{'rang': rang + 1,
                 'tuile': int(indices[position]) if indices else int(position),
                 'poids': float(poids[position])}
                for rang, position in enumerate(ordre)]


def charger_representations(chemin):
    """Lit un fichier de representations UNI depose a cote de la lame.

    Formats acceptes : `.npy` (tableau brut) et `.npz` (cle `features` ou `embeddings`).
    Ce chemin existe pour les laboratoires qui calculent les representations en amont,
    sur une machine equipee, et n'ont pas a refaire le calcul a chaque consultation.
    """
    if chemin.lower().endswith('.npz'):
        archive = np.load(chemin)
        for cle in ('features', 'embeddings', 'representations'):
            if cle in archive.files:
                return archive[cle]
        raise ValueError(
            f"{os.path.basename(chemin)} ne contient aucune des cles attendues "
            f"(features, embeddings, representations). Trouve : {archive.files}")
    return np.load(chemin)


def chemin_representations(chemin_lame):
    """Emplacement conventionnel des representations d'une lame, s'il existe."""
    base = os.path.splitext(chemin_lame)[0]
    for suffixe in ('_uni.npy', '_uni.npz', '.uni.npy', '.uni.npz'):
        candidat = base + suffixe
        if os.path.exists(candidat):
            return candidat
    return None


class ExtracteurUNI:
    """Calcule les representations UNI a la demande. Exige le modele en local.

    Volontairement charge en differe : importer ce module ne doit pas declencher le
    telechargement d'un modele de 1,1 Go.
    """

    def __init__(self, appareil='cpu'):
        self.appareil = appareil
        self._reseau = None

    def disponible(self):
        try:
            self._charger()
            return True
        except Exception:
            return False

    def _charger(self):
        if self._reseau is not None:
            return self._reseau
        try:
            import timm
        except ImportError as erreur:
            raise RepresentationsIndisponibles(
                "timm est absent. Installer avec : pip install timm") from erreur
        try:
            reseau = timm.create_model(
                f'hf_hub:{DEPOT_UNI}', pretrained=True, init_values=1e-5, dynamic_img_size=True)
        except Exception as erreur:
            raise RepresentationsIndisponibles(
                f"UNI ({DEPOT_UNI}) n'a pas pu etre charge : {erreur}\n"
                "UNI est sous licence : il faut accepter les conditions sur la page du "
                "depot, puis renseigner un jeton HuggingFace dans la variable "
                "d'environnement HF_TOKEN. Sans lui, le verdict de lame par ABMIL est "
                "indisponible et le logiciel s'en tient au regroupement de regions."
            ) from erreur
        reseau.eval().to(self.appareil)
        self._reseau = reseau
        return reseau

    @torch.no_grad()
    def representer(self, images, lot=32):
        """Images RGB uint8 de 224x224 vers representations (N, 1024)."""
        from pathos.inference import ECART_TYPE_IMAGENET, MOYENNE_IMAGENET

        reseau = self._charger()
        sorties = []
        for debut in range(0, len(images), lot):
            morceau = np.stack(images[debut:debut + lot]).astype(np.float32) / 255.0
            morceau = (morceau - MOYENNE_IMAGENET) / ECART_TYPE_IMAGENET
            tenseur = torch.from_numpy(morceau.transpose(0, 3, 1, 2)).to(self.appareil)
            sorties.append(reseau(tenseur).cpu().numpy())
        return np.concatenate(sorties)


def resume_indisponible(raison):
    """Reponse normalisee quand le verdict ABMIL ne peut pas etre produit."""
    return {
        'disponible': False,
        'raison': raison,
        'repli': ("Le verdict affiche provient du regroupement des tuiles positives, "
                  "pas du modele a instances multiples. Les deux methodes ne sont pas "
                  "equivalentes et ne doivent pas etre comparees."),
    }
