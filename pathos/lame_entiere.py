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
H-optimus-0 gelees (Bioptimus, licence Apache 2.0, 1 536 dimensions), patches de 112 µm
lus a 224 px. Chiffres verifies (metrics_cv.json du depot hakim78/pathos-abmil-hoptimus0-112um) :
AUC test 0,9893 +/- 0,0051 sur cinq plis, 129 lames de test sur 130 (`test_049`, doublon
signale par les organisateurs de CAMELYON16, est exclue).

Pourquoi H-optimus-0 et non UNI
-------------------------------
UNI donnait 0,9954 +/- 0,0039 sur le meme protocole, mais sa licence (CC-BY-NC-SA 4.0)
interdit tout usage commercial : le produit ne peut pas en dependre. H-optimus-0 est
sous Apache 2.0. L'ecart, environ 0,6 point d'AUC, est mesure et assume ; il ne faut pas
ecrire que les deux sont equivalents.

Reproduction exacte de l'extraction de reference
------------------------------------------------
`ExtracteurHOptimus0` refait pas a pas `extract_hoptimus0_camelyon16_112um.py`, le script
qui a produit les representations d'entrainement : meme grille de tissu (Otsu sur la
saturation d'une vignette a 4 px par patch, couverture >= 50 %), meme niveau pyramidal,
meme redimensionnement bilineaire, memes moyennes et ecarts-types. La configuration est
hachee de la meme facon : une empreinte differente de `EMPREINTE_REFERENCE` signifie que
le reseau ABMIL recevrait des representations qu'il n'a jamais vues, et le verdict est
alors refuse. Le module n'importe rien d'autre de `pathos`, pour pouvoir etre verifie
seul sur une machine equipee d'un GPU.
"""
import hashlib
import sys
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Encodeur et configuration d'extraction : copies conformes du script de reference.
DEPOT_ENCODEUR = 'bioptimus/H-optimus-0'
DIMENSION_ENCODEUR = 1536
COTE_UM = 112.0
COTE_ENTREE = 224
MOYENNE = (0.707223, 0.578729, 0.703617)             # fiche modele Bioptimus
ECART_TYPE = (0.211883, 0.230117, 0.177517)
COUVERTURE_MIN = 0.5
SATURATION_MIN = 20
CONFIG_EXTRACTION = {'modele': DEPOT_ENCODEUR, 'patch_um': COTE_UM, 'entree_px': COTE_ENTREE,
                     'couverture_min': COUVERTURE_MIN, 'saturation_min': SATURATION_MIN,
                     'moyenne': MOYENNE, 'ecart_type': ECART_TYPE, 'redimensionnement': 'bilineaire',
                     'tissu': 'otsu saturation, vignette 4 px par patch'}
EMPREINTE_CONFIG = hashlib.sha256(json.dumps(CONFIG_EXTRACTION, sort_keys=True).encode()).hexdigest()[:12]
# Empreinte des representations sur lesquelles l'ABMIL a ete entraine (Kaggle, 6 oct. 2026).
EMPREINTE_REFERENCE = '03b29762f660'

# Reseau ABMIL du pli 0, entraine sur ces representations.
DEPOT_ABMIL = 'hakim78/pathos-abmil-hoptimus0-112um'
FICHIER_ABMIL = 'abmil_hoptimus0-112um.pt'
CHEMINS_POIDS = (
    f'modeles/{FICHIER_ABMIL}',
    f'evaluation_pro/wsi_hoptimus0/{FICHIER_ABMIL}',
)

DIMENSION_CACHEE = 256
NOMBRE_PLIS = 5
# Mesures de l'ensemble des 5 plis (14 oct. 2026). CAMELYON16 : 129 lames de test, une seule evaluation,
# donc sans ecart-type. SLN-Breast (TCIA, MSK, 130 lames, 36 positives, sans reentrainement) : IC bootstrap
# par lame, trop etroit puisque 130 lames viennent de 78 patients.
AUC_ENSEMBLE_CAMELYON16 = 0.9949
AUC_ENSEMBLE_SLN = {'auc': 0.9566, 'ic95': [0.9019, 0.9964], 'lames': 130, 'positives': 36,
                    'jeu': 'SLN-Breast (TCIA)'}

# Au-dela de ce nombre de tuiles, le sac est echantillonne. L'attention etant une
# moyenne ponderee, un sous-echantillon aleatoire reste un estimateur non biaise, mais
# il augmente la variance : le fait doit apparaitre dans le resultat.
TUILES_MAX_SAC = 20_000

SUFFIXES = ('_hoptimus0.pt', '_hoptimus0.npy', '_hoptimus0.npz', '.hoptimus0.pt')


class RepresentationsIndisponibles(RuntimeError):
    """Les representations H-optimus-0 ne peuvent pas etre produites sur cette machine."""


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

    def __init__(self, dimension_entree=DIMENSION_ENCODEUR, dimension_cachee=DIMENSION_CACHEE,
                 classes=1, dropout=0.25, tete_tuiles=False):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(dimension_entree, dimension_cachee), nn.ReLU(), nn.Dropout(dropout))
        self.attention = AttentionPortee(dimension_cachee, dimension_cachee // 2, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(dimension_cachee, dimension_cachee // 2), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dimension_cachee // 2, classes))
        # Tete par tuile (reseaux multicentres, 15 oct. 2026) : une probabilite de tumeur pour CHAQUE tuile,
        # apprise sur les contours annotes de CAMELYON16 et 17. L'attention dit ou le reseau a regarde ; cette
        # tete dit ce qu'il y a vu, et permet de classer tous les foyers suspects, pas seulement le premier.
        self.instance_classifier = nn.Linear(dimension_cachee, 1) if tete_tuiles else None

    def forward(self, sac, retourner_attention=False, retourner_tuiles=False):
        represente = self.feature_extractor(sac)
        attention, _ = self.attention(represente)
        logits = self.classifier(torch.sum(attention * represente, dim=0))
        if retourner_tuiles:
            tuiles = (self.instance_classifier(represente).squeeze(-1)
                      if self.instance_classifier is not None else None)
            return logits, attention, tuiles
        if retourner_attention:
            return logits, attention
        return logits


def trouver_poids(chemin=None, telecharger=True):
    """Chemin du checkpoint ABMIL : explicite, dans le projet, sinon cache Hugging Face."""
    if chemin:
        return os.path.abspath(chemin)
    for relatif in CHEMINS_POIDS:
        candidat = os.path.join(RACINE, relatif)
        if os.path.exists(candidat):
            return candidat
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(DEPOT_ABMIL, FICHIER_ABMIL, local_files_only=not telecharger)
    except Exception as erreur:
        raise FileNotFoundError(
            f"Aucun checkpoint ABMIL trouvé parmi {', '.join(CHEMINS_POIDS)}, ni dans le "
            f"dépôt {DEPOT_ABMIL} : {erreur}") from erreur


def trouver_plis(telecharger=True):
    """Les cinq reseaux de la validation croisee (plis/fold0.pt a fold4.pt du depot ABMIL)."""
    from huggingface_hub import hf_hub_download
    return [hf_hub_download(DEPOT_ABMIL, f'plis/fold{pli}.pt', local_files_only=not telecharger)
            for pli in range(NOMBRE_PLIS)]


class VerdictLame:
    """Charge le reseau ABMIL entraine et produit un verdict a partir d'un sac.

    Par defaut, les cinq reseaux de la validation croisee votent : la probabilite est la moyenne
    des cinq, l'attention aussi. Mesure (14 oct. 2026) : AUC 0,9949 contre 0,9852 pour le seul pli 0
    sur les 129 lames de test de CAMELYON16, et 0,9566 contre 0,9450 sur SLN-Breast. Un chemin
    explicite charge un seul reseau (tests, comparaison).
    """

    def __init__(self, chemin=None, appareil='cpu', ensemble=None):
        ensemble = chemin is None if ensemble is None else ensemble
        self.chemin = trouver_poids(chemin)
        self.appareil = appareil
        enveloppe = torch.load(self.chemin, map_location=appareil, weights_only=False)

        configuration = enveloppe.get('config', {})
        self.encodeur = configuration.get('encoder')
        self.empreintes = configuration.get('extraction_config_hash') or []
        if self.encodeur != DEPOT_ENCODEUR:
            raise ValueError(f"Checkpoint entraîné sur {self.encodeur!r}, attendu {DEPOT_ENCODEUR}.")
        self.dimension = configuration.get('embed_dim', DIMENSION_ENCODEUR)
        # Les reseaux multicentres (15 oct. 2026) portent une tete par tuile : la configuration le dit.
        self.tete_tuiles = bool(configuration.get('instance_head'))
        self.reseau = ABMIL(
            self.dimension,
            configuration.get('hidden_dim', DIMENSION_CACHEE),
            configuration.get('n_classes', 1),
            configuration.get('dropout', 0.25),
            tete_tuiles=self.tete_tuiles,
        ).to(appareil)
        self.reseau.load_state_dict(enveloppe['state_dict'])
        self.reseau.eval()
        self.reseaux = [self.reseau]
        if ensemble:
            self.reseaux = []
            for chemin_pli in trouver_plis():
                reseau = ABMIL(self.dimension, configuration.get('hidden_dim', DIMENSION_CACHEE),
                               configuration.get('n_classes', 1), configuration.get('dropout', 0.25),
                               tete_tuiles=self.tete_tuiles).to(appareil)
                reseau.load_state_dict(torch.load(chemin_pli, map_location=appareil, weights_only=False))
                self.reseaux.append(reseau.eval())

        # Les performances publiees voyagent AVEC le modele. Un verdict affiche sans
        # la performance du modele qui l'a produit n'est pas interpretable.
        self.performances = {
            'reseaux': len(self.reseaux),
            'auc_ensemble': AUC_ENSEMBLE_CAMELYON16 if len(self.reseaux) == NOMBRE_PLIS else None,
            'auc_externe': AUC_ENSEMBLE_SLN if len(self.reseaux) == NOMBRE_PLIS else None,
            'auc_validation_croisee': enveloppe.get('cv_test_auc_mean'),
            'ecart_type': enveloppe.get('cv_test_auc_std'),
            'auc_pli_0': enveloppe.get('fold0_test_auc'),
            'graine': enveloppe.get('seed'),
            'lames_test': 129,
            'lames_entrainement': 270,
            'jeu': 'CAMELYON16',
            'encodeur': 'H-optimus-0 (Apache 2.0)',
            'note': ("La lame test_049 est un doublon signale par les organisateurs "
                     "de CAMELYON16 et n'entre pas dans l'évaluation. Au seuil 0,5, la "
                     "sensibilité mesurée est de 0,939 : le seuil n'a pas été recalibré."),
        }
        self.parametres = sum(p.numel() for r in self.reseaux for p in r.parameters())

    @torch.no_grad()
    def predire(self, representations, graine=42, empreinte=None):
        """Retourne le verdict de lame et le poids d'attention de chaque tuile.

        `representations` : tableau (nombre de tuiles, 1536) de representations H-optimus-0.
        `empreinte` : empreinte de la configuration d'extraction, si elle est connue. Une
        empreinte differente de celle de l'entrainement fait refuser le verdict.
        """
        if empreinte is not None and self.empreintes and empreinte not in self.empreintes:
            raise ValueError(
                f"Représentations extraites avec la configuration {empreinte}, le modèle a été "
                f"entraîné sur {', '.join(self.empreintes)} : verdict refusé.")
        representations = np.asarray(representations, dtype=np.float32)
        if representations.ndim != 2 or representations.shape[1] != self.dimension:
            raise ValueError(
                f"Sac de forme {representations.shape} : attendu (N, {self.dimension}).")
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
        probabilites, attentions = [], []
        for reseau in self.reseaux:
            logits, attention = reseau(sac, retourner_attention=True)
            probabilites.append(float(torch.sigmoid(logits).squeeze().item()))
            attentions.append(attention.squeeze(-1).cpu().numpy())
        probabilite = float(np.mean(probabilites))
        poids = np.mean(attentions, axis=0)

        return {
            'probabilite': probabilite,
            'positive': probabilite >= 0.5,
            'tuiles': int(len(representations)),
            'indices': indices.tolist() if echantillonne else None,
            'attention': poids.tolist(),
            'attention_max': float(poids.max()),
            'echantillonne': echantillonne,
            'probabilites_reseaux': probabilites,
            'methode': ('Moyenne de 5 ABMIL' if len(self.reseaux) > 1 else 'ABMIL')
                       + ' à attention portée sur représentations H-optimus-0 gelées',
            'performances': self.performances,
        }

    def tuiles_decisives(self, resultat, nombre=10, coords=None, cote_px=None):
        """Les tuiles qui ont porte la decision, de la plus lourde a la moins lourde.

        C'est la seule justification verifiable d'un verdict de lame : sans elle, le
        pathologiste doit croire un nombre. Avec les coordonnees, chaque tuile se retrouve
        sur la lame (coin superieur gauche au niveau 0, cote en pixels du niveau 0).
        """
        poids = np.asarray(resultat['attention'])
        ordre = np.argsort(poids)[::-1][:nombre]
        indices = resultat['indices']
        decisives = []
        for rang, position in enumerate(ordre):
            tuile = int(indices[position]) if indices else int(position)
            entree = {'rang': rang + 1, 'tuile': tuile, 'poids': float(poids[position])}
            if coords is not None:
                entree.update(x=int(coords[tuile][0]), y=int(coords[tuile][1]), cote=cote_px)
            decisives.append(entree)
        return decisives


def charger_representations(chemin):
    """Lit les representations d'une lame. Retourne (features, coords, cote_px, empreinte).

    Format prefere : le `.pt` ecrit par `ExtracteurHOptimus0` (ou par le script Kaggle de
    reference), qui porte coordonnees et empreinte de configuration. `.npy` et `.npz`
    restent acceptes pour un laboratoire qui calcule ailleurs, sans coordonnees ni
    empreinte : la verification de configuration est alors impossible, et le dit.
    """
    nom = os.path.basename(chemin)
    if chemin.lower().endswith('.pt'):
        contenu = torch.load(chemin, map_location='cpu', weights_only=False)
        features = contenu['features'].float().numpy()
        coords = contenu['coords'].numpy() if 'coords' in contenu else None
        return features, coords, contenu.get('patch_px_niveau0'), contenu.get('config_hash')
    if chemin.lower().endswith('.npz'):
        archive = np.load(chemin)
        for cle in ('features', 'embeddings', 'representations'):
            if cle in archive.files:
                coords = archive['coords'] if 'coords' in archive.files else None
                return archive[cle], coords, None, None
        raise ValueError(
            f"{nom} ne contient aucune des clés attendues "
            f"(features, embeddings, representations). Trouvé : {archive.files}")
    return np.load(chemin), None, None, None


def chemin_representations(chemin_lame):
    """Emplacement conventionnel des representations d'une lame, s'il existe."""
    base = os.path.splitext(chemin_lame)[0]
    for suffixe in SUFFIXES:
        candidat = base + suffixe
        if os.path.exists(candidat):
            return candidat
    return None


# --------------------------------------------------------------------------------------
# Extraction : grille de tissu et representations, a l'identique du script de reference
# --------------------------------------------------------------------------------------

def nettete(images):
    """Variance du laplacien de chaque tuile (N, H, W, 3) en niveaux de gris : faible = floue.

    Les planches d'erreurs SLN-Breast (14 oct. 2026) montrent des tuiles floues en bord de tissu parmi celles
    qui ont porte une fausse alerte. Le score est garde par tuile pour pouvoir les ecarter ou les signaler.
    """
    gris = images.astype(np.float32).mean(axis=3)
    laplacien = (4 * gris[:, 1:-1, 1:-1] - gris[:, :-2, 1:-1] - gris[:, 2:, 1:-1]
                 - gris[:, 1:-1, :-2] - gris[:, 1:-1, 2:])
    return laplacien.reshape(len(images), -1).var(axis=1)


def seuil_otsu(valeurs):
    histogramme = np.bincount(valeurs.ravel(), minlength=256).astype(float)
    p = histogramme / max(histogramme.sum(), 1)
    poids = np.cumsum(p)
    moyenne = np.cumsum(p * np.arange(256))
    variance = (moyenne[-1] * poids - moyenne) ** 2 / (poids * (1 - poids) + 1e-12)
    return int(np.argmax(variance))


def grille_tissu(source, mpp):
    """Coins (x, y) au niveau 0 des patches de 112 µm couverts de tissu a 50 % au moins."""
    largeur, hauteur = source.dimensions
    cote = COTE_UM / mpp
    nx, ny = int(largeur // cote), int(hauteur // cote)
    vignette = source.get_thumbnail((nx * 4, ny * 4)).convert('HSV')
    saturation = np.asarray(vignette)[..., 1]
    seuil = max(seuil_otsu(saturation), SATURATION_MIN)
    tissu = (saturation > seuil).astype(np.float32)
    h, w = tissu.shape[0] // 4 * 4, tissu.shape[1] // 4 * 4
    couverture = tissu[:h, :w].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3))
    lignes, colonnes = np.nonzero(couverture >= COUVERTURE_MIN)
    coords = np.stack([np.round(colonnes * cote), np.round(lignes * cote)], axis=1).astype(np.int64)
    return coords, int(round(cote)), seuil


class ExtracteurHOptimus0:
    """Calcule les representations H-optimus-0 d'une lame. Exige le modele en local.

    Charge en differe : importer ce module ne doit pas declencher le telechargement d'un
    modele de plusieurs gigaoctets. Le depot Hugging Face est a acces controle : accepter
    ses conditions une fois, puis renseigner HF_TOKEN. Sur processeur, compter plusieurs
    heures par lame ; c'est un travail de serveur GPU, fait une fois a l'arrivee de la lame.
    """

    def __init__(self, appareil=None, lot=64, travailleurs=0):
        self.appareil = torch.device(appareil or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.lot = lot
        self.travailleurs = travailleurs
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
            reseau = timm.create_model(f'hf-hub:{DEPOT_ENCODEUR}', pretrained=True,
                                       init_values=1e-5, dynamic_img_size=False)
        except Exception as erreur:
            raise RepresentationsIndisponibles(
                f"H-optimus-0 ({DEPOT_ENCODEUR}) n'a pas pu être chargé : {erreur}\n"
                "Le dépôt est à accès contrôlé : accepter ses conditions sur sa page Hugging "
                "Face, puis renseigner un jeton dans la variable d'environnement HF_TOKEN."
            ) from erreur
        reseau.eval().to(self.appareil)
        self._reseau = reseau
        return reseau

    @torch.inference_mode()
    def extraire(self, chemin_lame, sortie=None, progression=None):
        """Represente toutes les tuiles de tissu d'une lame et ecrit `<lame>_hoptimus0.pt`.

        `progression(faites, total)` est appele apres chaque lot : la visionneuse en tire sa barre d'avancement.
        """
        import time
        from concurrent.futures import ThreadPoolExecutor

        import openslide
        from PIL import Image

        source = openslide.OpenSlide(chemin_lame)
        mpp = float(source.properties.get('openslide.mpp-x', 'nan'))
        if not np.isfinite(mpp):
            raise ValueError("Échelle (µm par pixel) absente des métadonnées de la lame.")
        coords, cote0, seuil = grille_tissu(source, mpp)
        niveau = source.get_best_level_for_downsample(cote0 / COTE_ENTREE)
        cote_niveau = int(round(cote0 / source.level_downsamples[niveau]))
        if len(coords) == 0:
            raise ValueError("Aucun patch de tissu sur cette lame.")

        reseau = self._charger()
        moyenne = torch.tensor(MOYENNE).view(1, 3, 1, 1)
        ecart_type = torch.tensor(ECART_TYPE).view(1, 3, 1, 1)

        def lire(coin):
            image = source.read_region((int(coin[0]), int(coin[1])), niveau, (cote_niveau, cote_niveau)).convert('RGB')
            if cote_niveau != COTE_ENTREE:
                image = image.resize((COTE_ENTREE, COTE_ENTREE), Image.BILINEAR)
            return np.asarray(image, dtype=np.uint8)

        # La lecture des tuiles, et non le reseau, limite le debit sur GPU (18 tuiles/s mesurees
        # sur T4 en lecture sequentielle). OpenSlide accepte des lectures concurrentes : les
        # tuiles d'un lot se lisent en parallele, l'ordre et donc le resultat sont inchanges.
        pool = ThreadPoolExecutor(self.travailleurs) if self.travailleurs else None
        lecteur = pool.map if pool else map
        sorties, nettetes = [], []
        debut = time.perf_counter()
        try:
            for depart in range(0, len(coords), self.lot):
                images = list(lecteur(lire, coords[depart:depart + self.lot]))
                nettetes.append(nettete(np.stack(images)))
                lot = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.0
                lot = ((lot - moyenne) / ecart_type).to(self.appareil)
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.appareil.type == 'cuda'):
                    sorties.append(reseau(lot).half().cpu())
                if progression:
                    progression(min(depart + self.lot, len(coords)), len(coords))
        finally:
            if pool:
                pool.shutdown()
            source.close()
        duree = time.perf_counter() - debut
        features = torch.cat(sorties)
        assert features.shape == (len(coords), DIMENSION_ENCODEUR), features.shape
        resultat = {'features': features, 'coords': torch.from_numpy(coords.astype(np.int32)),
                    'patch_px_niveau0': cote0, 'niveau_lu': niveau, 'cote_lu_px': cote_niveau, 'mpp': mpp,
                    'seuil_saturation': seuil, 'config': CONFIG_EXTRACTION, 'config_hash': EMPREINTE_CONFIG,
                    'secondes': round(duree, 1), 'appareil': str(self.appareil),
                    # Hors de CONFIG_EXTRACTION : la nettete n'entre pas dans les representations, elle les
                    # accompagne. L'empreinte reste donc celle de l'entrainement.
                    'nettete': torch.from_numpy(np.concatenate(nettetes).astype(np.float16))}
        sortie = sortie or os.path.splitext(chemin_lame)[0] + SUFFIXES[0]
        torch.save(resultat, sortie + '.partiel')
        os.replace(sortie + '.partiel', sortie)
        return sortie, resultat


def resume_indisponible(raison):
    """Reponse normalisee quand le verdict ABMIL ne peut pas etre produit."""
    return {
        'disponible': False,
        'raison': raison,
        'repli': ("Le verdict affiché provient du regroupement des tuiles positives, "
                  "pas du modèle a instances multiples. Les deux méthodes ne sont pas "
                  "équivalentes et ne doivent pas être comparees."),
    }


def principal(arguments=None):
    """Ligne de commande : extraire les representations d'une lame, puis rendre son verdict.

    python -m pathos.lame_entiere extraire LAME [--appareil cuda]
    python -m pathos.lame_entiere verdict LAME_OU_REPRESENTATIONS
    """
    import argparse
    analyseur = argparse.ArgumentParser(prog='python -m pathos.lame_entiere')
    commandes = analyseur.add_subparsers(dest='commande', required=True)
    extraire = commandes.add_parser('extraire', help="représentations H-optimus-0 à côté de la lame")
    extraire.add_argument('lame')
    extraire.add_argument('--appareil', default=None)
    extraire.add_argument('--lot', type=int, default=64)
    extraire.add_argument('--travailleurs', type=int, default=8, help='lectures de tuiles en parallèle')
    verdict = commandes.add_parser('verdict', help='verdict ABMIL de la lame')
    verdict.add_argument('chemin')
    verdict.add_argument('--poids', default=None)
    options = analyseur.parse_args(arguments)

    if options.commande == 'extraire':
        sortie, resultat = ExtracteurHOptimus0(options.appareil, options.lot, options.travailleurs).extraire(options.lame)
        print(f"{len(resultat['coords'])} tuiles en {resultat['secondes']} s sur {resultat['appareil']}, "
              f"configuration {resultat['config_hash']} : {sortie}")
        return
    chemin = options.chemin
    if not chemin.lower().endswith(('.pt', '.npy', '.npz')):
        chemin = chemin_representations(chemin) or sys.exit(f"Aucune représentation à côté de {chemin}")
    features, coords, cote, empreinte = charger_representations(chemin)
    modele = VerdictLame(options.poids)
    resultat = modele.predire(features, empreinte=empreinte)
    print(json.dumps({'probabilite': resultat['probabilite'], 'positive': resultat['positive'],
                      'tuiles': resultat['tuiles'], 'empreinte': empreinte,
                      'decisives': modele.tuiles_decisives(resultat, 3, coords, cote)}, indent=1))


if __name__ == '__main__':
    principal()
