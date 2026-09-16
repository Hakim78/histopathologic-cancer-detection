"""Conversion congelé vers FFPE par AI-FFPE (Ozyoruk et al., Nature Biomedical Engineering 2022).

Le générateur est celui de CUT (ResNet à 9 blocs) auquel AI-FFPE ajoute un bloc d'attention
spatiale après la première convolution (third_party/AI-FFPE/models/networks.py:974-975,
classe SpatialAttention lignes 912-940). Le code est importé tel quel depuis
`third_party/AI-FFPE`, licence BSD (Park et Zhu 2020, LICENSE du dépôt), jamais modifié.

Conventions relevées dans leur code :
- entrée : image RGB uint8, côté multiple de 4 (`data/base_dataset.py:117`, `__make_power_2`
  base 4), ToTensor puis Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) (`data/base_dataset.py`,
  convention CUT) ;
- sortie : Tanh (`models/networks.py:1014`), ramenée en uint8 par `(x + 1) / 2 * 255`
  (`util/util.py:56-58`, tensor2im) ;
- options d'entraînement des poids fournis (`train_opt.txt` de l'archive) : netG
  resnet_9blocks, ngf 64, normG instance, no_antialias False, input_nc 3, output_nc 3.

Les poids ne couvrent que le cerveau (TCGA-GBM, TCGA-LGG) et le poumon (TCGA-LUAD,
TCGA-LUSC) : aucun modèle sein. Le poumon est retenu par défaut comme organe le plus proche
(carcinome épithélial), et le rapport le dit.
"""
import os
import sys
import time
import zipfile

import numpy as np
import torch
from PIL import Image

RACINE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
DEPOT_AI_FFPE = os.path.join(RACINE, 'third_party', 'AI-FFPE')
ARCHIVE_POIDS = os.path.join(RACINE, 'experiments', 'frozen_2026-09-16', 'poids', 'ai_ffpe',
                             'Pretrained_Models.zip')
DOSSIER_POIDS = os.path.dirname(ARCHIVE_POIDS)

# Chemins des générateurs complets (attention spatiale + perte d'auto-régularisation) dans
# l'archive Dropbox du README (ligne 93), telle que listée le 16 septembre 2026.
GENERATEURS = {
    'poumon': 'Lung/FrozGAN/wAtt_wLoss/5_net_G.pth',
    'cerveau': 'Brain/FrozGanModels/wAtt_wLoss/Case-I/5_net_G.pth',
}


def extraire_poids(organe):
    """Extrait le générateur demandé de l'archive, une fois, et rend son chemin local."""
    relatif = GENERATEURS[organe]
    cible = os.path.join(DOSSIER_POIDS, relatif.replace('/', os.sep))
    if not os.path.exists(cible):
        with zipfile.ZipFile(ARCHIVE_POIDS) as archive:
            archive.extract(relatif, DOSSIER_POIDS)
    return cible


class ConvertisseurAIFFPE:
    """Applique le générateur AI-FFPE à des tuiles RGB uint8 (N, H, W, 3)."""

    def __init__(self, organe='poumon', appareil='cpu', fils=None):
        if DEPOT_AI_FFPE not in sys.path:
            sys.path.insert(0, DEPOT_AI_FFPE)
        from models import networks            # code BSD de third_party/AI-FFPE
        self.organe = organe
        self.appareil = torch.device(appareil)
        if fils:
            torch.set_num_threads(fils)
        # Mêmes arguments que train_opt.txt ; gpu_ids vide : CPU. Les poids initialisés
        # sont aussitôt remplacés par le checkpoint.
        self.reseau = networks.define_G(3, 3, 64, 'resnet_9blocks', norm='instance',
                                        use_dropout=False, init_type='xavier',
                                        init_gain=0.02, no_antialias=False,
                                        no_antialias_up=False, gpu_ids=[], opt=None)
        chemin = extraire_poids(organe)
        etat = torch.load(chemin, map_location='cpu')
        if hasattr(etat, '_metadata'):
            del etat._metadata
        manquantes, inattendues = self.reseau.load_state_dict(etat, strict=True), None
        self.chemin_poids = chemin
        self.reseau.eval().to(self.appareil)
        self.duree_totale_s = 0.0
        self.tuiles_converties = 0

    @staticmethod
    def _preparer(images):
        tableau = np.asarray(images, dtype=np.float32) / 255.0      # ToTensor
        tableau = (tableau - 0.5) / 0.5                              # Normalize 0.5
        return torch.from_numpy(tableau).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _vers_uint8(sortie):
        tableau = sortie.clamp(-1.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
        return ((tableau + 1.0) / 2.0 * 255.0).astype(np.uint8)          # tensor2im

    @torch.no_grad()
    def convertir(self, images, lot=8):
        """Tuiles RGB uint8 (N, H, W, 3), H et W multiples de 4, vers tuiles converties."""
        images = np.asarray(images)
        if images.ndim == 3:
            images = images[None]
        if images.shape[1] % 4 or images.shape[2] % 4:
            raise ValueError("Le générateur attend un côté multiple de 4 "
                             "(data/base_dataset.py:117, __make_power_2 base 4).")
        sorties = []
        debut = time.perf_counter()
        for i in range(0, len(images), lot):
            entree = self._preparer(images[i:i + lot]).to(self.appareil)
            sorties.append(self._vers_uint8(self.reseau(entree)))
        self.duree_totale_s += time.perf_counter() - debut
        self.tuiles_converties += len(images)
        return np.concatenate(sorties, axis=0)


if __name__ == '__main__':
    # Vérification de chargement et coût par tuile sur ce poste.
    convertisseur = ConvertisseurAIFFPE('poumon')
    aleatoire = np.random.default_rng(0).integers(0, 255, size=(8, 192, 192, 3), dtype=np.uint8)
    convertisseur.convertir(aleatoire[:1])                                  # échauffement
    debut = time.perf_counter()
    sortie = convertisseur.convertir(aleatoire)
    duree = (time.perf_counter() - debut) / len(aleatoire)
    print(f"poids : {convertisseur.chemin_poids}")
    print(f"sortie : {sortie.shape} {sortie.dtype}, min {sortie.min()} max {sortie.max()}")
    print(f"coût CPU : {duree * 1000:.0f} ms par tuile de 192 px "
          f"({torch.get_num_threads()} fils)")
