"""
Grad-CAM : ou le modele a regarde pour decider.

Composante structurante, pas raffinement optionnel. La section 3.3.1 du memoire place
les trois methodes d'explicabilite au titre de la supervision humaine exigee par le
reglement europeen, et l'article L.4001-3 du code de la sante publique impose au
concepteur de « s'assurer de l'explicabilite du fonctionnement pour les utilisateurs ».

Ce que cette carte montre, et ce qu'elle ne montre pas
-----------------------------------------------------
Elle montre les regions dont l'activation a le plus pese sur le logit de sortie. Elle
ne montre PAS une segmentation de lesion, ni un contour diagnostique. Confondre les
deux serait la faute la plus grave que puisse commettre une interface d'explicabilite :
un pathologiste qui prendrait une carte d'attention pour une delimitation tumorale
serait induit en erreur par l'outil meme cense l'assister.

Chiffres mesures sur ce modele, a rappeler dans l'interface
----------------------------------------------------------
Ratio d'attention centre / peripherie sur 300 patches du test verrouille :
1,96 pour les cancers, 0,60 pour les sains. Le modele regarde donc bien la region
diagnostique centrale 32x32 du protocole PatchCamelyon quand il conclut au cancer.

Test contrefactuel sur 250 patches, masquage des 20 % de pixels de plus forte
attention : chute mediane de 0,085, et 44 % des patches chutent de plus de 0,1.
La mediane est la valeur a afficher, pas la moyenne : la distribution est fortement
asymetrique et la moyenne (0,167) est tiree par une minorite.
"""
import numpy as np
import torch

# Region diagnostique du protocole PatchCamelyon : seule la zone centrale 32x32 d'une
# tuile 96x96 determine l'etiquette. C'est le repere que le pathologiste attend.
CENTRE = 32


class GradCAM:
    """Grad-CAM sur la derniere etape du backbone ConvNeXt.

    On accroche `backbone.stages[-1]`, comme le `gradcam.py` a la racine du depot qui a
    produit les figures du memoire. Changer de couche changerait les cartes, et elles ne
    seraient plus comparables a ce qui est publie.
    """

    def __init__(self, modele, couche=None):
        self.modele = modele
        self.couche = couche if couche is not None else modele.backbone.stages[-1]
        self._activations = None
        self._gradients = None
        self._prises = [
            self.couche.register_forward_hook(self._noter_activations),
            self.couche.register_full_backward_hook(self._noter_gradients),
        ]

    def _noter_activations(self, _module, _entree, sortie):
        self._activations = sortie.detach()

    def _noter_gradients(self, _module, _entree_grad, sortie_grad):
        self._gradients = sortie_grad[0].detach()

    def liberer(self):
        for prise in self._prises:
            prise.remove()
        self._prises = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.liberer()

    def carte(self, tenseur):
        """Carte d'attention normalisee 0-1, de la taille de l'entree.

        Le gradient est pris sur le logit brut, pas sur la sigmoide : la saturation de
        cette derniere ecrase les gradients des predictions confiantes, precisement les
        cas ou l'on veut voir ce qui a decide.
        """
        etait_en_eval = not self.modele.training
        self.modele.zero_grad(set_to_none=True)

        with torch.enable_grad():
            tenseur = tenseur.clone().requires_grad_(True)
            logit = self.modele(tenseur).squeeze()
            logit.sum().backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Aucune activation capturee : la couche accrochee "
                               "n'a pas ete traversee.")

        # Poids de chaque canal = gradient moyen spatial. C'est la formulation d'origine
        # de Selvaraju et al. : l'importance d'un canal est sa contribution moyenne.
        poids = self._gradients.mean(dim=(2, 3), keepdim=True)
        carte = torch.relu((poids * self._activations).sum(dim=1, keepdim=True))

        carte = torch.nn.functional.interpolate(
            carte, size=tenseur.shape[-2:], mode='bilinear', align_corners=False)
        carte = carte.squeeze(1).cpu().numpy()

        # Normalisation par carte, pas par lot : chaque tuile est lue seule, et une
        # normalisation globale rendrait les faibles attentions invisibles.
        for indice in range(carte.shape[0]):
            minimum, maximum = carte[indice].min(), carte[indice].max()
            carte[indice] = ((carte[indice] - minimum) / (maximum - minimum)
                             if maximum > minimum else np.zeros_like(carte[indice]))

        self.modele.zero_grad(set_to_none=True)
        if etait_en_eval:
            self.modele.eval()
        return carte


def ratio_centre(carte, centre=CENTRE):
    """Attention moyenne au centre rapportee a celle de la peripherie.

    Au-dessus de 1, le modele regarde la region diagnostique. En dessous, il s'appuie
    sur du contexte hors de la zone qui definit l'etiquette : ce qui n'est pas une
    faute en soi, mais doit etre visible.
    """
    hauteur, largeur = carte.shape
    y0, x0 = (hauteur - centre) // 2, (largeur - centre) // 2
    masque = np.zeros(carte.shape, bool)
    masque[y0:y0 + centre, x0:x0 + centre] = True
    peripherie = carte[~masque].mean()
    return float(carte[masque].mean() / peripherie) if peripherie > 0 else float('inf')


def contrefactuel(modele, tenseur, carte, part=0.20):
    """Chute de probabilite quand on masque les pixels de plus forte attention.

    C'est le seul test qui distingue une carte d'attention decorative d'une dependance
    reelle : si masquer ce que le modele dit regarder ne change pas sa sortie, la carte
    ne decrit pas sa decision.

    Retourne (probabilite_initiale, probabilite_masquee, chute).
    """
    with torch.no_grad():
        initiale = torch.sigmoid(modele(tenseur).squeeze()).item()

    seuil = np.quantile(carte, 1.0 - part)
    masque = torch.from_numpy((carte >= seuil).astype(np.float32))
    masque = masque.unsqueeze(0).unsqueeze(0).to(tenseur.device)

    # On remplace par la moyenne du lot plutot que par du noir : un aplat noir est une
    # structure que le reseau n'a jamais vue et produirait une chute artificielle.
    remplacement = tenseur.mean(dim=(2, 3), keepdim=True)
    masquee = tenseur * (1 - masque) + remplacement * masque

    with torch.no_grad():
        apres = torch.sigmoid(modele(masquee).squeeze()).item()
    return initiale, apres, initiale - apres


def colorer(carte, image_rgb, opacite=0.45, seuil_bas=0.35):
    """Superpose la carte sur la tuile, en laissant le tissu lisible.

    Palette « inferno tronquee » : violet sombre pour les attentions faibles, orange
    puis jaune pour les fortes. Elle est choisie pour trois raisons.

    D'abord, elle est monotone en luminosite, donc elle reste lisible en niveaux de gris
    et pour un daltonisme rouge-vert : ce qu'une palette arc-en-ciel ne permet pas.

    Ensuite, elle ne reutilise pas le rouge des couches de probabilite : deux echelles de
    couleur differentes ne doivent jamais se ressembler dans la meme interface, sous
    peine de faire lire une attention comme une probabilite.

    Enfin, le seuil bas rend les zones peu regardees TRANSPARENTES plutot que teintees :
    on voit le tissu la ou le modele n'a rien vu, ce qui est exactement l'information
    utile au pathologiste.
    """
    ancres = np.array([[  0,   0,   4],
                       [ 87,  16, 110],
                       [188,  55,  84],
                       [249, 142,  9],
                       [252, 255, 164]], dtype=np.float64)
    positions = np.linspace(0.0, 1.0, len(ancres))

    plate = np.clip(carte, 0.0, 1.0).ravel()
    couleurs = np.stack([np.interp(plate, positions, ancres[:, canal])
                         for canal in range(3)], axis=1)
    couleurs = couleurs.reshape(*carte.shape, 3)

    # Opacite proportionnelle a l'attention, nulle sous le seuil : le fondu evite la
    # frontiere franche qui se lirait comme un contour de lesion.
    alpha = np.clip((carte - seuil_bas) / max(1e-6, 1.0 - seuil_bas), 0.0, 1.0)
    alpha = (alpha ** 0.7 * opacite)[..., None]

    melange = image_rgb.astype(np.float64) * (1 - alpha) + couleurs * alpha
    return np.clip(melange, 0, 255).astype(np.uint8)


def cadre_central(image_rgb, centre=CENTRE, couleur=(127, 212, 232), epaisseur=2):
    """Trace le cadre de la region diagnostique 32x32.

    Ce cadre n'est pas decoratif : il rappelle que l'etiquette de PatchCamelyon ne
    depend que de cette zone. Sans lui, une attention peripherique forte peut passer
    pour un bon comportement alors qu'elle interroge le modele.
    """
    sortie = image_rgb.copy()
    hauteur, largeur = sortie.shape[:2]
    y0, x0 = (hauteur - centre) // 2, (largeur - centre) // 2
    y1, x1 = y0 + centre, x0 + centre
    for decalage in range(epaisseur):
        sortie[y0 + decalage, x0:x1] = couleur
        sortie[y1 - 1 - decalage, x0:x1] = couleur
        sortie[y0:y1, x0 + decalage] = couleur
        sortie[y0:y1, x1 - 1 - decalage] = couleur
    return sortie


def expliquer(modele, image_rgb, tenseur, avec_contrefactuel=True):
    """Explication complete d'une tuile : carte, superposition, ratio, contrefactuel.

    Retourne un dictionnaire pret a serialiser, plus les images en tableaux numpy.
    """
    with GradCAM(modele) as cam:
        carte = cam.carte(tenseur)[0]

    resultat = {
        'ratio_centre': round(ratio_centre(carte), 3),
        'attention_max': round(float(carte.max()), 4),
        'part_forte_attention': round(float((carte > 0.5).mean()), 4),
    }
    if avec_contrefactuel:
        initiale, apres, chute = contrefactuel(modele, tenseur, carte)
        resultat.update({
            'probabilite': round(initiale, 4),
            'probabilite_masquee': round(apres, 4),
            'chute': round(chute, 4),
        })

    return resultat, carte, cadre_central(colorer(carte, image_rgb))
