"""
Recherche par similarite : montrer des cas comparables deja tranches.

Troisieme methode d'explicabilite du memoire, avec Grad-CAM et Monte Carlo Dropout.
La section 3.3.1 les qualifie de « composante structurante », au titre de la supervision
humaine exigee par le reglement europeen.

Pourquoi elle est differente des deux autres
--------------------------------------------
Grad-CAM dit OU le modele a regarde. Le Monte Carlo dit S'IL hesite. La similarite dit
A QUOI le cas ressemble — et c'est le seul des trois qui parle le langage du praticien,
qui raisonne par comparaison a des cas connus. Un pathologiste ne demande pas « quelle
est la probabilite », il demande « qu'est-ce que ca me rappelle ».

Ce que les voisins portent, et ce qu'ils ne portent pas
------------------------------------------------------
Un voisin peut porter deux choses tres differentes : une PREDICTION du modele, ou un
VERDICT humain issu du journal. La confondre serait grave — une prediction voisine ne
valide rien, elle ne fait que montrer que le modele traite les deux cas pareil. Chaque
voisin declare donc sa provenance, et l'interface doit la rendre visible.

Methode
-------
Vecteurs de 768 dimensions produits par le backbone, EN AMONT de la tete residuelle,
normalises en L2. Le produit interne devient alors la similarite cosinus : on compare
des directions, independamment de l'intensite des activations.

Index plat, recherche exacte. A cette echelle le parcours exhaustif est instantane, et
un index approximatif n'apporterait qu'une perte de precision sans gain utile.

Repere mesure sur le test verrouille : precision au rang 5 de 97,9 % global,
98,2 % sur les sains, 97,6 % sur les cancers.
"""
import os

import numpy as np
import torch

DIMENSION = 768
K_DEFAUT = 5

try:
    import faiss
    FAISS_DISPONIBLE = True
except Exception:                                   # pragma: no cover
    FAISS_DISPONIBLE = False


def _normaliser(vecteurs):
    """Normalisation L2 en place. Sans elle, le produit interne n'est pas un cosinus."""
    normes = np.linalg.norm(vecteurs, axis=1, keepdims=True)
    return vecteurs / np.maximum(normes, 1e-12)


@torch.no_grad()
def extraire(modele, images, lot=32, appareil='cpu'):
    """Vecteurs du backbone pour une liste d'images RGB uint8, forme (N, 768).

    On prend la sortie du backbone et non celle de la tete : la tete comprime vers une
    decision binaire, et deux tuiles tres differentes qui aboutissent au meme verdict y
    deviendraient voisines. Le backbone conserve la morphologie.
    """
    from pathos.inference import _en_tenseur
    modele.eval()
    morceaux = []
    for debut in range(0, len(images), lot):
        tenseur = _en_tenseur(images[debut:debut + lot]).to(appareil)
        morceaux.append(modele.backbone(tenseur).float().cpu().numpy())
    return np.concatenate(morceaux).astype('float32')


class Index:
    """Base de reference interrogeable. Utilise FAISS s'il est present, numpy sinon.

    Le repli numpy n'est pas une degradation : sur une base de cette taille il produit
    exactement les memes voisins, verifie sur le test verrouille (0,977 et 0,979
    identiques). Il evite d'imposer une dependance a un laboratoire qui ne pourrait pas
    l'installer.
    """

    def __init__(self, dimension=DIMENSION):
        self.dimension = dimension
        self.vecteurs = np.zeros((0, dimension), 'float32')
        self.metadonnees = []
        self._faiss = faiss.IndexFlatIP(dimension) if FAISS_DISPONIBLE else None

    def __len__(self):
        return len(self.metadonnees)

    @property
    def moteur(self):
        return 'faiss' if self._faiss is not None else 'numpy'

    def ajouter(self, vecteurs, metadonnees):
        """Ajoute des vecteurs et leurs metadonnees.

        Chaque metadonnee DOIT porter une cle `provenance` valant 'prediction' ou
        'verdict' : c'est ce qui empeche de faire passer une sortie de modele pour un
        avis humain.
        """
        if len(vecteurs) != len(metadonnees):
            raise ValueError("Autant de vecteurs que de metadonnees attendus.")
        for meta in metadonnees:
            if meta.get('provenance') not in ('prediction', 'verdict'):
                raise ValueError(
                    "Chaque voisin doit declarer sa provenance : 'prediction' pour une "
                    "sortie de modele, 'verdict' pour une decision humaine journalisee."
                )
        vecteurs = _normaliser(np.asarray(vecteurs, 'float32'))
        self.vecteurs = np.concatenate([self.vecteurs, vecteurs])
        self.metadonnees.extend(metadonnees)
        if self._faiss is not None:
            self._faiss.add(vecteurs)

    def chercher(self, requetes, k=K_DEFAUT, exclure=None):
        """Retourne, pour chaque requete, la liste de ses k plus proches voisins.

        `exclure` ecarte un index de la base : indispensable quand la requete est
        elle-meme dans la base, sinon elle se retrouve premiere de sa propre liste et
        l'explication ne dit plus rien.
        """
        if len(self) == 0:
            return [[] for _ in requetes]

        requetes = _normaliser(np.asarray(requetes, 'float32'))
        marge = k + (1 if exclure is not None else 0)
        marge = min(marge, len(self))

        if self._faiss is not None:
            similarites, indices = self._faiss.search(requetes, marge)
        else:
            produits = requetes @ self.vecteurs.T
            indices = np.argsort(-produits, axis=1)[:, :marge]
            similarites = np.take_along_axis(produits, indices, axis=1)

        resultats = []
        for ligne_indices, ligne_similarites in zip(indices, similarites):
            voisins = []
            for indice, similarite in zip(ligne_indices, ligne_similarites):
                if indice < 0 or indice == exclure:
                    continue
                voisin = dict(self.metadonnees[indice])
                voisin['similarite'] = round(float(similarite), 4)
                voisins.append(voisin)
                if len(voisins) == k:
                    break
            resultats.append(voisins)
        return resultats

    def enregistrer(self, chemin):
        """Serialise la base. Les vecteurs ne permettent pas de reconstituer l'image,
        mais ils en derivent : ce fichier suit le meme regime que les lames."""
        os.makedirs(os.path.dirname(os.path.abspath(chemin)) or '.', exist_ok=True)
        np.savez_compressed(chemin, vecteurs=self.vecteurs,
                            metadonnees=np.array(self.metadonnees, dtype=object))
        return chemin

    @classmethod
    def charger(cls, chemin):
        donnees = np.load(chemin, allow_pickle=True)
        index = cls(dimension=donnees['vecteurs'].shape[1])
        index.vecteurs = donnees['vecteurs'].astype('float32')
        index.metadonnees = list(donnees['metadonnees'])
        if index._faiss is not None:
            index._faiss.add(index.vecteurs)
        return index


def construire_depuis_lame(modele, source, tuiles, predictions, lame_nom,
                           maximum=500, graine=42):
    """Construit une base de reference a partir d'une lame deja analysee.

    Les etiquettes portees sont des PREDICTIONS, pas des verdicts : la base dit ce que
    le modele a conclu ailleurs, pas ce qu'un pathologiste a valide. C'est utile — cela
    montre la coherence interne du modele — mais cela ne constitue pas une preuve.
    """
    generateur = np.random.default_rng(graine)
    choix = generateur.choice(len(tuiles), size=min(maximum, len(tuiles)), replace=False)

    images = [source.region(tuiles[i].x, tuiles[i].y, tuiles[i].cote, tuiles[i].cote)
              for i in choix]
    vecteurs = extraire(modele, images)

    metadonnees = [{
        'lame': lame_nom,
        'x': int(tuiles[i].x), 'y': int(tuiles[i].y), 'cote': int(tuiles[i].cote),
        'probabilite': round(float(predictions[i].probabilite), 4),
        'etiquette': 'suspect' if predictions[i].probabilite >= 0.5 else 'non suspect',
        'provenance': 'prediction',
    } for i in choix]

    index = Index()
    index.ajouter(vecteurs, metadonnees)
    return index


def resumer_voisins(voisins):
    """Synthese exploitable d'une liste de voisins.

    `concordance` est la proportion de voisins portant la meme etiquette que la
    majorite. Elle ne dit pas que la prediction est juste : elle dit si le modele
    traite ce cas comme il traite ses semblables. Un cas isole — concordance faible —
    merite un regard, meme si le score est confiant.
    """
    if not voisins:
        return {'voisins': 0, 'concordance': None, 'etiquette_majoritaire': None,
                'similarite_max': None, 'verdicts_humains': 0}

    etiquettes = [v['etiquette'] for v in voisins]
    majoritaire = max(set(etiquettes), key=etiquettes.count)
    return {
        'voisins': len(voisins),
        'concordance': round(etiquettes.count(majoritaire) / len(voisins), 3),
        'etiquette_majoritaire': majoritaire,
        'similarite_max': max(v['similarite'] for v in voisins),
        'verdicts_humains': sum(1 for v in voisins if v['provenance'] == 'verdict'),
    }
