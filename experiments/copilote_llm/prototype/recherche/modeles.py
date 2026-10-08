"""Les deux modèles de la recherche par le sens, chargés seulement s'ils sont là.

  bge-m3              représentations denses (1024 dimensions), multilingue, licence MIT
  bge-reranker-v2-m3  reclasseur : lit la question et le passage ensemble, licence Apache 2.0

Sur un poste sans GPU ni place disque (le PC de développement, 8 octobre 2026), aucun des deux n'est
téléchargé : la recherche reste lexicale et le dit. Sur Kaggle ou sur le serveur GPU de l'hôpital, ils sont
chargés une fois, en demi-précision. Un modèle absent ne déclenche jamais de téléchargement silencieux : il faut
PATHOS_TELECHARGER_MODELES=1 (sur un serveur d'hôpital, les poids sont déposés à l'avance).
"""
import os

import numpy as np

ENCODEUR = os.environ.get('PATHOS_ENCODEUR', 'BAAI/bge-m3')
RECLASSEUR = os.environ.get('PATHOS_RECLASSEUR', 'BAAI/bge-reranker-v2-m3')
LONGUEUR_MAX = 512


def appareil():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def present(depot):
    """Vrai si les poids sont dans le cache local, ou si le téléchargement est autorisé."""
    if os.environ.get('PATHOS_TELECHARGER_MODELES') == '1':
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(depot, 'config.json'), str)
    except Exception:
        return False


class Encodeur:
    """bge-m3, représentation dense : jeton [CLS] normalisé (la méthode de ses auteurs)."""

    def __init__(self, depot=ENCODEUR):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.depot, self.appareil = depot, appareil()
        local = os.environ.get('PATHOS_TELECHARGER_MODELES') != '1'
        self.tokenizer = AutoTokenizer.from_pretrained(depot, local_files_only=local)
        self.modele = AutoModel.from_pretrained(depot, local_files_only=local,
                                                torch_dtype=torch.float16 if self.appareil == 'cuda' else torch.float32)
        self.modele.eval().to(self.appareil)

    def encoder(self, textes, lot=32):
        import torch
        sorties = []
        with torch.no_grad():
            for debut in range(0, len(textes), lot):
                entree = self.tokenizer(textes[debut:debut + lot], padding=True, truncation=True,
                                        max_length=LONGUEUR_MAX, return_tensors='pt').to(self.appareil)
                cls = self.modele(**entree).last_hidden_state[:, 0].float()
                sorties.append(torch.nn.functional.normalize(cls, dim=-1).cpu().numpy())
        return np.concatenate(sorties) if sorties else np.zeros((0, 1024), dtype=np.float32)


class Reclasseur:
    """bge-reranker-v2-m3 : probabilité que le passage réponde à la question (sigmoïde du logit)."""

    def __init__(self, depot=RECLASSEUR):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.depot, self.appareil = depot, appareil()
        local = os.environ.get('PATHOS_TELECHARGER_MODELES') != '1'
        self.tokenizer = AutoTokenizer.from_pretrained(depot, local_files_only=local)
        self.modele = AutoModelForSequenceClassification.from_pretrained(
            depot, local_files_only=local, torch_dtype=torch.float16 if self.appareil == 'cuda' else torch.float32)
        self.modele.eval().to(self.appareil)

    def noter(self, question, textes, lot=16):
        import torch
        scores = []
        with torch.no_grad():
            for debut in range(0, len(textes), lot):
                paires = [[question, t] for t in textes[debut:debut + lot]]
                entree = self.tokenizer(paires, padding=True, truncation=True, max_length=LONGUEUR_MAX,
                                        return_tensors='pt').to(self.appareil)
                logits = self.modele(**entree).logits.view(-1).float()
                scores.extend(torch.sigmoid(logits).cpu().tolist())
        return scores
