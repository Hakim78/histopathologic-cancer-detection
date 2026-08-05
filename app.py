"""
Pathos Pro — Module 1 : Analyse d'image (aide au diagnostic)
============================================================
Application d'inference REELLE branchee sur le modele ConvNeXt-Tiny
(repo HuggingFace : hakim78/Cancer_pathos).

Detection de metastase ganglionnaire sur patch histopathologique 96x96 (PatchCamelyon).
Fonctions : prediction calibree + Grad-CAM + Test-Time Augmentation + incertitude (MC Dropout)
+ panneau d'aide a la decision (routage des cas incertains vers le pathologiste).

ATTENTION : outil d'AIDE A LA DECISION, non autonome. Le pathologiste valide et signe.
Ce n'est pas un dispositif medical certifie (MDR 2017/745).

Lancement :
    pip install -r requirements.txt gradio
    python app.py
Puis ouvrir l'URL locale affichee (http://127.0.0.1:7860).

Auteur : Hakim Djaalal
"""

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import gradio as gr

from model import build_model  # ton code existant

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 96
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MC_PASSES = 30            # nombre de passes Monte Carlo Dropout (identique au protocole evalue)
# Seuil d'incertitude : 90e percentile de l'ecart-type mesure sur le test verrouille.
# Il correspond au tri decrit dans le memoire : relire les 10 % de patches les plus
# incertains capte 20,2 % des erreurs (taux d'erreur 3,50 % contre 1,73 % globalement).
# L'ancienne valeur de 0.15 etait dix fois superieure au plus grand ecart-type observe
# (~0.035) : le critere ne se declenchait jamais.
UNC_THRESHOLD = 0.017
CONF_THRESHOLD = 0.85     # confiance en-deca de laquelle on alerte

# --------------------------------------------------------------------------------------
# Chargement du modele (une seule fois)
# --------------------------------------------------------------------------------------
print(f"[Pathos Pro] Device : {DEVICE}")
print("[Pathos Pro] Telechargement + chargement des poids depuis HuggingFace (hakim78/Cancer_pathos)...")
MODEL = build_model(pretrained_weights=True, device=DEVICE)
MODEL.eval()
# Couche cible Grad-CAM : derniere etape du backbone ConvNeXt (cf. ton gradcam.py)
TARGET_LAYER = MODEL.backbone.stages[-1]
print("[Pathos Pro] Modele pret.")

# --------------------------------------------------------------------------------------
# Pre-traitement (identique a ta transform 'val' : Resize + Normalize ImageNet)
# --------------------------------------------------------------------------------------
_base = [A.Resize(IMG_SIZE, IMG_SIZE),
         A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
         ToTensorV2()]
VAL_TF = A.Compose(_base)

# Test-Time Augmentation : original + 4 transformations geometriques (cf. datasets.py)
TTA_TF = [
    A.Compose(_base),
    A.Compose([A.HorizontalFlip(p=1.0)] + _base),
    A.Compose([A.VerticalFlip(p=1.0)] + _base),
    A.Compose([A.RandomRotate90(p=1.0)] + _base),
    A.Compose([A.Transpose(p=1.0)] + _base),
]


def _to_rgb(image):
    """Gradio fournit un np.array RGB ; on securise les cas RGBA / gris."""
    if image is None:
        return None
    img = np.asarray(image)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img.astype(np.uint8)


def denormalize(tensor):
    """Tenseur normalise -> image RGB 0..1 (pour superposition Grad-CAM)."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor.detach().cpu() * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return img


# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------
@torch.no_grad()
def predict_prob(tensor):
    """Probabilite de cancer pour un batch [B,3,96,96]."""
    logits = MODEL(tensor.to(DEVICE)).squeeze(1)
    return torch.sigmoid(logits).cpu().numpy()


def predict_tta(rgb):
    """Prediction moyennee sur les 5 vues TTA."""
    probs = [predict_prob(tf(image=rgb)["image"].unsqueeze(0))[0] for tf in TTA_TF]
    return float(np.mean(probs)), float(np.std(probs))


def enable_dropout(model):
    """Active uniquement les couches Dropout (pour Monte Carlo Dropout)."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


@torch.no_grad()
def mc_dropout_uncertainty(tensor, passes=MC_PASSES):
    """Incertitude epistemique : ecart-type des probas sur N passes avec Dropout actif."""
    MODEL.eval()
    enable_dropout(MODEL)
    t = tensor.to(DEVICE)
    probs = [float(torch.sigmoid(MODEL(t).squeeze(1)).cpu().numpy()[0]) for _ in range(passes)]
    MODEL.eval()  # on remet tout en eval
    return float(np.mean(probs)), float(np.std(probs))


def grad_cam(tensor):
    """Grad-CAM sur la couche cible (reprise de ta logique gradcam.py)."""
    activations, gradients = {}, {}

    def fwd_hook(_m, _i, o):
        activations["v"] = o.detach()

    def bwd_hook(_m, _gi, go):
        gradients["v"] = go[0].detach()

    h1 = TARGET_LAYER.register_forward_hook(fwd_hook)
    h2 = TARGET_LAYER.register_full_backward_hook(bwd_hook)

    MODEL.eval()
    t = tensor.to(DEVICE).requires_grad_(True)
    out = MODEL(t).squeeze()
    MODEL.zero_grad()
    out.backward()

    grads = gradients["v"]
    acts = activations["v"]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam = cam.squeeze().cpu().numpy()

    h1.remove()
    h2.remove()
    return cam


def overlay_cam(tensor, cam, draw_center=True):
    """Superpose la heatmap Grad-CAM sur le patch denormalise."""
    img = denormalize(tensor.squeeze())  # 96x96x3, 0..1
    cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heat = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = np.clip(0.55 * img + 0.45 * heat, 0, 1)
    overlay = np.uint8(255 * overlay)
    if draw_center:
        # Region diagnostique PCam : centre 32x32 (cf. ton README)
        cv2.rectangle(overlay, (32, 32), (64, 64), (255, 255, 0), 1)
    # agrandissement x4 pour lisibilite
    return cv2.resize(overlay, (IMG_SIZE * 4, IMG_SIZE * 4), interpolation=cv2.INTER_NEAREST)


# --------------------------------------------------------------------------------------
# Pipeline complet appele par l'interface
# --------------------------------------------------------------------------------------
def analyse(image, use_tta):
    if image is None:
        return None, {"En attente d'une image": 1.0}, "_Depose un patch histologique 96x96 pour lancer l'analyse._"

    rgb = _to_rgb(image)
    tensor = VAL_TF(image=rgb)["image"].unsqueeze(0)

    # Prediction
    if use_tta:
        prob, tta_std = predict_tta(rgb)
    else:
        prob = float(predict_prob(tensor)[0])
        tta_std = None

    # Incertitude (MC Dropout)
    _, mc_std = mc_dropout_uncertainty(tensor)

    # Grad-CAM
    cam = grad_cam(tensor)
    overlay = overlay_cam(tensor, cam)

    # Decision
    label = "Metastase detectee" if prob >= 0.5 else "Tissu sain"
    confidence = prob if prob >= 0.5 else 1 - prob
    probs_dict = {"Metastase (cancer)": round(prob, 4),
                  "Tissu sain": round(1 - prob, 4)}

    uncertain = (mc_std > UNC_THRESHOLD) or (confidence < CONF_THRESHOLD)

    # Panneau d'aide a la decision
    md = []
    md.append(f"## {'🔴' if prob >= 0.5 else '🟢'} {label} — {confidence*100:.1f} % de confiance")
    md.append("")
    md.append(f"| Indicateur | Valeur |")
    md.append(f"|---|---|")
    md.append(f"| Probabilite de metastase | **{prob*100:.2f} %** |")
    md.append(f"| Incertitude (MC Dropout, σ sur {MC_PASSES} passes) | **{mc_std:.3f}** |")
    if tta_std is not None:
        md.append(f"| Stabilite TTA (σ sur 5 vues) | {tta_std:.3f} |")
    md.append(f"| Calibration du modele (Brier, test verrouille) | 0.0172 |")
    md.append("")
    if uncertain:
        md.append("> ⚠️ **Cas incertain — relecture humaine requise.** "
                  "Conformement au principe de responsabilite clinique, ce cas est **route vers le pathologiste** "
                  "(confiance moderee ou incertitude elevee). L'IA ne tranche pas seule.")
    else:
        md.append("> ✅ **Prediction confiante et bien calibree.** "
                  "Reste soumise a la **validation du pathologiste** avant compte-rendu. L'IA est une aide, pas un decideur.")
    md.append("")
    md.append("La carte Grad-CAM (a gauche) montre les zones ayant influence la decision. "
              "Le cadre jaune delimite la region diagnostique centrale 32×32 du protocole PatchCamelyon.")

    return overlay, probs_dict, "\n".join(md)


# --------------------------------------------------------------------------------------
# Interface (marque Pathos Pro)
# --------------------------------------------------------------------------------------
CSS = """
.gradio-container{max-width:1100px !important}
#title h1{font-weight:800;letter-spacing:-.5px;margin-bottom:0}
#bar{height:5px;border-radius:6px;background:linear-gradient(90deg,#39E0D6,#8BD450,#F4D03F,#F39C12,#EC2C8E);margin:6px 0 14px}
footer{visibility:hidden}
"""

with gr.Blocks(css=CSS, title="Pathos Pro — Module 1", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Pathos Pro <span style='font-size:14px;background:#111;color:#fff;padding:2px 7px;border-radius:5px;'>PRO</span>", elem_id="title")
    gr.HTML("<div id='bar'></div>")
    gr.Markdown(
        "**Module 1 — Analyse d'image · aide au diagnostic histopathologique du cancer du sein.** "
        "Detection de metastase ganglionnaire (ConvNeXt-Tiny, AUC 0.9979 sur test verrouille, "
        "IC 95 % 0.9975-0.9982, n = 33 004) avec Grad-CAM, TTA et incertitude MC Dropout. "
        "_Outil d'aide a la decision, non autonome — le pathologiste valide et signe._"
    )

    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="Patch histologique (96×96, PatchCamelyon)", type="numpy", height=260)
            tta = gr.Checkbox(label="Test-Time Augmentation (×5) — plus stable, plus lent", value=True)
            btn = gr.Button("Analyser", variant="primary")
            gr.Markdown("<small>Le modele est telecharge depuis HuggingFace au premier lancement.</small>")
        with gr.Column(scale=1):
            out_img = gr.Image(label="Grad-CAM — zones d'attention (centre 32×32 en jaune)", height=260)
            out_label = gr.Label(label="Prediction", num_top_classes=2)

    out_md = gr.Markdown()

    btn.click(analyse, inputs=[inp, tta], outputs=[out_img, out_label, out_md])
    inp.change(analyse, inputs=[inp, tta], outputs=[out_img, out_label, out_md])

    gr.Markdown(
        "---\n"
        "**Limites** : entraine/valide sur PatchCamelyon (2 CHU neerlandais). Une validation externe multicentrique "
        "et une normalisation de coloration inter-laboratoires sont requises avant tout usage clinique. "
        "Prototype de recherche — non certifie MDR 2017/745."
    )

if __name__ == "__main__":
    demo.launch()
