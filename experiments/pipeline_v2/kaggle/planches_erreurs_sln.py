"""Planches des erreurs du produit sur SLN-Breast : ce que le modèle a regardé quand il s'est trompé.

À lancer sur Kaggle après validation_sln_breast.py : GPU inutile (CPU suffit), Internet ON, secret `HF_TOKEN`.
Session courte (environ 30 min, surtout le téléchargement Aspera de 53 Go).

Pour chaque lame mal classée par la moyenne des 5 ABMIL au seuil 0,5 (14 oct. 2026 : 3 métastases manquées,
7 fausses alertes), la planche montre :
- la vignette de la lame entière, les 8 tuiles de plus forte attention entourées et numérotées ;
- ces 8 tuiles à pleine résolution (112 µm, 224 px), avec leur poids d'attention.
L'attention vient des représentations déjà calculées (dépôt hakim78/sln-breast-hoptimus0), pas d'un nouveau calcul.

Sorties : /kaggle/working/planches/<lame>.png et un index planches.md, poussés aussi dans le dépôt HF
(dossier planches/). Une métastase manquée dont aucune tuile décisive ne porte de tumeur dit que le modèle a
regardé ailleurs ; une fausse alerte dont les tuiles montrent un centre germinatif ou un artefact dit pourquoi.
"""
import subprocess
import sys

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.25', 'openslide-python',
                'openslide-bin'], check=True)

import glob       # noqa: E402
import json       # noqa: E402
import os         # noqa: E402
import shutil     # noqa: E402

import numpy as np  # noqa: E402
import openslide  # noqa: E402
import torch      # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download, login  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

DEPOT_RESULTATS = 'hakim78/sln-breast-hoptimus0'
DEPOT_ABMIL = 'hakim78/pathos-abmil-hoptimus0-112um'
LIEN_FASPEX = ('https://faspex.cancerimagingarchive.net/aspera/faspex/public/package?context=eyJyZXNvdXJjZSI6InBhY2th'
               'Z2VzIiwidHlwZSI6ImV4dGVybmFsX2Rvd25sb2FkX3BhY2thZ2UiLCJpZCI6Ijc0OSIsInBhc3Njb2RlIjoiMDZjYTgzNjczMjE3MDAz'
               'NzM4MzhlNDBhNzg2MTgxNmU4MDQ3ZmE2OSIsInBhY2thZ2VfaWQiOiI3NDkiLCJlbWFpbCI6ImhlbHBAY2FuY2VyaW1hZ2luZ2Fy'
               'Y2hpdmUubmV0In0=')
LAMES = '/kaggle/tmp/sln_breast'
SORTIE = '/kaggle/working/planches'
TUILES = 8
os.makedirs(LAMES, exist_ok=True)
os.makedirs(SORTIE, exist_ok=True)

try:
    from kaggle_secrets import UserSecretsClient
    JETON = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    JETON = os.environ.get('HF_TOKEN')
assert JETON, "HF_TOKEN introuvable : Add-ons > Secrets > HF_TOKEN."
login(token=JETON, add_to_git_credential=False)
api = HfApi()


# ----------------------------------------------------------------------------- réseau (copie du produit)
class AttentionPortee(nn.Module):
    def __init__(self, entree, cachee, dropout=0.25):
        super().__init__()
        self.attention_V = nn.Sequential(nn.Linear(entree, cachee), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(entree, cachee), nn.Sigmoid())
        self.attention_w = nn.Linear(cachee, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        porte = self.dropout(self.attention_V(x) * self.attention_U(x))
        return F.softmax(self.attention_w(porte), dim=0)


class ABMIL(nn.Module):
    def __init__(self, entree=1536, cachee=256, dropout=0.25):
        super().__init__()
        self.feature_extractor = nn.Sequential(nn.Linear(entree, cachee), nn.ReLU(), nn.Dropout(dropout))
        self.attention = AttentionPortee(cachee, cachee // 2, dropout)
        self.classifier = nn.Sequential(nn.Linear(cachee, cachee // 2), nn.ReLU(), nn.Dropout(dropout),
                                        nn.Linear(cachee // 2, 1))

    def forward(self, sac):
        h = self.feature_extractor(sac)
        a = self.attention(h)
        return torch.sigmoid(self.classifier((a * h).sum(0))).item(), a.squeeze(-1)


plis = []
for pli in range(5):
    reseau = ABMIL()
    reseau.load_state_dict(torch.load(hf_hub_download(DEPOT_ABMIL, f'plis/fold{pli}.pt'), map_location='cpu',
                                      weights_only=False))
    plis.append(reseau.eval())

# ----------------------------------------------------------------------------- lames mal classées
verdicts = [json.load(open(hf_hub_download(DEPOT_RESULTATS, f, repo_type='dataset'), encoding='utf-8'))
            for f in api.list_repo_files(DEPOT_RESULTATS, repo_type='dataset') if f.startswith('verdicts/')]
erreurs = [v for v in verdicts if (np.mean(v['probabilite_plis']) >= 0.5) != bool(v['cible'])]
erreurs.sort(key=lambda v: (-v['cible'], np.mean(v['probabilite_plis'])))
print(f"{len(erreurs)} lames mal classées : {sum(v['cible'] for v in erreurs)} métastases manquées, "
      f"{sum(1 - v['cible'] for v in erreurs)} fausses alertes", flush=True)

# ----------------------------------------------------------------------------- téléchargement Aspera
if not glob.glob(f'{LAMES}/**/*.svs', recursive=True):
    if not shutil.which('ascli'):
        subprocess.run('apt-get -qq update && apt-get -qq install -y ruby-full > /dev/null', shell=True, check=True)
        subprocess.run(['gem', 'install', '--no-document', 'aspera-cli'], check=True)
        subprocess.run(['ascli', 'config', 'ascp', 'install'], check=True)
    subprocess.run(['ascli', 'faspex5', 'packages', 'receive', f'--url={LIEN_FASPEX}', f'--to-folder={LAMES}'],
                   check=True)
chemins = {os.path.basename(c)[:-4]: c for c in glob.glob(f'{LAMES}/**/*.svs', recursive=True)}

# ----------------------------------------------------------------------------- planches
police = ImageFont.load_default()
index = ['# Erreurs du produit sur SLN-Breast (moyenne des 5 ABMIL, seuil 0,5)', '']
for v in erreurs:
    lame = v['lame']
    representations = torch.load(hf_hub_download(DEPOT_RESULTATS, f'representations/{lame}.pt', repo_type='dataset'),
                                 map_location='cpu', weights_only=False)
    features, coords, cote = representations['features'].float(), representations['coords'].numpy(), \
        representations['patch_px_niveau0']
    with torch.no_grad():
        sorties = [r(features) for r in plis]
    probabilite = float(np.mean([s[0] for s in sorties]))
    attention = torch.stack([s[1] for s in sorties]).mean(0).numpy()
    rangs = np.argsort(attention)[::-1][:TUILES]

    source = openslide.OpenSlide(chemins[lame])
    largeur, hauteur = source.dimensions
    vignette = source.get_thumbnail((900, 900)).convert('RGB')
    echelle = vignette.width / largeur
    dessin = ImageDraw.Draw(vignette)
    for numero, i in enumerate(rangs, 1):
        x, y = coords[i] * echelle
        c = max(6, cote * echelle)
        dessin.rectangle([x, y, x + c, y + c], outline=(220, 30, 30), width=3)
        dessin.text((x + c + 2, y), str(numero), fill=(220, 30, 30), font=police)

    tuiles = []
    for numero, i in enumerate(rangs, 1):
        tuile = source.read_region((int(coords[i][0]), int(coords[i][1])), 0, (cote, cote)).convert('RGB')
        tuile = tuile.resize((280, 280))
        ImageDraw.Draw(tuile).text((6, 6), f"{numero}  attention {attention[i]:.4f}", fill=(0, 0, 0), font=police)
        tuiles.append(tuile)
    source.close()

    planche = Image.new('RGB', (max(vignette.width, 4 * 290) + 20, vignette.height + 2 * 290 + 70), 'white')
    titre = (f"{lame}   vérité : {'MÉTASTASE' if v['cible'] else 'négative'}   produit : p = {probabilite:.3f}   "
             f"({'métastase manquée' if v['cible'] else 'fausse alerte'})")
    ImageDraw.Draw(planche).text((10, 10), titre, fill=(0, 0, 0), font=police)
    planche.paste(vignette, (10, 35))
    for k, tuile in enumerate(tuiles):
        planche.paste(tuile, (10 + (k % 4) * 290, vignette.height + 50 + (k // 4) * 290))
    planche.save(f'{SORTIE}/{lame}.png')
    index.append(f"- **{lame}** : {'métastase manquée' if v['cible'] else 'fausse alerte'}, p = {probabilite:.3f}, "
                 f"{len(coords)} tuiles ; ![{lame}](planches/{lame}.png)")
    print(f"{lame} : planche écrite (p = {probabilite:.3f})", flush=True)

with open('/kaggle/working/planches.md', 'w', encoding='utf-8') as flux:
    flux.write('\n'.join(index) + '\n')
api.upload_folder(folder_path='/kaggle/working', path_in_repo='.', repo_id=DEPOT_RESULTATS, repo_type='dataset',
                  allow_patterns=['planches/*.png', 'planches.md'], commit_message='planches des erreurs')
print('terminé : planches dans /kaggle/working/planches et sur le dépôt HF', flush=True)
