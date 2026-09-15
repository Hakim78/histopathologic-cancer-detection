"""Quatre vignettes pour la slide « Ce que j'ai construit » : Detecter, Etendre, Douter, Justifier.

Regles : donnees reelles du projet uniquement, aucun chiffre visible, ni titre ni legende.
Carre 800 x 800 rendu a 2x (1600 px), fond transparent, meme palette que les figures.
Chaque composition tient dans la meme boite de 1400 x 1400 centree, pour que les quatre
se lisent comme une serie.

Donnees :
  Detecter   la tuile mediane des cellules isolees CAMELYON17 (patient_086_node_0)
  Etendre    la lame test_064 de CAMELYON16 et l'attention ABMIL reelle de ses 1 808 tuiles
  Douter     trente vraies passes Monte Carlo sur la tuile la plus ambigue du corpus
  Justifier  les cinq plus proches voisins FAISS de la tuile requete, parmi 1 481 tuiles
"""
import csv, os, sys, math
from collections import deque
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, '.')
from pathos import inference, modele, similarite, lame as module_lame
from pathos.modele import activer_dropout_seul

S = 1600; W = 8; M = 100                     # cote, trait, marge de la boite commune
D = 'donnees/camelyon17/tuiles_f4'; OUT = 'figures_v2/vignettes'; os.makedirs(OUT, exist_ok=True)
LAME_064 = 'donnees/camelyon16/lames/test_064.tif'
INK=(49,64,77,255); MUTED=(138,151,162,255); GRID=(223,227,230,255); LINE=(198,193,220,255)
VIOLET=(111,66,245,255); RED=(192,80,77,255); GREEN=(63,143,90,255); AMBER=(214,142,40,255)
AMBER_SOFT=(253,244,227,255); WHITE=(255,255,255,255)
try: FONT = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 92)
except Exception: FONT = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 92)

def canvas(): return Image.new('RGBA', (S, S), (0, 0, 0, 0))
def coller(cv, img, x, y, t, couleur, w=W, r=20):
    im = Image.fromarray(img).convert('RGBA').resize((t, t), Image.NEAREST)
    m = Image.new('L', (t, t), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, t-1, t-1], radius=r, fill=255)
    cv.paste(im, (x, y), m)
    ImageDraw.Draw(cv).rounded_rectangle([x-w//2, y-w//2, x+t+w//2, y+t+w//2], radius=r+w//2, outline=couleur, width=w)
def pointille(d, p0, p1, couleur, w=W//2, seg=22, trou=18):
    x0,y0=p0; x1,y1=p1; L=math.hypot(x1-x0,y1-y0); ux,uy=(x1-x0)/L,(y1-y0)/L; s=0
    while s < L:
        e=min(s+seg,L); d.line([(x0+ux*s,y0+uy*s),(x0+ux*e,y0+uy*e)], fill=couleur, width=w); s+=seg+trou
def fleche(d, p0, p1, couleur, w=W):
    d.line([p0,p1], fill=couleur, width=w); x1,y1=p1; x0,y0=p0; a=math.atan2(y1-y0,x1-x0); h=34
    d.polygon([(x1,y1),(x1-h*math.cos(a-0.5),y1-h*math.sin(a-0.5)),(x1-h*math.cos(a+0.5),y1-h*math.sin(a+0.5))], fill=couleur)

# ---------- donnees reelles ----------
lignes = list(csv.DictReader(open(D+'/manifeste.csv', encoding='utf-8')))
charge = lambda l: np.load(os.path.join(D, l['fichier']))
reseau, _ = modele.charger(appareil='cpu'); moteur = inference.MoteurLocal(reseau, appareil='cpu', lot=32)
def probas(imgs, tta=True):
    out=[]
    for i in range(0, len(imgs), 32): out += [p.probabilite for p in moteur.predire(imgs[i:i+32], tta=tta, incertitude=False)]
    return out

itc = [l for l in lignes if l['classe']=='itc' and float(l['taille_lesion_mm'])<=0.2]
neg = [l for l in lignes if l['classe']=='negative']
cible = min(itc, key=lambda l: abs(float(l['taille_lesion_mm'])-0.0583) + (0 if l['lame']=='patient_086_node_0' else 1))
img_cible = charge(cible); p_cible = probas([img_cible])[0]
print('DETECTER :', cible['fichier'], f'p={p_cible:.3f}')

# ---------- 1. DETECTER : une tuile, son verdict ----------
cv = canvas(); d = ImageDraw.Draw(cv)
T = 980; x = (S-T)//2; y = 170
coller(cv, img_cible, x, y, T, RED if p_cible >= .5 else GREEN)
# la lesion annotee, a son diametre reel : la tuile est centree dessus par construction
rayon = int(T * float(cible['taille_lesion_mm']) * 1000 / 96 / 2)
for a in range(0, 360, 14):
    d.arc([S//2-rayon, y+T//2-rayon, S//2+rayon, y+T//2+rayon], start=a, end=a+7, fill=INK, width=6)
actif_droite = p_cible >= .5
for i, (mot, actif) in enumerate([('sain', not actif_droite), ('tumeur', actif_droite)]):
    cx = 430 + i*740; box=[cx-200, 1240, cx+200, 1400]
    coul = GREEN if mot=='sain' else RED
    d.rounded_rectangle(box, radius=80, fill=coul if actif else None, outline=coul if actif else MUTED, width=W)
    tw = d.textlength(mot, font=FONT); d.text((cx-tw/2, 1320-56), mot, font=FONT, fill=WHITE if actif else MUTED)
xa = 430 + (1 if actif_droite else 0)*740
d.line([(S//2, y+T+W//2), (S//2, 1195), (xa, 1195), (xa, 1240)], fill=INK, width=W//2, joint='curve')
cv.save(f'{OUT}/01_detecter.png')

# ---------- 2. ETENDRE : la vraie lame test_064, sa grille, une tuile allumee par fragment ----------
z = np.load('evaluation_pro/wsi_step2_cv/heatmap_input_test_064.npz')
coords = z['coords'].astype(int); att = z['attention']; ps = int(z['patch_size'])
lisible = False
try:
    src = module_lame.ouvrir(LAME_064); lisible = True
except Exception as erreur:
    print('ETENDRE : lame non lisible pour le moment,', str(erreur)[:80])
if lisible:
    with src:
        # region qui contient toutes les tuiles, avec une marge d'une tuile
        x0, y0 = coords.min(0) - ps; x1, y1 = coords.max(0) + 2*ps
        x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(src.largeur, x1), min(src.hauteur, y1)
        # lecture au niveau le plus grossier qui garde au moins 1 400 px sur le grand cote
        niveau, ech = 0, 1.0
        for n in range(src.niveaux):
            e = src._lame.level_downsamples[n]
            if max((x1-x0), (y1-y0)) / e >= 1400: niveau, ech = n, e
        vue = src._lame.read_region((int(x0), int(y0)), niveau,
                                    (int((x1-x0)/ech), int((y1-y0)/ech))).convert('RGB')
    lw, lh = vue.size; sc = min((S-2*M)/lw, (S-2*M)/lh)
    photo = vue.resize((int(lw*sc), int(lh*sc)), Image.LANCZOS)
    cv = canvas(); ox = (S-photo.size[0])//2; oy = (S-photo.size[1])//2
    m = Image.new('L', photo.size, 0); ImageDraw.Draw(m).rounded_rectangle([0,0,photo.size[0]-1,photo.size[1]-1], radius=28, fill=255)
    cv.paste(photo.convert('RGBA'), (ox, oy), m)
    d = ImageDraw.Draw(cv, 'RGBA')
    def pos(cx, cy): return ox + (cx-x0)/ech*sc, oy + (cy-y0)/ech*sc
    t = ps/ech*sc
    for (cx, cy) in coords:
        px, py = pos(cx, cy); d.rectangle([px, py, px+t, py+t], outline=(49,64,77,90), width=1)
    # une tuile allumee par fragment de tissu : la plus forte attention de chaque composante
    grille = {(int((cx-coords[:,0].min())//ps), int((cy-coords[:,1].min())//ps)): i for i, (cx, cy) in enumerate(coords)}
    vus, marqueurs = set(), []
    for cle in grille:
        if cle in vus: continue
        comp, file = [], deque([cle]); vus.add(cle)
        while file:
            c = file.popleft(); comp.append(grille[c])
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
                v = (c[0]+dx, c[1]+dy)
                if v in grille and v not in vus: vus.add(v); file.append(v)
        if len(comp) >= 5: marqueurs.append(max(comp, key=lambda i: att[i]))
    marqueurs = sorted(marqueurs, key=lambda i: -att[i])[:8]
    for i in marqueurs:
        px, py = pos(*coords[i])
        d.rectangle([px, py, px+t, py+t], fill=(111,66,245,140), outline=VIOLET, width=3)
        d.ellipse([px+t/2-26, py+t/2-26, px+t/2+26, py+t/2+26], outline=VIOLET, width=5)
    d.rounded_rectangle([ox-W//2, oy-W//2, ox+photo.size[0]+W//2, oy+photo.size[1]+W//2], radius=28+W//2, outline=INK, width=W)
    cv.save(f'{OUT}/02_etendre.png')
    print('ETENDRE : test_064 lue au niveau', niveau, '|', len(coords), 'tuiles |', len(marqueurs), 'fragments marques')

# ---------- 3. DOUTER : trente reponses a la suite, la tuile mise de cote ----------
cand = itc + neg[:300]; pc = probas([charge(l) for l in cand], tta=False)
amb = cand[int(np.argmin([abs(p-.5) for p in pc]))]; img_amb = charge(amb)
tens = inference._en_tenseur([img_amb]); activer_dropout_seul(reseau)
with torch.no_grad(): tirages = [float(torch.sigmoid(reseau(tens).squeeze(1))[0]) for _ in range(30)]
reseau.eval()
print('DOUTER :', amb['fichier'], f"p={pc[cand.index(amb)]:.3f}", f"passes>=0,5 : {sum(t>=.5 for t in tirages)}/30, ecart-type {np.std(tirages):.4f}")
cv = canvas(); d = ImageDraw.Draw(cv)
T = 520; coller(cv, img_amb, (S-T)//2, M, T, INK)
fleche(d, (S//2, M+T+W), (S//2, 760), INK)
r = 21; pas = (S-2*M-2*r)/29
for i, p in enumerate(tirages):
    x = M + r + i*pas; y = 840
    d.ellipse([x-r, y-r, x+r, y+r], fill=RED if p >= .5 else GRID, outline=RED if p >= .5 else MUTED, width=3)
d.rounded_rectangle([M, 1000, S-M, 1500], radius=40, fill=AMBER_SOFT, outline=AMBER, width=W)
pointille(d, (S//2, 900), (S//2, 1000), AMBER)
coller(cv, img_amb, 200, 1090, 320, AMBER, r=16)
for k in (1, 2): d.rounded_rectangle([200+k*400, 1090, 520+k*400, 1410], radius=16, outline=(214,142,40,110), width=W//2)
cv.save(f'{OUT}/03_douter.png')

# ---------- 4. JUSTIFIER : la tuile requete et ses cinq voisins, en deux colonnes ----------
imgs = [charge(l) for l in lignes]; vecs = similarite.extraire(reseau, imgs); index = similarite.Index()
index.ajouter(vecs, [{'i': i, 'provenance': 'prediction'} for i in range(len(lignes))])
iq = lignes.index(cible); vq = similarite.extraire(reseau, [img_cible])
vois = [v for v in index.chercher(vq, k=7)[0] if v['i'] != iq][:5]
pv = probas([imgs[v['i']] for v in vois])
print('JUSTIFIER : requete', cible['fichier'], '| voisins', [(lignes[v['i']]['classe'], round(p,2)) for v,p in zip(vois,pv)])
cv = canvas(); d = ImageDraw.Draw(cv)
Q = 620; coller(cv, img_cible, M, (S-Q)//2, Q, VIOLET)
T = 330; positions = [(800, 150), (800, 635), (800, 1120), (1170, 392), (1170, 877)]
for (v, p), (x, y) in zip(zip(vois, pv), positions):
    d.line([(M+Q+W//2, S//2), (x-W//2, y+T//2)], fill=LINE, width=W//2)
for (v, p), (x, y) in zip(zip(vois, pv), positions):
    coller(cv, imgs[v['i']], x, y, T, INK, w=W//2+1, r=16)
    c = RED if p >= .5 else GREEN
    d.ellipse([x+T//2-18, y+T+22, x+T//2+18, y+T+58], fill=c)
cv.save(f'{OUT}/04_justifier.png')
print('ecrit dans', OUT)
