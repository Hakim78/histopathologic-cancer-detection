"""Les quatre vignettes animees, rendues image par image avec le code des PNG.

Pourquoi pas un generateur video : il redessine le tissu, invente des cellules, impose
son cadrage et son fond. Ici chaque image est dessinee par le meme code que la vignette
fixe : tissu strictement fige, palette identique, format carre, et la DERNIERE image de
chaque video est reecrite comme PNG de la slide, donc video et image fixe coincident.

Les tirages et les tuiles choisies sont conserves dans animation_data.json : une fois
tires, ils ne changent plus d'une execution a l'autre, et --seule permet de reencoder
une seule etape sans toucher aux autres.

Sorties, par etape : un MP4 carre 1600 px sur fond couleur de slide (--fond pour la
changer), et un WebM VP9 a fond transparent si l'encodeur est disponible.
"""
import argparse, csv, json, math, os, subprocess, sys
from collections import deque
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, '.')
from pathos import inference, modele, similarite, lame as module_lame
from pathos.modele import activer_dropout_seul

S = 1600; W = 8; M = 100; FPS = 30
D = 'donnees/camelyon17/tuiles_f4'; OUT = 'figures_v2/vignettes'; os.makedirs(OUT, exist_ok=True)
LAME_064 = 'donnees/camelyon16/lames/test_064.tif'
DATA = f'{OUT}/animation_data.json'
INK=(49,64,77,255); MUTED=(138,151,162,255); GRID=(223,227,230,255); LINE=(198,193,220,255)
VIOLET=(111,66,245,255); RED=(192,80,77,255); GREEN=(63,143,90,255); AMBER=(214,142,40,255)
AMBER_SOFT=(253,244,227,255); WHITE=(255,255,255,255)
try:
    FONT = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 92)
    FONT_S = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 60)
    FONT_B = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 64)
except Exception:
    FONT = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 92)
    FONT_S = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 60)
    FONT_B = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 64)

lisse = lambda u: u*u*(3-2*u)
def part(t, t0, t1):
    if t <= t0: return 0.0
    if t >= t1: return 1.0
    return (t-t0)/(t1-t0)
def lerp(a, b, u): return tuple(int(x+(y-x)*u) for x, y in zip(a, b))

def canvas(): return Image.new('RGBA', (S, S), (0, 0, 0, 0))
def tuile_rgba(img, t, r=20):
    im = Image.fromarray(img).convert('RGBA').resize((t, t), Image.NEAREST)
    m = Image.new('L', (t, t), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, t-1, t-1], radius=r, fill=255)
    im.putalpha(m); return im
def cadre(d, x, y, t, couleur, w=W, r=20):
    d.rounded_rectangle([x-w//2, y-w//2, x+t+w//2, y+t+w//2], radius=r+w//2, outline=couleur, width=w)
def polyligne_partielle(d, pts, prog, couleur, w):
    longs = [math.dist(pts[i], pts[i+1]) for i in range(len(pts)-1)]
    reste = sum(longs)*prog
    for (p0, p1), L in zip(zip(pts, pts[1:]), longs):
        if reste <= 0: break
        f = min(1.0, reste/L); x0, y0 = p0; x1, y1 = p1
        d.line([p0, (x0+(x1-x0)*f, y0+(y1-y0)*f)], fill=couleur, width=w); reste -= L
def pointille_partiel(d, p0, p1, prog, couleur, w=W//2, seg=22, trou=18):
    x0, y0 = p0; x1, y1 = p1; L = math.dist(p0, p1); ux, uy = (x1-x0)/L, (y1-y0)/L
    lim = L*prog; s = 0
    while s < lim:
        e = min(s+seg, lim); d.line([(x0+ux*s, y0+uy*s), (x0+ux*e, y0+uy*e)], fill=couleur, width=w); s += seg+trou

# ================= donnees reelles, tirees une fois puis conservees =================
lignes = list(csv.DictReader(open(D+'/manifeste.csv', encoding='utf-8')))
par_fichier = {l['fichier']: l for l in lignes}
charge = lambda l: np.load(os.path.join(D, l['fichier']))
reseau, _ = modele.charger(appareil='cpu'); moteur = inference.MoteurLocal(reseau, appareil='cpu', lot=32)
def probas(imgs, tta=True):
    out = []
    for i in range(0, len(imgs), 32): out += [p.probabilite for p in moteur.predire(imgs[i:i+32], tta=tta, incertitude=False)]
    return out

itc = [l for l in lignes if l['classe']=='itc' and float(l['taille_lesion_mm'])<=0.2]
neg = [l for l in lignes if l['classe']=='negative']

anciennes = {}
if os.path.exists(DATA):
    try: anciennes = json.load(open(DATA, encoding='utf-8'))
    except Exception: anciennes = {}

if anciennes.get('detecter', {}).get('tuile') in par_fichier:
    cible = par_fichier[anciennes['detecter']['tuile']]
else:
    cible = min(itc, key=lambda l: abs(float(l['taille_lesion_mm'])-0.0583) + (0 if l['lame']=='patient_086_node_0' else 1))
img_cible = charge(cible); p_cible = probas([img_cible])[0]

if anciennes.get('douter', {}).get('tuile') in par_fichier and anciennes['douter'].get('tirages'):
    amb = par_fichier[anciennes['douter']['tuile']]; tirages = anciennes['douter']['tirages']
else:
    cand = itc + neg[:300]; pc = probas([charge(l) for l in cand], tta=False)
    amb = cand[int(np.argmin([abs(p-.5) for p in pc]))]
    tens = inference._en_tenseur([charge(amb)]); activer_dropout_seul(reseau)
    with torch.no_grad(): tirages = [float(torch.sigmoid(reseau(tens).squeeze(1))[0]) for _ in range(30)]
    reseau.eval()
img_amb = charge(amb)

if all(v[0] in par_fichier for v in anciennes.get('justifier', {}).get('voisins', [])) and anciennes.get('justifier', {}).get('voisins'):
    fichiers_vois = [v[0] for v in anciennes['justifier']['voisins']]
else:
    imgs_tous = [charge(l) for l in lignes]; vecs = similarite.extraire(reseau, imgs_tous)
    index = similarite.Index(); index.ajouter(vecs, [{'i': i, 'provenance': 'prediction'} for i in range(len(lignes))])
    iq = lignes.index(cible); vq = similarite.extraire(reseau, [img_cible])
    fichiers_vois = [lignes[v['i']]['fichier'] for v in index.chercher(vq, k=7)[0] if v['i'] != iq][:5]
imgs_vois = [charge(par_fichier[f]) for f in fichiers_vois]
pv = probas(imgs_vois)

json.dump({'detecter': {'tuile': cible['fichier'], 'p': round(p_cible, 4)},
           'douter': {'tuile': amb['fichier'], 'tirages': [round(t, 4) for t in tirages],
                      'libelle_interface': 'Indecis'},
           'justifier': {'requete': cible['fichier'],
                         'voisins': [[f, round(p, 4)] for f, p in zip(fichiers_vois, pv)]}},
          open(DATA, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print(f"donnees : detecter p={p_cible:.3f} | douter {sum(t>=.5 for t in tirages)}/30 au-dessus de 0,50 | 5 voisins")

# ================= scene 1 : DETECTER, 6 s =================
DET = {'T': 980, 'y': 170}
DET['x'] = (S-DET['T'])//2
DET['tuile'] = tuile_rgba(img_cible, DET['T'])
DET['rayon'] = int(DET['T'] * float(cible['taille_lesion_mm']) * 1000 / 96 / 2)
DET['actif'] = p_cible >= .5

def rendre_detecter(t):
    cv = canvas(); d = ImageDraw.Draw(cv)
    T, x, y = DET['T'], DET['x'], DET['y']
    cv.paste(DET['tuile'], (x, y), DET['tuile'])
    u = lisse(part(t, 4.5, 5.0))
    cadre(d, x, y, T, lerp(MUTED, RED if DET['actif'] else GREEN, u))
    sweep = 360 * lisse(part(t, 1.0, 3.0)); r = DET['rayon']; cx, cy = S//2, y+T//2
    for a in range(0, 360, 14):
        fin = min(a+7, sweep)
        if a < sweep: d.arc([cx-r, cy-r, cx+r, cy+r], start=a-90, end=fin-90, fill=INK, width=6)
    xa = 430 + (1 if DET['actif'] else 0)*740
    pts = [(S//2, y+T+W//2), (S//2, 1195), (xa, 1195), (xa, 1240)]
    polyligne_partielle(d, pts, lisse(part(t, 3.0, 4.5)), INK, W//2)
    for i, (mot, actif) in enumerate([('sain', not DET['actif']), ('tumeur', DET['actif'])]):
        ccx = 430 + i*740; box = [ccx-200, 1240, ccx+200, 1400]
        coul = GREEN if mot == 'sain' else RED
        if actif and u > 0:
            d.rounded_rectangle(box, radius=80, fill=lerp((0,0,0,0), coul, u), outline=lerp(MUTED, coul, u), width=W)
            texte = lerp(MUTED, WHITE, u)
        else:
            d.rounded_rectangle(box, radius=80, outline=MUTED, width=W); texte = MUTED
        tw = d.textlength(mot, font=FONT); d.text((ccx-tw/2, 1320-56), mot, font=FONT, fill=texte)
    return cv

# ================= scene 2 : ETENDRE, 8 s =================
z = np.load('evaluation_pro/wsi_step2_cv/heatmap_input_test_064.npz')
coords = z['coords'].astype(int); att = z['attention']; ps = int(z['patch_size'])
src = module_lame.ouvrir(LAME_064)
with src:
    x0, y0 = coords.min(0) - ps; x1, y1 = coords.max(0) + 2*ps
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(src.largeur, x1), min(src.hauteur, y1)
    niveau, ech = 0, 1.0
    for n in range(src.niveaux):
        e = src._lame.level_downsamples[n]
        if max((x1-x0), (y1-y0)) / e >= 1400: niveau, ech = n, e
    vue = src._lame.read_region((int(x0), int(y0)), niveau,
                                (int((x1-x0)/ech), int((y1-y0)/ech))).convert('RGB')
lw, lh = vue.size; sc = min((S-2*M)/lw, (S-2*M)/lh)
photo = vue.resize((int(lw*sc), int(lh*sc)), Image.LANCZOS)
ETX = {'ox': (S-photo.size[0])//2, 'oy': (S-photo.size[1])//2, 'l': photo.size[0], 'h': photo.size[1]}
base_et = canvas()
mp = Image.new('L', photo.size, 0); ImageDraw.Draw(mp).rounded_rectangle([0,0,photo.size[0]-1,photo.size[1]-1], radius=28, fill=255)
base_et.paste(photo.convert('RGBA'), (ETX['ox'], ETX['oy']), mp)
def pos_et(cx, cy): return ETX['ox'] + (cx-x0)/ech*sc, ETX['oy'] + (cy-y0)/ech*sc
t_cell = ps/ech*sc
grille_layer = canvas(); dg = ImageDraw.Draw(grille_layer)
for (cx, cy) in coords:
    px, py = pos_et(cx, cy); dg.rectangle([px, py, px+t_cell, py+t_cell], outline=(49,64,77,90), width=1)
gr = {(int((cx-coords[:,0].min())//ps), int((cy-coords[:,1].min())//ps)): i for i, (cx, cy) in enumerate(coords)}
vus, marqueurs = set(), []
for cle in gr:
    if cle in vus: continue
    comp, file = [], deque([cle]); vus.add(cle)
    while file:
        c = file.popleft(); comp.append(gr[c])
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
            v = (c[0]+dx, c[1]+dy)
            if v in gr and v not in vus: vus.add(v); file.append(v)
    if len(comp) >= 5: marqueurs.append(max(comp, key=lambda i: att[i]))
marqueurs = sorted(marqueurs, key=lambda i: -att[i])[:8]

def rendre_etendre(t):
    cv = base_et.copy(); d = ImageDraw.Draw(cv, 'RGBA')
    prog = lisse(part(t, 1.0, 4.5)); scan_x = ETX['ox'] + prog*ETX['l']
    if prog > 0:
        larg = max(1, int(scan_x-ETX['ox']))
        bande = grille_layer.crop((ETX['ox'], ETX['oy'], ETX['ox']+larg, ETX['oy']+ETX['h']))
        cv.paste(bande, (ETX['ox'], ETX['oy']), bande)
        if t < 4.55:
            d.line([(scan_x, ETX['oy']), (scan_x, ETX['oy']+ETX['h'])], fill=(111,66,245,170), width=5)
    for k, i in enumerate(marqueurs):
        u = lisse(part(t, 4.5+k*0.42, 4.5+k*0.42+0.28))
        if u <= 0: continue
        px, py = pos_et(*coords[i])
        d.rectangle([px+1, py+1, px+t_cell-1, py+t_cell-1], fill=(111, 66, 245, int(140*u)))
        rr = 26*u
        d.ellipse([px+t_cell/2-rr, py+t_cell/2-rr, px+t_cell/2+rr, py+t_cell/2+rr], outline=VIOLET, width=5)
    d.rounded_rectangle([ETX['ox']-W//2, ETX['oy']-W//2, ETX['ox']+ETX['l']+W//2, ETX['oy']+ETX['h']+W//2],
                        radius=28+W//2, outline=INK, width=W)
    return cv

# ================= scene 3 : DOUTER, 11 s =================
# Les trente reponses tombent sur l'axe sain-tumeur, a leur probabilite MESUREE, et
# s'empilent sur le seuil verrouille de 0,50. L'axe va de 0 a 1 : aucun zoom qui
# exagererait la dispersion. Le mot qui apparait, « indecis », est le libelle exact de
# la galerie de confiance de l'interface (serveur.py, DEGRES).
DOU = {'T': 420, 'AX0': 235, 'AX1': 1365, 'AXY': 900, 'R': 13}
DOU['tuile'] = tuile_rgba(img_amb, DOU['T']); DOU['petite'] = tuile_rgba(img_amb, 240, r=14)
def _essaim():
    places, pos = [], []
    lanes = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7]
    pas_lane = 2*DOU['R']+4
    for p in tirages:
        x = DOU['AX0'] + p*(DOU['AX1']-DOU['AX0'])
        for lane in lanes:
            if all(abs(x-x2) >= 2*DOU['R']+3 for (x2, l2) in places if l2 == lane):
                places.append((x, lane))
                if lane >= 0: y = DOU['AXY'] - 6 - DOU['R'] - lane*pas_lane
                else: y = DOU['AXY'] + 6 + DOU['R'] + (-lane-1)*pas_lane
                pos.append((x, y)); break
    return pos
DOU['pos'] = _essaim()

def rendre_douter(t):
    cv = canvas(); d = ImageDraw.Draw(cv, 'RGBA')
    T = DOU['T']; xt = (S-T)//2
    cv.paste(DOU['tuile'], (xt, M), DOU['tuile']); cadre(d, xt, M, T, INK)
    # l'axe, ses deux mots, le seuil au centre
    d.line([(DOU['AX0'], DOU['AXY']), (DOU['AX1'], DOU['AXY'])], fill=MUTED, width=4)
    d.line([(800, DOU['AXY']-16), (800, DOU['AXY']+16)], fill=INK, width=5)
    for mot, cx, coul in [('sain', 130, GREEN), ('tumeur', 1478, RED)]:
        tw = d.textlength(mot, font=FONT_S); d.text((cx-tw/2, DOU['AXY']-34), mot, font=FONT_S, fill=coul)
    # bac de relecture
    d.rounded_rectangle([M, 1180, S-M, 1500], radius=40, fill=AMBER_SOFT, outline=AMBER, width=W)
    for k in (0, 1, 2):
        d.rounded_rectangle([200+k*310, 1220, 440+k*310, 1460], radius=16, outline=(214,142,40,110), width=W//2)
    # fleche de la tuile vers l'axe
    uf = lisse(part(t, 1.0, 1.5))
    if uf > 0:
        y1 = (M+T+W) + uf*(590-(M+T+W)); d.line([(800, M+T+W), (800, y1)], fill=INK, width=W)
        if uf >= 1: d.polygon([(800, 620), (800-17, 590), (800+17, 590)], fill=INK)
    # les trente reponses tombent a leur position mesuree
    for i, (p, (x, y)) in enumerate(zip(tirages, DOU['pos'])):
        u = lisse(part(t, 1.5+i*(5.0/30), 1.5+i*(5.0/30)+0.3))
        if u <= 0: continue
        yy = 660 + (y-660)*u; rr = DOU['R']
        coul = RED if p >= .5 else GRID; bord = RED if p >= .5 else MUTED
        d.ellipse([x-rr, yy-rr, x+rr, yy+rr], fill=coul, outline=bord, width=3)
    # le libelle de l'interface, une fois toutes les reponses tombees
    ub = lisse(part(t, 6.8, 7.3))
    if ub > 0:
        mot = 'indécis'; tw = d.textlength(mot, font=FONT_B)
        boite = [800-tw/2-46, 652, 800+tw/2+46, 748]
        d.rounded_rectangle(boite, radius=48, fill=lerp((0,0,0,0), AMBER_SOFT, ub),
                            outline=lerp((0,0,0,0), AMBER, ub), width=W//2+1)
        d.text((800-tw/2, 700-36), mot, font=FONT_B, fill=lerp((0,0,0,0), AMBER, ub))
    # mise de cote
    pointille_partiel(d, (800, 1075), (800, 1180), lisse(part(t, 7.6, 8.4)), AMBER)
    ut = lisse(part(t, 8.4, 9.2))
    if ut > 0:
        pt = DOU['petite'].copy(); pt.putalpha(pt.getchannel('A').point(lambda a: int(a*ut)))
        cv.paste(pt, (200, 1220), pt)
        d.rounded_rectangle([200-3, 1220-3, 440+3, 1460+3], radius=18, outline=lerp((0,0,0,0), AMBER, ut), width=W//2+1)
    return cv

# ================= scene 4 : JUSTIFIER, 9 s =================
JUS = {'Q': 620, 'T': 330, 'positions': [(800, 150), (800, 635), (800, 1120), (1170, 392), (1170, 877)]}
JUS['requete'] = tuile_rgba(img_cible, JUS['Q'])
JUS['cartes'] = [tuile_rgba(im, JUS['T'], r=16) for im in imgs_vois]
def rendre_justifier(t):
    cv = canvas(); d = ImageDraw.Draw(cv, 'RGBA')
    Q, T = JUS['Q'], JUS['T']; yq = (S-Q)//2
    for k, ((x, y), p) in enumerate(zip(JUS['positions'], pv)):
        t0 = 1.0 + k*1.1
        ul = lisse(part(t, t0, t0+0.35))
        if ul > 0:
            polyligne_partielle(d, [(M+Q+W//2, S//2), (x-W//2, y+T//2)], ul, LINE, W//2)
    cv.paste(JUS['requete'], (M, yq), JUS['requete'])
    ImageDraw.Draw(cv).rounded_rectangle([M-W//2, yq-W//2, M+Q+W//2, yq+Q+W//2], radius=24, outline=VIOLET, width=W)
    d = ImageDraw.Draw(cv, 'RGBA')
    for k, ((x, y), p, carte) in enumerate(zip(JUS['positions'], pv, JUS['cartes'])):
        t0 = 1.0 + k*1.1
        uc = lisse(part(t, t0+0.35, t0+0.7))
        if uc > 0:
            ct = carte.copy(); ct.putalpha(ct.getchannel('A').point(lambda a: int(a*uc)))
            cv.paste(ct, (x, y), ct)
            d.rounded_rectangle([x-2, y-2, x+T+2, y+T+2], radius=18, outline=lerp((0,0,0,0), INK, uc), width=W//2+1)
        ud = lisse(part(t, t0+0.7, t0+0.85))
        if ud > 0:
            c = RED if p >= .5 else GREEN; rr = 18*ud
            d.ellipse([x+T/2-rr, y+T+40-rr, x+T/2+rr, y+T+40+rr], fill=c)
    return cv

# ================= encodage =================
def vp9_disponible():
    try:
        s = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], capture_output=True, text=True, timeout=30)
        return 'libvpx-vp9' in s.stdout
    except Exception:
        return False

def encoder(nom, rendre, duree, fond, vp9):
    n = int(duree*FPS)
    mp4 = f'{OUT}/{nom}.mp4'; webm = f'{OUT}/{nom}.webm'
    pmp4 = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', f'{S}x{S}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium',
                             '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4], stdin=subprocess.PIPE)
    pweb = None
    if vp9:
        pweb = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba',
                                 '-s', f'{S}x{S}', '-r', str(FPS), '-i', '-', '-c:v', 'libvpx-vp9',
                                 '-pix_fmt', 'yuva420p', '-b:v', '0', '-crf', '26', '-row-mt', '1',
                                 '-auto-alt-ref', '0', webm], stdin=subprocess.PIPE)
    fond_img = Image.new('RGBA', (S, S), fond)
    for i in range(n):
        frame = rendre(i/FPS)
        pmp4.stdin.write(Image.alpha_composite(fond_img, frame).convert('RGB').tobytes())
        if pweb: pweb.stdin.write(frame.tobytes())
    pmp4.stdin.close(); pmp4.wait()
    if pweb: pweb.stdin.close(); pweb.wait()
    # la vignette fixe de la slide est la derniere image de la video : les deux coincident
    rendre(duree).save(f'{OUT}/{nom.split("_anim")[0]}.png')
    tailles = f"{os.path.getsize(mp4)//1024} Ko mp4" + (f" | {os.path.getsize(webm)//1024} Ko webm" if pweb else '')
    print(f'{nom} : {n} images, {tailles}')

SCENES = {'detecter': ('01_detecter_anim', rendre_detecter, 6.0),
          'etendre': ('02_etendre_anim', rendre_etendre, 8.0),
          'douter': ('03_douter_anim', rendre_douter, 11.0),
          'justifier': ('04_justifier_anim', rendre_justifier, 9.0)}

if __name__ == '__main__':
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument('--fond', default='#f5f4f6', help='couleur de fond du MP4, hex')
    parseur.add_argument('--seule', default='tout', choices=list(SCENES) + ['tout'])
    args = parseur.parse_args()
    fond = tuple(int(args.fond.lstrip('#')[i:i+2], 16) for i in (0, 2, 4)) + (255,)
    vp9 = vp9_disponible()
    print('encodeur VP9 alpha :', 'oui' if vp9 else 'non, MP4 seulement')
    voulues = list(SCENES) if args.seule == 'tout' else [args.seule]
    with torch.no_grad():
        for cle in voulues:
            nom, rendre, duree = SCENES[cle]
            encoder(nom, rendre, duree, fond, vp9)
    print('termine')
