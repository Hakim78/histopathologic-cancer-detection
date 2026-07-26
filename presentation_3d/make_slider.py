"""
Slider avant/apres facon Owkin HistoPLUS, sur des donnees REELLES du projet :
lame Camelyon16 test_064 -> tissu H&E brut  |  carte d'attention du modele ABMIL + UNI.

Sorties : slider_test_064.gif (anime, curseur qui balaie) + slider_test_064.html (interactif).
Aucune dependance lourde : PIL uniquement.
"""
import os
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "figures_v2", "wsi")
OUT = os.path.join(ROOT, "presentation_3d", "slider")
os.makedirs(OUT, exist_ok=True)

LEFT_IMG = os.path.join(SRC, "overlay_test_064.png")    # figure 2 panneaux : tissu | attention
RIGHT_IMG = os.path.join(SRC, "overlay_test_064.png")   # attention superposee

CREAM = (250, 247, 240)
INK = (43, 43, 43)
GREY = (120, 120, 120)
RED = (200, 58, 38)
TEAL = (31, 138, 138)
W = 1280


def font(sz, bold=False):
    for p in ([r"C:\Windows\Fonts\arialbd.ttf"] if bold else [r"C:\Windows\Fonts\arial.ttf"]):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def chip(d, xy, text, f, fg=INK, bg=(255, 255, 255), pad=9, radius=6):
    x, y = xy
    bb = d.textbbox((0, 0), text, font=f)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    d.rounded_rectangle((x, y, x + w + 2 * pad, y + h + 2 * pad), radius=radius,
                        fill=bg, outline=(225, 220, 210))
    d.text((x + pad, y + pad - bb[1]), text, font=f, fill=fg)
    return w + 2 * pad, h + 2 * pad


# ---------- chargement + recadrage identique des deux vues ----------
assert os.path.exists(LEFT_IMG) and os.path.exists(RIGHT_IMG), "images source introuvables"
L = Image.open(LEFT_IMG).convert("RGB")
R = Image.open(RIGHT_IMG).convert("RGB")

# bornes des 2 panneaux MESUREES sur la figure (panneaux identiques, alignement garanti)
LBOX = (30, 215, 1290, 1420)     # panneau gauche : tissu H&E (hors titres)
RBOX = (1457, 215, 2717, 1420)   # panneau droit  : attention (hors titres)
src = Image.open(RIGHT_IMG).convert("RGB")
L2 = src.crop(LBOX)
R = src.crop(RBOX)
assert L2.size == R.size, "panneaux de tailles differentes"

W = 900                                    # compact : GIF leger
H = int(W * L2.size[1] / L2.size[0])
L2 = L2.resize((W, H), Image.LANCZOS)
R = R.resize((W, H), Image.LANCZOS)

BAR = 52          # bandeau legende en haut
FOOT = 46         # bandeau note en bas
f_lbl = font(22, True)
f_leg = font(19)
f_note = font(17)


def compose(split_x):
    """Une frame : gauche = H&E, droite = attention, separees par le curseur."""
    canvas = Image.new("RGB", (W, H + BAR + FOOT), CREAM)
    frame = L2.copy()
    frame.paste(R.crop((split_x, 0, W, H)), (split_x, 0))
    canvas.paste(frame, (0, BAR))
    d = ImageDraw.Draw(canvas)

    # bandeau legende
    d.rectangle((0, 0, W, BAR), fill=CREAM)
    lx = 18
    for col, txt in [(RED, "attention forte"), ((235, 170, 120), "attention faible"),
                     ((185, 199, 214), "tissu sans attention")]:
        d.ellipse((lx, BAR // 2 - 7, lx + 14, BAR // 2 + 7), fill=col, outline=(120, 110, 100))
        d.text((lx + 22, BAR // 2 - 10), txt, font=f_leg, fill=INK)
        lx += 24 + d.textlength(txt, font=f_leg) + 30
    ttl = "Camelyon16  -  lame test_064"
    d.text((W - d.textlength(ttl, font=f_lbl) - 18, BAR // 2 - 11), ttl, font=f_lbl, fill=GREY)

    # curseur
    d.line((split_x, BAR, split_x, BAR + H), fill=(255, 255, 255), width=4)
    d.line((split_x, BAR, split_x, BAR + H), fill=(150, 150, 150), width=1)
    cy = BAR + H // 2
    d.ellipse((split_x - 17, cy - 17, split_x + 17, cy + 17), fill=(255, 255, 255),
              outline=(170, 170, 170), width=2)
    d.polygon([(split_x - 9, cy), (split_x - 3, cy - 5), (split_x - 3, cy + 5)], fill=(90, 90, 90))
    d.polygon([(split_x + 9, cy), (split_x + 3, cy - 5), (split_x + 3, cy + 5)], fill=(90, 90, 90))

    # etiquettes des deux cotes
    chip(d, (16, BAR + 14), "H&E", f_lbl, INK)
    tw = d.textlength("Attention du modele", font=f_lbl)
    chip(d, (W - tw - 40, BAR + 14), "Attention du modele", f_lbl, RED)

    # bandeau note (honnetete scientifique)
    d.rectangle((0, BAR + H, W, BAR + H + FOOT), fill=CREAM)
    note = ("ABMIL + UNI  -  AUC test 0.9954 ± 0.0039   |   "
            "carte d'attention du modele, non validee contre les annotations lesionnelles")
    d.text((18, BAR + H + 14), note, font=f_note, fill=GREY)
    return canvas


# ---------- GIF anime : le curseur balaie ----------
frames = []
seq = list(range(70, W - 70, 58)) + list(range(W - 70, 70, -58))
for x in seq:
    frames.append(compose(x))
frames = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
frames[0].save(os.path.join(OUT, "slider_test_064.gif"), save_all=True,
               append_images=frames[1:], duration=110, loop=0, optimize=True, disposal=2)
print("GIF :", os.path.join(OUT, "slider_test_064.gif"), len(frames), "frames")

# images fixes pour le HTML
L2.save(os.path.join(OUT, "he.jpg"), quality=88)
R.save(os.path.join(OUT, "attention.jpg"), quality=88)

# ---------- version HTML interactive ----------
html = """<!doctype html><meta charset="utf-8">
<title>Camelyon16 test_064 - H&E vs attention du modele</title>
<style>
 body{margin:0;background:#faf7f0;font-family:Arial,Helvetica,sans-serif;color:#2b2b2b}
 .wrap{max-width:1280px;margin:24px auto;padding:0 16px}
 .legend{display:flex;gap:26px;align-items:center;margin:0 0 12px;font-size:15px;flex-wrap:wrap}
 .dot{width:14px;height:14px;border-radius:50%;display:inline-block;margin-right:8px;
      border:1px solid #8a8a8a;vertical-align:-2px}
 .box{position:relative;overflow:hidden;border-radius:6px;user-select:none;cursor:ew-resize}
 .box img{display:block;width:100%}
 .top{position:absolute;inset:0;overflow:hidden}
 .top img{position:absolute;top:0;right:0;height:100%;width:auto;max-width:none}
 .bar{position:absolute;top:0;bottom:0;width:3px;background:#fff;box-shadow:0 0 0 1px #aaa}
 .knob{position:absolute;top:50%;width:34px;height:34px;margin:-17px 0 0 -17px;border-radius:50%;
       background:#fff;border:2px solid #aaa;display:flex;align-items:center;justify-content:center;
       font-size:13px;color:#555}
 .tag{position:absolute;top:14px;background:#fff;border:1px solid #e1dcd2;border-radius:6px;
      padding:7px 11px;font-weight:bold;font-size:15px}
 .note{margin-top:12px;font-size:14px;color:#787878}
</style>
<div class="wrap">
 <div class="legend">
   <span><i class="dot" style="background:#c83a26"></i>attention forte</span>
   <span><i class="dot" style="background:#eba878"></i>attention faible</span>
   <span><i class="dot" style="background:#b9c7d6"></i>tissu sans attention</span>
   <span style="margin-left:auto;color:#888"><b>Camelyon16 - lame test_064</b></span>
 </div>
 <div class="box" id="box">
   <img src="he.jpg" alt="H&E">
   <div class="top" id="top"><img src="attention.jpg" alt="attention"></div>
   <div class="bar" id="bar"></div><div class="knob" id="knob">&#9664;&#9654;</div>
   <div class="tag" style="left:14px">H&amp;E</div>
   <div class="tag" style="right:14px;color:#c83a26">Attention du modele</div>
 </div>
 <p class="note">ABMIL + UNI &middot; AUC test 0.9954 &plusmn; 0.0039 (5 plis, 129 lames) &middot;
 carte d'attention du modele, non validee contre les annotations lesionnelles.</p>
</div>
<script>
const box=document.getElementById('box'),top_=document.getElementById('top'),
      bar=document.getElementById('bar'),knob=document.getElementById('knob');
function set(p){p=Math.max(2,Math.min(98,p));top_.style.width=(100-p)+'%';
  top_.style.left=p+'%';bar.style.left=p+'%';knob.style.left=p+'%';}
function ev(e){const r=box.getBoundingClientRect();
  const x=(e.touches?e.touches[0].clientX:e.clientX)-r.left;set(x/r.width*100);}
let down=false;
box.addEventListener('mousedown',e=>{down=true;ev(e)});
window.addEventListener('mouseup',()=>down=false);
window.addEventListener('mousemove',e=>{if(down)ev(e)});
box.addEventListener('touchstart',ev);box.addEventListener('touchmove',ev);
set(50);
</script>
"""
with open(os.path.join(OUT, "slider_test_064.html"), "w", encoding="utf-8") as f:
    f.write(html)
print("HTML:", os.path.join(OUT, "slider_test_064.html"))
print("DONE")
