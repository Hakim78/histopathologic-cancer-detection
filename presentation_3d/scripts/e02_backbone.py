import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edu_common as E

NAME = "edu_02"
ENGINE = os.environ.get("ENGINE", "CYCLES")
SAMPLES = int(os.environ.get("SAMPLES", "64"))
TEX = os.path.join(E.HERE, "tex")

YAW = -22          # angle 3/4 : on voit la FACE des feature maps
E.reset(); E.setup(ENGINE, SAMPLES); E.lights()
E.freestyle(1.05)
E.set_cam_yaw(YAW)   # les labels pivotent pour rester face camera

m_k = E.mat("kern", E.BLUE_K, 0.5)
m_line = E.mat("ln", E.GREY, 0.7)
m_teal = E.mat("teal", E.TEAL, 0.45)

LBL_Z = -2.75
DIM_Z = -3.32
KER_Z = -1.85


def label(key, x, title, dim=None, color=None):
    E.text("l" + key, title, (x, 0, LBL_Z), 0.30, color or E.INK, bold=True)
    if dim:
        E.text("d" + key, dim, (x, 0, DIM_Z), 0.235, E.GREY, mono=True)


# ---------------- ENTREE : VRAIE tuile H&E ----------------
X_IN = -8.6
m_he = E.mat_image("he", os.path.join(TEX, "slide.png"), 0.55)
E.slab("in_img", (X_IN + 0.16, 0, 0), (0.09, 2.7, 2.7), m_he)
for k, c in enumerate([E.BLUE_IN, E.GREEN_IN, E.RED_IN]):
    E.slab(f"in_c{k}", (X_IN - 0.16 + k * 0.10, 0, 0), (0.06, 2.7, 2.7),
           E.mat(f"inm{k}", c, 0.45))
label("in", X_IN, "Entrée", "96 x 96 x 3")
E.text("in_note", "tuile H&E", (X_IN, 0, 1.72), 0.235, E.GREY)

# ---------------- STEM ----------------
X_STEM = -6.5
E.slab("stem", (X_STEM, 0, 0), (0.34, 2.7, 2.7), m_teal)
#E.grid_lines("gstem", X_STEM + 0.18, 2.7, 6, E.mat("gsm", E.hexcol('0E6B6B'), 0.6))
label("stem", X_STEM, "Stem", "conv 4x4  s4", E.TEAL)
# pas de noyau depthwise sous le stem : c'est une conv dense 4x4
E.dotted((X_IN + 0.45, 0, 0), (X_STEM - 0.22, 0, 0), m_line, 7)

# ---------------- 4 STAGES (feature maps texturees) ----------------
# (x, cote, nb dalles, spatial, canaux, blocs, echelle bruit, cellules de la dalle avant)
stages = [
    (-4.3, 2.34, 5,  "24 x 24", 96,  3, 8.0,  8),
    (-1.6, 1.74, 7,  "12 x 12", 192, 3, 11.0, 6),
    (1.0,  1.26, 9,  "6 x 6",   384, 9, 15.0, 6),
    (3.4,  0.88, 12, "3 x 3",   768, 3, 20.0, 3),
]
prev_end = X_STEM + 0.22
for i, (x, side, nb, sp, ch, blocks, nscale, ncell) in enumerate(stages, 1):
    total = (nb - 1) * 0.086
    x0 = x - total / 2
    for k in range(nb - 1):          # dalles du fond : motif d'activation
        mm = E.mat_featuremap(f"fm{i}_{k}", seed=i * 7 + k, scale=nscale)
        E.slab(f"s{i}_{k}", (x0 + k * 0.086, 0, 0), (0.058, side, side), mm)
    # dalle AVANT : vraies cellules d'activation (le detail visible)
    E.cell_grid(f"cg{i}", x0 + (nb - 1) * 0.086, side, ncell, 0.062, seed=i * 13)
    label(f"s{i}", x, f"Stage {i}", f"{sp} x {ch}")
    E.text(f"nb{i}", f"{blocks} blocs", (x, 0, 1.62), 0.225, E.GREY)
    # noyaux depthwise : uniquement sous les 4 stages (pas sous l'entree ni le stem)
    E.kernel_patches(f"k{i}", x, KER_Z, 3, 0.28, 0.38, m_k)
    E.dotted((prev_end, 0, 0), (x0 - 0.04, 0, 0), m_line, 6)
    # couche de downsampling : elle appartient a l'ENTREE du stage (stages 2, 3 et 4)
    if i > 1:
        xd = x0 - 0.30
        E.slab(f"dsb{i}", (xd, 0, 0), (0.16, side * 1.30, side * 1.30),
               E.mat(f"dsm{i}", E.TEAL, 0.45))
        E.text(f"ds{i}", "downsampling", (xd, 0, -1.28), 0.185, E.TEAL)
        E.text(f"dsv{i}", "conv 2x2  s2", (xd, 0, -1.52), 0.175, E.GREY, mono=True)
    prev_end = x0 + total + 0.09

# legende generale : le noyau depthwise concerne TOUS les stages
E.text("dwlg", "chaque stage :  noyau depthwise 7x7 (padding 3)", (-8.6, 0, KER_Z - 0.62),
       0.225, E.BLUE_D, align='LEFT')
E.slab("dwsw", (-8.95, 0, KER_Z - 0.62), (0.05, 0.22, 0.22), m_k)

# ---------------- GAP + vecteur ----------------
X_GAP = 5.1
E.slab("gap", (X_GAP, 0, 0), (0.24, 0.88, 0.88), m_teal)
label("gap", X_GAP, "GAP", "moyenne", E.TEAL)
E.dotted((prev_end, 0, 0), (X_GAP - 0.16, 0, 0), m_line, 5)

X_VEC = 6.7
E.slab("vec", (X_VEC, 0, 0), (0.18, 0.38, 2.6), E.mat("vm", E.ORANGE, 0.42))
for k in range(11):
    E.slab(f"vs{k}", (X_VEC + 0.10, 0, -1.18 + k * 0.236), (0.035, 0.40, 0.05),
           E.mat(f"vsm{k}", E.ORANGE_D, 0.5), bevel=0)
label("vec", X_VEC, "Vecteur", "768")
E.dotted((X_GAP + 0.16, 0, 0), (X_VEC - 0.14, 0, 0), m_line, 5)

# ---------------- titre ----------------
E.text("title", "ConvNeXt-Tiny  -  backbone convolutif", (-1.0, 0, 3.65), 0.50, E.INK, bold=True)
E.text("sub", "la surface spatiale diminue, le nombre de canaux augmente",
       (-1.0, 0, 3.05), 0.265, E.GREY)

E.camera(target=(-1.0, 0, 0.05), radius=26.0, height=0.0, lens=48, yaw=YAW,
         ortho=True, ortho_scale=19.5,
         animate=(os.environ.get("DO_MP4") == "1"), orbit_deg=7)
print("PNG", os.path.exists(E.render_png(NAME)))
if os.environ.get("DO_MP4") == "1":
    E.animate_flow(total=300, build_frac=0.72, dur=14)
    E.flow_pulse(-8.6, 6.7, 0.0, total=300, cycles=3)
if os.environ.get("DO_MP4") == "1":
    print("MP4", os.path.exists(E.render_mp4(NAME)))
E.save_blend(NAME)
print("DONE")
