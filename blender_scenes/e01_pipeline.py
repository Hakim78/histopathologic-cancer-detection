import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edu_common as E

NAME = "edu_01"
YAW = -22
TEX = os.path.join(E.HERE, "tex")
E.reset(); E.setup(os.environ.get("ENGINE", "CYCLES"), int(os.environ.get("SAMPLES", "48")))
E.lights(); E.freestyle(1.05); E.set_cam_yaw(YAW)

m_line = E.mat("ln", E.GREY, 0.7)
m_teal = E.mat("teal", E.TEAL, 0.45)
m_or = E.mat("or", E.ORANGE, 0.42)
LBL_Z, DIM_Z = -2.75, -3.32


def label(k, x, t, d=None, c=None):
    E.text("l" + k, t, (x, 0, LBL_Z), 0.30, c or E.INK, bold=True)
    if d:
        E.text("d" + k, d, (x, 0, DIM_Z), 0.235, E.GREY, mono=True)


# entree : vraie tuile H&E
X_IN = -8.4
E.slab("in", (X_IN, 0, 0), (0.10, 2.6, 2.6), E.mat_image("he", os.path.join(TEX, "he_0.png"), 0.55))
label("in", X_IN, "Patch", "96 x 96 x 3")

# backbone : pile compacte
X_BB = -5.2
for k in range(7):
    E.slab(f"bb{k}", (X_BB - 0.24 + k * 0.08, 0, 0), (0.06, 2.3, 2.3),
           E.mat_featuremap(f"bbm{k}", seed=k * 3, scale=10))
E.cell_grid("bbc", X_BB + 0.32, 2.3, 6, 0.06, seed=4)
label("bb", X_BB, "Backbone", "ConvNeXt-Tiny", E.TEAL)
E.text("bbn", "4 stages", (X_BB, 0, 1.45), 0.225, E.GREY)

# GAP
X_GAP = -2.3
E.slab("gap", (X_GAP, 0, 0), (0.26, 0.95, 0.95), m_teal)
label("gap", X_GAP, "GAP", "moyenne spatiale", E.TEAL)

# vecteur 768
X_VEC = -0.5
E.slab("vec", (X_VEC, 0, 0), (0.18, 0.40, 2.6), m_or)
for k in range(11):
    E.slab(f"vs{k}", (X_VEC + 0.10, 0, -0.58 + k * 0.118), (0.035, 0.42, 0.05),
           E.mat(f"vsm{k}", E.ORANGE_D, 0.5), bevel=0)
label("vec", X_VEC, "Vecteur", "768")

# tete MLP
X_MLP = 2.2
E.slab("mlp", (X_MLP, 0, 0), (0.55, 1.5, 2.1), E.mat("mlpm", E.hexcol('E8B45A'), 0.42))
label("mlp", X_MLP, "Tête MLP", "768 - 256 - 1")
E.text("mlpn", "résiduelle", (X_MLP, 0, 1.28), 0.225, E.GREY)

# sortie sigmoide
X_OUT = 4.9
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.52, location=(X_OUT, 0, 0), segments=32, ring_count=16)
o = bpy.context.active_object; o.name = "out"
bpy.ops.object.shade_smooth()
E.setmat(o, E.mat("outm", E.hexcol('E8503A'), 0.35))
label("out", X_OUT, "P(cancer)", "sigmoïde", E.hexcol('C23A26'))

# liaisons
for a, b in [(X_IN + 0.4, X_BB - 0.6), (X_BB + 0.7, X_GAP - 0.25), (X_GAP + 0.25, X_VEC - 0.2),
             (X_VEC + 0.2, X_MLP - 0.45), (X_MLP + 0.45, X_OUT - 0.55)]:
    E.dotted((a, 0, 0), (b, 0, 0), m_line, 6)

E.text("title", "Pipeline de détection  -  du patch à la probabilité", (-1.6, 0, 3.55), 0.50, E.INK, bold=True)
E.text("sub", "une tuile histopathologique 96x96 traverse le réseau et ressort en probabilité de cancer",
       (-1.6, 0, 2.98), 0.255, E.GREY)

E.camera(target=(-1.6, 0, 0.0), radius=26, height=0.0, lens=48, yaw=YAW,
         ortho=True, ortho_scale=18.5,
         animate=(os.environ.get("DO_MP4") == "1"), orbit_deg=7)
print("PNG", os.path.exists(E.render_png(NAME)))
if os.environ.get("DO_MP4") == "1":
    E.animate_flow(total=300, build_frac=0.72, dur=14)
    E.flow_pulse(-8.4, 4.9, 0.0, total=300, cycles=3)
if os.environ.get("DO_MP4") == "1":
    print("MP4", os.path.exists(E.render_mp4(NAME)))
E.save_blend(NAME)
print("DONE")
