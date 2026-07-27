import bpy, os, sys, math, mathutils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edu_common as E

NAME = "edu_04"
YAW = -16
TEX = os.path.join(E.HERE, "tex")
E.reset(); E.setup(os.environ.get("ENGINE", "CYCLES"), int(os.environ.get("SAMPLES", "48")))
E.lights(); E.freestyle(1.0); E.set_cam_yaw(YAW)

m_line = E.mat("ln", E.GREY, 0.7)
m_teal = E.mat("teal", E.TEAL, 0.45)

# 5 vues de la MEME tuile H&E, transformees (rotation reelle de l'objet)
views = [
    ("original",   (0, 0, 0)),
    ("flip H",     (0, math.pi, 0)),
    ("flip V",     (math.pi, 0, 0)),
    ("rotation 90", (0, 0, 0)),
    ("transposée", (math.pi, math.pi, 0)),
]
X_V = -6.2
zs = [2.55, 1.28, 0.0, -1.28, -2.55]
probs = ["0.982", "0.979", "0.985", "0.977", "0.981"]
m_he = E.mat_image("he", os.path.join(TEX, "he_1.png"), 0.55)

# tuiles FACE a la camera (fines en Y) ; la transformation est indiquee par un
# marqueur de coin qui se deplace, pas par une rotation de l'objet (sinon vue de tranche)
corner = {"original": (-1, 1), "flip H": (1, 1), "flip V": (-1, -1),
          "rotation 90": (1, -1), "transposée": (1, 1)}
m_mark = E.mat("mark", E.TEAL, 0.4)
for (nm, _r), z, p in zip(views, zs, probs):
    key = nm.replace(" ", "")
    E.slab("v" + key, (X_V, 0, z), (1.15, 0.09, 1.15), m_he)
    cy, cz = corner[nm]
    E.slab("mk" + key, (X_V + cy * 0.44, -0.08, z + cz * 0.44), (0.17, 0.05, 0.17), m_mark)
    E.text("t" + key, nm, (X_V - 1.15, 0, z), 0.245, E.INK, align='RIGHT')
    E.text("p" + key, p, (X_V + 1.30, 0, z), 0.245, E.ORANGE_D, mono=True)
    E.dotted((X_V + 0.75, 0, z), (-1.6, 0, 0.0), m_line, 7)

E.text("hdr_v", "5 vues géométriques", (X_V - 0.55, 0, 3.42), 0.285, E.INK, bold=True)
E.text("hdr_p", "P(cancer)", (X_V + 1.30, 0, 3.42), 0.255, E.ORANGE_D, bold=True)

# moyenne
X_AVG = -1.0
E.slab("avg", (X_AVG, 0, 0), (0.42, 1.5, 1.5), m_teal)
E.text("avgt", "moyenne", (X_AVG, 0, -1.35), 0.285, E.TEAL, bold=True)
E.text("avgf", "(p1 + ... + p5) / 5", (X_AVG, 0, -1.85), 0.225, E.GREY, mono=True)

# resultat
X_OUT = 1.9
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.55, location=(X_OUT, 0, 0), segments=28, ring_count=14)
o = bpy.context.active_object; o.name = "out"; bpy.ops.object.shade_smooth()
E.setmat(o, E.mat("outm", E.hexcol('E8503A'), 0.35))
E.text("outt", "prédiction TTA", (X_OUT, 0, -1.35), 0.285, E.hexcol('C23A26'), bold=True)
E.dotted((X_AVG + 0.25, 0, 0), (X_OUT - 0.6, 0, 0), m_line, 5)

# gain mesure (chiffres reels du test verrouille)
E.text("g1", "AUC  sans TTA", (5.0, 0, 0.95), 0.265, E.GREY)
E.text("g2", "0.9974", (5.0, 0, 0.42), 0.42, E.GREY, mono=True)
E.text("g3", "AUC  avec TTA x5", (5.0, 0, -0.45), 0.265, E.INK, bold=True)
E.text("g4", "0.9979", (5.0, 0, -1.0), 0.46, E.hexcol('C23A26'), mono=True, bold=True)
E.line((3.7, 0, 0.05), (6.3, 0, 0.05), 0.012, m_line)

E.text("title", "Test Time Augmentation  -  5 vues, une seule prédiction", (-0.6, 0, 4.28), 0.44, E.INK, bold=True)
E.text("sub", "la même tuile est vue sous 5 transformations ; les probabilités sont moyennées",
       (-0.6, 0, 3.86), 0.24, E.GREY)

E.camera(target=(-0.6, 0, 0.2), radius=26, height=0.0, lens=48, yaw=YAW,
         ortho=True, ortho_scale=16.2,
         animate=(os.environ.get("DO_MP4") == "1"), orbit_deg=7)
print("PNG", os.path.exists(E.render_png(NAME)))
if os.environ.get("DO_MP4") == "1":
    E.animate_flow(total=300, build_frac=0.72, dur=14)
    E.flow_pulse(-6.2, 1.9, 0.0, total=300, cycles=3)
if os.environ.get("DO_MP4") == "1":
    print("MP4", os.path.exists(E.render_mp4(NAME)))
E.save_blend(NAME)
print("DONE")
