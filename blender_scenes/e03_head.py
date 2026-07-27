import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edu_common as E

NAME = "edu_03"
YAW = -18
E.reset(); E.setup(os.environ.get("ENGINE", "CYCLES"), int(os.environ.get("SAMPLES", "48")))
E.lights(); E.freestyle(1.0); E.set_cam_yaw(YAW)

m_line = E.mat("ln", E.GREY, 0.7)
m_or = E.mat("or", E.ORANGE, 0.42)
m_ord = E.mat("ord", E.ORANGE_D, 0.45)
m_teal = E.mat("teal", E.TEAL, 0.45)
LBL_Z, DIM_Z = -2.85, -3.40


def label(k, x, t, d=None, c=None):
    E.text("l" + k, t, (x, 0, LBL_Z), 0.285, c or E.INK, bold=True)
    if d:
        E.text("d" + k, d, (x, 0, DIM_Z), 0.225, E.GREY, mono=True)


def neurons(name, x, n, r=0.075, gap=0.135, m=None):
    m = m or m_or
    z0 = -(n - 1) * gap / 2
    for k in range(n):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(x, 0, z0 + k * gap),
                                             segments=18, ring_count=10)
        o = bpy.context.active_object; o.name = f"{name}{k}"
        bpy.ops.object.shade_smooth(); E.setmat(o, m)
    return z0, z0 + (n - 1) * gap


# colonne d'entree 768
X_IN = -6.6
neurons("in", X_IN, 16, m=m_ord)
label("in", X_IN, "Entrée", "768")

# bloc 1
X_A = -4.2
E.slab("A", (X_A, 0, 0), (0.5, 1.3, 2.0), m_or)
label("A", X_A, "Linear + BN", "768 -> 256")
E.text("An", "GELU . Dropout 0.3", (X_A, 0, 1.25), 0.215, E.GREY)

# bloc 2
X_B = -1.6
E.slab("B", (X_B, 0, 0), (0.5, 1.3, 2.0), m_or)
label("B", X_B, "Linear + BN", "256 -> 256")

# colonne 256
X_M = 0.15
neurons("mid", X_M, 14, r=0.068, gap=0.125, m=m_ord)
label("mid", X_M, "256", None)

# addition
X_ADD = 1.7
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.34, location=(X_ADD, 0, 0), segments=24, ring_count=12)
o = bpy.context.active_object; o.name = "add"; bpy.ops.object.shade_smooth()
E.setmat(o, m_teal)
E.text("addsym", "+", (X_ADD, -0.4, 0), 0.42, E.hexcol('FFFFFF'))
label("add", X_ADD, "Addition", "résiduelle", E.TEAL)

# shortcut en arc
cx = (X_IN + X_ADD) / 2
R = (X_ADD - X_IN) / 2
pts = []
for k in range(19):
    t = math.pi * (1 - k / 18)
    pts.append((cx + R * math.cos(t), 0, 0.55 + (R * 0.30) * math.sin(t)))
for k in range(len(pts) - 1):
    E.line(pts[k], pts[k + 1], 0.022, m_teal)
E.text("sc", "shortcut  Linear 768 -> 256", (cx, 0, 0.55 + R * 0.30 + 0.42), 0.265, E.TEAL)

# bloc final
X_C = 3.5
E.slab("C", (X_C, 0, 0), (0.5, 1.3, 1.7), m_or)
label("C", X_C, "Linear", "256 -> 1")
E.text("Cn", "GELU . Dropout", (X_C, 0, 1.12), 0.215, E.GREY)

# logit -> sigmoide
X_OUT = 5.6
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.45, location=(X_OUT, 0, 0), segments=28, ring_count=14)
o = bpy.context.active_object; o.name = "out"; bpy.ops.object.shade_smooth()
E.setmat(o, E.mat("outm", E.hexcol('E8503A'), 0.35))
label("out", X_OUT, "P(cancer)", "sigmoïde", E.hexcol('C23A26'))

for a, b in [(X_IN + 0.2, X_A - 0.3), (X_A + 0.3, X_B - 0.3), (X_B + 0.3, X_M - 0.15),
             (X_M + 0.15, X_ADD - 0.36), (X_ADD + 0.36, X_C - 0.3), (X_C + 0.3, X_OUT - 0.48)]:
    E.dotted((a, 0, 0), (b, 0, 0), m_line, 5)

E.text("title", "Tête de classification résiduelle", (-0.5, 0, 3.75), 0.50, E.INK, bold=True)
E.text("sub", "le raccourci contourne les deux couches et s'ajoute au chemin principal",
       (-0.5, 0, 3.18), 0.255, E.GREY)

E.camera(target=(-0.5, 0, 0.15), radius=26, height=0.0, lens=48, yaw=YAW,
         ortho=True, ortho_scale=17.5,
         animate=(os.environ.get("DO_MP4") == "1"), orbit_deg=7)
print("PNG", os.path.exists(E.render_png(NAME)))
if os.environ.get("DO_MP4") == "1":
    E.animate_flow(total=300, build_frac=0.72, dur=14)
    E.flow_pulse(-6.6, 5.6, 0.0, total=300, cycles=3)
if os.environ.get("DO_MP4") == "1":
    print("MP4", os.path.exists(E.render_mp4(NAME)))
E.save_blend(NAME)
print("DONE")
