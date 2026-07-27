import bpy, os, sys, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edu_common as E

NAME = "edu_05"
YAW = -14
random.seed(42)
E.reset(); E.setup(os.environ.get("ENGINE", "CYCLES"), int(os.environ.get("SAMPLES", "48")))
E.lights(); E.freestyle(1.0); E.set_cam_yaw(YAW)

m_line = E.mat("ln", E.GREY, 0.7)
m_or = E.mat("or", E.ORANGE, 0.42)
m_teal = E.mat("teal", E.TEAL, 0.45)
m_red = E.mat("red", E.hexcol('E8503A'), 0.4)

# axe des probabilites
def px(p): return -5.0 + 8.0 * p


E.line((px(0), 0, -2.6), (px(1), 0, -2.6), 0.018, m_line)
for p in (0.0, 0.25, 0.5, 0.75, 1.0):
    E.line((px(p), 0, -2.6), (px(p), 0, -2.78), 0.016, m_line)
    E.text(f"tk{p}", f"{p:.2f}", (px(p), 0, -3.08), 0.225, E.GREY, mono=True)
E.text("axl", "P(cancer)", (px(0.5), 0, -3.55), 0.275, E.INK, bold=True)

# modele avec dropout actif
X_M = -7.6
E.slab("mdl", (X_M, 0, 0.4), (0.5, 1.5, 1.9), m_teal)
E.text("mdl1", "modèle", (X_M, 0, -0.85), 0.285, E.TEAL, bold=True)
E.text("mdl2", "Dropout ACTIF", (X_M, 0, -1.3), 0.235, E.INK)
E.text("mdl3", "30 passes", (X_M, 0, -1.72), 0.235, E.GREY)
for k in range(6):
    E.dotted((X_M + 0.35, 0, 0.4), (-5.2, 0, 1.9 - k * 0.5), m_line, 4)

# cas CONFIANT : 30 points serres (écart-type faible)
zc = 1.55
for k in range(30):
    v = min(max(random.gauss(0.955, 0.0086), 0), 1)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.055, location=(px(v), random.gauss(0, 0.10), zc + random.gauss(0, 0.16)),
                                         segments=12, ring_count=7)
    o = bpy.context.active_object; bpy.ops.object.shade_smooth(); E.setmat(o, m_teal)
E.text("c1", "patch CONFIANT", (px(0.955), 0, zc + 0.75), 0.265, E.TEAL, bold=True)
E.text("c2", "écart-type = 0.0086", (px(0.955), 0, zc - 0.68), 0.225, E.GREY, mono=True)

# cas INCERTAIN : 30 points disperses (écart-type eleve)
zu = -0.75
for k in range(30):
    v = min(max(random.gauss(0.52, 0.016 * 6), 0), 1)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.055, location=(px(v), random.gauss(0, 0.10), zu + random.gauss(0, 0.16)),
                                         segments=12, ring_count=7)
    o = bpy.context.active_object; bpy.ops.object.shade_smooth(); E.setmat(o, m_red)
E.text("u1", "patch INCERTAIN", (px(0.52), 0, zu + 0.75), 0.265, E.hexcol('C23A26'), bold=True)
E.text("u2", "écart-type = 0.0160", (px(0.52), 0, zu - 0.70), 0.225, E.GREY, mono=True)

# resultats reels
E.text("r1", "l'incertitude est 1.86x plus élevée sur les erreurs", (px(0.5), 0, -4.05), 0.285, E.INK, bold=True)
E.text("r2", "en relisant les 10% de patches les plus incertains, on capture 47% des erreurs",
       (px(0.5), 0, -4.48), 0.245, E.GREY)

E.text("title", "Monte Carlo Dropout  -  mesurer ce que le modèle ne sait pas", (-0.6, 0, 3.62), 0.44, E.INK, bold=True)
E.text("sub", "30 passes avec dropout actif : la dispersion des probabilités donne l'incertitude",
       (-0.6, 0, 3.20), 0.24, E.GREY)

E.camera(target=(-0.9, 0, -0.4), radius=26, height=0.0, lens=48, yaw=YAW,
         ortho=True, ortho_scale=17.0,
         animate=(os.environ.get("DO_MP4") == "1"), orbit_deg=7)
print("PNG", os.path.exists(E.render_png(NAME)))
if os.environ.get("DO_MP4") == "1":
    E.animate_flow(total=300, build_frac=0.72, dur=14)
    E.flow_pulse(-7.6, 3.0, 0.0, total=300, cycles=3)
if os.environ.get("DO_MP4") == "1":
    print("MP4", os.path.exists(E.render_mp4(NAME)))
E.save_blend(NAME)
print("DONE")
