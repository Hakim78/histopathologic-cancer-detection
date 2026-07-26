import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcv_common as C

NAME = "scene_01"
DO_MP4 = os.environ.get("DO_MP4") == "1"

C.reset()
C.setup_render()
C.key_lights()

mat_night = C.mat_solid("night", C.NIGHT, rough=0.4, metal=0.2)
mat_ocre = C.mat_solid("ocre", C.OCRE, rough=0.45, metal=0.1)
mat_flux = C.mat_emissive("flux", C.FLUX, 4.0)
mat_cyan = C.mat_emissive("cyanEmit", C.CYAN, 5.0)

def connector(x0, x1, z=0.0):
    xm = (x0 + x1) / 2.0
    C.cylinder("cx", (xm, 0, z), radius=0.05, depth=(x1 - x0), rot=(0, math.radians(90), 0), mat=mat_flux, verts=16)

# --- patch 96x96x3 (slab) ---
patch = C.cube("patch", (-7, 0, 0), (1.6, 1.6, 0.35), mat_night)
C.emissive_edges(patch, C.CYAN, 0.03, 5.0)
C.text("t_patch", "patch 96x96x3", (-7, 0, 1.5), 0.32)

connector(-6.2, -5.4)
# --- backbone ---
bb = C.cube("backbone", (-4, 0, 0), (2.6, 1.8, 1.8), mat_night)
C.emissive_edges(bb, C.CYAN, 0.025, 5.0)
C.text("t_bb", "backbone", (-4, 0, 1.6), 0.34)

connector(-2.7, -1.6)
# --- GAP ---
C.cylinder("gap", (-1.0, 0, 0), radius=0.55, depth=0.4, rot=(math.radians(90), 0, 0), mat=mat_cyan)
C.text("t_gap", "GAP", (-1.0, 0, 1.2), 0.3)

connector(-0.4, 0.6)
# --- vecteur 768 (colonne fine) ---
vec = C.cube("vec768", (1.2, 0, 0), (0.35, 0.35, 2.4), mat_flux)
C.text("t_vec", "vecteur 768", (1.2, 0, 1.7), 0.3)

connector(1.6, 2.6)
# --- tete MLP ---
mlp = C.cube("mlp", (3.4, 0, 0), (1.4, 1.4, 1.6), mat_ocre)
C.emissive_edges(mlp, C.OCRE, 0.03, 4.0)
C.text("t_mlp", "tete MLP", (3.4, 0, 1.5), 0.34)

connector(4.2, 5.2)
# --- sigmoide P(cancer) ---
C.sphere("out", (6.0, 0, 0), 0.7, C.mat_emissive("outM", C.FLUX, 8.0))
C.text("t_out", "sigmoide  P(cancer)", (6.0, 0, 1.5), 0.32)

# --- pulse lumineux glissant, en boucle ---
C.pulse(path_x=(-7, 6), y=0.0, z=0.0, frames=300, radius=0.26, color=C.CYAN, loop=True)

C.orbit_camera(target=(-0.5, 0, 0.4), radius=18, height=5.0, frames=300, lens=32)

C.save_blend(NAME)
png = C.render_png(NAME)
print("SCENE1_PNG", os.path.exists(png), png)
if DO_MP4:
    C.setup_mp4(NAME)
    bpy.ops.render.render(animation=True)
    print("SCENE1_MP4", os.path.exists(os.path.join(C.HERE, NAME + ".mp4")))
print("SCENE1_DONE")
