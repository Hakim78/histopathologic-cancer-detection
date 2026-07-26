import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcv_common as C

NAME = "scene_03"
DO_MP4 = os.environ.get("DO_MP4") == "1"

C.reset(); C.setup_render(); C.key_lights()
ocre = C.mat_solid("ocre", C.OCRE, 0.45, 0.1)
ocreE = C.mat_emissive("ocreE", C.OCRE, 4.0)
flux = C.mat_emissive("flux", C.FLUX, 5.0)

def neuron_col(name, x, n=16, r=0.12, gap=0.26, mat=ocreE):
    z0 = -(n - 1) * gap / 2.0
    for k in range(n):
        C.sphere(f"{name}{k}", (x, 0, z0 + k * gap), r, mat)

def block(name, x, label, w=1.3):
    b = C.cube(name, (x, 0, 0), (w, 1.5, 2.3), ocre)
    C.emissive_edges(b, C.OCRE, 0.025, 4.0)
    C.text("t_" + name, label, (x, 0, 1.55), 0.24)
    return b

# entree 768
neuron_col("in", -7.2, 16, mat=flux)
C.text("t_in", "768", (-7.2, 0, 2.1), 0.34, C.FLUX)

# chemin principal
block("A", -4.6, "Linear 768->256\nBN . GELU . Dropout 0.3")
block("B", -1.8, "Linear 256->256 . BN")
neuron_col("mid", -0.4, 16, r=0.1, gap=0.24, mat=ocreE)
C.text("t_mid", "256", (-0.4, 0, 2.1), 0.28, C.OCRE)

# addition (+)
add = C.sphere("add", (1.4, 0, 0), 0.55, flux)
C.text("t_addsym", "+", (1.4, 0, 0), 0.6, C.BG, rot=(math.radians(90), 0, 0))
C.text("t_add", "addition", (1.4, 0, 1.3), 0.26)

# shortcut : arc de spheres qui contourne (Linear 768->256)
cx, R = (-7.2 + 1.4) / 2.0, (1.4 + 7.2) / 2.0
for k in range(17):
    t = math.pi * (1 - k / 16.0)          # pi -> 0 (demi-cercle superieur)
    x = cx + R * math.cos(t); z = 1.2 + (R * 0.75) * math.sin(t)
    C.sphere(f"arc{k}", (x, 0, z), 0.11, flux)
C.text("t_sc", "shortcut  Linear 768->256", (cx, 0, R * 0.75 + 1.9), 0.3, C.FLUX)

# apres addition : GELU . Dropout . Linear 256->1 -> sigmoide
block("C", 3.6, "GELU . Dropout\nLinear 256->1 (logit)")
C.sphere("out", 6.0, 0, 0) if False else None
outn = C.sphere("out", (6.0, 0, 0), 0.7, C.mat_emissive("outM", C.FLUX, 8.0))
C.text("t_out", "sigmoide", (6.0, 0, 1.4), 0.3)

# connecteurs principaux
for (x0, x1) in [(-6.4, -5.5), (-3.6, -2.7), (-0.9, 0.85), (2.0, 2.9), (4.3, 5.2)]:
    xm = (x0 + x1) / 2
    C.cylinder("c", (xm, 0, 0), 0.045, (x1 - x0), (0, math.radians(90), 0), flux, 12)

C.orbit_camera(target=(-0.6, 0, 1.6), radius=20, height=5.5, frames=300, lens=30)
C.save_blend(NAME)
print("SCENE_PNG", os.path.exists(C.render_png(NAME)))
if DO_MP4:
    C.setup_mp4(NAME); bpy.ops.render.render(animation=True)
print("SCENE_DONE")
