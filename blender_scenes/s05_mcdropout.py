import bpy, os, sys, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcv_common as C

NAME = "scene_05"
DO_MP4 = os.environ.get("DO_MP4") == "1"
random.seed(42)

C.reset(); C.setup_render(); C.key_lights()
night = C.mat_solid("night", C.NIGHT, 0.4, 0.15)
flux = C.mat_emissive("flux", C.FLUX, 6.0)
ocreE = C.mat_emissive("ocreE", C.OCRE, 6.0)

def p_to_x(p):
    return -6 + 12 * p

# axe de probabilite
ax = C.cylinder("axis", (0, 0, -3), 0.03, 12.4, (0, math.radians(90), 0), flux, 12)
for p in (0.0, 0.5, 1.0):
    C.cylinder("tick", (p_to_x(p), 0, -3), 0.03, 0.4, (math.radians(90), 0, 0), flux, 10)
    C.text("tk" + str(p), f"{p:.1f}", (p_to_x(p), 0, -3.6), 0.28, C.FLUX)
C.text("t_axis", "P(cancer) sur 30 passes", (0, 0, -4.3), 0.34)

# modele + dropout actif
mdl = C.cube("model", (-7.5, 0, 1.0), (1.0, 1.4, 1.4), night)
C.emissive_edges(mdl, C.CYAN, 0.03, 5.0)
C.text("t_mdl", "modele\nDropout actif\n30 passes", (-7.5, 0, 2.4), 0.24)

def cloud(center, sigma, z, mat, n=30):
    for k in range(n):
        px = center + random.gauss(0, sigma)
        yy = random.gauss(0, 0.35); zz = z + random.gauss(0, 0.45)
        C.sphere(f"pt{z}{k}", (p_to_x(min(max(px, 0), 1)), yy, zz), 0.09, mat)

# exemple confiant : nuage serre pres de p=0.95
cloud(0.95, 0.012, 1.6, flux)
C.text("t_conf", "confiant  (ecart-type faible)", (p_to_x(0.95) - 0.3, 0, 2.7), 0.26, C.FLUX)

# exemple incertain : nuage large autour de p=0.5
cloud(0.5, 0.11, 0.2, ocreE)
C.text("t_unc", "incertain  (ecart-type eleve = incertitude)", (0, 0, 1.5), 0.28, C.OCRE)
# crochet d'ecart-type
for xx in (p_to_x(0.5 - 0.11), p_to_x(0.5 + 0.11)):
    C.cylinder("brk", (xx, 0, -1.4), 0.03, 0.5, (math.radians(90), 0, 0), ocreE, 8)
C.cylinder("brkh", (0, 0, -1.65), 0.03, p_to_x(0.61) - p_to_x(0.39), (0, math.radians(90), 0), ocreE, 8)

# banniere resultat
C.text("t_res", "10% des patches les plus incertains  ->  47% des erreurs capturees",
       (0, 0, -5.1), 0.42, C.CYAN)

C.orbit_camera(target=(-0.5, 0, -0.3), radius=20, height=3.5, frames=300, lens=33)
C.save_blend(NAME)
print("SCENE_PNG", os.path.exists(C.render_png(NAME)))
if DO_MP4:
    C.setup_mp4(NAME); bpy.ops.render.render(animation=True)
print("SCENE_DONE")
