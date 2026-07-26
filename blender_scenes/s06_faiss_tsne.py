import bpy, os, sys, math, random, mathutils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcv_common as C

NAME = "scene_06"
DO_MP4 = os.environ.get("DO_MP4") == "1"
random.seed(7)

C.reset(); C.setup_render(); C.key_lights()
cancer_m = C.mat_emissive("cancerM", C.OCRE, 4.0)
sain_m = C.mat_emissive("sainM", C.CYAN, 4.0)
flux = C.mat_emissive("flux", C.FLUX, 4.5)

def tube(p0, p1, r=0.05, mat=flux):
    p0 = mathutils.Vector(p0); p1 = mathutils.Vector(p1); d = p1 - p0
    C.cylinder("c", tuple((p0 + p1) / 2), r, d.length,
               tuple(d.to_track_quat('Z', 'Y').to_euler()), mat, 10)

def blob(center, sigma, n, mat, tag):
    pts = []
    for k in range(n):
        p = (center[0] + random.gauss(0, sigma), center[1] + random.gauss(0, sigma * 0.7),
             center[2] + random.gauss(0, sigma))
        C.sphere(f"{tag}{k}", p, 0.16, mat); pts.append(p)
    return pts

cancer_pts = blob((-3.2, 0, 1.3), 1.5, 40, cancer_m, "ca")
sain_pts = blob((3.4, 0, -1.3), 1.5, 40, sain_m, "sa")
C.text("t_cancer", "cancer", (-3.2, 0, 3.6), 0.5, C.OCRE)
C.text("t_sain", "sain", (3.4, 0, -3.6), 0.5, C.CYAN)

# patch requete + 5 plus proches voisins (dans le cluster cancer)
q = (-3.0, 0.6, 1.8)
C.sphere("query", q, 0.30, flux)
C.text("t_q", "requete", (-3.0, 0.6, 2.6), 0.34, C.FLUX)
qv = mathutils.Vector(q)
nearest = sorted(cancer_pts, key=lambda p: (mathutils.Vector(p) - qv).length)[:5]
for i, p in enumerate(nearest):
    tube(q, p, 0.05, flux)
    C.sphere(f"nn{i}", p, 0.22, flux)     # surligne le voisin
C.text("t_nn", "5 plus proches voisins", (-3.0, 0, -3.2), 0.34, C.FLUX)

# titres
C.text("t_space", "espace 768D  projete en 3D", (0, 0, 3.9), 0.5)
C.text("t_prec", "precision@5 = 0.979", (0, 0, -4.0), 0.5, C.CYAN)

C.orbit_camera(target=(0, 0, 0), radius=16, height=5.0, frames=300, lens=40)
C.save_blend(NAME)
print("SCENE_PNG", os.path.exists(C.render_png(NAME)))
if DO_MP4:
    C.setup_mp4(NAME); bpy.ops.render.render(animation=True)
print("SCENE_DONE")
