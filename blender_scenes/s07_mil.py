import bpy, os, sys, math, mathutils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcv_common as C

NAME = "scene_07"
DO_MP4 = os.environ.get("DO_MP4") == "1"

C.reset(); C.setup_render(); C.key_lights()
flux = C.mat_emissive("flux", C.FLUX, 5.0)

def lerp(a, b, t): return tuple(a[k] + (b[k] - a[k]) * t for k in range(4))
def tube(p0, p1, r=0.03, mat=flux):
    p0 = mathutils.Vector(p0); p1 = mathutils.Vector(p1); d = p1 - p0
    C.cylinder("c", tuple((p0 + p1) / 2), r, d.length,
               tuple(d.to_track_quat('Z', 'Y').to_euler()), mat, 8)

# grille de tuiles (sac de tuiles = lame tuilee)
NX, NY, S = 15, 10, 0.72
gx, gy = 10, 6                      # foyer tumoral (indice de tuile)
sigma = 1.15                        # attention TRES concentree
def world(i, j): return ((i - (NX - 1) / 2) * S, (j - (NY - 1) / 2) * S, 0.0)

hot = []
for i in range(NX):
    for j in range(NY):
        d2 = (i - gx) ** 2 + (j - gy) ** 2
        a = math.exp(-d2 / (2 * sigma ** 2))      # poids d'attention
        col = lerp(C.NIGHT, C.OCRE, a)
        m = C.mat_emissive(f"t{i}_{j}", col, 0.25 + 7.0 * a)
        p = world(i, j)
        C.cube(f"tile{i}_{j}", p, (S * 0.9, S * 0.9, 0.12), m)
        if a > 0.35:
            hot.append(p)

# noeud ABMIL (attention gated) au-dessus
node = (world(gx, gy)[0], world(gx, gy)[1], 4.2)
C.sphere("abmil", node, 0.6, C.mat_emissive("abmilM", C.FLUX, 7.0))
for p in hot:
    tube((p[0], p[1], 0.1), node, 0.028, flux)
C.text("t_abmil", "attention gated  ABMIL", (node[0], node[1], 5.1), 0.42)

# annotations
C.text("t_bag", "sac de tuiles  (lame entiere Camelyon16)", (0, -(NY / 2) * S - 0.9, 0.0),
       0.42, C.FLUX, rot=(0, 0, 0))
C.text("t_foyer", "foyer tumoral", (world(gx, gy)[0] + 1.6, world(gx, gy)[1] + 1.4, 0.3), 0.34, C.OCRE)
C.text("t_conc", "attention concentree : top 1% des tuiles", (0, (NY / 2) * S + 1.4, 0.0),
       0.4, C.CYAN, rot=(0, 0, 0))
C.text("t_auc", "AUC 0.9954", (0, (NY / 2) * S + 2.5, 0.0), 0.5, C.CYAN, rot=(0, 0, 0))

C.orbit_camera(target=(0, 0, 0.8), radius=17, height=8.5, frames=300, lens=38)
C.save_blend(NAME)
print("SCENE_PNG", os.path.exists(C.render_png(NAME)))
if DO_MP4:
    C.setup_mp4(NAME); bpy.ops.render.render(animation=True)
print("SCENE_DONE")
