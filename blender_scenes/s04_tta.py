import bpy, os, sys, math, mathutils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcv_common as C

NAME = "scene_04"
DO_MP4 = os.environ.get("DO_MP4") == "1"

C.reset(); C.setup_render(); C.key_lights()
night = C.mat_solid("night", C.NIGHT, 0.4, 0.15)
flux = C.mat_emissive("flux", C.FLUX, 5.0)
ocreE = C.mat_emissive("ocreE", C.OCRE, 5.0)

def tube(p0, p1, r=0.045, mat=flux):
    p0 = mathutils.Vector(p0); p1 = mathutils.Vector(p1); d = p1 - p0
    C.cylinder("c", tuple((p0 + p1) / 2), r, d.length,
               tuple(d.to_track_quat('Z', 'Y').to_euler()), mat, 12)

views = ["original", "flip H", "flip V", "rotation 90", "transposee"]
zs = [3.6, 1.8, 0.0, -1.8, -3.6]
# marqueur de coin par vue (montre la transformation)
corners = [(-0.5, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5), (0.5, -0.5)]
agg = (0.8, 0, 0)
for v, z, cn in zip(views, zs, corners):
    t = C.cube("tile_" + v.replace(" ", ""), (-6, 0, z), (0.25, 1.5, 1.5), night)
    C.emissive_edges(t, C.CYAN, 0.03, 5.0)
    C.sphere("mk_" + v.replace(" ", ""), (-5.85, cn[0], z + cn[1]), 0.13, ocreE)  # coin oriente
    C.text("t_" + v.replace(" ", ""), v, (-6, 0, z + 0.95), 0.26, C.FLUX)
    tube((-5.7, 0, z), agg)

# noeud d'agregation (moyenne)
C.sphere("agg", agg, 0.7, C.mat_emissive("aggM", C.FLUX, 7.0))
C.text("t_agg", "moyenne des 5 vues", (0.8, 0, 1.5), 0.3)

# sortie + gain AUC
tube(agg, (4.3, 0, 0))
C.sphere("out", (5.0, 0, 0), 0.62, ocreE)
C.text("t_out", "prediction TTA x5", (5.0, 0, 1.3), 0.28, C.OCRE)
C.text("t_auc", "AUC  0.9974  ->  0.9979", (0.5, 0, -4.9), 0.5, C.CYAN)

C.orbit_camera(target=(-0.6, 0, 0), radius=21, height=3.0, frames=300, lens=34)
C.save_blend(NAME)
print("SCENE_PNG", os.path.exists(C.render_png(NAME)))
if DO_MP4:
    C.setup_mp4(NAME); bpy.ops.render.render(animation=True)
print("SCENE_DONE")
