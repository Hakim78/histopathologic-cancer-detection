import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcv_common as C

NAME = "scene_02"
DO_MP4 = os.environ.get("DO_MP4") == "1"

C.reset(); C.setup_render(); C.key_lights()
night = C.mat_solid("night", C.NIGHT, 0.4, 0.2)
flux = C.mat_emissive("flux", C.FLUX, 4.0)
cyan = C.mat_emissive("cyanE", C.CYAN, 5.0)

# stages : (x, spatial, canaux)
stages = [(-6, 24, 96), (-3, 12, 192), (0, 6, 384), (3, 3, 768)]

# stem : conv 4x4 stride 4 (dalle large et fine)
stem = C.cube("stem", (-9, 0, 0), (0.5, 3.0, 3.0), night)
C.emissive_edges(stem, C.CYAN, 0.02, 5.0)
C.text("t_stem", "stem  conv 4x4 s4", (-9, 0, 2.3), 0.34)

prev_x = -9
for i, (x, spatial, ch) in enumerate(stages, 1):
    side = 0.4 + 2.2 * (spatial / 24.0)      # section (spatial) -> diminue
    thick = 0.4 + 1.6 * (ch / 768.0)         # epaisseur (canaux) -> augmente
    b = C.cube(f"stage{i}", (x, 0, 0), (thick, side, side), night)
    C.emissive_edges(b, C.CYAN, 0.02, 5.0)
    C.text(f"t_s{i}", f"{spatial}x{spatial}  .  {ch} canaux", (x, 0, -2.2), 0.3, C.CYAN)
    C.text(f"t_sn{i}", f"stage {i}", (x, 0, 2.2), 0.3)
    # downsampling conv 2x2 s2 entre stages
    xm = (prev_x + x) / 2.0
    ds = C.cube(f"ds{i}", (xm, 0, 0), (0.3, 0.5, 0.5), None); C.setmat(ds, cyan)
    C.text(f"t_d{i}", "2x2 s2", (xm, 0, 0.9), 0.22, C.FLUX)
    prev_x = x

# annotation noyau depthwise 7x7 padding 3
C.text("t_dw", "noyaux depthwise 7x7  (padding 3)", (-2.5, 0, 3.3), 0.4, C.FLUX)

# pulse qui traverse le backbone
C.pulse(path_x=(-9, 3.2), y=0.0, z=0.0, frames=300, radius=0.22, color=C.CYAN, loop=True)

C.orbit_camera(target=(-3, 0, 0.2), radius=19, height=5.5, frames=300, lens=32)
C.save_blend(NAME)
png = C.render_png(NAME)
print("SCENE_PNG", os.path.exists(png))
if DO_MP4:
    C.setup_mp4(NAME); bpy.ops.render.render(animation=True)
print("SCENE_DONE")
