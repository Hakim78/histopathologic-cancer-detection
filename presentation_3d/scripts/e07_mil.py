"""
Scene 7 : MIL / lame entiere (Camelyon16), avec les VRAIES donnees d'attention
du modele ABMIL + UNI (evaluation_pro/wsi_step2_cv/heatmap_input_test_064.npz).
"""
import bpy, os, sys, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edu_common as E

NAME = "edu_07"
YAW = -20
E.reset(); E.setup(os.environ.get("ENGINE", "CYCLES"), int(os.environ.get("SAMPLES", "48")))
E.lights(); E.freestyle(0.9); E.set_cam_yaw(YAW)

m_line = E.mat("ln", E.GREY, 0.7)
m_teal = E.mat("teal", E.TEAL, 0.45)

# ---- vraies coords + attention de la lame test_064 ----
NPZ = os.path.join(os.path.dirname(E.HERE), "evaluation_pro", "wsi_step2_cv",
                   "heatmap_input_test_064.npz")
GRID = 26
att_grid = np.zeros((GRID, GRID))
real = False
if os.path.exists(NPZ):
    z = np.load(NPZ, allow_pickle=True)
    co = z['coords'].astype(float); at = z['attention'].astype(float)
    x0, y0 = co[:, 0].min(), co[:, 1].min()
    sx = (co[:, 0].max() - x0) or 1.0
    sy = (co[:, 1].max() - y0) or 1.0
    for (cx, cy), a in zip(co, at):
        i = min(GRID - 1, int((cx - x0) / sx * GRID))
        j = min(GRID - 1, int((cy - y0) / sy * GRID))
        att_grid[i, j] = max(att_grid[i, j], a)
    if att_grid.max() > 0:
        att_grid /= att_grid.max()
    real = True

# ---- grille de tuiles = sac de tuiles de la lame ----
S = 0.30
occupied = att_grid > 0
for i in range(GRID):
    for j in range(GRID):
        if real and not occupied[i, j]:
            continue
        a = float(att_grid[i, j])
        col = E._mix(E.hexcol('B9C7D6'), E.hexcol('E8503A'), a ** 0.55)
        y = (i - GRID / 2) * S
        zz = (j - GRID / 2) * S
        E.slab(f"t{i}_{j}", (0.0 + a * 0.16, y, zz), (0.07, S * 0.86, S * 0.86),
               E.mat(f"tm{i}_{j}", col, 0.45), bevel=0.0018)

# foyer : convergence de l'attention vers le noeud ABMIL
top = np.dstack(np.unravel_index(np.argsort(att_grid.ravel())[::-1][:14], att_grid.shape))[0]
NODE = (2.9, 0.0, 2.55)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.34, location=NODE, segments=26, ring_count=13)
o = bpy.context.active_object; bpy.ops.object.shade_smooth(); E.setmat(o, m_teal)
for (i, j) in top:
    y = (i - GRID / 2) * S; zz = (j - GRID / 2) * S
    E.line((0.12, y, zz), NODE, 0.012, E.mat("attl", E.hexcol('E8503A'), 0.5))

E.text("abmil", "attention gated  ABMIL", (NODE[0] + 1.9, 0, NODE[2] + 0.30), 0.30, E.TEAL, bold=True)
E.text("abmil2", "un poids par tuile,  somme = 1", (NODE[0] + 1.9, 0, NODE[2] - 0.10), 0.235, E.GREY)

# legende
E.text("lg1", "sac de tuiles  -  lame entière Camelyon16", (-6.6, 0, -2.60), 0.285, E.INK, bold=True, align='LEFT')
E.text("lg2", "un seul label pour toute la lame ;", (-6.6, 0, -3.05), 0.240, E.GREY, align='LEFT')
E.text("lg3", "le modèle décide seul où regarder", (-6.6, 0, -3.45), 0.240, E.GREY, align='LEFT')
E.text("foyer", "foyer tumoral", (2.55, 0, -1.35), 0.265, E.hexcol('C23A26'), bold=True)

# chiffres reels
E.text("r1", "top 1% des tuiles  =  99.9% de l'attention", (-6.6, 0, 1.95), 0.285, E.INK, bold=True, align='LEFT')
E.text("r2", "AUC test  0.9954 ± 0.0039   (5 plis, 129 lames)", (-6.6, 0, 1.50), 0.245, E.GREY, align='LEFT')
if real:
    E.text("r3", "données réelles : lame test_064, 1808 tuiles", (-6.6, 0, 1.08), 0.220, E.BLUE_D, align='LEFT')

E.text("title", "MIL faiblement supervisé  -  décider à l'échelle de la lame", (0.2, 0, 3.95), 0.44, E.INK, bold=True)
E.text("sub", "l'attention se concentre sur une région minuscule : c'est une force et une fragilité",
       (0.2, 0, 3.50), 0.24, E.GREY)

E.camera(target=(0.4, 0, 0.0), radius=28, height=0.0, lens=48, yaw=YAW,
         ortho=True, ortho_scale=15.5,
         animate=(os.environ.get("DO_MP4") == "1"), orbit_deg=7)
print("REAL_DATA", real)
print("PNG", os.path.exists(E.render_png(NAME)))
if os.environ.get("DO_MP4") == "1":
    E.animate_flow(total=300, build_frac=0.72, dur=14)
if os.environ.get("DO_MP4") == "1":
    print("MP4", os.path.exists(E.render_mp4(NAME)))
E.save_blend(NAME)
print("DONE")
