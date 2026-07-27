import bpy, os, sys, math, random, mathutils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edu_common as E

NAME = "edu_06"
YAW = -20
TEX = os.path.join(E.HERE, "tex")
random.seed(11)
E.reset(); E.setup(os.environ.get("ENGINE", "CYCLES"), int(os.environ.get("SAMPLES", "48")))
E.lights(); E.freestyle(0.95); E.set_cam_yaw(YAW)

m_line = E.mat("ln", E.GREY, 0.7)
m_ca = E.mat("ca", E.hexcol('E8503A'), 0.42)     # cancer
m_sa = E.mat("sa", E.TEAL, 0.42)                 # sain
m_q = E.mat("q", E.ORANGE_D, 0.4)


def ball(p, r, m):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=p, segments=16, ring_count=9)
    o = bpy.context.active_object; bpy.ops.object.shade_smooth(); E.setmat(o, m)
    return o


# nuage 3D : deux classes separees (t-SNE du meme espace 768D)
cancer_pts, sain_pts = [], []
for k in range(46):
    p = (-2.6 + random.gauss(0, 0.95), random.gauss(0, 0.75), 0.9 + random.gauss(0, 0.85))
    ball(p, 0.11, m_ca); cancer_pts.append(p)
for k in range(46):
    p = (2.5 + random.gauss(0, 0.95), random.gauss(0, 0.75), -0.9 + random.gauss(0, 0.85))
    ball(p, 0.11, m_sa); sain_pts.append(p)

E.text("lc", "cancer", (-2.6, 0, 3.05), 0.32, E.hexcol('C23A26'), bold=True)
E.text("ls", "sain", (2.5, 0, -3.05), 0.32, E.TEAL, bold=True)

# requete + 5 plus proches voisins
q = (-2.35, 0.15, 1.25)
ball(q, 0.20, m_q)
qv = mathutils.Vector(q)
nn = sorted(cancer_pts, key=lambda p: (mathutils.Vector(p) - qv).length)[:5]
for i, p in enumerate(nn):
    E.line(q, p, 0.016, m_q)
    ball(p, 0.145, m_q)
E.text("lq", "patch requête", (-2.35, 0, 2.15), 0.265, E.ORANGE_D, bold=True)
E.text("lnn", "5 plus proches voisins", (-2.35, 0, -2.35), 0.255, E.ORANGE_D)

# vignettes H&E : la requête et ses voisins (vraies tuiles)
XV = -6.9
E.slab("qimg", (XV, 0, 1.6), (0.08, 0.95, 0.95),
       E.mat_image("qhe", os.path.join(TEX, "he_2.png"), 0.55))
E.text("qt", "requête", (XV, 0, 0.85), 0.235, E.ORANGE_D, bold=True)
for i in range(5):
    E.slab(f"nn{i}", (XV, 0, -0.15 - i * 0.62), (0.06, 0.52, 0.52),
           E.mat_image(f"nhe{i}", os.path.join(TEX, f"he_{(i % 5) + 1}.png"), 0.55))
E.text("nt", "voisins retrouvés", (XV, 0, -3.4), 0.235, E.INK)
E.dotted((XV + 0.6, 0, 0.6), (q[0] - 0.4, 0, q[2]), m_line, 8)

# resultat
E.text("r1", "precision@5  =  0.979", (2.6, 0, 2.85), 0.42, E.INK, bold=True, mono=True)
E.text("r2", "98% des voisins retrouvés partagent la classe de la requête",
       (2.6, 0, 2.35), 0.245, E.GREY)

E.text("title", "Recherche par similarité  -  l'espace de représentation 768D", (-0.6, 0, 4.05), 0.44, E.INK, bold=True)
E.text("sub", "FAISS interroge le même espace que le t-SNE visualise : la proximité géométrique suit la classe",
       (-0.6, 0, 3.62), 0.24, E.GREY)

E.camera(target=(-1.0, 0, 0.0), radius=26, height=0.0, lens=48, yaw=YAW,
         ortho=True, ortho_scale=16.8,
         animate=(os.environ.get("DO_MP4") == "1"), orbit_deg=7)
print("PNG", os.path.exists(E.render_png(NAME)))
if os.environ.get("DO_MP4") == "1":
    E.animate_flow(total=300, build_frac=0.72, dur=14)
if os.environ.get("DO_MP4") == "1":
    print("MP4", os.path.exists(E.render_mp4(NAME)))
E.save_blend(NAME)
print("DONE")
