"""
Scene 6 : t-SNE et FAISS ne font PAS la meme chose.
  pipeline reelle commune  ->  tuile H&E -> ConvNeXt -> vecteur 768
  puis DEUX VOIES contrastees :
     t-SNE  : reduit 768 -> 3, approximatif, une fois, POUR VOIR
     FAISS  : ne reduit rien, reste en 768, exact, POUR CHERCHER
  et deux cas REELS compares (requete cancer / requete saine) avec leurs vrais voisins.
Vignettes = sortie reelle de la recherche (figures_v2/similarity).
"""
import bpy, os, sys, math, random, mathutils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edu_common as E

NAME = "edu_06"
TOTAL = 660                      # 22 s a 30 fps
TEX = os.path.join(E.HERE, "tex")
random.seed(11)

E.reset(); E.setup(os.environ.get("ENGINE", "CYCLES"), int(os.environ.get("SAMPLES", "48")))
bpy.context.scene.frame_end = TOTAL
E.lights(); E.set_cam_yaw(0)
_sc = bpy.context.scene
if hasattr(_sc.eevee, 'use_gtao'):
    _sc.eevee.use_gtao = True; _sc.eevee.gtao_distance = 0.8

GREY = E.GREY; INK = E.INK
RED = E.hexcol('C23A26'); REDL = E.hexcol('E8503A')
TEAL = E.TEAL; ORA = E.ORANGE_D; BLU = E.hexcol('2E6FBF')
m_line = E.mat("ln", GREY, 0.7)
m_ca = E.mat("ca", REDL, 0.28, spec=0.6)
m_sa = E.mat("sa", TEAL, 0.28, spec=0.6)
m_q = E.mat("q", ORA, 0.26, spec=0.7)
for _m in (m_ca, m_sa, m_q):
    _b = _m.node_tree.nodes.get('Principled BSDF')
    for _k, _v in (('Coat Weight', 0.7), ('Coat Roughness', 0.06)):
        if _k in _b.inputs:
            _b.inputs[_k].default_value = _v


def ball(n, p, r, m):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=p, segments=26, ring_count=14)
    o = bpy.context.active_object; o.name = n
    bpy.ops.object.shade_smooth(); E.setmat(o, m); return o


def tile(n, x, z, size, img, border=None):
    """Vignette H&E reelle, en emission pour garder ses vraies couleurs."""
    if border:
        E.slab(n + "_b", (x, 0.06, z), (size + 0.14, 0.03, size + 0.14),
               E.mat(n + "_bm", border, 0.5))
    m = bpy.data.materials.new(n + "_m"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(os.path.join(TEX, img))
    c = nt.nodes.new('ShaderNodeTexCoord')
    e = nt.nodes.new('ShaderNodeEmission'); e.inputs['Strength'].default_value = 1.0
    o = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(c.outputs['UV'], t.inputs['Vector'])
    nt.links.new(t.outputs['Color'], e.inputs['Color'])
    nt.links.new(e.outputs['Emission'], o.inputs['Surface'])
    return E.slab(n, (x, 0, z), (size, 0.07, size), m)


def vec768(n, x, z, h=2.0, w=0.42):
    """Le vecteur 768 : une colonne de valeurs."""
    for k in range(16):
        v = random.random()
        E.slab(f"{n}{k}", (x, 0, z - h / 2 + k * (h / 15)), (w, 0.05, h / 22),
               E.mat(f"{n}m{k}", E._mix(E.hexcol('DCE0E6'), ORA, v), 0.45), bevel=0)


# ======================= PIPELINE REELLE (commune) =======================
ZP = 3.9
E.text("hdr_p", "la pipeline réelle", (-9.6, 0, ZP + 1.95), 0.40, INK, bold=True)
tile("P_tile", -11.2, ZP, 1.9, "q_can.png", REDL)
E.text("P_t1", "tuile H&E", (-11.2, 0, ZP - 1.55), 0.28, INK)
E.text("P_t1b", "96 x 96", (-11.2, 0, ZP - 1.95), 0.24, GREY, mono=True)

for k in range(6):
    E.slab(f"P_bb{k}", (-8.7 + k * 0.13, 0, ZP), (0.10, 1.35, 1.35),
           E.mat_featuremap(f"P_bbm{k}", seed=k * 3, scale=10))
E.text("P_t2", "ConvNeXt-Tiny", (-8.4, 0, ZP - 1.55), 0.28, TEAL, bold=True)
E.text("P_t2b", "backbone", (-8.4, 0, ZP - 1.95), 0.24, GREY)
E.dotted((-10.2, 0, ZP), (-9.0, 0, ZP), m_line, 5)

vec768("P_v", -6.1, ZP)
E.text("P_t3", "vecteur 768", (-6.1, 0, ZP - 1.55), 0.28, ORA, bold=True)
E.text("P_t3b", "la signature de la tuile", (-6.1, 0, ZP - 1.95), 0.24, GREY)
E.dotted((-7.9, 0, ZP), (-6.4, 0, ZP), m_line, 5)
E.text("P_split", "à partir d'ici, deux outils très différents", (-3.4, 0, ZP + 0.55), 0.28, INK)
E.dotted((-5.8, 0, ZP), (-4.3, 0, ZP + 1.5), m_line, 6)
E.dotted((-5.8, 0, ZP), (-4.3, 0, ZP - 1.5), m_line, 6)

# ======================= VOIE 1 : t-SNE (POUR VOIR) =======================
ZT = 0.35
E.slab("T_bar", (-3.6, 0.10, ZT), (0.10, 0.05, 3.1), E.mat("T_bm", BLU, 0.5))
E.text("T_h", "t-SNE", (-3.3, 0, ZT + 1.25), 0.46, BLU, bold=True, align='LEFT')
E.text("T_role", "POUR VOIR", (-3.3, 0, ZT + 0.72), 0.34, BLU, bold=True, align='LEFT')
E.text("T_1", "réduit  768  ->  3 dimensions", (-3.3, 0, ZT + 0.22), 0.27, INK, align='LEFT')
E.text("T_2", "approximatif : il déforme les distances", (-3.3, 0, ZT - 0.20), 0.25, GREY, align='LEFT')
E.text("T_3", "calculé une seule fois, pour l'oeil humain", (-3.3, 0, ZT - 0.60), 0.25, GREY, align='LEFT')
E.text("T_4", "il ne cherche rien", (-3.3, 0, ZT - 1.06), 0.26, RED, bold=True, align='LEFT')

CX = 5.6
for k in range(40):
    ball(f"T_ca{k}", (CX - 1.7 + random.gauss(0, 0.72), random.gauss(0, 0.9),
                      ZT + 0.95 + random.gauss(0, 0.62)), 0.155, m_ca)
for k in range(40):
    ball(f"T_sa{k}", (CX + 1.7 + random.gauss(0, 0.72), random.gauss(0, 0.9),
                      ZT - 0.95 + random.gauss(0, 0.62)), 0.155, m_sa)
E.text("T_out", "un nuage qu'on peut regarder", (CX, 0, ZT - 2.35), 0.28, BLU, bold=True)
E.dotted((2.6, 0, ZT), (CX - 3.0, 0, ZT), m_line, 6)

# ======================= VOIE 2 : FAISS (POUR CHERCHER) =======================
ZF = -4.6
E.slab("F_bar", (-3.6, 0.10, ZF), (0.10, 0.05, 3.1), E.mat("F_bm", ORA, 0.5))
E.text("F_h", "FAISS", (-3.3, 0, ZF + 1.25), 0.46, ORA, bold=True, align='LEFT')
E.text("F_role", "POUR CHERCHER", (-3.3, 0, ZF + 0.72), 0.34, ORA, bold=True, align='LEFT')
E.text("F_1", "reste dans les  768  dimensions", (-3.3, 0, ZF + 0.22), 0.27, INK, align='LEFT')
E.text("F_2", "exact : aucune perte, similarité cosinus", (-3.3, 0, ZF - 0.20), 0.25, GREY, align='LEFT')
E.text("F_3", "compare à 20 000 tuiles en millisecondes", (-3.3, 0, ZF - 0.60), 0.25, GREY, align='LEFT')
E.text("F_4", "il ne montre rien", (-3.3, 0, ZF - 1.06), 0.26, RED, bold=True, align='LEFT')

E.text("F_out", "les 5 tuiles les plus proches", (CX + 0.6, 0, ZF + 1.35), 0.28, ORA, bold=True)
for i in range(5):
    tile(f"F_nn{i}", 2.9 + i * 1.35, ZF, 1.15, f"nn_can{i+1}.png", REDL)
    E.text(f"F_s{i}", "1.00", (2.9 + i * 1.35, 0, ZF - 0.92), 0.21, RED, mono=True)
E.dotted((2.6, 0, ZF), (2.2, 0, ZF), m_line, 3)

# ======================= LES DEUX CAS COMPARES =======================
ZC = -7.9
E.text("C_h", "le même mécanisme, sur deux cas réels", (0.0, 0, ZC + 1.85), 0.38, INK, bold=True)
# cas 1 : requete cancer
tile("C_q1", -9.6, ZC, 1.25, "q_can.png", REDL)
E.text("C_l1", "requête cancer", (-9.6, 0, ZC - 1.05), 0.25, RED, bold=True)
for i in range(5):
    tile(f"C_a{i}", -7.6 + i * 1.35, ZC, 1.05, f"nn_can{i+1}.png", REDL)
E.text("C_r1", "5 voisins : cancer", (-5.9, 0, ZC - 1.05), 0.25, RED)

# cas 2 : requete saine
tile("C_q2", 1.4, ZC, 1.25, "q_non.png", TEAL)
E.text("C_l2", "requête saine", (1.4, 0, ZC - 1.05), 0.25, TEAL, bold=True)
for i in range(5):
    tile(f"C_b{i}", 3.4 + i * 1.35, ZC, 1.05, f"nn_non{i+1}.png", TEAL)
E.text("C_r2", "5 voisins : sains", (5.1, 0, ZC - 1.05), 0.25, TEAL)

E.text("C_res", "précision@5  =  0.979", (0.0, 0, ZC - 1.95), 0.46, INK, bold=True, mono=True)
E.text("C_res2", "résultats réels : base de 20 000 tuiles, 1 000 requêtes",
       (0.0, 0, ZC - 2.45), 0.25, BLU)

# ======================= titre =======================
E.text("title", "t-SNE et FAISS  -  deux outils, deux rôles", (-1.0, 0, 7.15), 0.56, INK, bold=True)
E.text("sub", "l'un réduit pour montrer, l'autre cherche sans réduire", (-1.0, 0, 6.55), 0.32, GREY)

E.camera(target=(-1.0, 0, -1.15), radius=34, height=1.0, lens=34, yaw=-4,
         ortho=False, animate=False)

print("PNG", os.path.exists(E.render_png(NAME)))

if os.environ.get("DO_MP4") == "1":
    # revelation par ZONES narratives (pipeline -> t-SNE -> FAISS -> comparaison)
    order = [('P_', 0.02), ('T_', 0.24), ('F_', 0.46), ('C_', 0.70)]
    sc = bpy.context.scene
    for o in sc.objects:
        if o.type not in {'MESH', 'FONT'}:
            continue
        if o.name.startswith(('title', 'sub', 'hdr_')):
            f = 2
        else:
            f = int(TOTAL * 0.90)
            for pfx, frac in order:
                if o.name.startswith(pfx):
                    f = max(2, int(TOTAL * frac) + random.randint(0, 26))
                    break
        for prop in ('hide_viewport', 'hide_render'):
            setattr(o, prop, True); o.keyframe_insert(prop, frame=f - 1)
            setattr(o, prop, False); o.keyframe_insert(prop, frame=f)
        if o.animation_data and o.animation_data.action:
            for fc in o.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = 'CONSTANT'
    # le nuage t-SNE tourne : c'est ce qui fait lire la 3D
    piv = bpy.data.objects.new('Pivot', None); bpy.context.collection.objects.link(piv)
    piv.location = (CX, 0, ZT)
    for o in list(sc.objects):
        if o.name.startswith(('T_ca', 'T_sa')) and o.type == 'MESH':
            o.parent = piv
            o.matrix_parent_inverse = piv.matrix_world.inverted()
    piv.rotation_euler = (0, 0, math.radians(-14))
    piv.keyframe_insert('rotation_euler', frame=int(TOTAL * 0.28), index=2)
    piv.rotation_euler = (0, 0, math.radians(14))
    piv.keyframe_insert('rotation_euler', frame=TOTAL, index=2)
    if piv.animation_data and piv.animation_data.action:
        for fc in piv.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'SINE'; kp.easing = 'EASE_IN_OUT'
    print("MP4", os.path.exists(E.render_mp4(NAME)))

E.save_blend(NAME)
print("DONE")
