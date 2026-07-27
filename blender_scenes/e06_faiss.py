"""
Scene 6 : recherche par similarite (FAISS).
UNE SEULE IDEE, montree avec de VRAIES donnees :
  chaque tuile devient un point ; les tuiles qui se ressemblent atterrissent au même endroit,
  donc chercher un voisin dans cet espace revient a chercher une tuile qui se ressemble.
Les vignettes sont les VRAIS resultats de la recherche (figures_v2/similarity).
"""
import bpy, os, sys, math, random, mathutils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edu_common as E

NAME = "edu_06"
TOTAL = 450
TEX = os.path.join(E.HERE, "tex")
random.seed(11)

E.reset(); E.setup(os.environ.get("ENGINE", "CYCLES"), int(os.environ.get("SAMPLES", "48")))
bpy.context.scene.frame_end = TOTAL
E.lights(); E.set_cam_yaw(0)

_sc = bpy.context.scene
_sc.world.node_tree.nodes.get('Background').inputs[1].default_value = 1.0
if hasattr(_sc.eevee, 'use_gtao'):
    _sc.eevee.use_gtao = True; _sc.eevee.gtao_distance = 0.8
_rl = bpy.data.lights.new('Rim', 'AREA'); _rl.energy = 2200; _rl.size = 10
_rlo = bpy.data.objects.new('Rim', _rl); bpy.context.collection.objects.link(_rlo)
_rlo.location = (2.0, 10.0, 6.0); _rlo.rotation_euler = (math.radians(-52), 0, 0)

m_line = E.mat("ln", E.GREY, 0.7)
m_ca = E.mat("ca", E.hexcol('E8503A'), 0.28, spec=0.6)
m_sa = E.mat("sa", E.TEAL, 0.28, spec=0.6)
m_q = E.mat("q", E.ORANGE_D, 0.26, spec=0.7)
for _m in (m_ca, m_sa, m_q):
    _b = _m.node_tree.nodes.get('Principled BSDF')
    for _k, _v in (('Coat Weight', 0.7), ('Coat Roughness', 0.06)):
        if _k in _b.inputs:
            _b.inputs[_k].default_value = _v


def ball(name, p, r, m):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=p, segments=28, ring_count=16)
    o = bpy.context.active_object; o.name = name
    bpy.ops.object.shade_smooth(); E.setmat(o, m)
    return o


def tile(name, x, z, size, img, border=None):
    """
    Vignette H&E reelle. Materiau EMISSIF : l'image s'affiche avec ses couleurs d'origine,
    sans etre delavee par l'eclairage de la scene (le detail des noyaux doit rester lisible).
    """
    if border:
        E.slab(name + "_b", (x, 0.06, z), (size + 0.16, 0.03, size + 0.16),
               E.mat(name + "_bm", border, 0.5))
    m = bpy.data.materials.new(name + "_m"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(os.path.join(TEX, img))
    coord = nt.nodes.new('ShaderNodeTexCoord')
    emi = nt.nodes.new('ShaderNodeEmission'); emi.inputs['Strength'].default_value = 1.0
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(coord.outputs['UV'], tex.inputs['Vector'])
    nt.links.new(tex.outputs['Color'], emi.inputs['Color'])
    nt.links.new(emi.outputs['Emission'], out.inputs['Surface'])
    o = E.slab(name, (x, 0, z), (size, 0.07, size), m)
    return o


# ================= 1. LA QUESTION : une tuile =================
XQ = -8.4
E.text("hdr_q", "1  une tuile", (XQ, 0, 3.45), 0.40, E.INK, bold=True)
tile("A_q", XQ, 1.35, 3.1, "q_can.png", E.hexcol('E8503A'))
E.text("A_qs", "cancer  P = 0.99", (XQ, 0, -0.95), 0.30, E.hexcol('C23A26'), bold=True)

# ================= 2. ELLE DEVIENT UN POINT =================
CX = -0.7
E.text("hdr_s", "2  elle devient un point dans l'espace des tuiles", (CX, 0, 3.45), 0.40, E.INK, bold=True)
cancer_pts, sain_pts = [], []
for k in range(46):
    p = (CX - 1.9 + random.gauss(0, 0.80), random.gauss(0, 1.0), 1.15 + random.gauss(0, 0.70))
    ball(f"B_ca{k}", p, 0.17, m_ca); cancer_pts.append(p)
for k in range(46):
    p = (CX + 1.9 + random.gauss(0, 0.80), random.gauss(0, 1.0), -1.15 + random.gauss(0, 0.70))
    ball(f"B_sa{k}", p, 0.17, m_sa); sain_pts.append(p)

q3 = (CX - 1.75, 0.35, 1.45)
ball("C_query", q3, 0.30, m_q)
qv = mathutils.Vector(q3)
nn3 = sorted(cancer_pts, key=lambda p: (mathutils.Vector(p) - qv).length)[:5]
for i, p in enumerate(nn3):
    lk = E.line(q3, p, 0.026, m_q)
    if lk:
        lk.name = f"C_link{i}"
    ball(f"C_nn{i}", p, 0.235, m_q)
E.dotted((XQ + 1.5, 0, 1.35), (q3[0] - 0.5, 0, q3[2]), m_line, 7)
E.text("B_note", "les tuiles qui se ressemblent atterrissent au même endroit",
       (CX, 0, -3.05), 0.30, E.GREY)

# legende de classes
ball("B_lgca", (CX - 3.5, -1.0, -4.05), 0.20, m_ca)
E.text("B_lc", "tuiles cancer", (CX - 3.2, 0, -4.05), 0.30, E.hexcol('C23A26'), bold=True, align='LEFT')
ball("B_lgsa", (CX + 0.6, -1.0, -4.05), 0.20, m_sa)
E.text("B_ls", "tuiles saines", (CX + 0.9, 0, -4.05), 0.30, E.TEAL, bold=True, align='LEFT')

# ================= 3. SES VOISINS SONT DE VRAIES TUILES =================
XN0 = 4.3
E.text("hdr_n", "3  ses 5 plus proches voisins  -  ils se ressemblent",
       (XN0 + 3.2, 0, 3.45), 0.40, E.INK, bold=True)
for i in range(5):
    tile(f"D_nn{i}", XN0 + i * 1.62, 1.35, 1.45, f"nn_can{i+1}.png", E.hexcol('E8503A'))
    E.text(f"D_s{i}", "1.00", (XN0 + i * 1.62, 0, 0.28), 0.22, E.hexcol('C23A26'), mono=True)
E.text("D_sim", "similarité cosinus", (XN0 + 3.2, 0, 0.02), 0.24, E.GREY)
E.dotted((q3[0] + 1.0, 0, q3[2]), (XN0 - 0.9, 0, 1.35), m_line, 7)

E.text("D_res", "précision@5  =  0.979", (XN0 + 3.2, 0, -1.35), 0.50, E.INK, bold=True, mono=True)
E.text("D_res2", "98% des voisins retrouvés sont bien de la même classe",
       (XN0 + 3.2, 0, -1.95), 0.27, E.GREY)
E.text("D_res3", "résultats réels du modèle  (base 20 000 tuiles, 1 000 requêtes)",
       (XN0 + 3.2, 0, -2.45), 0.23, E.BLUE_D)

# ================= titres =================
E.text("title", "Recherche par similarité  -  retrouver des cas qui se ressemblent",
       (-0.4, 0, 5.15), 0.54, E.INK, bold=True)
E.text("sub", "le modèle range les tuiles dans un espace ; FAISS y cherche les plus proches",
       (-0.4, 0, 4.60), 0.30, E.GREY)

cam, tgt = E.camera(target=(-0.4, 0, 0.35), radius=30, height=1.6, lens=36, yaw=-5,
                    ortho=False, animate=False)

print("PNG", os.path.exists(E.render_png(NAME)))

if os.environ.get("DO_MP4") == "1":
    E.animate_flow(total=TOTAL, build_frac=0.70, dur=16)
    piv = bpy.data.objects.new('Pivot', None); bpy.context.collection.objects.link(piv)
    piv.location = (CX, 0, 0)
    for o in list(bpy.context.scene.objects):
        if o.name.startswith(('B_ca', 'B_sa', 'C_')) and o.type == 'MESH':
            o.parent = piv
            o.matrix_parent_inverse = piv.matrix_world.inverted()
    piv.rotation_euler = (0, 0, math.radians(-15))
    piv.keyframe_insert('rotation_euler', frame=int(TOTAL * 0.40), index=2)
    piv.rotation_euler = (0, 0, math.radians(15))
    piv.keyframe_insert('rotation_euler', frame=TOTAL, index=2)
    if piv.animation_data and piv.animation_data.action:
        for fc in piv.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'SINE'; kp.easing = 'EASE_IN_OUT'
    print("MP4", os.path.exists(E.render_mp4(NAME)))

E.save_blend(NAME)
print("DONE")
