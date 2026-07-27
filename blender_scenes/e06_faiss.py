"""
Scene 6 : t-SNE + FAISS.
Narration en 3 temps : (1) ce que FAIT le t-SNE (768 valeurs -> 1 point en 3D),
(2) l'espace obtenu (deux nuages separes), (3) ce que FAIT FAISS dans cet espace
(une requete, ses 5 plus proches voisins).
Camera PERSPECTIVE + profondeur de champ + nuage qui tourne : la 3D se lit vraiment.
"""
import bpy, os, sys, math, random, mathutils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edu_common as E

NAME = "edu_06"
TOTAL = 450                      # video plus longue (15 s a 30 fps)
TEX = os.path.join(E.HERE, "tex")
random.seed(11)

E.reset(); E.setup(os.environ.get("ENGINE", "CYCLES"), int(os.environ.get("SAMPLES", "48")))
bpy.context.scene.frame_end = TOTAL
E.lights(); E.set_cam_yaw(0)


# ---- profondeur : ambiante basse (le modele apparait), fond blanc recompose ----
_sc = bpy.context.scene
_sc.world.node_tree.nodes.get('Background').inputs[1].default_value = 0.72
_sc.render.film_transparent = True
if hasattr(_sc.eevee, 'use_gtao'):
    _sc.eevee.use_gtao = True
    _sc.eevee.gtao_distance = 0.8
# brume : les points lointains se delavent vers le blanc
_vl = _sc.view_layers[0]; _vl.use_pass_mist = True
_ms = _sc.world.mist_settings
_ms.use_mist = True; _ms.start = 30.0; _ms.depth = 14.0; _ms.falloff = 'LINEAR'
# rim light derriere le nuage : detache les spheres du fond clair
_rl = bpy.data.lights.new('Rim', 'AREA'); _rl.energy = 3000; _rl.size = 10
_rlo = bpy.data.objects.new('Rim', _rl); bpy.context.collection.objects.link(_rlo)
_rlo.location = (4.0, 11.0, 7.0)
_rlo.rotation_euler = (math.radians(-52), 0, math.radians(8))
# recomposition : brume vers le blanc + fond blanc pur
_sc.use_nodes = True
_nt = _sc.node_tree; _nt.nodes.clear()
_n_rl = _nt.nodes.new('CompositorNodeRLayers')
_n_w = _nt.nodes.new('CompositorNodeRGB'); _n_w.outputs[0].default_value = (1, 1, 1, 1)
_n_mr = _nt.nodes.new('CompositorNodeMapRange')
_n_mr.inputs['From Min'].default_value = 0.0; _n_mr.inputs['From Max'].default_value = 1.0
_n_mr.inputs['To Min'].default_value = 0.0;   _n_mr.inputs['To Max'].default_value = 0.22
_n_fade = _nt.nodes.new('CompositorNodeMixRGB')
_n_over = _nt.nodes.new('CompositorNodeAlphaOver')
_n_gl = _nt.nodes.new('CompositorNodeGlare'); _n_gl.glare_type = 'FOG_GLOW'
_n_c = _nt.nodes.new('CompositorNodeComposite')
_nt.links.new(_n_rl.outputs['Mist'], _n_mr.inputs['Value'])
_nt.links.new(_n_mr.outputs['Value'], _n_fade.inputs['Fac'])
_nt.links.new(_n_rl.outputs['Image'], _n_fade.inputs[1])
_nt.links.new(_n_w.outputs[0], _n_fade.inputs[2])
_nt.links.new(_n_w.outputs[0], _n_over.inputs[1])
_nt.links.new(_n_fade.outputs['Image'], _n_over.inputs[2])
_nt.links.new(_n_over.outputs['Image'], _n_c.inputs['Image'])

m_line = E.mat("ln", E.GREY, 0.7)
m_ca = E.mat("ca", E.hexcol('E8503A'), 0.34, spec=0.6)
m_sa = E.mat("sa", E.TEAL, 0.34, spec=0.6)
m_q = E.mat("q", E.ORANGE_D, 0.30, spec=0.7)
m_dim = E.mat("dim", E.hexcol('C9CBD0'), 0.5)


def _volume(m):
    """Coat + roughness basse : le point speculaire fait lire la courbure."""
    b = m.node_tree.nodes.get('Principled BSDF')
    for k, v in (('Roughness', 0.25), ('Specular IOR Level', 0.5),
                 ('Coat Weight', 0.7), ('Coat Roughness', 0.06)):
        if k in b.inputs:
            b.inputs[k].default_value = v
    return m


for _m in (m_ca, m_sa, m_q):
    _volume(_m)


def ball(name, p, r, m):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=p, segments=28, ring_count=16)
    o = bpy.context.active_object; o.name = name
    bpy.ops.object.shade_smooth(); E.setmat(o, m)
    return o


# ============ TEMPS 1 : ce que fait le t-SNE ============
# une tuile -> son vecteur 768 -> un point unique dans l'espace 3D
XT = -9.4
E.slab("A_tile", (XT, 0, 1.4), (1.5, 0.10, 1.5),
       E.mat_image("qhe", os.path.join(TEX, "he_2.png"), 0.55))
E.text("A_t1", "1 tuile", (XT, 0, 3.15), 0.40, E.INK, bold=True)

# colonne des 768 valeurs (le vecteur d'embedding)
XV = -6.9
for k in range(24):
    v = random.random()
    E.slab(f"A_v{k}", (XV, 0, 1.4 - 1.35 + k * 0.115), (0.62, 0.06, 0.085),
           E.mat(f"A_vm{k}", E._mix(E.hexcol('D8DCE2'), E.ORANGE_D, v), 0.45), bevel=0)
E.text("A_t2", "768 valeurs", (XV, 0, 3.15), 0.40, E.INK, bold=True)
E.text("A_t3", "sortie du backbone", (XV, 0, -0.55), 0.24, E.GREY)
E.dotted((XT + 0.85, 0, 1.4), (XV - 0.45, 0, 1.4), m_line, 6)

# la projection t-SNE : 768 dimensions -> 3
XP = -4.6
E.text("A_t4", "t-SNE", (XP, 0, 3.15), 0.46, E.hexcol('C23A26'), bold=True)
E.text("A_t5", "768 D", (XP, 0, 1.85), 0.26, E.GREY, mono=True)
E.text("A_t6", "3 D", (XP, 0, 0.95), 0.26, E.hexcol('C23A26'), mono=True)
for k in range(7):
    E.slab(f"A_ar{k}", (XP, 0, 1.62 - k * 0.10), (0.30 - k * 0.03, 0.05, 0.045),
           E.mat(f"A_am{k}", E.hexcol('C23A26'), 0.45), bevel=0)
ball("A_pt", (XP, 0, 0.30), 0.20, m_q)
E.text("A_t7", "= 1 point", (XP, 0, -0.35), 0.26, E.ORANGE_D, bold=True)

E.text("A_lgd", "le t-SNE résume chaque tuile en un point : les tuiles semblables se retrouvent proches",
       (-4.0, 0, -1.75), 0.32, E.INK, align='CENTER')

# ============ TEMPS 2 : l'espace obtenu (nuage 3D) ============
CX = 4.6            # centre du nuage
cancer_pts, sain_pts = [], []
# clusters nettement separes : c'est le message (l'espace distingue les deux classes)
for k in range(60):
    p = (CX - 2.6 + random.gauss(0, 0.95), random.gauss(0, 1.25), 1.75 + random.gauss(0, 0.85))
    ball(f"B_ca{k}", p, 0.20, m_ca); cancer_pts.append(p)
for k in range(60):
    p = (CX + 2.7 + random.gauss(0, 0.95), random.gauss(0, 1.25), -1.75 + random.gauss(0, 0.85))
    ball(f"B_sa{k}", p, 0.20, m_sa); sain_pts.append(p)
# boite englobante en fil de fer : donne les lignes de fuite qui ancrent le nuage
_bw, _bh, _bd = 5.4, 3.4, 3.4
_m_box = E.mat("boxm", E.hexcol('AEBAC6'), 0.55)
_cs = [(CX + sx * _bw, sy * _bd, sz * _bh) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
for _i in range(8):
    for _j in range(_i + 1, 8):
        _d = sum(1 for _k in range(3) if abs(_cs[_i][_k] - _cs[_j][_k]) > 1e-6)
        if _d == 1:
            E.line(_cs[_i], _cs[_j], 0.013, _m_box)

# libelles places HORS de la boite (sinon les aretes les barrent)
# legende de classes placee dans l'espace libre en bas a gauche
ball("B_lgca", (-8.6, -1.0, -3.25), 0.26, m_ca)
E.text("B_lc", "tuiles cancer", (-8.1, 0, -3.25), 0.40, E.hexcol('C23A26'), bold=True, align='LEFT')
ball("B_lgsa", (-8.6, -1.0, -4.05), 0.26, m_sa)
E.text("B_ls", "tuiles saines", (-8.1, 0, -4.05), 0.40, E.TEAL, bold=True, align='LEFT')

# ============ TEMPS 3 : ce que fait FAISS ============
q = (CX - 1.75, 0.45, 1.45)
ball("C_query", q, 0.34, m_q)
qv = mathutils.Vector(q)
nn = sorted(cancer_pts, key=lambda p: (mathutils.Vector(p) - qv).length)[:5]
for i, p in enumerate(nn):
    # IMPORTANT : nommer le lien "C_..." pour qu'il tourne AVEC le nuage,
    # sinon les traits restent fixes et se detachent des spheres.
    lk = E.line(q, p, 0.030, m_q)
    if lk:
        lk.name = f"C_link{i}"
    ball(f"C_nn{i}", p, 0.26, m_q)
E.text("C_lq", "requête", (q[0], 0, q[2] + 1.15), 0.38, E.ORANGE_D, bold=True)
# legendes hors de la boite (les aretes barraient le texte)
E.text("C_lnn", "FAISS : les 5 plus proches voisins", (CX, 0, -5.10), 0.40, E.ORANGE_D, bold=True)
# resultat place en bas a droite : ne heurte plus le titre
E.text("C_r1", "précision@5  =  0.979", (CX, 0, -6.05), 0.56, E.INK, bold=True, mono=True)
E.text("C_r2", "98% des voisins partagent la classe de la requête", (CX, 0, -6.60), 0.30, E.GREY)

# ============ titres ============
E.text("title", "t-SNE et FAISS  -  le même espace de représentation", (-1.2, 0, 5.35), 0.56, E.INK, bold=True)
E.text("sub", "le t-SNE le rend visible, FAISS l'interroge", (-1.2, 0, 4.80), 0.32, E.GREY)

# ============ camera PERSPECTIVE + profondeur de champ ============
cam, tgt = E.camera(target=(-0.9, 0, 0.10), radius=30, height=2.0, lens=36, yaw=-7,
                    ortho=False, animate=False)

print("PNG", os.path.exists(E.render_png(NAME)))

if os.environ.get("DO_MP4") == "1":
    # revelation par temps narratifs (A -> B -> C), titres d'abord
    E.animate_flow(total=TOTAL, build_frac=0.66, dur=16)
    # le nuage TOURNE : c'est ce qui fait lire la 3D
    piv = bpy.data.objects.new('Pivot', None); bpy.context.collection.objects.link(piv)
    piv.location = (CX, 0, 0)
    for o in list(bpy.context.scene.objects):
        if o.name.startswith(('B_', 'C_')) and o.type == 'MESH':
            o.parent = piv
            o.matrix_parent_inverse = piv.matrix_world.inverted()
    piv.rotation_euler = (0, 0, math.radians(-14))
    piv.keyframe_insert('rotation_euler', frame=int(TOTAL * 0.42), index=2)
    piv.rotation_euler = (0, 0, math.radians(26))
    piv.keyframe_insert('rotation_euler', frame=TOTAL, index=2)
    if piv.animation_data and piv.animation_data.action:
        for fc in piv.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'SINE'; kp.easing = 'EASE_IN_OUT'
    print("MP4", os.path.exists(E.render_mp4(NAME)))

E.save_blend(NAME)
print("DONE")
