"""
Module PEDAGOGIQUE (style schema technique "sous le capot").
Reference : diagrammes CNN en dalles empilees (NN-SVG AlexNet / PlotNeuralNet),
fond clair, feature maps orange, noyaux bleu-gris, labels sobres dessous.
Objectif : faire COMPRENDRE le mecanisme, pas faire joli.
"""
import bpy, os, math, mathutils

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else \
    r"C:\Users\willi\Documents\CNN_Cancer_classification\blender_scenes"
FONT = r"C:\Windows\Fonts\arial.ttf"
FONT_B = r"C:\Windows\Fonts\arialbd.ttf"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"


def _s2l(c):
    c /= 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hexcol(h, a=1.0):
    h = h.lstrip('#')
    return (_s2l(int(h[0:2], 16)), _s2l(int(h[2:4], 16)), _s2l(int(h[4:6], 16)), a)


# --- palette pedagogique (calee sur les references) ---
ORANGE = hexcol('F0A02E')     # feature maps (couleur dominante)
ORANGE_D = hexcol('D4821A')   # tranche / cote des dalles
BLUE_K = hexcol('7FA8C9')     # noyaux / patches
BLUE_D = hexcol('4A7BA7')
RED_IN = hexcol('E8503A')     # canal R de l'entree
GREEN_IN = hexcol('4CAF50')
BLUE_IN = hexcol('2E7FD4')
INK = hexcol('2B2B2B')        # texte
GREY = hexcol('8A8A8A')       # traits de liaison
BG = hexcol('FFFFFF')
TEAL = hexcol('1F8A8A')       # accent secondaire


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, 300
    return sc


def setup(engine='CYCLES', samples=64, res=(1920, 1080)):
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.fps = 30
    if engine == 'CYCLES':
        sc.render.engine = 'CYCLES'
        sc.cycles.samples = samples
        sc.cycles.use_denoising = True
        sc.cycles.max_bounces = 4
    else:
        sc.render.engine = 'BLENDER_EEVEE_NEXT'
        sc.eevee.taa_render_samples = samples
        sc.eevee.use_raytracing = True
        sc.eevee.use_fast_gi = True
    sc.view_settings.view_transform = 'Standard'   # rendu graphique net, pas filmique
    # monde blanc uniforme (eclairage doux type studio blanc)
    w = bpy.data.worlds.new('W'); sc.world = w
    w.use_nodes = True
    bgn = w.node_tree.nodes.get('Background')
    bgn.inputs[0].default_value = (1, 1, 1, 1)
    bgn.inputs[1].default_value = 1.05
    sc.render.film_transparent = False
    return sc


def mat(name, color, rough=0.42, spec=0.35):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = color
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = 0.0
    try:
        b.inputs['Specular IOR Level'].default_value = spec
    except Exception:
        pass
    return m


def setmat(o, m):
    o.data.materials.clear(); o.data.materials.append(m); return o


def mat_image(name, path, rough=0.5, emit=0.0):
    """Materiau avec une VRAIE image (tuile H&E) projetee sur la face."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes.get('Principled BSDF')
    tex = nt.nodes.new('ShaderNodeTexImage')
    try:
        tex.image = bpy.data.images.load(path)
    except Exception:
        return mat(name + '_fb', ORANGE)
    coord = nt.nodes.new('ShaderNodeTexCoord')
    # UV : chaque face du cube recoit l'image correctement (pas d'etirement)
    nt.links.new(coord.outputs['UV'], tex.inputs['Vector'])
    nt.links.new(tex.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = 0.0
    if emit:
        nt.links.new(tex.outputs['Color'], b.inputs['Emission Color'])
        b.inputs['Emission Strength'].default_value = emit
    return m


def mat_featuremap(name, seed=0, base=None, hi=None, scale=9.0, rough=0.42):
    """
    Motif d'ACTIVATION procedural : la dalle ressemble a une vraie feature map
    (taches claires/sombres) au lieu d'un aplat orange.
    """
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes.get('Principled BSDF')
    coord = nt.nodes.new('ShaderNodeTexCoord')
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Location'].default_value = (seed * 3.1, seed * 1.7, 0)
    mp.inputs['Scale'].default_value = (1.0, 1.0, 0.02)   # motif dans le plan de la dalle
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = scale
    noise.inputs['Detail'].default_value = 4.0
    try:
        noise.inputs['Roughness'].default_value = 0.65
    except Exception:
        pass
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.interpolation = 'B_SPLINE'
    ramp.color_ramp.elements[0].position = 0.34
    ramp.color_ramp.elements[0].color = base or ORANGE_D
    ramp.color_ramp.elements[1].position = 0.66
    ramp.color_ramp.elements[1].color = hi or hexcol('FFD08A')
    nt.links.new(coord.outputs['Object'], mp.inputs['Vector'])
    nt.links.new(mp.outputs['Vector'], noise.inputs['Vector'])
    nt.links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
    nt.links.new(ramp.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = 0.0
    return m


def freestyle(thickness=1.1, color=None):
    """Contours vectoriels : le look 'schema technique' (NN-SVG) mais en 3D ombre."""
    sc = bpy.context.scene
    sc.render.use_freestyle = True
    vl = sc.view_layers[0]
    vl.use_freestyle = True
    fs = vl.freestyle_settings
    fs.crease_angle = math.radians(134)
    if not fs.linesets:
        ls = fs.linesets.new('LS')
    else:
        ls = fs.linesets[0]
    ls.select_silhouette = True
    ls.select_border = True
    ls.select_crease = True
    ls.select_edge_mark = False
    lst = ls.linestyle
    if lst is None:                       # en headless, la lineset n'a pas de style
        lst = bpy.data.linestyles.new('LineStyle')
        ls.linestyle = lst
    lst.color = (color or hexcol('3A3A3A'))[:3]
    lst.thickness = thickness
    lst.alpha = 0.85
    return fs


def cell_grid(name, x, side, n=8, thick=0.06, mat_fn=None, seed=0, relief=0.018):
    """
    Feature map faite de VRAIES cellules (n x n), chacune avec sa valeur d'activation.
    C'est le detail visuel qui manque a une dalle plate.
    """
    import random as _r
    rng = _r.Random(seed)
    # slab() rend des objets a la moitie de la taille demandee : on s'aligne dessus
    side = side * 0.5
    step = side / n
    cell = step * 0.92
    objs = []
    for iy in range(n):
        for iz in range(n):
            v = rng.random()
            y = -side / 2 + step * (iy + 0.5)
            z = -side / 2 + step * (iz + 0.5)
            c = mat_fn(v) if mat_fn else mat(f"{name}_c{iy}{iz}",
                                            _mix(ORANGE_D, hexcol('FFD9A0'), v), 0.45)
            o = slab(f"{name}_{iy}_{iz}", (x + v * relief, y, z),
                     (thick, cell * 2, cell * 2), c, bevel=0.0022)
            objs.append(o)
    return objs


def _mix(a, b, t):
    return tuple(a[k] + (b[k] - a[k]) * t for k in range(3)) + (1.0,)


def grid_lines(name, x, side, n=6, m=None, thick=0.004):
    """Quadrillage fin sur la face d'une dalle : montre la resolution spatiale."""
    m = m or mat(name + '_gm', hexcol('B0670C'), 0.6)
    step = side / n
    objs = []
    for k in range(1, n):
        off = -side / 2 + k * step
        o = slab(f"{name}_v{k}", (x, off, 0), (thick, thick * 1.2, side), m, bevel=0)
        objs.append(o)
        o = slab(f"{name}_h{k}", (x, 0, off), (thick, side, thick * 1.2), m, bevel=0)
        objs.append(o)
    return objs


def slab(name, loc, size, m, bevel=0.006):
    """Dalle = une feature map. size=(epaisseur X, largeur Y, hauteur Z)."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object; o.name = name
    o.scale = (size[0] / 2, size[1] / 2, size[2] / 2)
    bpy.ops.object.transform_apply(scale=True)
    setmat(o, m)
    if bevel > 0:
        bv = o.modifiers.new('bevel', 'BEVEL')
        bv.width = bevel; bv.segments = 2
        bv.limit_method = 'ANGLE'; bv.angle_limit = math.radians(30)
    return o


def stack(name, x, n_plates, side, thick=0.055, gap=0.075, m=None, jitter=0.0):
    """
    Pile de dalles = un tenseur de feature maps.
    n_plates : nb de dalles dessinees (symbolique), side : taille spatiale,
    renvoie (objets, x_debut, x_fin).
    """
    m = m or mat(name + '_m', ORANGE)
    objs = []
    total = (n_plates - 1) * gap
    x0 = x - total / 2
    for k in range(n_plates):
        o = slab(f"{name}_{k}", (x0 + k * gap, 0, 0), (thick, side, side), m)
        objs.append(o)
    return objs, x0 - thick / 2, x0 + total + thick / 2


def rgb_input(name, x, side=2.6, thick=0.07, gap=0.11):
    """Entree image : 3 canaux R,G,B en dalles decalees (convention des schemas)."""
    cols = [BLUE_IN, GREEN_IN, RED_IN]
    objs = []
    for k, c in enumerate(cols):
        o = slab(f"{name}_{k}", (x + k * gap, 0, 0), (thick, side, side),
                 mat(f"{name}_m{k}", c, 0.45))
        objs.append(o)
    return objs


def kernel_patches(name, x, z=-2.2, n=3, size=0.34, spacing=0.42, m=None):
    """Petites tuiles bleu-gris sous une couche = les noyaux / patches."""
    m = m or mat(name + '_m', BLUE_K, 0.5)
    out = []
    for k in range(n):
        o = slab(f"{name}_{k}", (x + k * 0.05, (k - (n - 1) / 2) * spacing, z),
                 (0.05, size, size), m)
        out.append(o)
    return out


def line(p0, p1, r=0.012, m=None):
    p0 = mathutils.Vector(p0); p1 = mathutils.Vector(p1); d = p1 - p0
    if d.length < 1e-6:
        return None
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length,
                                        location=tuple((p0 + p1) / 2), vertices=12,
                                        rotation=tuple(d.to_track_quat('Z', 'Y').to_euler()))
    o = bpy.context.active_object; o.name = 'line'
    setmat(o, m or mat('lineM', GREY, 0.6))
    return o


def dotted(p0, p1, m=None, n=9, r=0.014):
    p0 = mathutils.Vector(p0); p1 = mathutils.Vector(p1)
    m = m or mat('dotM', GREY, 0.6)
    for k in range(n):
        t = (k + 0.5) / n
        p = p0.lerp(p1, t)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=tuple(p), segments=10, ring_count=6)
        o = bpy.context.active_object
        setmat(o, m)
        bpy.ops.object.shade_smooth()


# yaw courant de la camera : les textes pivotent pour rester face a l'objectif
CAM_YAW = [0.0]


def set_cam_yaw(deg):
    CAM_YAW[0] = math.radians(deg)


def text(name, body, loc, size=0.26, color=None, bold=False, mono=False,
         align='CENTER', rot=None):
    if rot is None:
        rot = (math.radians(90), 0, CAM_YAW[0])
    cur = bpy.data.curves.new(name, 'FONT'); cur.body = body
    try:
        cur.font = bpy.data.fonts.load(FONT_MONO if mono else (FONT_B if bold else FONT))
    except Exception:
        pass
    cur.align_x = align; cur.align_y = 'CENTER'; cur.size = size
    cur.extrude = 0.0
    o = bpy.data.objects.new(name, cur); bpy.context.collection.objects.link(o)
    o.location = loc; o.rotation_euler = rot
    m = bpy.data.materials.new(name + '_m'); m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = color or INK
    b.inputs['Roughness'].default_value = 0.9
    o.data.materials.append(m)
    return o


def lights():
    """Eclairage studio blanc : doux, uniforme, sans ombre dure."""
    def area(nm, loc, rot, energy, size):
        ld = bpy.data.lights.new(nm, 'AREA'); ld.energy = energy; ld.size = size
        ld.color = (1, 1, 1)
        o = bpy.data.objects.new(nm, ld); bpy.context.collection.objects.link(o)
        o.location = loc; o.rotation_euler = rot
        return o
    area('Top', (0, -3, 14), (0, 0, 0), 2600, 20)
    area('Left', (-11, -8, 6), (math.radians(62), 0, math.radians(-40)), 900, 12)
    area('Right', (11, -8, 5), (math.radians(66), 0, math.radians(40)), 700, 12)


def camera(target=(0, 0, 0), radius=20, height=5.5, lens=50, yaw=-26,
           ortho=False, ortho_scale=18, animate=False, orbit_deg=40, frames=300):
    tgt = bpy.data.objects.new('Target', None); bpy.context.collection.objects.link(tgt)
    tgt.location = target
    cd = bpy.data.cameras.new('Cam'); cd.lens = lens
    if ortho:
        cd.type = 'ORTHO'; cd.ortho_scale = ortho_scale
    cam = bpy.data.objects.new('Cam', cd); bpy.context.collection.objects.link(cam)
    cam.parent = tgt
    cam.location = (0, -radius, height)
    tc = cam.constraints.new('TRACK_TO'); tc.target = tgt
    tc.track_axis = 'TRACK_NEGATIVE_Z'; tc.up_axis = 'UP_Y'
    bpy.context.scene.camera = cam
    tgt.rotation_euler = (0, 0, math.radians(yaw))
    if animate:
        tgt.keyframe_insert('rotation_euler', frame=1, index=2)
        tgt.rotation_euler = (0, 0, math.radians(yaw + orbit_deg))
        tgt.keyframe_insert('rotation_euler', frame=frames, index=2)
        if tgt.animation_data and tgt.animation_data.action:
            for fc in tgt.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = 'SINE'; kp.easing = 'EASE_IN_OUT'
    return cam, tgt


def render_png(name):
    sc = bpy.context.scene
    sc.render.image_settings.file_format = 'PNG'
    p = os.path.join(HERE, name + '.png')
    sc.render.filepath = p
    sc.frame_set(1)
    bpy.ops.render.render(write_still=True)
    return p


def save_blend(name):
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, name + '.blend'))


def render_mp4(name):
    """Rend l'animation orbite en MP4 (H264) si DO_MP4=1."""
    sc = bpy.context.scene
    sc.render.image_settings.file_format = 'FFMPEG'
    sc.render.ffmpeg.format = 'MPEG4'
    sc.render.ffmpeg.codec = 'H264'
    sc.render.ffmpeg.constant_rate_factor = 'MEDIUM'
    sc.render.ffmpeg.ffmpeg_preset = 'GOOD'
    out = os.path.join(HERE, name + '.mp4')
    sc.render.filepath = out
    bpy.ops.render.render(animation=True)
    return out


def animate_flow(total=300, build_frac=0.72, dur=14, hold_start=8, axis='x',
                 first=('title', 'sub', 'hdr', 'lg', 'axl')):
    """
    ANIME LE MECANISME (pas la camera) : les elements apparaissent dans le SENS DU FLUX.
    Revelation par VISIBILITE (hide_render/hide_viewport) : fiable sur tous les objets,
    y compris ceux qui portent un modificateur de biseau.
    """
    sc = bpy.context.scene
    objs = [o for o in sc.objects if o.type in {'MESH', 'FONT'}]
    if not objs:
        return 0
    key = {'x': 0, 'y': 1, 'z': 2}[axis]

    def wcenter(o):
        # transform_apply integre la position dans la geometrie : l'origine reste a 0.
        # On prend donc le centre de la boite englobante en coordonnees monde.
        bb = [o.matrix_world @ mathutils.Vector(c) for c in o.bound_box]
        return sum((v[key] for v in bb), 0.0) / len(bb)

    pos = {o: wcenter(o) for o in objs}
    xs = [pos[o] for o in objs]
    x0, x1 = min(xs), max(xs)
    span = (x1 - x0) or 1.0
    last = hold_start + int(total * build_frac)
    for o in objs:
        # les TITRES apparaissent en premier : ils posent le cadre de lecture
        if any(o.name.startswith(pfx) for pfx in first):
            f = 2
        else:
            t = (pos[o] - x0) / span
            f = max(2, hold_start + int(t * (last - hold_start)))
        for prop in ('hide_viewport', 'hide_render'):
            setattr(o, prop, True)
            o.keyframe_insert(prop, frame=f - 1)
            setattr(o, prop, False)
            o.keyframe_insert(prop, frame=f)
        if o.animation_data and o.animation_data.action:
            for fc in o.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = 'CONSTANT'
    return last


def flow_pulse(x_from, x_to, z=0.0, total=300, radius=0.16, cycles=3, color=None):
    """Impulsion lumineuse qui parcourt le pipeline : materialise le sens du flux."""
    m = bpy.data.materials.new('pulseM'); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    e = nt.nodes.new('ShaderNodeEmission')
    e.inputs['Color'].default_value = color or (1.0, 0.55, 0.15, 1.0)
    e.inputs['Strength'].default_value = 9.0
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(e.outputs['Emission'], out.inputs['Surface'])
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=(x_from, -0.6, z),
                                         segments=18, ring_count=10)
    o = bpy.context.active_object; o.name = 'FlowPulse'
    bpy.ops.object.shade_smooth(); setmat(o, m)
    seg = total // cycles
    for c in range(cycles):
        f0 = 1 + c * seg
        o.location = (x_from, -0.6, z); o.keyframe_insert('location', frame=f0)
        o.location = (x_to, -0.6, z); o.keyframe_insert('location', frame=f0 + int(seg * 0.85))
    if o.animation_data and o.animation_data.action:
        for fc in o.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
    return o
