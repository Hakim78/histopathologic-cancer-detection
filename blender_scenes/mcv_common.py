"""
Module commun pour les 7 scenes d'architecture (medtech premium, EEVEE Next, Blender 4.5).
Charte : fond #0a0e17, backbone bleu nuit #1F3864 (aretes emissives cyan), tete MLP ocre #b07c2e,
flux blanc-cyan, 2 area lights rasantes, leger bloom, camera orbite 300 frames, 1920x1080 30fps MP4.
Geometrie = primitives uniquement.
"""
import bpy, os, math, mathutils

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else \
    r"C:\Users\willi\Documents\CNN_Cancer_classification\blender_scenes"

# ---------- couleurs (hex sRGB -> linear) ----------
def _s2l(c):
    c /= 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

def hexcol(h, a=1.0):
    h = h.lstrip('#')
    return (_s2l(int(h[0:2], 16)), _s2l(int(h[2:4], 16)), _s2l(int(h[4:6], 16)), a)

BG      = hexcol('0a0e17')
NIGHT   = hexcol('1F3864')   # backbone bleu nuit
CYAN    = (0.0, 0.85, 1.0, 1.0)
OCRE    = hexcol('b07c2e')   # tete MLP
FLUX    = (0.75, 0.95, 1.0, 1.0)  # blanc-cyan
WHITE   = (0.9, 0.95, 1.0, 1.0)

# ---------- reset propre ----------
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.frame_start = 1
    sc.frame_end = 300
    return sc

# ---------- EEVEE Next + monde + bloom ----------
def setup_render(res=(1920, 1080), fps=30):
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_EEVEE_NEXT'
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.fps = fps
    ev = sc.eevee
    for attr, val in (('use_raytracing', True), ('taa_render_samples', 64), ('taa_samples', 16)):
        if hasattr(ev, attr):
            try: setattr(ev, attr, val)
            except Exception: pass
    # monde sombre
    world = bpy.data.worlds.new('W'); sc.world = world
    world.use_nodes = True
    bgn = world.node_tree.nodes.get('Background')
    if bgn:
        bgn.inputs[0].default_value = BG
        bgn.inputs[1].default_value = 0.15
    # bloom leger via compositeur (Glare Fog Glow)
    sc.use_nodes = True
    nt = sc.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new('CompositorNodeRLayers')
    glare = nt.nodes.new('CompositorNodeGlare')
    glare.glare_type = 'FOG_GLOW'
    try: glare.threshold = 0.9
    except Exception: pass
    try: glare.size = 7
    except Exception: pass
    comp = nt.nodes.new('CompositorNodeComposite')
    nt.links.new(rl.outputs['Image'], glare.inputs['Image'])
    nt.links.new(glare.outputs['Image'], comp.inputs['Image'])
    return sc

# ---------- materiaux ----------
def mat_solid(name, color, rough=0.45, metal=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = color
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    return m

def mat_emissive(name, color, strength=6.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    e = nt.nodes.new('ShaderNodeEmission')
    e.inputs['Color'].default_value = color
    e.inputs['Strength'].default_value = strength
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(e.outputs['Emission'], out.inputs['Surface'])
    return m

def setmat(obj, mat):
    obj.data.materials.clear(); obj.data.materials.append(mat)
    return obj

# ---------- primitives ----------
def cube(name, loc, size=(1, 1, 1), mat=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object; o.name = name
    o.scale = (size[0] / 2, size[1] / 2, size[2] / 2)
    bpy.ops.object.transform_apply(scale=True)
    if mat: setmat(o, mat)
    return o

def cylinder(name, loc, radius=0.5, depth=1.0, rot=(0, 0, 0), mat=None, verts=48):
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=depth, location=loc, vertices=verts, rotation=rot)
    o = bpy.context.active_object; o.name = name
    if mat: setmat(o, mat)
    return o

def sphere(name, loc, radius=0.5, mat=None):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=loc, segments=24, ring_count=12)
    o = bpy.context.active_object; o.name = name
    bpy.ops.object.shade_smooth()
    if mat: setmat(o, mat)
    return o

def emissive_edges(obj, color=CYAN, thickness=0.02, strength=5.0):
    """Duplique l'objet et applique un modifier Wireframe -> aretes emissives."""
    dup = obj.copy(); dup.data = obj.data.copy(); dup.name = obj.name + '_edges'
    bpy.context.collection.objects.link(dup)
    wf = dup.modifiers.new('wire', 'WIREFRAME')
    wf.thickness = thickness; wf.use_replace = True
    setmat(dup, mat_emissive(obj.name + '_edgemat', color, strength))
    return dup

def text(name, body, loc, size=0.4, color=WHITE, align='CENTER', rot=(math.radians(90), 0, 0)):
    cur = bpy.data.curves.new(name, 'FONT'); cur.body = body
    cur.align_x = align; cur.size = size
    o = bpy.data.objects.new(name, cur); bpy.context.collection.objects.link(o)
    o.location = loc; o.rotation_euler = rot
    setmat(o, mat_emissive(name + '_m', color, 2.2))
    return o

# ---------- lumieres rasantes ----------
def key_lights():
    def area(nm, loc, rot, energy, size):
        ld = bpy.data.lights.new(nm, 'AREA'); ld.energy = energy; ld.size = size
        ld.color = (0.8, 0.9, 1.0)
        o = bpy.data.objects.new(nm, ld); bpy.context.collection.objects.link(o)
        o.location = loc; o.rotation_euler = rot
        return o
    area('KeyL', (-8, -4, 5), (math.radians(60), 0, math.radians(-35)), 900, 8)
    area('FillR', (8, -5, 3), (math.radians(70), 0, math.radians(35)), 500, 10)

# ---------- camera orbite amortie ----------
def orbit_camera(target=(0, 0, 0), radius=14.0, height=4.0, frames=300, lens=50):
    tgt = bpy.data.objects.new('Target', None); bpy.context.collection.objects.link(tgt)
    tgt.location = target
    cd = bpy.data.cameras.new('Cam'); cd.lens = lens
    cam = bpy.data.objects.new('Cam', cd); bpy.context.collection.objects.link(cam)
    cam.parent = tgt
    cam.location = (0, -radius, height)
    tc = cam.constraints.new('TRACK_TO'); tc.target = tgt
    tc.track_axis = 'TRACK_NEGATIVE_Z'; tc.up_axis = 'UP_Y'
    bpy.context.scene.camera = cam
    tgt.rotation_euler = (0, 0, 0); tgt.keyframe_insert('rotation_euler', frame=1, index=2)
    tgt.rotation_euler = (0, 0, math.radians(360)); tgt.keyframe_insert('rotation_euler', frame=frames, index=2)
    if tgt.animation_data and tgt.animation_data.action:
        for fc in tgt.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'BEZIER'; kp.handle_left_type = kp.handle_right_type = 'AUTO_CLAMPED'
    return cam, tgt

# ---------- pulse lumineux glissant ----------
def pulse(path_x=(-6, 6), y=0.0, z=0.0, frames=300, radius=0.28, color=FLUX, loop=True):
    o = sphere('Pulse', (path_x[0], y, z), radius, mat_emissive('PulseM', color, 14.0))
    n = frames
    o.location = (path_x[0], y, z); o.keyframe_insert('location', frame=1, index=0)
    o.location = (path_x[1], y, z); o.keyframe_insert('location', frame=n, index=0)
    if o.animation_data and o.animation_data.action:
        for fc in o.animation_data.action.fcurves:
            fc.modifiers.new('CYCLES') if loop else None
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
    return o

# ---------- sortie ----------
def render_png(name):
    sc = bpy.context.scene
    sc.render.image_settings.file_format = 'PNG'
    sc.render.filepath = os.path.join(HERE, name + '.png')
    sc.frame_set(1)
    bpy.ops.render.render(write_still=True)
    return os.path.join(HERE, name + '.png')

def setup_mp4(name):
    sc = bpy.context.scene
    sc.render.image_settings.file_format = 'FFMPEG'
    sc.render.ffmpeg.format = 'MPEG4'
    sc.render.ffmpeg.codec = 'H264'
    sc.render.ffmpeg.constant_rate_factor = 'MEDIUM'
    sc.render.ffmpeg.ffmpeg_preset = 'GOOD'
    sc.render.filepath = os.path.join(HERE, name + '.mp4')

def save_blend(name):
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, name + '.blend'))
    return os.path.join(HERE, name + '.blend')
