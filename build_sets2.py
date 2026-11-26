"""build_sets2.py - every interior set, built from ONE shared asset library (same door, window, picture,
plant, lamp, shelf design everywhere) and dressed in three layers: big furniture, mid objects, small clutter.
Blender: metres, Z up, Y = depth away from camera. Export: cm, y up, z = depth.
Interior convention: back wall face at Y = WALL (2.0 m), floor Z = 0, ceiling Z = CEIL, actors near Y = 0."""
import sys, math, random
import bpy
import numpy as np

OUT = sys.argv[-1]
WALL, CEIL = 2.0, 2.9
R = random.Random(7)

def reset():
    global OBJS
    bpy.ops.wm.read_factory_settings(use_empty=True); OBJS = []

def mat(n): return bpy.data.materials.get(n) or bpy.data.materials.new(n)
def add(ob, g, m, smooth=False):
    if m: ob.data.materials.clear(); ob.data.materials.append(mat(m))
    OBJS.append((ob, g, smooth)); return ob

def box(x, y, z, sx, sy, sz, g, m, rx=0.0, ry=0.0, rz=0.0, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z)); ob = bpy.context.active_object
    ob.scale = (sx, sy, sz); ob.rotation_euler = (rx, ry, rz)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    if not bevel and g not in ('wall', 'ceiling', 'floor', 'outside'):     # v11.1: soft rounded edges on every object
        bevel = min(0.025, 0.3 * min(sx, sy, sz))
    if bevel: mm = ob.modifiers.new('bv', 'BEVEL'); mm.width = bevel; mm.segments = 3; mm.limit_method = 'ANGLE'
    return add(ob, g, m)

def cyl(x, y, z, r, h, g, m, v=20, r2=None, rx=0.0, ry=0.0, rz=0.0, smooth=True):
    if r2 is None: bpy.ops.mesh.primitive_cylinder_add(vertices=v, radius=r, depth=h, location=(x, y, z))
    else: bpy.ops.mesh.primitive_cone_add(vertices=v, radius1=r, radius2=r2, depth=h, location=(x, y, z))
    ob = bpy.context.active_object; ob.rotation_euler = (rx, ry, rz)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
    return add(ob, g, m, smooth)

def sphere(x, y, z, r, g, m, sc=(1, 1, 1), seg=16):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(x, y, z), segments=seg, ring_count=seg // 2); ob = bpy.context.active_object; ob.scale = sc
    bpy.ops.object.transform_apply(scale=True); return add(ob, g, m, True)

def cutter(x, y, z, sx, sy, sz):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z)); ob = bpy.context.active_object; ob.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(scale=True); ob.hide_render = True; ob.display_type = 'WIRE'; return ob

def cut(ob, cs):
    for c in cs:
        mm = ob.modifiers.new('cut', 'BOOLEAN'); mm.operation = 'DIFFERENCE'; mm.object = c; mm.solver = 'EXACT'

# ====================================================================== the shared asset library
WIN_W, WIN_H = 1.5, 1.3          # every window in every room has this design and size
DOOR_W, DOOR_H = 0.95, 2.1       # every door has this design (the closet door is the same design, wider)

def room(x0=-6.0, x1=6.0, windows=(), planks=True, sockets=(), switches=(), side=None):
    """back wall + ceiling + cornice + skirting + floor; windows cut through with the outside behind"""
    w = box((x0 + x1) / 2, WALL + 0.1, CEIL / 2, x1 - x0, 0.2, CEIL, 'wall', 'wall')
    cut(w, [cutter(wx, WALL + 0.1, wz, WIN_W, 0.5, WIN_H) for (wx, wz) in windows])
    box((x0 + x1) / 2, -1.2, CEIL + 0.05, x1 - x0, 6.6, 0.1, 'ceiling', 'ceiling')
    box((x0 + x1) / 2, WALL - 0.04, CEIL - 0.05, x1 - x0, 0.08, 0.10, 'wall', 'frame')        # cornice
    box((x0 + x1) / 2, WALL - 0.02, CEIL - 0.13, x1 - x0, 0.04, 0.04, 'wall', 'frame')
    box((x0 + x1) / 2, WALL - 0.015, 0.06, x1 - x0, 0.03, 0.12, 'wall', 'frame')             # skirting
    if planks:
        for k in range(18):
            y = -3.4 + k * 0.32
            box((x0 + x1) / 2, y + 0.16, -0.01, x1 - x0, 0.315, 0.02, 'floor', 'floor')
    else:
        for k in range(10):
            box((x0 + x1) / 2, -3.4 + k * 0.6 + 0.3, -0.01, x1 - x0, 0.595, 0.02, 'floor', 'tile')
    for (wx, wz) in windows: window(wx, wz)
    for (sx, sz) in sockets: socket(sx, sz)
    for (sx, sz) in switches: switch(sx, sz)
    if windows: outside()
    if side is not None:                          # v15 three-quarter view: left side wall closes the corner
        y0, y1 = -3.4, WALL + 0.2; yc, L = (y0 + y1) / 2, y1 - y0
        box(side - 0.1, yc, CEIL / 2, 0.2, L, CEIL, 'wall', 'wall')
        box(side + 0.04, yc, CEIL - 0.05, 0.08, L, 0.10, 'wall', 'frame')              # cornice
        box(side + 0.02, yc, CEIL - 0.13, 0.04, L, 0.04, 'wall', 'frame')
        box(side + 0.015, yc, 0.06, 0.03, L, 0.12, 'wall', 'frame')                    # skirting
        box(side + 0.01, 0.4, 0.3, 0.012, 0.09, 0.09, 'wall', 'frame', bevel=0.003)    # socket

def outside():
    """the same rooftops seen through every window"""
    rr = random.Random(3)
    x = -8.0
    while x < 8.0:
        wb = rr.uniform(1.4, 2.6); hb = rr.uniform(2.0, 3.4)
        box(x + wb / 2, 9.0 + rr.uniform(0, 1.5), hb / 2 - 0.5, wb, 1.0, hb, 'outside', 'outside')
        for k in range(int(hb / 0.9)):
            for j in range(int(wb / 0.7)):
                box(x + 0.35 + j * 0.7, 8.45, 0.6 + k * 0.9, 0.3, 0.05, 0.42, 'outside', 'glass')
        x += wb + rr.uniform(0.2, 0.8)

def window(wx, wz, curtains=True):
    ww, wh = WIN_W, WIN_H
    for (ox, oz, sx, sz) in ((0, wh / 2, ww + 0.14, 0.08), (0, -wh / 2, ww + 0.14, 0.08), (-ww / 2, 0, 0.08, wh + 0.14), (ww / 2, 0, 0.08, wh + 0.14)):
        box(wx + ox, WALL - 0.01, wz + oz, sx, 0.06, sz, 'window', 'frame')
    box(wx, WALL + 0.12, wz, 0.045, 0.05, wh, 'window', 'frame')                 # mullion + transom (4 panes)
    box(wx, WALL + 0.12, wz + 0.08, ww, 0.05, 0.045, 'window', 'frame')
    for sgn in (-1, 1):                                                           # reveal (wall thickness)
        box(wx + sgn * (ww / 2 - 0.01), WALL + 0.1, wz, 0.02, 0.2, wh, 'window', 'plaster')
    box(wx, WALL + 0.1, wz + wh / 2 - 0.01, ww, 0.2, 0.02, 'window', 'plaster')
    box(wx, WALL - 0.06, wz - wh / 2 - 0.06, ww + 0.36, 0.2, 0.05, 'window', 'frame', bevel=0.01)   # sill
    if curtains:
        box(wx, WALL - 0.12, wz + wh / 2 + 0.22, ww + 1.3, 0.03, 0.03, 'curtain', 'metal')
        for sgn in (-1, 1):
            sphere(wx + sgn * (ww / 2 + 0.66), WALL - 0.12, wz + wh / 2 + 0.22, 0.04, 'curtain', 'metal')
            for k in range(5):
                box(wx + sgn * (ww / 2 + 0.12 + k * 0.09), WALL - 0.15 - 0.035 * (k % 2), (wz + wh / 2 + 0.2) / 2 + 0.05,
                    0.10, 0.07, wz + wh / 2 + 0.1, 'curtain', 'curtain', bevel=0.025)

def door_mesh(cx, y, w=DOOR_W, h=DOOR_H, g='doors', casing=True, z0=0.0):
    """THE door: slab, two raised panels (upper taller), knob + rose, two hinges, casing"""
    box(cx, y, z0 + h / 2, w, 0.045, h, g, 'door', bevel=0.004)
    pw = w * 0.66
    for (pz, ph) in ((0.73, 0.38), (0.25, 0.30)):                                 # fractions of the height
        box(cx, y - 0.026, z0 + h * pz, pw, 0.012, h * ph, g, 'frame', bevel=0.006)
        box(cx, y - 0.033, z0 + h * pz, pw - 0.08, 0.006, h * ph - 0.08, g, 'door')
    kx = cx + w / 2 - 0.09
    cyl(kx, y - 0.03, z0 + 1.0, 0.03, 0.012, g, 'metal', 16, rx=math.pi / 2)
    sphere(kx, y - 0.06, z0 + 1.0, 0.03, g, 'metal')
    for hz in (0.25, h - 0.25): box(cx - w / 2 + 0.01, y - 0.03, z0 + hz, 0.02, 0.012, 0.09, g, 'metal')
    if casing:
        for (ox, oz, sx, sz) in ((-w / 2 - 0.04, h / 2, 0.08, h + 0.04), (w / 2 + 0.04, h / 2, 0.08, h + 0.04), (0, h + 0.04, w + 0.16, 0.08)):
            box(cx + ox, y - 0.01, z0 + oz, sx, 0.06, sz, g, 'frame', bevel=0.008)

ARTS = ('mountain', 'sun', 'tree')
def picture(x, z, w, h, art, g='pictures'):
    """THE picture frame: frame + mat + its artwork in low relief (always the same art at the same place)"""
    y = WALL - 0.03
    box(x, y, z, w, 0.035, h, g, 'frame', bevel=0.01)
    box(x, y - 0.02, z, w - 0.07, 0.006, h - 0.07, g, 'canvas')
    iw, ih = w - 0.2, h - 0.2; yy = y - 0.026
    if art == 'mountain':
        for (mx, mh, mw) in ((-0.12, 0.62, 0.55), (0.18, 0.42, 0.4)):
            cyl(x + mx * iw, yy, z - ih / 2 + mh * ih / 2, mw * iw / 1.7, 0.004, g, 'art', 3, rx=math.pi / 2)
        sphere(x + 0.3 * iw, yy, z + 0.28 * ih, 0.08 * iw, g, 'art', sc=(1, 0.15, 1))
    elif art == 'sun':
        box(x, yy, z - 0.12 * ih, iw, 0.004, 0.012, g, 'art')
        sphere(x, yy, z - 0.12 * ih, 0.2 * iw, g, 'art', sc=(1, 0.12, 1))
        for k in range(5):
            a = math.pi * (0.15 + 0.175 * k)
            box(x + 0.32 * iw * math.cos(a), yy, z - 0.12 * ih + 0.32 * iw * math.sin(a), 0.008, 0.004, 0.06 * ih, g, 'art', ry=-(a - math.pi / 2))
    else:
        box(x, yy, z - 0.18 * ih, 0.03 * iw, 0.004, 0.35 * ih, g, 'art')
        sphere(x, yy, z + 0.12 * ih, 0.26 * iw, g, 'art', sc=(1, 0.12, 0.9))
        box(x, yy, z - 0.36 * ih, iw * 0.8, 0.004, 0.01, g, 'art')

def plant(x, y, s=1.0, g='plant'):
    """THE plant: tapered pot + rim + blade leaves fanning out (snake plant)"""
    cyl(x, y, 0.16 * s, 0.15 * s, 0.32 * s, g, 'pot', 20, r2=0.19 * s)
    cyl(x, y, 0.33 * s, 0.2 * s, 0.035 * s, g, 'pot', 20)
    rr = random.Random(11)
    for k in range(11):
        a = k * 2.4; tilt = 0.12 + 0.22 * (k % 3) / 2
        hh = (0.55 + 0.25 * rr.random()) * s
        lx, ly = x + 0.06 * s * math.cos(a), y + 0.06 * s * math.sin(a)
        box(lx + math.sin(tilt) * math.cos(a) * hh / 2, ly + math.sin(tilt) * math.sin(a) * hh / 2, 0.33 * s + hh / 2,
            0.07 * s, 0.012 * s, hh, g, 'leaves', rx=-math.sin(a) * tilt, ry=math.cos(a) * tilt, rz=a + math.pi / 2, bevel=0.005)

def ceiling_light(x, y, g='lights'):
    cyl(x, y, CEIL - 0.03, 0.07, 0.04, g, 'metal', 16)
    cyl(x, y, CEIL - 0.13, 0.006, 0.2, g, 'metal', 6)
    cyl(x, y, CEIL - 0.3, 0.17, 0.16, g, 'shade', 24, r2=0.05)

def floor_lamp(x, y, g='lamp'):
    cyl(x, y, 0.015, 0.16, 0.03, g, 'metal', 20)
    cyl(x, y, 0.75, 0.012, 1.45, g, 'metal', 8)
    cyl(x, y, 1.55, 0.24, 0.32, g, 'shade', 24, r2=0.17)

def desk_lamp(x, y, z, g):
    cyl(x, y, z + 0.012, 0.08, 0.024, g, 'metal', 16)
    cyl(x - 0.06, y, z + 0.2, 0.01, 0.38, g, 'metal', 8, ry=0.35)
    cyl(x - 0.02, y, z + 0.44, 0.01, 0.26, g, 'metal', 8, ry=-1.0)
    cyl(x + 0.1, y, z + 0.44, 0.1, 0.14, g, 'shade', 16, r2=0.035, ry=-2.4)

def books(x0, y, z, n, g, seed=0, lean_last=True, depth=0.2):
    rr = random.Random(seed); x = x0
    for k in range(n):
        th = rr.uniform(0.025, 0.05); hb = rr.uniform(0.18, 0.28)
        lean = 0.35 if (lean_last and k == n - 1) else 0.0
        box(x + th / 2 + (0.06 if lean else 0), y, z + hb / 2 - (0.02 if lean else 0), th, depth, hb, g, 'book', ry=lean, bevel=0.003)
        x += th + 0.004
    return x

def shelf(x, z, w, g='shelf', seed=0):
    box(x, WALL - 0.13, z, w, 0.24, 0.03, g, 'woodd', bevel=0.004)
    for sx in (-w / 2 + 0.1, w / 2 - 0.1): box(x + sx, WALL - 0.04, z - 0.07, 0.02, 0.1, 0.12, g, 'metal')
    e = books(x - w / 2 + 0.05, WALL - 0.14, z + 0.015, int(w / 0.06), g, seed)
    if e < x + w / 2 - 0.15: cyl(x + w / 2 - 0.1, WALL - 0.13, z + 0.1, 0.045, 0.17, g, 'pot', 12, r2=0.03)

def bookcase(x, w=0.8, h=1.9, g='bookcase', seed=0):
    y = WALL - 0.2
    box(x - w / 2 + 0.015, y, h / 2, 0.03, 0.36, h, g, 'woodd'); box(x + w / 2 - 0.015, y, h / 2, 0.03, 0.36, h, g, 'woodd')
    box(x, y + 0.17, h / 2, w, 0.02, h, g, 'woodd')
    for k in range(5):
        zz = 0.05 + k * (h - 0.1) / 4
        box(x, y, zz, w, 0.36, 0.025, g, 'woodd')
        if k < 4:
            e = books(x - w / 2 + 0.05, y - 0.02, zz + 0.013, int((w - 0.1) / 0.045) - R.randint(0, 5), g, seed + k, depth=0.24)
            if k == 1: box(x + w / 2 - 0.13, y, zz + 0.07, 0.14, 0.2, 0.12, g, 'wood', bevel=0.005)

def radiator(x, w=1.0, g='radiator'):
    for k in range(int(w / 0.07)):
        box(x - w / 2 + 0.035 + k * 0.07, WALL - 0.07, 0.45, 0.05, 0.08, 0.55, g, 'metal', bevel=0.01)
    box(x, WALL - 0.07, 0.15, w, 0.03, 0.03, g, 'metal')

def socket(x, z, g='decor'):
    box(x, WALL - 0.008, z, 0.09, 0.012, 0.09, g, 'frame', bevel=0.003)
    for dx in (-0.018, 0.018): box(x + dx, WALL - 0.016, z, 0.008, 0.004, 0.018, g, 'dark')

def switch(x, z, g='decor'):
    box(x, WALL - 0.008, z, 0.08, 0.012, 0.12, g, 'frame', bevel=0.003)
    box(x, WALL - 0.017, z + 0.01, 0.025, 0.006, 0.04, g, 'frame')

def rug(x, y, w, d, g='rug'):
    box(x, y, 0.006, w, d, 0.012, g, 'rug', bevel=0.003)
    box(x, y, 0.013, w - 0.16, d - 0.16, 0.002, g, 'frame')

def mug(x, y, z, g):
    cyl(x, y, z + 0.05, 0.04, 0.1, g, 'mug', 16)
    cyl(x + 0.05, y, z + 0.05, 0.025, 0.01, g, 'mug', 12, rx=math.pi / 2)

def papers(x, y, z, n, g, seed=0):
    rr = random.Random(seed)
    for k in range(n): box(x + rr.uniform(-0.03, 0.03), y + rr.uniform(-0.02, 0.02), z + 0.003 + k * 0.004, 0.21, 0.297, 0.003, g, 'paper', rz=rr.uniform(-0.25, 0.25))

def chair(cx, cy, face=1, g='chair'):
    """THE chair (face=+1: sitter faces +x)"""
    box(cx, cy, 0.46, 0.46, 0.46, 0.05, g, 'woodd', bevel=0.01)
    box(cx - face * 0.21, cy, 0.85, 0.04, 0.44, 0.75, g, 'woodd', bevel=0.01)
    for k in range(3): box(cx - face * 0.205, cy, 0.62 + k * 0.17, 0.045, 0.4, 0.035, g, 'wood')
    for lx in (cx - 0.2, cx + 0.2):
        for ly in (cy - 0.2, cy + 0.2): box(lx, ly, 0.22, 0.035, 0.035, 0.44, g, 'woodd')

def coat_hooks(x, z, n=3, coats=2, g='coats'):
    box(x, WALL - 0.02, z, 0.16 * n + 0.1, 0.03, 0.08, g, 'woodd', bevel=0.005)
    for k in range(n): cyl(x - 0.16 * (n - 1) / 2 + k * 0.16, WALL - 0.07, z, 0.012, 0.09, g, 'metal', 8, rx=math.pi / 2)
    for k in range(coats):
        cx = x - 0.16 * (n - 1) / 2 + k * 0.16 * 2
        cyl(cx, WALL - 0.13, z - 0.45, 0.17, 0.85, g, 'coat', 16, r2=0.09)
        sphere(cx, WALL - 0.11, z - 0.04, 0.08, g, 'coat', sc=(1.3, 0.8, 0.7))

def basket(x, y, g='basket'):
    cyl(x, y, 0.22, 0.24, 0.44, g, 'wood', 24, r2=0.27)
    for k in range(3): sphere(x - 0.1 + k * 0.1, y, 0.45, 0.13, g, 'fabric', sc=(1, 1, 0.5))

def wall_clock_face(x, z, r=0.22, g='decor'):
    cyl(x, WALL - 0.03, z, r, 0.04, g, 'frame', 32, rx=math.pi / 2)
    cyl(x, WALL - 0.051, z, r - 0.03, 0.004, g, 'canvas', 32, rx=math.pi / 2)

def sconce(x, z, g='lights'):
    box(x, WALL - 0.02, z, 0.07, 0.03, 0.12, g, 'metal', bevel=0.005)
    cyl(x, WALL - 0.07, z + 0.02, 0.012, 0.08, g, 'metal', 6, rx=math.pi / 2)
    cyl(x, WALL - 0.11, z + 0.07, 0.07, 0.13, g, 'shade', 16, r2=0.05)

def export(name):
    dg = bpy.context.evaluated_depsgraph_get(); groups = {}
    for ob, g, smooth in OBJS:
        if ob.hide_render: continue
        ev = ob.evaluated_get(dg); me = ev.to_mesh(); me.calc_loop_triangles()
        if len(me.vertices) == 0 or len(me.loop_triangles) == 0: ev.to_mesh_clear(); continue
        M = ob.matrix_world
        co = np.array([tuple(M @ v.co) for v in me.vertices], float)
        tris = np.array([tuple(t.vertices) for t in me.loop_triangles], np.int64)
        mn = [m.name if m else '' for m in me.materials] or ['']
        cls = np.array([mn[min(t.material_index, len(mn) - 1)] for t in me.loop_triangles])
        N3 = M.to_3x3().inverted().transposed()
        if smooth:
            V, N, T = co, np.array([tuple((N3 @ v.normal).normalized()) for v in me.vertices]), tris
        else:
            fn = np.array([tuple((N3 @ t.normal).normalized()) for t in me.loop_triangles])
            V = co[tris].reshape(-1, 3); N = np.repeat(fn, 3, 0); T = np.arange(len(V)).reshape(-1, 3)
        ev.to_mesh_clear()
        cv = lambda A: np.c_[A[:, 0], A[:, 2], A[:, 1]]
        G = groups.setdefault(g, dict(V=[], N=[], T=[], C=[], n=0))
        G['V'].append(cv(V) * 100); G['N'].append(cv(N)); G['T'].append(T + G['n']); G['C'].append(cls); G['n'] += len(V)
    out = {}
    for g, G in groups.items():
        out[g + '__V'] = np.vstack(G['V']); out[g + '__N'] = np.vstack(G['N']); out[g + '__T'] = np.vstack(G['T']); out[g + '__C'] = np.concatenate(G['C'])
    np.savez_compressed(OUT + '/set_%s.npz' % name, **out)
    print(name, {g: len(np.vstack(G['T'])) for g, G in groups.items()}, flush=True)

# ====================================================================== bedroom (bed at left, window at right)
reset()
room(windows=[(1.9, 1.72)], sockets=[(0.6, 0.3), (-3.3, 0.3)], switches=[(-0.55, 1.2)], side=-4.75)
BX0, BX1 = -2.3, -0.1
box((BX0 + BX1) / 2, 1.15, 0.2, BX1 - BX0, 1.6, 0.22, 'bed', 'woodd', bevel=0.02)
box((BX0 + BX1) / 2, 1.15, 0.43, BX1 - BX0 - 0.05, 1.5, 0.24, 'bed', 'sheet', bevel=0.05)
box(BX0 - 0.05, 1.15, 0.6, 0.1, 1.65, 1.2, 'bed', 'woodd', bevel=0.02)
for k in range(4): box(BX0 - 0.0, 1.15, 0.75 + k * 0.1, 0.02, 1.5, 0.015, 'bed', 'wood')
box(BX1 + 0.04, 1.15, 0.36, 0.08, 1.65, 0.72, 'bed', 'woodd', bevel=0.02)
for lx in (BX0 + 0.05, BX1 - 0.05): box(lx, 0.42, 0.05, 0.08, 0.08, 0.1, 'bed', 'woodd')
sphere(BX0 + 0.32, 1.45, 0.62, 0.3, 'bed', 'sheet', sc=(0.7, 0.9, 0.33))
sphere(BX0 + 0.32, 0.85, 0.62, 0.3, 'bed', 'sheet', sc=(0.7, 0.9, 0.33))
box(-2.85, 1.55, 0.3, 0.5, 0.45, 0.6, 'stand', 'wood', bevel=0.015)                 # nightstand
box(-2.85, 1.32, 0.38, 0.4, 0.02, 0.16, 'stand', 'frame'); sphere(-2.85, 1.31, 0.38, 0.018, 'stand', 'metal')
cyl(-2.98, 1.62, 0.66, 0.06, 0.12, 'stand', 'metal', 16); cyl(-2.98, 1.62, 0.86, 0.16, 0.24, 'stand', 'shade', 24, r2=0.10)
cyl(-2.7, 1.7, 0.65, 0.035, 0.1, 'stand', 'glassb', 16)                             # glass of water
box(-2.78, 1.45, 0.615, 0.16, 0.22, 0.03, 'stand', 'book')
bookcase(-4.1, seed=1)
picture(-1.2, 2.0, 0.75, 0.55, 'mountain')
wall_clock_face(0.3, 2.18)
radiator(1.9, 1.0)
rug(1.0, 0.9, 2.4, 1.4)
box(3.6, 1.6, 0.55, 0.7, 0.55, 1.1, 'dresser', 'wood', bevel=0.015)                 # dresser
for k in range(3): box(3.6, 1.32, 0.2 + k * 0.33, 0.6, 0.02, 0.26, 'dresser', 'frame')
for k in range(3): sphere(3.6, 1.3, 0.2 + k * 0.33, 0.015, 'dresser', 'metal')
box(3.6, WALL - 0.03, 1.55, 0.55, 0.03, 0.75, 'dresser', 'glassb', bevel=0.02)       # mirror over it
box(3.45, 1.6, 1.16, 0.18, 0.12, 0.12, 'dresser', 'woodd', bevel=0.01)
plant(3.85, 1.55, 0.45, g='dresser')
basket(2.85, 1.55)
box(-0.35, 0.55, 0.03, 0.12, 0.26, 0.06, 'slippers', 'fabric', bevel=0.02); box(-0.2, 0.6, 0.03, 0.12, 0.26, 0.06, 'slippers', 'fabric', bevel=0.02)
ceiling_light(-1.2, 0.9)
export('bedroom')

# ====================================================================== evidence-board room
reset()
room(sockets=[(-1.0, 0.3), (2.2, 0.3)], switches=[(2.6, 1.2)], side=-3.0)
box(0, WALL - 0.04, 1.75, 3.4, 0.05, 2.0, 'board', 'cork', bevel=0.01)
for (ox, oz, sx, sz) in ((0, 1.0, 3.5, 0.06), (0, -1.0, 3.5, 0.06), (-1.72, 0, 0.06, 2.06), (1.72, 0, 0.06, 2.06)):
    box(ox, WALL - 0.07, 1.75 + oz, sx, 0.06, sz, 'board', 'woodd')
box(0, 0.9, 0.38, 1.6, 0.7, 0.04, 'desk', 'wood', bevel=0.01)
for lx in (-0.75, 0.75):
    for ly in (0.6, 1.2): box(lx, ly, 0.18, 0.05, 0.05, 0.36, 'desk', 'woodd')
desk_lamp(0.55, 1.0, 0.4, 'desk')
papers(-0.35, 0.85, 0.4, 5, 'desk', 1); mug(0.2, 0.75, 0.4, 'desk')
box(-0.95, 0.9, 0.18, 0.45, 0.45, 0.36, 'desk', 'wood')
for k in range(3): box(-2.4 + k * 0.02, 1.6, 0.17 + k * 0.33, 0.5 - 0.04 * k, 0.4, 0.32, 'boxes', 'wood', rz=0.08 * k, bevel=0.01)   # archive boxes
for k in range(4): box(-2.4, 1.38, 0.17 + k * 0.33 - 0.12, 0.2, 0.01, 0.06, 'boxes', 'paper')
cyl(1.25, 0.6, 0.17, 0.15, 0.34, 'bin', 'metal', 20, r2=0.17)                         # waste bin + paper balls
for k in range(4): sphere(1.18 + 0.05 * k, 0.6 + 0.03 * (k % 2), 0.36 + 0.03 * (k % 2), 0.045, 'bin', 'paper')
sphere(1.5, 0.45, 0.04, 0.045, 'bin', 'paper')
for k, (px, pz) in enumerate(((-2.35, 2.2), (-2.25, 1.65), (2.3, 2.1), (2.4, 1.55))):
    box(px, WALL - 0.008, pz, 0.21, 0.004, 0.297, 'decor', 'paper', ry=0.06 * (k - 1.5))
    sphere(px, WALL - 0.012, pz + 0.12, 0.012, 'decor', 'metal')
coat_hooks(3.35, 1.75, n=2, coats=1)
chair(-0.3, 0.35, face=-1)
ceiling_light(0, 0.5)
export('evidence')

# ====================================================================== desk room (window at left)
reset()
room(windows=[(-2.75, 1.75)], sockets=[(1.9, 0.3)], switches=[(2.75, 1.2)], side=-4.5)
box(0.6, 1.25, 0.74, 1.7, 0.75, 0.05, 'desk', 'wood', bevel=0.01)
for lx in (-0.2, 1.4):
    for ly in (0.92, 1.58): box(lx, ly, 0.36, 0.05, 0.05, 0.72, 'desk', 'woodd')
box(1.15, 1.25, 0.5, 0.42, 0.66, 0.44, 'desk', 'wood')
for k in range(3): box(1.15, 0.91, 0.36 + k * 0.14, 0.36, 0.02, 0.1, 'desk', 'frame')
cyl(1.5, 1.45, 0.83, 0.04, 0.12, 'desk', 'metal', 12)                                   # pen cup + pens
for k in range(5): cyl(1.5 + 0.01 * k - 0.02, 1.45, 0.93, 0.004, 0.14, 'desk', 'dark', 6, rx=0.15 * (k - 2))
mug(0.05, 1.5, 0.765, 'desk')
box(0.9, 1.5, 0.98, 0.55, 0.03, 0.34, 'desk', 'tv', bevel=0.01); box(0.9, 1.52, 0.8, 0.04, 0.04, 0.1, 'desk', 'metal')   # monitor
box(0.9, 1.5, 0.772, 0.2, 0.15, 0.012, 'desk', 'metal')
box(0.9, 1.15, 0.775, 0.42, 0.13, 0.015, 'desk', 'frame', bevel=0.003)               # keyboard
desk_lamp(1.3, 1.5, 0.765, 'desk')
for k, (sx, sz) in enumerate(((0.35, 1.45), (0.48, 1.52), (1.45, 1.4))):
    box(sx, WALL - 0.006, sz, 0.08, 0.004, 0.08, 'decor', 'paper', ry=0.1 * (k - 1))   # sticky notes
shelf(0.6, 1.62, 1.1, seed=2)
picture(0.6, 2.25, 0.8, 0.5, 'sun')
chair(-0.75, 0.95, face=1)
cyl(1.75, 1.0, 0.16, 0.13, 0.32, 'bin', 'metal', 20, r2=0.15)
rug(-0.6, 0.95, 1.4, 1.2)
plant(2.45, 1.55, 0.95)
bookcase(3.3, seed=5)
ceiling_light(0.4, 0.9)
export('desk')

# ====================================================================== living room (TV left, couch right)
reset()
room(windows=[(0.2, 1.85)], sockets=[(-1.2, 0.3), (3.1, 0.3)], switches=[(-0.75, 1.2)], side=-3.0)
CX0, CX1 = 0.6, 2.9
box((CX0 + CX1) / 2, 1.25, 0.25, CX1 - CX0, 0.9, 0.3, 'couch', 'fabric', bevel=0.06)
for k in range(2): box(CX0 + 0.12 + 0.55 + k * 1.1, 1.18, 0.47, 1.05, 0.8, 0.16, 'couch', 'fabric', bevel=0.07)
box((CX0 + CX1) / 2, 1.62, 0.65, CX1 - CX0, 0.22, 0.65, 'couch', 'fabric', bevel=0.08)
for ax in (CX0, CX1): box(ax, 1.25, 0.42, 0.22, 0.95, 0.5, 'couch', 'fabric', bevel=0.08)
for lx in (CX0 + 0.05, CX1 - 0.05): box(lx, 0.85, 0.04, 0.05, 0.05, 0.08, 'couch', 'woodd')
box(CX0 + 0.35, 1.45, 0.72, 0.42, 0.14, 0.38, 'couch', 'cushion', rx=-0.25, ry=0.2, bevel=0.06)
box(CX1 - 0.4, 1.45, 0.72, 0.42, 0.14, 0.38, 'couch', 'cushion', rx=-0.25, ry=-0.15, bevel=0.06)
box(CX1 - 0.25, 1.25, 0.66, 0.35, 0.85, 0.03, 'couch', 'coat', ry=0.1, bevel=0.01)     # throw over the arm
box(-2.0, 1.6, 0.28, 1.5, 0.45, 0.55, 'tvstand', 'woodd', bevel=0.01)
for k in range(2): box(-2.35 + k * 0.7, 1.37, 0.28, 0.6, 0.02, 0.38, 'tvstand', 'frame')
box(-2.62, 1.6, 0.6, 0.12, 0.2, 0.1, 'tvstand', 'tv', bevel=0.01)                    # speaker / console
box(-1.4, 1.6, 0.6, 0.12, 0.2, 0.1, 'tvstand', 'tv', bevel=0.01)
box(-2.0, 1.62, 1.12, 1.5, 0.08, 0.9, 'tv', 'tv', bevel=0.01)
box(-2.0, 1.58, 1.12, 1.38, 0.01, 0.78, 'tv', 'screen')
box(-2.0, 1.65, 0.58, 0.3, 0.15, 0.06, 'tv', 'tv')
box(0.7, 0.55, 0.22, 1.0, 0.5, 0.04, 'table', 'wood', bevel=0.01)
for lx in (0.25, 1.15):
    for ly in (0.35, 0.75): box(lx, ly, 0.1, 0.04, 0.04, 0.2, 'table', 'woodd')
mug(0.4, 0.55, 0.24, 'table')
papers(0.95, 0.55, 0.24, 3, 'table', 4)
box(0.65, 0.45, 0.25, 0.16, 0.05, 0.02, 'table', 'tv', rz=0.4, bevel=0.005)            # remote
rug(0.8, 0.75, 2.6, 1.6)
picture(1.75, 2.05, 1.1, 0.55, 'mountain')
shelf(-2.0, 2.1, 1.2, seed=7)
floor_lamp(3.3, 1.55)
plant(3.75, 1.45, 1.0)
box(-0.75, 1.75, 0.27, 0.4, 0.3, 0.54, 'sidetable', 'wood', bevel=0.01)
plant(-0.75, 1.75, 0.42, g='sidetable')
ceiling_light(0.7, 0.8)
export('living')

# ====================================================================== war room
reset()
room(planks=False, sockets=[(-3.0, 0.3), (3.0, 0.3)], switches=[(3.6, 1.2)], side=-4.2)
box(0, WALL - 0.04, 1.65, 4.2, 0.05, 2.1, 'map', 'mapb', bevel=0.01)
for (ox, oz, sx, sz) in ((0, 1.05, 4.3, 0.07), (0, -1.05, 4.3, 0.07), (-2.12, 0, 0.07, 2.17), (2.12, 0, 0.07, 2.17)):
    box(ox, WALL - 0.08, 1.65 + oz, sx, 0.07, sz, 'map', 'woodd')
box(0, 0.6, 0.82, 2.8, 1.1, 0.06, 'table', 'woodd', bevel=0.02)
for lx in (-1.3, 1.3):
    for ly in (0.15, 1.05): box(lx, ly, 0.4, 0.08, 0.08, 0.8, 'table', 'woodd')
for k in range(7):
    cyl(-1.0 + k * 0.32, 0.5 + 0.12 * (k % 3), 0.88, 0.03, 0.06, 'table', 'metal', 10)
    sphere(-1.0 + k * 0.32, 0.5 + 0.12 * (k % 3), 0.93, 0.03, 'table', 'metal')
box(0.3, 0.6, 0.856, 1.4, 0.8, 0.006, 'table', 'paper')
mug(-1.15, 0.3, 0.85, 'table'); mug(1.1, 0.9, 0.85, 'table')
cyl(0.95, 0.35, 0.88, 0.04, 0.5, 'table', 'paper', 12, ry=math.pi / 2)                # rolled map
for k, cxp in enumerate((-0.9, 0.0, 0.9)):
    chair(cxp, 1.35, face=1, g='chairs') if False else None
for k, (cxp, cyp, rz_) in enumerate(((-0.8, 1.45, 0.0), (0.7, 1.5, 0.15))):            # chairs behind the table
    box(cxp, cyp, 0.46, 0.46, 0.46, 0.05, 'chairs', 'woodd', bevel=0.01)
    box(cxp, cyp + 0.21, 0.85, 0.44, 0.04, 0.75, 'chairs', 'woodd', rz=rz_, bevel=0.01)
for side in (-1, 1):
    cyl(side * 2.6, 1.7, 1.2, 0.02, 2.4, 'flags', 'metal', 8)
    box(side * 2.6 + side * 0.32, 1.7, 2.1, 0.62, 0.02, 0.42, 'flags', 'curtain', bevel=0.01)
box(-3.5, 1.7, 0.5, 0.9, 0.45, 1.0, 'cabinet', 'metal', bevel=0.01)                   # cabinet + globe
for k in range(3): box(-3.5, 1.47, 0.2 + k * 0.32, 0.8, 0.01, 0.26, 'cabinet', 'frame')
cyl(-3.5, 1.7, 1.06, 0.1, 0.03, 'cabinet', 'woodd', 16); cyl(-3.5, 1.7, 1.16, 0.012, 0.2, 'cabinet', 'metal', 8)
sphere(-3.5, 1.7, 1.38, 0.2, 'cabinet', 'mapb', seg=24)
cyl(3.5, 1.7, 0.55, 0.16, 1.1, 'cooler', 'metal', 20); cyl(3.5, 1.7, 1.3, 0.14, 0.4, 'cooler', 'glassb', 20)
ceiling_light(-1.0, 0.6); ceiling_light(1.0, 0.6)
export('warroom')

# ====================================================================== hallway (long wall with doors)
reset()
room(x0=-14, x1=14)
for k, dx in enumerate(np.arange(-12, 13, 3.5)):
    door_mesh(dx, WALL - 0.03)
    picture(dx + 1.75, 1.65, 0.5, 0.4, ARTS[k % 3])
    sconce(dx + 1.75, 2.3)
    switch(dx + 0.68, 1.15)
    if k % 2 == 0: coat_hooks(dx - 1.35, 1.75, n=3, coats=2)
    else:
        box(dx - 1.4, 1.8, 0.4, 0.8, 0.32, 0.04, 'console', 'wood', bevel=0.01)          # console table + bowl + plant
        for lx in (-0.35, 0.35): box(dx - 1.4 + lx, 1.8, 0.2, 0.03, 0.03, 0.4, 'console', 'woodd')
        cyl(dx - 1.6, 1.8, 0.44, 0.09, 0.05, 'console', 'pot', 16, r2=0.06)
        plant(dx - 1.15, 1.8, 0.5, g='console')
rug(0, 1.0, 26.0, 0.9)
for k, dx in enumerate(np.arange(-10.25, 12, 3.5)): ceiling_light(dx, 0.9)
export('hallway')

# ====================================================================== closet room (closet at right, calendar at left)
reset()
room(sockets=[(-2.4, 0.3)], switches=[(2.55, 1.2)], side=-3.8)
CLX, CLW, CLH = 1.5, 1.5, 2.2
box(CLX, WALL + 0.25, CLH / 2, CLW, 0.5, CLH, 'closet_in', 'dark')
for (ox, oz, sx, sz) in ((-CLW / 2 - 0.04, CLH / 2, 0.08, CLH + 0.04), (CLW / 2 + 0.04, CLH / 2, 0.08, CLH + 0.04), (0, CLH + 0.04, CLW + 0.16, 0.08)):
    box(CLX + ox, WALL - 0.03, oz, sx, 0.06, sz, 'closet_frame', 'frame', bevel=0.008)          # same casing as THE door
box(-1.4, WALL - 0.03, 1.75, 0.8, 0.04, 0.05, 'cal', 'metal')
picture(0.15, 2.05, 0.6, 0.5, 'tree')
radiator(-0.35, 0.9)
coat_hooks(-3.2, 1.75, n=3, coats=2)
for k in range(4): box(-3.3 + k * 0.22, 1.7, 0.05, 0.12, 0.28, 0.08, 'shoes', 'dark', rz=0.1 * (k % 2), bevel=0.02)
box(-3.0, 1.7, 0.18, 1.0, 0.35, 0.03, 'shoes', 'woodd')
plant(-2.0, 1.65, 0.9)
box(3.25, WALL - 0.03, 1.4, 0.5, 0.03, 1.2, 'mirror', 'glassb', bevel=0.02)
box(3.25, WALL - 0.035, 1.4, 0.58, 0.02, 1.28, 'mirror', 'frame', bevel=0.01)
basket(3.6, 1.5)
rug(0.0, 0.9, 2.2, 1.3)
ceiling_light(0.3, 0.8)
export('closet')

# ====================================================================== THE door as a free asset (hinge on its right edge at the origin)
reset()
door_mesh(CLW / 2, 0.0, w=CLW, h=CLH, g='door', casing=False)     # hinges at x=0 (mirrored on load)
export('asset_door')
