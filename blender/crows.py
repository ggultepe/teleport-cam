"""Carrion crow (Corvus corone) flight sprites for the teleport-cam "crow clone" dissolve.

    tools/blender.sh blender/crows.py -- preview      # large check renders into assets/crows/_preview
    tools/blender.sh blender/crows.py -- flight       # 12 frames x 8 yaws x 2 elevations + manifest.json
    tools/blender.sh blender/crows.py -- feathers     # 8 loose feathers
    tools/blender.sh blender/crows.py -- sheets       # contact sheets from the rendered sprites

The bird is procedural and rebuilt for every frame of the flap cycle:
  * body, beak and nasal bristles are superellipse lofts with subdivision surface;
  * every flight feather (10 primaries, 9 secondaries, 3 tertials per wing), the covert rows, the alula,
    the scapulars and the 12 tail feathers are individual cambered feather cards;
  * a wing is laid out flat in "planform" space (s = out along the span, c = forward, h = up) from a
    three-bone skeleton (humerus, ulna, hand) and then mapped to 3D: the hand curls about the wrist,
    the wing twists, the arm is raised or lowered about the shoulder, and the whole wing sweeps.
Axes: the bird flies along +X, +Z is up, its left wing is +Y. Units are metres.
Camera: orthographic, fixed; the bird is yawed. Yaw 0 flies to image right, 90 away from the camera.
"""
import json
import math
import os
import random
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

ROOT = "/workspace"
OUT = ROOT + "/assets/crows"
FRAMES = 12
YAWS = [0, 45, 90, 135, 180, 225, 270, 315]
ELEVS = [0, 35]
SIZE = 256
FILL = 0.80
SHOULDER = (0.045, 0.040, 0.020)

rad = math.radians


def args():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def sstep(a, b, x):
    t = clamp((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def lerp2(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def dirv(deg):
    return (math.cos(rad(deg)), math.sin(rad(deg)))


# --------------------------------------------------------------------- materials

def _math(nt, op, a, b=None, c=None, clamp_=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp_
    for i, v in enumerate((a, b, c)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def _smooth(nt, x, a, b):
    n = nt.nodes.new("ShaderNodeMapRange")
    n.interpolation_type = "SMOOTHSTEP"
    nt.links.new(x, n.inputs["Value"])
    n.inputs["From Min"].default_value = a
    n.inputs["From Max"].default_value = b
    return n.outputs["Result"]


def feather_mat(name, base=(0.020, 0.022, 0.045), metal=0.12, rough=0.47, splits=0.0, downy=0.0, dens=9.0):
    """Glossy black vane with a blue-violet metallic sheen, barb bump, a rachis line, and (for loose
    feathers) wedge-shaped splits between barbs cut with alpha. UVMap = (along, across); fx = (random, len*10)."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]
    uvn = nt.nodes.new("ShaderNodeUVMap"); uvn.uv_map = "UVMap"
    fxn = nt.nodes.new("ShaderNodeUVMap"); fxn.uv_map = "fx"
    s1 = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(uvn.outputs[0], s1.inputs[0])
    s2 = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(fxn.outputs[0], s2.inputs[0])
    u, v = s1.outputs[0], s1.outputs[1]
    rnd, len10 = s2.outputs[0], s2.outputs[1]
    va = _math(nt, "ABSOLUTE", _math(nt, "MULTIPLY_ADD", v, 2.0, -1.0))
    ul = _math(nt, "MULTIPLY", u, len10)                      # length along the feather, decimetres
    # barbs run diagonally out from the rachis
    barb = _math(nt, "SINE", _math(nt, "SUBTRACT", _math(nt, "MULTIPLY", ul, 75.0), _math(nt, "MULTIPLY", va, 9.0)))
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.0008
    nt.links.new(barb, bump.inputs["Height"])
    nt.links.new(bump.outputs[0], b.inputs["Normal"])
    rach = _math(nt, "SUBTRACT", 1.0, _smooth(nt, va, 0.025, 0.07))
    # colour: per-feather brightness, slightly paler rachis
    mixc = nt.nodes.new("ShaderNodeMix"); mixc.data_type = "RGBA"
    mixc.inputs["A"].default_value = (*base, 1)
    mixc.inputs["B"].default_value = (0.05, 0.05, 0.055, 1)
    nt.links.new(rach, mixc.inputs["Factor"])
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    nt.links.new(mixc.outputs["Result"], hsv.inputs["Color"])
    nt.links.new(_math(nt, "MULTIPLY_ADD", rnd, 0.5, 0.75), hsv.inputs["Value"])
    nt.links.new(hsv.outputs[0], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = metal
    b.inputs["Specular Tint"].default_value = (0.70, 0.74, 1.0, 1)
    b.inputs["Specular IOR Level"].default_value = 0.36
    nt.links.new(_math(nt, "ADD", _math(nt, "MULTIPLY_ADD", rnd, 0.16, rough - 0.08),
                       _math(nt, "MULTIPLY", rach, -0.12)), b.inputs["Roughness"])
    if splits > 0:
        # narrow V-shaped slits between barbs: cells along the barb coordinate, some of them split open
        base_k = _math(nt, "SUBTRACT", 1.0, _smooth(nt, u, 0.08, 0.42))          # 1 at the quill end
        side = _math(nt, "MULTIPLY", _math(nt, "GREATER_THAN", v, 0.5), 17.3)
        w = _math(nt, "ADD", _math(nt, "SUBTRACT", _math(nt, "MULTIPLY", ul, dens), _math(nt, "MULTIPLY", va, 1.3)),
                  _math(nt, "ADD", side, _math(nt, "MULTIPLY", rnd, 50.0)))
        cid = _math(nt, "FLOOR", w)
        x = _math(nt, "ABSOLUTE", _math(nt, "SUBTRACT", _math(nt, "FRACT", w), 0.5))
        n1 = nt.nodes.new("ShaderNodeTexWhiteNoise"); n1.noise_dimensions = "1D"; nt.links.new(cid, n1.inputs["W"])
        n2 = nt.nodes.new("ShaderNodeTexWhiteNoise"); n2.noise_dimensions = "1D"
        nt.links.new(_math(nt, "ADD", cid, 0.37), n2.inputs["W"])
        prob = _math(nt, "MULTIPLY_ADD", base_k, 0.55 * downy, 0.18 + 0.22 * splits)
        exists = _math(nt, "GREATER_THAN", n1.outputs["Value"], _math(nt, "SUBTRACT", 1.0, prob))
        start = _math(nt, "MULTIPLY", n2.outputs["Value"], _math(nt, "MULTIPLY_ADD", base_k, -0.5 * downy, 0.7))
        half = _math(nt, "MULTIPLY", _math(nt, "DIVIDE", _math(nt, "SUBTRACT", va, start), _math(nt, "SUBTRACT", 1.0, start)),
                     _math(nt, "MULTIPLY_ADD", base_k, 0.2 * downy, 0.17))
        alpha = _math(nt, "SUBTRACT", 1.0, _math(nt, "MULTIPLY", exists, _math(nt, "LESS_THAN", x, half)))
        nt.links.new(alpha, b.inputs["Alpha"])
    return m


def plain_mat(name, colour, rough, metal=0.0, coat=0.0, bump=None):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.05
    if bump:
        # contour feathers: noise stretched along the body, as overlapping feather tips
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = bump
        nt.links.new(tc.outputs["Object"], mp.inputs[0])
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 1.0
        nz.inputs["Detail"].default_value = 3.0
        nt.links.new(mp.outputs[0], nz.inputs["Vector"])
        bn = nt.nodes.new("ShaderNodeBump")
        bn.inputs["Strength"].default_value = 0.45
        bn.inputs["Distance"].default_value = 0.003
        nt.links.new(nz.outputs["Fac"], bn.inputs["Height"])
        nt.links.new(bn.outputs[0], b.inputs["Normal"])
        nt.links.new(_math(nt, "MULTIPLY_ADD", nz.outputs["Fac"], 0.3, rough - 0.15), b.inputs["Roughness"])
    return m


def materials():
    return {
        "feather": feather_mat("CrowFlightFeather"),
        "covert": feather_mat("CrowCovertFeather", base=(0.018, 0.019, 0.036), metal=0.10, rough=0.55),
        "body": plain_mat("CrowBodyPlumage", (0.016, 0.017, 0.030), 0.55, metal=0.08, bump=(55, 190, 190)),
        "beak": plain_mat("CrowBeakHorn", (0.010, 0.010, 0.011), 0.38),
        "eye": plain_mat("CrowEyeDark", (0.010, 0.006, 0.004), 0.06, coat=1.0),
        "leg": plain_mat("CrowLegScale", (0.014, 0.014, 0.015), 0.5),
    }


# --------------------------------------------------------------------- mesh helpers

class Cards:
    """Collects feather cards into one mesh."""

    def __init__(self):
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")
        self.fx = self.bm.loops.layers.uv.new("fx")

    def add(self, rows, fmap, rnd, length):
        """rows: [[(s, c, h, u, v) x n] ...] in planform; fmap(s, c, h) -> world xyz."""
        vs = [[(self.bm.verts.new(fmap(p[0], p[1], p[2])), p[3], p[4]) for p in row] for row in rows]
        for i in range(len(vs) - 1):
            for j in range(len(vs[i]) - 1):
                quad = (vs[i][j], vs[i][j + 1], vs[i + 1][j + 1], vs[i + 1][j])
                f = self.bm.faces.new([q[0] for q in quad])
                f.smooth = True
                for loop, q in zip(f.loops, quad):
                    loop[self.uv].uv = (q[1], q[2])
                    loop[self.fx].uv = (rnd, length * 10.0)

    def finish(self, name, mat, parent, subsurf=1):
        me = bpy.data.meshes.new(name)
        self.bm.to_mesh(me)
        self.bm.free()
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        ob.data.materials.append(mat)
        if subsurf:
            md = ob.modifiers.new("sub", "SUBSURF")
            md.levels = md.render_levels = subsurf
        ob.parent = parent
        return ob


def feather_rows(base, ang, L, wl, wt, h0=0.0, tilt=0.0, camber=0.10, curve=0.0, em=None, tip=0.75,
                 nu=13, droop=0.0, root=0.35):
    """One feather card in planform space. base (s, c); ang in degrees from the span axis towards forward.
    wl / wt are the leading / trailing vane widths. em = (u, leading factor, trailing factor) narrows the
    outer part (the emargination that makes the wingtip 'fingers'). v = -1 is the leading edge."""
    d = dirv(ang)
    lead = (-d[1], d[0])
    rows = []
    for i in range(nu):
        u = i / (nu - 1)
        u = 1 - (1 - u) ** 1.25                 # more stations near the tip
        shape = root + (1 - root) * sstep(0.0, 0.2, u)
        if u > tip:
            shape *= max(0.0, 1 - ((u - tip) / (1 - tip)) ** 2) ** 0.5
        shape = max(shape, 0.05)
        fl = ft = 1.0
        if em:
            k = sstep(em[0] - 0.07, em[0] + 0.07, u)
            fl = 1 - (1 - em[1]) * k
            ft = 1 - (1 - em[2]) * k
        cs = base[0] + L * u * d[0] - curve * L * u * u * lead[0]
        cc = base[1] + L * u * d[1] - curve * L * u * u * lead[1]
        row = []
        for v in (-1.0, -0.5, 0.0, 0.5, 1.0):
            w = (wl * fl if v < 0 else wt * ft) * shape
            off = -v * w
            h = h0 + math.tan(rad(tilt)) * off + camber * (wl + wt) * 0.5 * shape * (1 - v * v) - droop * L * u * u
            row.append((cs + lead[0] * off, cc + lead[1] * off, h, u, (v + 1) / 2))
        rows.append(row)
    return rows


def loft(name, sections, mat, parent, n=16, expo=2.0, subsurf=2):
    """sections: (x, zc, half width, top, bottom[, expo]). Superellipse rings, closed with poles."""
    bm = bmesh.new()
    rings = []
    for sec in sections:
        x, zc, hw, top, bot = sec[:5]
        e = sec[5] if len(sec) > 5 else expo
        ring = []
        for k in range(n):
            a = 2 * math.pi * k / n
            ca, sa = math.cos(a), math.sin(a)
            y = hw * math.copysign(abs(ca) ** (2 / e), ca)
            z = zc + (top if sa > 0 else bot) * math.copysign(abs(sa) ** (2 / e), sa)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)
    for a, b in zip(rings, rings[1:]):
        for k in range(n):
            bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k])).smooth = True
    for ring, sec in ((rings[0], sections[0]), (rings[-1], sections[-1])):
        dx = (sections[1][0] - sections[0][0]) if ring is rings[0] else (sections[-1][0] - sections[-2][0])
        sgn = -1 if ring is rings[0] else 1
        pole = bm.verts.new((sec[0] + sgn * abs(dx) * 0.25, 0, sec[1]))
        for k in range(n):
            bm.faces.new((ring[k], ring[(k + 1) % n], pole)).smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(mat)
    md = ob.modifiers.new("sub", "SUBSURF")
    md.levels = md.render_levels = subsurf
    ob.parent = parent
    return ob


def tube(name, pts, radii, mat, parent):
    """Bevelled curve through pts with per-point radius."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 1.0
    cu.bevel_resolution = 3
    cu.use_fill_caps = True
    sp = cu.splines.new("NURBS")
    sp.points.add(len(pts) - 1)
    for p, co, r in zip(sp.points, pts, radii):
        p.co = (*co, 1)
        p.radius = r
    sp.use_endpoint_u = True
    sp.order_u = 3
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(mat)
    ob.parent = parent
    return ob


# --------------------------------------------------------------------- flap cycle

def pose(phase):
    """Wing pose at phase 0..1. 0 = top of the stroke, 0.5 = bottom, then the folded upstroke."""
    w = 2 * math.pi * phase
    up = max(0.0, -math.sin(w))          # upstroke (phase 0.5..1)
    dn = max(0.0, math.sin(w))           # downstroke
    p = {
        "theta": 9 + 43 * math.cos(w),               # arm elevation about the shoulder, degrees
        "fold": 0.52 * up ** 0.75,                   # elbow and wrist flex
        "delta": 13 * dn - 38 * up,                  # hand curl: tips bent up under load / hanging on the upstroke
        "twist": -7 * dn + 15 * up,                  # leading edge down on the power stroke
        "sweep": -8 * math.cos(w) - 5 * up,          # back at the top, forward at the bottom
        "louvre": 5 + 13 * up,                       # primaries rotate open on the upstroke
        "up": up, "dn": dn,
    }
    f = p["fold"]
    p["a_h"] = -30 - 48 * f
    p["a_f"] = 38 + 40 * f
    p["a_m"] = -2 - 78 * f
    S = (0.0, 0.0)
    dh, df, dm = dirv(p["a_h"]), dirv(p["a_f"]), dirv(p["a_m"])
    E = (0.070 * dh[0], 0.070 * dh[1])
    W = (E[0] + 0.085 * df[0], E[1] + 0.085 * df[1])
    T = (W[0] + 0.060 * dm[0], W[1] + 0.060 * dm[1])
    p.update(S=S, E=E, W=W, T=T)
    p["spread"] = 1 - 0.62 * f                       # the primary fan closes as the wrist flexes
    p["db"] = dirv(p["a_m"] - 12 * p["spread"])      # curl direction: along the middle primaries
    return p


def wing_map(p, side, wb=1.0):
    """Planform (s, c, h) -> body space for one wing. wb weights the hand curl."""
    W, db = p["W"], p["db"]
    delta, tw_max, th, sw = rad(p["delta"]) * wb, rad(p["twist"]), rad(p["theta"]), rad(p["sweep"])
    Q = 0.24

    def f(s, c, h):
        if c < 0:
            h -= 0.45 * c * c                         # chordwise camber: the trailing edge droops
        rs, rc = s - W[0], c - W[1]
        q = rs * db[0] + rc * db[1]
        if q > 0 and abs(delta) > 1e-5:
            k = -rs * db[1] + rc * db[0]
            n = 10
            dq = q / n
            ic = isn = 0.0
            for j in range(n):
                a = delta * sstep(0, Q, (j + 0.5) * dq)
                ic += math.cos(a) * dq
                isn += math.sin(a) * dq
            a = delta * sstep(0, Q, q)
            along = ic - h * math.sin(a)
            h = isn + h * math.cos(a)
            s = W[0] + along * db[0] - k * db[1]
            c = W[1] + along * db[1] + k * db[0]
        tw = tw_max * clamp(s / 0.42)
        c, h = c * math.cos(tw) - h * math.sin(tw), c * math.sin(tw) + h * math.cos(tw)
        y = s * math.cos(th) - h * math.sin(th)
        z = s * math.sin(th) + h * math.cos(th)
        x = c * math.cos(sw) + y * math.sin(sw)
        y = -c * math.sin(sw) + y * math.cos(sw)
        return (SHOULDER[0] + x, side * (SHOULDER[1] + y), SHOULDER[2] + z)
    return f


# primaries P1 (inner) .. P10 (outer): length, direction when spread (deg from the span axis), emargination
PRIM = [
    (0.170, -84, None), (0.174, -74, None), (0.182, -63, None), (0.198, -51, None),
    (0.226, -39, (0.70, 0.80, 0.72)), (0.260, -27.5, (0.60, 0.62, 0.62)), (0.280, -16.5, (0.54, 0.55, 0.55)),
    (0.278, -6, (0.48, 0.52, 0.52)), (0.254, 4, (0.42, 0.52, 0.52)), (0.196, 14, (0.36, 0.55, 0.50)),
]


def build_wing(p, side, mats, parent, rng):
    S, E, W, T = p["S"], p["E"], p["W"], p["T"]
    flight, covert = Cards(), Cards()
    fm = wing_map(p, side)
    hand_ang = p["a_m"]
    lv = p["louvre"]

    def padd(cards, rows, L, wb=1.0):
        cards.add(rows, fm if wb == 1.0 else wing_map(p, side, wb), rng.random(), L)

    # ---- primaries, their coverts above and below
    prim = []
    for i, (L, a0, em) in enumerate(PRIM):
        t = i / 9
        base = lerp2(W, T, t)
        ang = hand_ang + (a0 + 2) * p["spread"]
        prim.append((base, ang, L))
        outer = i >= 4
        padd(flight, feather_rows(base, ang, L, 0.013 if outer else 0.016, 0.031 if outer else 0.030,
                                  tilt=lv, camber=0.10, curve=0.05 + 0.03 * t, em=em, tip=0.74 if outer else 0.84,
                                  droop=0.02, nu=15), L)
    for i in range(9):
        base, ang, L = prim[i]
        padd(covert, feather_rows(base, ang - 1, 0.070 + 0.012 * (i / 8), 0.010, 0.016, h0=0.0035, tilt=4, tip=0.6, nu=7), 0.07)
        padd(covert, feather_rows(base, ang - 2, 0.062, 0.011, 0.017, h0=-0.0040, tilt=4, tip=0.6, nu=7), 0.06)
    # alula at the wrist leading edge
    lead_h = (-math.sin(rad(hand_ang)), math.cos(rad(hand_ang)))
    for k in range(3):
        b = (W[0] + lead_h[0] * 0.009 + 0.004 * k * math.cos(rad(hand_ang)), W[1] + lead_h[1] * 0.009 + 0.004 * k * math.sin(rad(hand_ang)))
        padd(covert, feather_rows(b, hand_ang + 3 - 3 * k, 0.050 - 0.008 * k, 0.005, 0.008, h0=0.005 + 0.001 * k, tilt=3, tip=0.6, nu=7), 0.05)

    # ---- secondaries along the ulna (S1 at the wrist), coverts
    sec_rot = 0.38 * (p["a_f"] - 38)
    nsec = 9
    for i in range(nsec):
        t = i / (nsec - 1)
        base = lerp2(W, E, t * 0.97)
        ang = -87 - 9 * t + sec_rot
        L = 0.170 - 0.012 * t
        wb = (0.75, 0.5, 0.28, 0.1)[i] if i < 4 else 0.0
        padd(flight, feather_rows(base, ang, L, 0.019, 0.027, tilt=5, camber=0.10, curve=0.03, tip=0.88, droop=0.03), L, wb)
        padd(covert, feather_rows(base, ang - 2, 0.082, 0.015, 0.020, h0=0.0040, tilt=4, tip=0.62, nu=7), 0.08, wb)
        padd(covert, feather_rows(base, ang - 2, 0.092, 0.015, 0.020, h0=-0.0045, tilt=4, tip=0.62, nu=7), 0.09, wb)
        # median coverts, half a step along
        b2 = lerp2(W, E, min(1.0, (i + 0.5) / (nsec - 1)))
        padd(covert, feather_rows(b2, ang - 4, 0.050, 0.012, 0.015, h0=0.0068, tilt=4, tip=0.55, nu=6), 0.05, wb * 0.8)
        padd(covert, feather_rows(b2, ang - 4, 0.056, 0.012, 0.015, h0=-0.0072, tilt=4, tip=0.55, nu=6), 0.05, wb * 0.8)

    # ---- tertials on the humerus by the elbow, scapulars and axillaries closing the gap to the body
    ter_rot = 0.30 * (p["a_h"] + 30)
    for k, (L, a0) in enumerate(((0.135, -101), (0.118, -111), (0.098, -123))):
        base = lerp2(E, S, 0.10 + 0.22 * k)
        flight.add(feather_rows(base, a0 + ter_rot, L, 0.019, 0.025, h0=0.001 + 0.0012 * k, tilt=5, tip=0.80, droop=0.04),
                   wing_map(p, side, 0.0), rng.random(), L)
    for k in range(5):
        base = lerp2(S, E, 0.05 + 0.2 * k)
        a = -112 - 7 * (4 - k) + ter_rot
        covert.add(feather_rows(base, a, 0.100 - 0.008 * (4 - k), 0.016, 0.020, h0=0.008, tilt=4, tip=0.6, nu=7, droop=0.10),
                   wing_map(p, side, 0.0), rng.random(), 0.09)
        covert.add(feather_rows(base, a + 4, 0.095, 0.016, 0.020, h0=-0.008, tilt=4, tip=0.6, nu=7, droop=-0.06),
                   wing_map(p, side, 0.0), rng.random(), 0.09)

    flight.finish("wing_flight", mats["feather"], parent)
    covert.finish("wing_covert", mats["covert"], parent)

    # ---- the arm: bones, muscle, patagium and lesser coverts as one lens-section loft
    FS = (-0.012, 0.014)
    FW = (W[0] + 0.004, W[1] + 0.013)
    ld = (FW[0] - FS[0], FW[1] - FS[1])
    ll = math.hypot(*ld)
    nrm = (-ld[1] / ll, ld[0] / ll)                    # forward normal of the leading edge
    stations = []
    lh, lu = 0.070, 0.085
    for k in range(7):
        t = k / 6
        d = t * (lh + lu)
        B = lerp2((-0.012, 0.0), E, d / lh) if d < lh else lerp2(E, W, (d - lh) / lu)
        F = lerp2(FS, FW, t)
        if (F[0] - B[0]) * nrm[0] + (F[1] - B[1]) * nrm[1] < 0.010:
            F = (B[0] + nrm[0] * 0.010, B[1] + nrm[1] * 0.010)
        R = (B[0] - nrm[0] * lerp(0.026, 0.021, t), B[1] - nrm[1] * lerp(0.026, 0.021, t))
        stations.append((F, R, lerp(0.0085, 0.0052, t)))
    hd = dirv(hand_ang)
    for k in range(1, 5):
        t = k / 4
        B = (W[0] + hd[0] * 0.068 * t, W[1] + hd[1] * 0.068 * t)
        F = (B[0] + lead_h[0] * lerp(0.012, 0.003, t), B[1] + lead_h[1] * lerp(0.012, 0.003, t))
        R = (B[0] - lead_h[0] * lerp(0.019, 0.004, t), B[1] - lead_h[1] * lerp(0.019, 0.004, t))
        stations.append((F, R, lerp(0.0045, 0.0015, t)))
    bm = bmesh.new()
    n = 10
    rings = []
    for F, R, th in stations:
        C = lerp2(R, F, 0.5)
        a = ((F[0] - R[0]) / 2, (F[1] - R[1]) / 2)
        ring = []
        for k in range(n):
            ph = 2 * math.pi * k / n
            cp, sp = math.cos(ph), math.sin(ph)
            # blunt leading edge, sharp trailing edge
            hh = th * sp * (1.0 if cp > 0 else (1 - 0.35 * cp * cp))
            ring.append(bm.verts.new(fm(C[0] + a[0] * cp, C[1] + a[1] * cp, hh)))
        rings.append(ring)
    for a_, b_ in zip(rings, rings[1:]):
        for k in range(n):
            bm.faces.new((a_[k], a_[(k + 1) % n], b_[(k + 1) % n], b_[k])).smooth = True
    bm.faces.new(rings[0]).smooth = True
    bm.faces.new(rings[-1]).smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("wing_arm")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("wing_arm", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(mats["body"])
    md = ob.modifiers.new("sub", "SUBSURF")
    md.levels = md.render_levels = 2
    ob.parent = parent


def build_body(mats, parent, rng, tail_spread=23.0):
    # (x, zc, half width, top, bottom)
    loft("body", [
        (-0.128, 0.006, 0.011, 0.005, 0.006),
        (-0.098, 0.004, 0.027, 0.014, 0.017),
        (-0.062, 0.000, 0.040, 0.027, 0.033),
        (-0.022, -0.002, 0.049, 0.040, 0.046),
        (0.024, -0.003, 0.053, 0.045, 0.052),
        (0.064, 0.000, 0.049, 0.043, 0.047),
        (0.094, 0.006, 0.042, 0.038, 0.040),
        (0.116, 0.012, 0.035, 0.035, 0.033),
        (0.136, 0.017, 0.031, 0.0335, 0.030),
        (0.154, 0.018, 0.027, 0.029, 0.026),
        (0.168, 0.015, 0.018, 0.020, 0.018),
    ], mats["body"], parent, expo=2.15)
    # heavy, slightly decurved beak
    bs = []
    for t in (0.0, 0.14, 0.30, 0.48, 0.66, 0.82, 0.93, 1.0):
        x = 0.164 + 0.060 * t
        zc = 0.0135 - 0.0035 * t * t
        hw = 0.0125 * (1 - t) ** 0.62 + 0.0008
        top = 0.0150 * (1 - t ** 2.0) ** 0.9 + 0.0007      # culmen stays high, then curves down to the tip
        bot = 0.0105 * (1 - t) ** 0.85 + 0.0007
        bs.append((x, zc, hw, top, bot))
    loft("beak", bs, mats["beak"], parent, n=12, expo=2.3)
    # nasal bristles over the base of the upper mandible
    loft("bristles", [(0.154 + 0.036 * t, 0.0195 - 0.003 * t, 0.0165 * (1 - t) ** 0.6 + 0.001,
                       0.0165 * (1 - t) ** 0.5 + 0.001, 0.005 * (1 - t) + 0.0008) for t in (0.0, 0.3, 0.6, 0.85, 1.0)],
         mats["body"], parent, n=12)
    for side in (-1, 1):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.0048, location=(0.149, side * 0.0243, 0.0245))
        eye = bpy.context.object
        bpy.ops.object.shade_smooth()
        eye.data.materials.append(mats["eye"])
        eye.parent = parent
        # legs tucked back under the belly, toes clenched
        y = side * 0.017
        tube("leg", [(-0.030, y, -0.044), (-0.055, y, -0.036), (-0.080, y * 0.95, -0.025), (-0.098, y * 0.9, -0.016)],
             [0.0045, 0.0036, 0.0030, 0.0030], mats["leg"], parent)
        for k in (-1, 0, 1):
            yy = y * 0.9 + k * 0.006
            tube("toe", [(-0.098, y * 0.9, -0.016), (-0.108, yy, -0.013), (-0.116, yy, -0.015), (-0.115, yy, -0.020)],
                 [0.0026, 0.0022, 0.0018, 0.0008], mats["leg"], parent)

    # tail: 12 rectrices, the middle pair on top, rounded fan
    tail = Cards()
    for side in (-1, 1):
        def tm(s, c, h, side=side):
            return (-0.078 + c, side * s, 0.005 + h + 0.06 * c)
        for i in range(6):
            t = (i + 0.5) / 6
            L = 0.176 - 0.024 * t ** 1.6
            tail.add(feather_rows(((i + 0.5) * 0.0042, 0.0), -90 + tail_spread * t, L, 0.012, 0.018, h0=-0.0013 * i, tilt=4,
                                  camber=0.08, curve=-0.015, tip=0.88, nu=11), tm, rng.random(), L)
        # upper and under tail coverts
        for i in range(4):
            t = (i + 0.5) / 4
            tail.add(feather_rows((t * 0.016, 0.012), -90 + 16 * t, 0.075, 0.012, 0.014, h0=0.0045, tilt=3, tip=0.55, nu=7, droop=0.05),
                     tm, rng.random(), 0.07)
            tail.add(feather_rows((t * 0.016, 0.012), -90 + 16 * t, 0.085, 0.012, 0.014, h0=-0.0075, tilt=3, tip=0.55, nu=7, droop=-0.03),
                     tm, rng.random(), 0.07)
    tail.finish("tail", mats["feather"], parent)


def build_crow(phase, mats):
    rng = random.Random(7)
    root = bpy.data.objects.new("crow", None)
    bpy.context.scene.collection.objects.link(root)
    p = pose(phase)
    build_body(mats, root, rng, tail_spread=23 + 3 * p["dn"])
    for side in (1, -1):
        build_wing(p, side, mats, root, random.Random(11 + side))
    return root


def clear_crow(root):
    for ob in list(root.children):
        data = ob.data
        bpy.data.objects.remove(ob)
        if data and data.users == 0:
            (bpy.data.meshes if isinstance(data, bpy.types.Mesh) else bpy.data.curves).remove(data)
    bpy.data.objects.remove(root)


def crow_points(root):
    pts = []
    for ob in root.children:
        if ob.type == "MESH":
            pts += [tuple(v.co) for v in ob.data.vertices]
    return np.array(pts)


# --------------------------------------------------------------------- scene

def setup_scene(size, samples=96):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.max_bounces = 4
    sc.cycles.transparent_max_bounces = 12
    sc.render.film_transparent = True
    sc.render.resolution_x = sc.render.resolution_y = size
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "8"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.render.threads_mode = "AUTO"
    world = bpy.data.worlds.new("room")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.50, 0.52, 0.56, 1)
    bg.inputs[1].default_value = 0.05                 # low ambient
    sc.world = world

    def area(name, direction, dist, size_, power, colour):
        li = bpy.data.lights.new(name, "AREA")
        li.shape = "DISK"
        li.size = size_
        li.energy = power
        li.color = colour
        ob = bpy.data.objects.new(name, li)
        d = Vector(direction).normalized()
        ob.location = d * dist
        ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
        sc.collection.objects.link(ob)
    # the camera sits at -Y: image left is -X, image top is +Z
    area("key", (-0.60, -0.62, 0.80), 3.0, 2.0, 90, (1.0, 0.97, 0.92))      # soft key, top-left, front
    area("rim", (0.55, 0.85, 0.55), 3.0, 1.8, 28, (0.62, 0.76, 1.0))        # cool rim from behind-right
    area("bounce", (0.2, -0.5, -0.9), 3.0, 3.0, 30, (1.0, 0.95, 0.9))        # floor bounce
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cob = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(cob)
    sc.camera = cob
    return sc, cob


def aim(cob, elev, scale):
    """Camera `elev` degrees below the bird, looking up at the origin."""
    a = rad(90 + elev)
    cob.rotation_euler = (a, 0, 0)
    d = Vector((0, math.sin(a), -math.cos(a)))
    cob.location = -d * 5.0
    cob.data.ortho_scale = scale
    cob.data.clip_start = 0.1
    cob.data.clip_end = 20


def project(pts, yaw, elev):
    """World points -> camera plane (u right, v up) for a bird yawed about Z."""
    cy, sy = math.cos(rad(yaw)), math.sin(rad(yaw))
    x = pts[:, 0] * cy - pts[:, 1] * sy
    y = pts[:, 0] * sy + pts[:, 1] * cy
    z = pts[:, 2]
    e = rad(elev)
    return x, z * math.cos(e) - y * math.sin(e)


def render(path):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


# --------------------------------------------------------------------- image helpers (numpy)

def load(path):
    im = bpy.data.images.load(path)
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[::-1].copy()


def save(arr, path):
    h, w = arr.shape[:2]
    im = bpy.data.images.new("out", w, h, alpha=True)
    im.alpha_mode = "STRAIGHT"
    im.pixels.foreach_set(np.ascontiguousarray(arr[::-1], np.float32).ravel())
    im.filepath_raw = path
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


def over(dst, src, x, y):
    """Composite a straight-alpha sprite onto an opaque RGB(A) canvas."""
    h, w = src.shape[:2]
    a = src[:, :, 3:4]
    dst[y:y + h, x:x + w, :3] = dst[y:y + h, x:x + w, :3] * (1 - a) + src[:, :, :3] * a
    dst[y:y + h, x:x + w, 3] = 1.0


def shrink(img, k):
    """Area downscale by an integer factor, alpha-weighted."""
    h, w = img.shape[:2]
    pm = img.copy()
    pm[:, :, :3] *= pm[:, :, 3:4]
    pm = pm.reshape(h // k, k, w // k, k, 4).mean(axis=(1, 3))
    a = np.maximum(pm[:, :, 3:4], 1e-6)
    pm[:, :, :3] /= a
    return pm


def grid(tiles, cols, bg):
    th, tw = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.empty((rows * th, cols * tw, 4), np.float32)
    canvas[:, :, :3] = bg
    canvas[:, :, 3] = 1
    for i, t in enumerate(tiles):
        over(canvas, t, (i % cols) * tw, (i // cols) * th)
    return canvas


def room_background(w, h, seed=3):
    """A soft, slightly noisy mid-grey 'webcam room': wall gradient, window glow, shelf edge, sensor grain."""
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = 0.50 - 0.10 * (yy / h) + 0.05 * (xx / w)
    img += 0.16 * np.exp(-(((xx - 0.78 * w) / (0.16 * w)) ** 2 + ((yy - 0.25 * h) / (0.30 * h)) ** 2))
    img -= 0.10 * np.exp(-(((xx - 0.12 * w) / (0.10 * w)) ** 2 + ((yy - 0.75 * h) / (0.35 * h)) ** 2))
    img -= 0.06 * ((yy > 0.62 * h) & (yy < 0.64 * h))
    low = r.normal(0, 1, (h // 16 + 2, w // 16 + 2)).astype(np.float32)
    low = np.kron(low, np.ones((16, 16), np.float32))[:h, :w]
    for k in (16, 12, 8, 6, 4, 3, 2, 1):
        low = (low + np.roll(low, k, 0) + np.roll(low, k, 1) + np.roll(low, -k, 0) + np.roll(low, -k, 1)) / 5
    img += 0.12 * low
    rgb = np.stack([img * 1.03, img, img * 0.96], -1)
    rgb += r.normal(0, 0.012, rgb.shape)
    out = np.ones((h, w, 4), np.float32)
    out[:, :, :3] = np.clip(rgb, 0, 1)
    return out


# --------------------------------------------------------------------- modes

def find_scale(mats):
    """One orthographic scale for every sprite: the widest pose fills FILL of the frame."""
    mu = mv = 0.0
    for f in range(FRAMES):
        root = build_crow(f / FRAMES, mats)
        pts = crow_points(root)
        for e in ELEVS:
            for yw in YAWS:
                u, v = project(pts, yw, e)
                mu = max(mu, float(np.abs(u).max()))
                mv = max(mv, float(np.abs(v).max()))
        clear_crow(root)
    return max(2 * mu / FILL, 2 * mv / 0.94), mu, mv


def mode_preview(sel):
    sc, cob = setup_scene(640, samples=64)
    mats = materials()
    os.makedirs(OUT + "/_preview", exist_ok=True)
    views = {"below": (0, 90), "side": (0, 0), "q": (315, 20), "top": (0, -90), "front": (270, 0), "away": (135, 35)}
    frames = [int(a) for a in sel if a.isdigit()] or [0, 3, 6, 9]
    names = [a for a in sel if a in views] or ["below", "side", "q"]
    for f in frames:
        root = build_crow(f / FRAMES, mats)
        tiles = []
        for nm in names:
            yaw, elev = views[nm]
            root.rotation_euler = (0, 0, rad(yaw))
            aim(cob, elev, 1.22)
            path = f"{OUT}/_preview/f{f:02d}_{nm}.png"
            render(path)
            tiles.append(load(path))
        save(grid(tiles, len(tiles), (0.5, 0.5, 0.5)), f"{OUT}/_preview/row_f{f:02d}.png")
        clear_crow(root)


def mode_flight():
    sc, cob = setup_scene(SIZE, samples=96)
    mats = materials()
    scale, mu, mv = find_scale(mats)
    os.makedirs(OUT + "/flight", exist_ok=True)
    for f in range(FRAMES):
        root = build_crow(f / FRAMES, mats)
        for e in ELEVS:
            aim(cob, e, scale)
            for yw in YAWS:
                root.rotation_euler = (0, 0, rad(yw))
                render(f"{OUT}/flight/e{e}_y{yw:03d}_f{f:02d}.png")
        clear_crow(root)
    anchor = [SIZE / 2, SIZE / 2]
    manifest = {
        "sprite_size": [SIZE, SIZE],
        "frames_per_cycle": FRAMES,
        "yaws": YAWS,
        "elevations": ELEVS,
        "yaw_convention": "degrees; 0 = flying to image right, 90 = away from the camera, 180 = left, 270 = towards the camera",
        "elevation_convention": "camera this many degrees below the bird, looking up; 0 = camera level",
        "frame_convention": "f00 = wings at the top, f01-f05 = downstroke (primaries spread), f06 = bottom, f07-f11 = folded upstroke",
        "file_pattern": "flight/e{elev}_y{yaw:03d}_f{frame:02d}.png",
        "alpha": "straight",
        "metres_per_pixel": scale / SIZE,
        "wingspan_m": 2 * mu,
        "body_length_m": 0.37 + 0.11,
        "wingspan_px": 2 * mu / scale * SIZE,
        "anchor_px": {f"e{e}": {f"y{yw:03d}": anchor for yw in YAWS} for e in ELEVS},
        "anchor_note": "body centre (between the shoulders), [x, y] from the top-left; identical for every frame of the cycle",
        "feathers": {"count": 8, "size": [128, 128], "file_pattern": "feathers/feather_{i}.png"},
    }
    with open(OUT + "/manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("SCALE", scale, mu, mv)


def mode_sheets():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for e in ELEVS:
        tiles = [load(f"{OUT}/flight/e{e}_y{yw:03d}_f{f:02d}.png") for yw in YAWS for f in range(FRAMES)]
        name = "contact_sheet" if e == 0 else f"contact_sheet_e{e}"
        save(grid(tiles, FRAMES, (0.5, 0.5, 0.5)), f"{OUT}/{name}.png")
        small = [shrink(t, 4) for t in tiles]
        bgd = room_background(FRAMES * 64, len(YAWS) * 64, seed=3 + e)
        for i, t in enumerate(small):
            over(bgd, t, (i % FRAMES) * 64, (i // FRAMES) * 64)
        save(bgd, f"{OUT}/{name}_64px.png")
    fe = [load(f"{OUT}/feathers/feather_{i}.png") for i in range(8)]
    save(grid(fe, 8, (0.5, 0.5, 0.5)), f"{OUT}/feathers/contact_sheet.png")


# --------------------------------------------------------------------- loose feathers

def mode_feathers():
    sc, cob = setup_scene(128, samples=160)
    os.makedirs(OUT + "/feathers", exist_ok=True)
    quill = plain_mat("CrowQuillHorn", (0.035, 0.034, 0.036), 0.28)
    # kind, length, leading w, trailing w, emargination, tip, curve, downy, (curl deg, twist deg), (rx, ry, rz)
    spec = [
        ("primary", 0.27, 0.012, 0.030, (0.52, 0.55, 0.55), 0.74, 0.07, 0.0, (22, 14), (-18, 10, 38)),
        ("contour", 0.062, 0.015, 0.016, None, 0.55, 0.02, 1.0, (55, 10), (25, -12, 118)),
        ("secondary", 0.16, 0.019, 0.028, None, 0.88, 0.04, 0.25, (-18, -10), (-30, -14, -52)),
        ("contour", 0.055, 0.014, 0.015, None, 0.5, -0.03, 1.0, (-60, -22), (-22, 22, -24)),
        ("tail", 0.18, 0.013, 0.019, None, 0.88, -0.02, 0.2, (12, 30), (12, 0, 84)),
        ("primary", 0.20, 0.014, 0.030, (0.38, 0.6, 0.55), 0.76, 0.08, 0.0, (-30, 40), (35, 18, 158)),
        ("contour", 0.07, 0.016, 0.018, None, 0.6, 0.05, 1.0, (45, 30), (-38, 26, 62)),
        ("covert", 0.085, 0.014, 0.019, None, 0.62, 0.04, 0.6, (40, -35), (28, -24, -128)),
    ]
    for i, (kind, L, wl, wt, em, tip, curve, downy, (curl, twist), rot) in enumerate(spec):
        mat = feather_mat(f"CrowLooseFeather{i}", splits=0.55 if kind != "contour" else 0.9, downy=downy,
                          rough=0.44 if kind != "contour" else 0.55, dens=9.0 if kind not in ("contour", "covert") else 26.0)
        root = bpy.data.objects.new("feather", None)
        sc.collection.objects.link(root)
        kc, kt = rad(curl) / L, rad(twist) / L

        def fmap(s, c, h, kc=kc, kt=kt, L=L):
            # s runs along the feather: curl it in the s-h plane, then twist about its length
            if abs(kc) > 1e-6:
                a = kc * s
                s, h = (math.sin(a) / kc) - h * math.sin(a), (1 - math.cos(a)) / kc + h * math.cos(a)
            t = kt * s
            c, h = c * math.cos(t) - h * math.sin(t), c * math.sin(t) + h * math.cos(t)
            return (s - L * 0.45, c, h)
        cards = Cards()
        cards.add(feather_rows((0, 0), 0, L, wl, wt, camber=0.16, curve=curve, em=em, tip=tip, nu=26,
                               root=0.2 if kind == "contour" else 0.3), fmap, 0.37 + 0.07 * i, L)
        cards.finish("vane", mat, root, subsurf=2)
        # rachis and bare calamus
        pts, radii = [], []
        cal = 0.16 if kind != "contour" else 0.10
        for k in range(14):
            u = -cal + (1 + cal) * k / 13
            d = (1.0, 0.0)
            lead = (0.0, 1.0)
            uu = max(u, 0.0)
            pts.append(fmap(L * u - curve * L * uu * uu * lead[0], -curve * L * uu * uu * lead[1], 0.0008))
            radii.append(lerp(0.0016, 0.0002, clamp((u + cal) / (1 + cal))) * (L / 0.2) ** 0.5)
        tube("rachis", pts, radii, quill, root)
        from mathutils import Matrix
        # broadside to the camera, then tilted, leaned, and spun in the image plane
        root.matrix_world = (Matrix.Rotation(rad(rot[2]), 4, "Y") @ Matrix.Rotation(rad(rot[1]), 4, "Z")
                             @ Matrix.Rotation(rad(90 + rot[0]), 4, "X"))
        bpy.context.view_layer.update()
        # frame it: the feather fills ~86% of the sprite
        P = []
        for ob in root.children:
            if ob.type == "MESH":
                P += [ob.matrix_world @ v.co for v in ob.data.vertices]
        xs = [q.x for q in P]; zs = [q.z for q in P]
        cx, cz = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2
        root.matrix_world.translation = (-cx, 0, -cz)
        aim(cob, 0, max(max(xs) - min(xs), max(zs) - min(zs)) / 0.86)
        render(f"{OUT}/feathers/feather_{i}.png")
        clear_crow(root)


if __name__ == "__main__":
    a = args()
    mode = a[0] if a else "preview"
    if mode == "preview":
        mode_preview(a[1:])
    elif mode == "flight":
        mode_flight()
    elif mode == "feathers":
        mode_feathers()
    elif mode == "sheets":
        mode_sheets()
    elif mode == "stats":
        for f in a[1:]:
            im = load(f"{OUT}/{f}.png")
            m = im[:, :, 3] > 0.9
            lum = im[:, :, :3].mean(-1)[m]
            print("STAT", f, int(m.sum()), np.percentile(lum, [10, 50, 90, 99]).round(2), im[:, :, :3][m].mean(0).round(2))
    else:
        raise SystemExit("unknown mode " + mode)
