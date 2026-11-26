"""v12.2 outfits: each person in a video wears their own fixed clothes (storyboard cast table).

The base figure's top is a smoothed jacket-and-shirt; an outfit reshapes it into a real garment:
  top:    'jacket' (the old look) | 'tee' (crew neck, short sleeves) | 'shirt' (collar, long sleeves) |
          'shirt_rolled' (collar, sleeves rolled to mid-forearm) | 'polo' (collar, short sleeves) |
          'blouse' (small collar, long sleeves) | 'cardigan' (no collar, long sleeves) | 'puffy' (a padded jacket)
  bottom: 'jeans' | 'chinos' | 'trousers' | 'work' | 'dress' (a long dress: no trousers under it)
  extras: 'apron' (bib + skirt panel), 'cake'... (held things are separate: grips)
  build:  'girth' (>1 heavier torso), 'limb' (thicker arms and legs)
  tones:  per garment (top, bottom, shoes, hair, extra) - light 0.02 ... dark 0.6
Everything works on the posed mesh parts in man() (model space, metres) before they go to the world."""
import numpy as np

# label numbers in the person's drawing (actors.MAN_STYLE): 0 skin, 1 top, 2 bottom, 3 shoes, 4 hair, 5 skirt,
# 6 cane, 7 soles, 8 grey hair; new here: 9 apron / extra garment, 10 rolled cuff / collar band
L_EXTRA, L_BAND = 9, 10

_CLS = {}
def _classify(model, tgt):
    """rest-pose classes of the top's triangles (cached per model): collar band, arm position along the arm
    (0 shoulder .. 1 elbow .. 2 wrist) per vertex, and which side"""
    if model in _CLS: return _CLS[model]
    nm = tgt.names; G = tgt.world(tgt.local(None, 0.0))
    P = lambda b: G[nm.index(b)][:3, 3]
    out = {}
    for p in tgt.pose():
        if p['node'] != 'Wolf3D_Outfit_Top': continue
        v = p['verts']; d = np.array(p['dom']); T = p['tris']
        s = np.full(len(v), -1.0); side = np.zeros(len(v), int)
        for sg, sd in ((1, 'Left'), (-1, 'Right')):
            A, E, Hh = P(sd + 'Arm'), P(sd + 'ForeArm'), P(sd + 'Hand')
            for bone, a, b, s0 in ((sd + 'Arm', A, E, 0.0), (sd + 'ForeArm', E, Hh, 1.0)):
                m = d == bone
                if not m.any(): continue
                ab = b - a; u = np.clip(((v[m] - a) @ ab) / (ab @ ab), -0.3, 1.2)
                s[m] = s0 + u; side[m] = sg
            # shoulder verts out on the arm (weighted to the shoulder bone but past the joint) count as s ~ 0
        collar = (d == 'Neck')
        out = dict(s=s, side=side, collar_tri=collar[T].all(1), collar_y=v[:, 1], tris=T)
    _CLS[model] = out
    return out

def _seg_closest(P, a, b):
    ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab + 1e-12), 0, 1)
    return a + t[:, None] * ab[None]

def dress(model, tgt, parts, labs, Gf, v):
    """apply the variant's outfit (v['outfit']) to the posed parts / labels in place. Returns extra parts and their labels."""
    of = v.get('outfit')
    if not of: return [], []
    nm = tgt.names; J = lambda b: Gf[nm.index(b)][:3, 3]
    cl = _classify(model, tgt)
    top = of.get('top', 'jacket'); extra_p, extra_l = [], []
    if top != 'jacket':                                  # v12.2: a real garment built on the skeleton replaces the jacket top
        import garments as GA
        for i in range(len(parts) - 1, -1, -1):
            if parts[i]['node'] == 'Wolf3D_Outfit_Top': del parts[i]; del labs[i]
        gp, gl = GA.pose(model, tgt, of, Gf)
        extra_p.append(gp); extra_l.append(gl)
    for i, p in enumerate(parts):
        if top != 'jacket': break
        if p['node'] != 'Wolf3D_Outfit_Top' or len(p['verts']) != len(cl['s']): continue
        V = p['verts'].copy(); lab = labs[i]; T = p['tris']
        ctri = cl['collar_tri']
        if len(ctri) != len(T):                                  # the casual cut (coat tail gone) already dropped triangles
            from actor2 import _top_keep
            kp = _top_keep(model, tgt).get('keep')
            ctri = ctri[kp] if kp is not None and len(kp) == len(ctri) and kp.sum() == len(T) else np.zeros(len(T), bool)
        if top != 'jacket':
            p['uv'] = None; p['tangent'] = None                      # no printed-on jacket details (lapels, bow tie, buttons)
        # ---- sleeves
        cut = dict(tee=0.42, polo=0.42, shirt_rolled=1.42, dress=0.30).get(top)
        if cut is not None:
            s = cl['s']; bare = s > cut
            band = (s > cut - (0.16 if top == 'shirt_rolled' else 0.05)) & ~bare
            for sg, sd in ((1, 'Left'), (-1, 'Right')):
                A, E, Hh = J(sd + 'Arm'), J(sd + 'ForeArm'), J(sd + 'Hand')
                m = (cl['side'] == sg) & (s >= 0)
                if not m.any(): continue
                Q = V[m]; C1 = _seg_closest(Q, A, E); C2 = _seg_closest(Q, E, Hh)
                C = np.where((np.linalg.norm(Q - C1, axis=1) < np.linalg.norm(Q - C2, axis=1))[:, None], C1, C2)
                k = np.ones(len(Q))
                k[bare[m]] = np.where(s[m][bare[m]] > 1.0, 0.70, 0.80)    # bare arm: slimmer than the sleeve was
                k[band[m]] = 1.10 if top == 'shirt_rolled' else 1.03       # the rolled cuff / the hem stands proud a little
                V[m] = C + (Q - C) * k[:, None]
            tb = bare[T].sum(1) >= 2
            lab = lab.copy(); lab[tb] = 0
            if top == 'shirt_rolled': lab[(band[T].sum(1) >= 2) & ~tb] = L_BAND
            labs[i] = lab
        # ---- neckline: a crew neck (tee, cardigan, dress) drops the collar; collars stay for shirt/polo/blouse
        if top in ('tee', 'cardigan', 'dress', 'puffy_hood'):
            keep = ~ctri
            p['tris'] = T[keep]; labs[i] = labs[i][keep]; T = p['tris']
        if top in ('shirt', 'shirt_rolled', 'polo', 'blouse'):
            lab = labs[i].copy(); lab[ctri] = L_BAND if top != 'blouse' else 1; labs[i] = lab
        # ---- padding (a puffy jacket): the whole top swells out from the body's centre line and the arms
        if top == 'puffy':
            hip, nk = J('Hips'), J('Neck')
            C = _seg_closest(V, hip, nk); d_ = V - C; V = C + d_ * 1.16
        p['verts'] = V
    # ---- build: a heavier torso / thicker limbs (the whole body, clothes and all)
    gi, li = float(of.get('girth', 1.0)), float(of.get('limb', 1.0))
    if gi != 1.0 or li != 1.0:
        hip, sp2, nk = J('Hips'), J('Spine2'), J('Neck')
        fw = np.cross(J('LeftUpLeg') - J('RightUpLeg'), nk - hip); fw /= np.linalg.norm(fw) + 1e-9
        for p in parts:
            if p['node'] not in ('Wolf3D_Outfit_Bottom', 'Wolf3D_Body') and not (p['node'] == 'Wolf3D_Outfit_Top'): continue
            if p.get('dom') is None: continue
            d = np.array(p['dom']); V = p['verts'].copy()
            torso = np.isin(d, ['Hips', 'Spine', 'Spine1', 'Spine2', 'LeftShoulder', 'RightShoulder'])
            if torso.any() and gi != 1.0:
                Q = V[torso]; C = _seg_closest(Q, hip, nk); D = Q - C
                belly = np.clip((Q - hip) @ fw, 0, None)[:, None] * fw[None] * (gi - 1.0) * 0.9   # the front grows most
                yk = np.clip(1.0 - np.abs(((Q - hip) @ ((nk - hip) / np.linalg.norm(nk - hip))) / np.linalg.norm(nk - hip) - 0.45) * 1.6, 0.35, 1.0)[:, None]
                V[torso] = C + D * (1.0 + (gi - 1.0) * yk) + belly * yk
            if li != 1.0:
                for chain in (('LeftArm', 'LeftForeArm', 'LeftHand'), ('RightArm', 'RightForeArm', 'RightHand'), ('LeftUpLeg', 'LeftLeg', 'LeftFoot'), ('RightUpLeg', 'RightLeg', 'RightFoot')):
                    m = np.isin(d, chain[:2])
                    if not m.any(): continue
                    Q = V[m]; C1 = _seg_closest(Q, J(chain[0]), J(chain[1])); C2 = _seg_closest(Q, J(chain[1]), J(chain[2]))
                    C = np.where((np.linalg.norm(Q - C1, axis=1) < np.linalg.norm(Q - C2, axis=1))[:, None], C1, C2)
                    V[m] = C + (Q - C) * li
            p['verts'] = V
    # ---- a long dress: no trousers under it (the skirt_long accessory is the dress below the waist)
    if of.get('bottom') == 'dress':
        for i, p in enumerate(parts):
            if p['node'] == 'Wolf3D_Outfit_Bottom':
                y = p['verts'][:, 1]; keep = (y[p['tris']].min(1) > J('Hips')[1] - 0.12)       # just the waistband, under the dress top
                p['tris'] = p['tris'][keep]; labs[i] = labs[i][keep]
    # ---- an apron (the rice server): built with the garment (garments.py)
    if of.get('apron') and top == 'jacket':
        from actor2 import _ell, _xf, _rest
        rs = _rest(model); A = lambda bone: Gf[nm.index(bone)] @ np.linalg.inv(rs['G'][nm.index(bone)])
        import shapes as S
        def rb(c, sz, corner):
            m = S.prbox(c, sz, corner=corner, edge=min(sz) * 0.45, axis=2, label=0)
            return np.asarray(m[0], float), np.asarray(m[1], float), np.asarray(m[2])
        gi_ = gi
        for bone, (c, sz, cr) in (('Spine2', ((0, 1.33, 0.128 + 0.03 * (gi_ - 1)), (0.25, 0.22, 0.008), 0.03)),
                                  ('Hips', ((0, 0.86, 0.135 + 0.05 * (gi_ - 1)), (0.40, 0.40, 0.008), 0.04))):
            P_, N_, T_ = rb(c, sz, cr); P_, N_ = _xf(A(bone), P_, N_)
            extra_p.append(dict(verts=P_, normals=N_, tris=T_, mat='', node='acc_apron', dom=None)); extra_l.append(L_EXTRA)
    return extra_p, extra_l

def style(v, base):
    """the variant's tones on top of the base style table"""
    of = v.get('outfit') or {}
    st = dict(base)
    def put(k, tone): st[k] = dict(st.get(k, dict(hatch=None)), tone=float(tone))
    if 'top_tone' in of: put(1, of['top_tone'])
    if 'bottom_tone' in of: put(2, of['bottom_tone'])
    if 'shoe_tone' in of: put(3, of['shoe_tone'])
    if 'hair_tone' in of: put(4, of['hair_tone']); put(8, of['hair_tone'])
    if 'skirt_tone' in of: put(5, of['skirt_tone'])
    st[L_EXTRA] = dict(tone=float(of.get('extra_tone', 0.05)), hatch=None)
    st[L_BAND] = dict(tone=float(of.get('band_tone', of.get('top_tone', 0.06))), hatch=None)
    return st
