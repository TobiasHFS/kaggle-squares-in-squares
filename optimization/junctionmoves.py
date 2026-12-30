"""Rebuild a tilted row where its last square meets an upright stair.

The six-site rows in 413 and 455 changed together with a third square,
the next upright at the step. In a local frame the step consists of J at
the origin, B above it, and E at the right end of a descending tilted row.
Quarter turns and reflections of that frame are equivalent.

This constructor changes the support triangle E,J,B and refits the row to
it. Other rows, counts and site indices are preserved. An output can still
overlap the surrounding cap. Rebuild the free NLP and certify independently.
"""
import numpy as np
from scipy.spatial import cKDTree


_Q = np.pi/2


def _fold(theta):
    return (theta + _Q/2) % _Q - _Q/2


def _h(theta):
    return .5*(np.abs(np.cos(theta)) + np.abs(np.sin(theta)))


def _axis(theta):
    return np.stack((np.cos(theta), np.sin(theta)), axis=-1)


def _perp(a):
    return np.stack((-a[..., 1], a[..., 0]), axis=-1)


def _row(p, tree, tip, e, t):
    """Follow unit spacings backwards. Adjacent bars can slide independently."""
    row = [tip]
    while len(row) < 15:
        last = row[-1]
        near = np.asarray(tree.query_ball_point(p[last, :2]-e, .53), dtype=int)
        if not len(near):
            break
        step = p[last, :2]-p[near, :2]
        gap = abs(step @ e-1.)
        shift = abs(step @ t)
        turn = abs(_fold(p[near, 2]-p[tip, 2]))
        ok = (gap < .065) & (turn < .082) & (shift < .48)
        if not ok.any():
            break
        r = np.argmin(np.where(ok, gap+.16*shift+turn, np.inf))
        row.append(int(near[r]))
    return row


def _sites(p, L, weight, tree):
    """Locate a nearly common corner using angles, projected distances and load."""
    i, j = tree.query_pairs(1.46, output_type='ndarray').T
    i, j = np.r_[i, j], np.r_[j, i]
    delta = p[j, :2]-p[i, :2]
    rel = _fold(p[i, 2]-p[j, 2])
    a = abs(rel)
    normal = np.arctan2(delta[:, 1], delta[:, 0])
    u = _axis(p[j, 2]+_Q*np.rint((normal-p[j, 2])/_Q))
    hand = np.where(rel < 0., 1., -1.)
    v = hand[:, None]*_perp(u)
    x = (delta*u).sum(1)
    y = -(delta*v).sum(1)
    w = .5+_h(a)
    # At equal support on J's normal and E's normal, E=(-w,w-cos(a)).
    dx, dy = x-w, y-(w-np.cos(a))
    keep = ((a > .21) & (a < .625) & (abs(_fold(p[j, 2])) < .1)
            & (abs(dx) < .055) & (abs(dy) < .135))
    options = []
    for r in np.flatnonzero(keep):
        tip, base = int(i[r]), int(j[r])
        distance, b = tree.query(p[base, :2]+v[r])
        b = int(b)
        beta = -hand[r]*_fold(p[b, 2]-p[base, 2])
        if distance > .145 or abs(beta) > .15:
            continue
        e = np.cos(a[r])*u[r]-np.sin(a[r])*v[r]
        t = np.sin(a[r])*u[r]+np.cos(a[r])*v[r]
        row = _row(p, tree, tip, e, t)
        if len(row) < 2:
            continue
        # A long wall-anchored row with a loaded tip is preferred. Neither
        # wall contact nor a particular row length is required for transfer.
        end = p[row[-1]]
        axis = int(np.argmax(abs(u[r])))
        wall = (end[axis] if u[r, axis] > 0 else L-end[axis])-_h(end[2])
        support = float(weight[tip]+weight[base]+.5*weight[b])
        scale = (1.+.6*(abs(wall) < .04))*(1.+.7*np.exp(-abs(len(row)-6)/2))
        prior = 1./(1.+((a[r]-.4045)/.105)**2)
        merit = scale*prior*(.35+support)/(.035+abs(dx[r])+abs(dy[r]))
        # Prefer tips that currently bear on the upright face.
        if dx[r] < -.002:
            merit *= .57
        options.append((float(merit), row, base, b, u[r], v[r], float(hand[r]),
                        float(a[r]), float(beta), support, float(wall)))
    return sorted(options, key=lambda a: (-a[0], a[1][0], a[2]))


def _phase(p, L, tree, row, end, e, t, theta):
    """Place all remaining sites at integer distance along e from E.

    At fixed angles each other square forbids one open interval on a site's
    tangent line. Intersect the four SAT slabs, then test the endpoints of
    their union, including box endpoints. Minimize peak penetration with a
    separate slack bisection per site. The new row has unit normal separations
    internally, so these one-dimensional choices are independent.
    """
    ids = np.asarray(row[1:], dtype=int)
    old = p[ids, :2]
    correction = (end-old) @ e - np.arange(1, len(row))
    if abs(correction).max() > .19:
        return None
    start = old+correction[:, None]*e
    # Wall bounds on the signed slide along t.
    h = _h(theta)
    den = np.where(abs(t) > 1.e-12, t, 1.)
    low, high = (h-start)/den, (L-h-start)/den
    fixed = abs(t) <= 1.e-12
    if np.any(fixed & ((start < h-1.e-10) | (start > L-h+1.e-10))):
        return None
    lo = np.maximum(-.18, np.where(fixed, -np.inf, np.minimum(low, high)).max(1))
    hi = np.minimum(.18, np.where(fixed, np.inf, np.maximum(low, high)).min(1))
    if (lo > hi+1.e-10).any():
        return None
    # Tree refers to the source packing. Only B has moved outside this row
    # and its shift is bounded by the neighbourhood test in _proposal.
    fixed_ids = np.ones(len(p), dtype=bool)
    fixed_ids[row] = False
    blocks = [[b for b in near if fixed_ids[b]]
              for near in tree.query_ball_point(start, 1.98)]
    width = max(map(len, blocks))
    if not width:
        return start+np.clip(np.zeros(len(ids)), lo, hi)[:, None]*t
    idx = np.array([b+[0]*(width-len(b)) for b in blocks])
    use = np.arange(width)[None, :] < np.array(list(map(len, blocks)))[:, None]
    other = p[idx]
    g = _axis(other[:, :, 2])
    axes = np.stack((np.broadcast_to(e, g.shape), np.broadcast_to(t, g.shape),
                     g, _perp(g)), axis=2)
    proj = np.einsum('ijk,ijlk->ijl', start[:, None, :]-other[:, :, :2], axes)
    vel = axes @ t
    proj = np.where(vel < 0., -proj, proj)
    speed = np.maximum(abs(vel), 1.e-14)
    w = .5+_h(theta-other[:, :, 2])

    def pick(eps):
        bound = np.maximum(0., w-eps[:, None])[:, :, None]
        left = ((-bound-proj)/speed).max(axis=2)
        right = ((bound-proj)/speed).min(axis=2)
        # The nearest free point must be the projected origin or an endpoint.
        d = np.column_stack((np.zeros(len(ids)), left, right))
        d = np.clip(d, lo[:, None], hi[:, None])
        inside = ((d[:, :, None] > left[:, None, :]+1.e-11)
                  & (d[:, :, None] < right[:, None, :]-1.e-11) & use[:, None, :])
        valid = ~inside.any(2)
        best = np.argmin(np.where(valid, abs(d), np.inf), axis=1)
        return valid.any(1), d[np.arange(len(ids)), best]

    lower, upper = np.zeros(len(ids)), np.full(len(ids), .24)
    ok, shift = pick(upper)
    if not ok.all():
        return None
    for _ in range(12):
        mid = (lower+upper)/2
        ok, trial = pick(mid)
        upper = np.where(ok, mid, upper)
        lower = np.where(ok, lower, mid)
        shift = np.where(ok, trial, shift)
    return start+shift[:, None]*t


def _proposal(p, L, tree, site, mode):
    merit, row, j, b, u, v, hand, a0, b0, load, wall = site
    # Six-site rows in the two calibration cases relaxed to a=0.3732..0.3741
    # and b=0.0446..0.0460. The remaining choices test shallower/deeper
    # openings and a shorter segment that can fan away from the rest.
    m = len(row)
    if mode == 0:
        a = .3736 if m == 6 and abs(a0-.4045) < .041 else a0-.18/max(m, 4)
        beta = .0453
    elif mode == 1:
        a, beta = a0-.014, .022
    elif mode == 2:
        a, beta = a0-.031, .046
        row = row[:3]
    elif mode == 3:
        a, beta = a0-.043, .068
    elif mode == 4:
        a, beta = a0, .034
    else:
        # Inverse topology: B upright, E bearing on J's vertical face.
        if b0 < .005:
            return None
        a, beta = a0+min(.035, .68*b0), 0.
    e = np.cos(a)*u-np.sin(a)*v
    t = np.sin(a)*u+np.cos(a)*v
    q = p.copy()
    center = p[j, :2]
    w = .5+_h(a)
    # B rests on J and against the next upright at local (1,1).
    wb = .5+_h(beta)
    z = (1.-wb)*u+wb*v
    q[b, :2] = center+z
    q[b, 2] = p[j, 2]-hand*beta
    # Enforce (J-E).e=w(a), (B-E).t=w(a-beta).
    end = center-w*e+(z@t-.5-_h(a-beta))*t
    if mode == 5:
        end -= .014*v
    tip = row[0]
    if max(np.linalg.norm(end-p[tip, :2]), np.linalg.norm(q[b, :2]-p[b, :2])) > .23:
        return None
    q[tip, :2] = end
    q[row, 2] = p[j, 2]-hand*a
    corner = q[[tip, b]]
    if np.any(np.minimum(corner[:, :2], L-corner[:, :2]) < _h(corner[:, 2])[:, None]-1.e-8):
        return None
    sites = _phase(q, L, tree, row, end, e, t, q[tip, 2])
    if sites is None:
        return None
    q[row[1:], :2] = sites
    ids = row+[b]
    if np.max(abs(p[ids]-q[ids])) < 1.e-9:
        return None
    info = dict(triangle=[tip, j, b], row=row, original_count=m, style=mode,
                original_tilt=a0, original_step=b0, tilt=float(a), step=float(beta),
                upright_gap=float((center-end)@u-w),
                tilted_gap=float((center-end)@e-w),
                load=load, wall_gap=wall, merit=merit)
    return ids, q[ids], info


def build(p, L, stress=None, variant=0):
    """Return full-count overlapping poses and JSON diagnostics.

    Expect centers in [0,L]^2 and angles in radians. Variants 0,1 open the
    two highest ranked junctions independently. 2,3 use a milder rotation,
    4,5 reshape just the final three squares, 6,7 a deeper rotation, 8,9
    keep the row angle and 10,11 close an existing tilted step. 12..23
    try two disjoint junctions together. 24..47 start two ranks lower.
    If no site matches, return an unchanged copy for the caller to skip.
    """
    p = np.asarray(p, dtype=float)
    L, variant = float(L), int(variant)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise ValueError('Expected finite n x 3 poses')
    if not np.isfinite(L) or L <= 0 or variant < 0:
        raise ValueError('Expected positive side and nonnegative variant')
    w = np.ones(len(p)) if stress is None else np.asarray(stress, dtype=float)
    if w.shape != (len(p),) or not np.isfinite(w).all() or w.min() < 0:
        raise ValueError('Expected one nonnegative load per square')
    weight = np.sqrt(w/max(float(w.max()), 1.e-15))
    tree = cKDTree(p[:, :2])
    choices = _sites(p, L, weight, tree)
    q = p.copy()
    mode, rank = (variant//2) % 6, variant % 2 + 2*(variant//24)
    double = bool((variant//12) % 2)
    info = dict(variant=variant, available=len(choices), moves=[])
    chosen = []
    for site in choices:
        opt = _proposal(p, L, tree, site, mode)
        if opt is None:
            continue
        ids, patch, meta = opt
        if rank:
            rank -= 1
            continue
        footprint = ids+[meta['triangle'][1]]
        if chosen:
            if cKDTree(p[chosen, :2]).query(p[footprint, :2])[0].min() < 2.1:
                continue
        q[ids] = patch
        info['moves'].append(meta)
        chosen.extend(footprint)
        if not double or len(info['moves']) == 2:
            break
    if double and len(info['moves']) != 2:
        info['moves'] = []
        return p.copy(), info
    return q, info
