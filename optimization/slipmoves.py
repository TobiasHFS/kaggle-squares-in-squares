"""Switch the supporting face at a loaded row end, preserving the square count.

At fixed angles a pair's configuration obstacle is a centrally symmetric
octagon (a square when aligned). Move their relative centre round a vertex
onto the next face. Other sites are pushed along the same ray by the smallest
slide compatible with the new contact and walls. A uniform slack per edge
allows a jammed stack to share the required travel. No stochastic motion.

This is a constructor. Its output can overlap and still requires the contact
solver and independent validation. No cached array is returned to the caller.
"""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


_REACH = .38
_TINY = 3.e-10


def _dot(x, y):
    return np.einsum('...k,...k->...', x, y)


class _Slides:
    def __init__(self, p, L, load):
        self.p, self.L, self.load = p, L, load
        self.n = n = len(p)
        theta = p[:, 2]
        c, s = np.cos(theta), np.sin(theta)
        # A pair outside this radius cannot acquire contact. Maximum relative
        # motion, even including the pushed squares, is _REACH.
        pair = cKDTree(p[:, :2]).query_pairs(2**.5 + _REACH, output_type='ndarray')
        self.i, self.j = i, j = pair.T
        self.dx = p[j, :2] - p[i, :2]
        axes = np.stack((c, s, -s, c), 1).reshape(n, 2, 2)
        self.axes = np.concatenate((axes[i], axes[j]), axis=1)
        self.u = _dot(self.axes, self.dx[:, None, :])
        h = .5 * (abs(c) + abs(s))
        self.left = np.maximum(0., p[:, :2] - h[:, None])
        self.right = np.maximum(0., L - p[:, :2] - h[:, None])
        t = theta[j] - theta[i]
        self.h = .5 * (1 + abs(np.sin(t)) + abs(np.cos(t)))
        self.best = abs(self.u).max(1)
        self.gap = self.best - self.h
        # If the input chart is slightly infeasible, constrain the additional
        # penetration only. The slack below is measured in ray length.
        self.width = (np.minimum(self.h, self.best) - _TINY)[:, None]

    def proposals(self, deep):
        """Find adjacent facets on the actual pair obstacle, using both signs."""
        p, i, j = self.p, self.i, self.j
        theta = (p[:, 2]+np.pi/4) % (np.pi/2)-np.pi/4
        change = abs((theta[j]-theta[i]+np.pi/4) % (np.pi/2)-np.pi/4)
        mask = (self.gap < .028) & (self.gap > -.04)
        mask &= (change > .018) & (np.maximum(abs(theta[i]), abs(theta[j])) > .09)
        k = np.flatnonzero(mask)
        if not len(k):
            return []
        u = self.u[k]
        normals = self.axes[k]*np.where(u < 0., -1., 1.)[:, :, None]
        aa = normals[np.arange(len(k)), abs(u).argmax(1)]
        # With a travel limit < 1/2, a reachable new supporting normal
        # necessarily has positive projection at the starting position.
        a = aa[:, None, :]
        b = normals
        cs = np.clip(_dot(a, b), -1., 1.)
        sn = np.sqrt(np.maximum(0., 1.-cs*cs))
        # Midpoint of the two normal lines' intersection in relative coordinates.
        vertex = self.h[k, None, None]*(a+b)/(1.+np.maximum(0., cs[:, :, None]))
        distance = np.linalg.norm(vertex-self.dx[k, None, :], axis=2)
        m, face = np.nonzero((sn>.017) & (cs>=-1.e-10) & (distance<_REACH))
        k = k[m]
        turn = sn[m, face]
        a = aa[m]
        b = normals[m, face]
        tangent = (cs[m, face, None]*b-a) / turn[:, None]
        run = distance[m, face]
        # Keep a definite gap to the old face. Half-turn equivalents are
        # handled by signed normals rather than angle bin assumptions.
        inset = np.minimum(.097, (.009 if deep else .0025) / turn)
        inset += (.025+.24*run) if deep else (.004+.09*run)
        target = vertex[m, face] + tangent*inset[:, None]
        proj = abs(_dot(self.axes[k], target[:, None, :]))
        # Reject nonadjacent facets and any step past the far vertex.
        valid = proj.max(1) <= self.h[k] + 1.e-8
        delta = target - self.dx[k]
        travel = np.linalg.norm(delta, axis=1)
        valid &= (travel < _REACH) & (travel > .003)
        w = self.load[i[k]] + self.load[j[k]]
        seam = np.minimum(abs(theta[i[k]]), abs(theta[j[k]])) < .035
        priority = ((.24 + w) * (.55 + turn) * (1.+.45*seam)
                    / (.012 + travel + 2.*abs(self.gap[k]))**.8)
        order = np.argsort(-priority, kind='stable')
        return [(int(k[r]), delta[r]/travel[r], float(travel[r]), float(turn[r]),
                 float(priority[r]), int(face[r])) for r in order if valid[r]]

    def slide(self, edge, d, length, turn, priority, face):
        """Push both ends of a support switch through a directed contact graph."""
        i, j = self.i, self.j
        lo, hi = i[edge], j[edge]
        inv = 1./np.maximum(abs(d), 1.e-14)
        plus = np.where(d>0., self.right, self.left)*inv
        minus = np.where(d>0., self.left, self.right)*inv
        plus[:, abs(d)<1.e-14] = np.inf
        minus[:, abs(d)<1.e-14] = np.inf
        plus, minus = plus.min(1), minus.min(1)
        if plus[hi]+minus[lo] < length:
            return None

        # Intersect the ray with all four open support slabs. The forbidden
        # interval for i moving towards j is (enter, -reverse). Its reverse
        # is the interval for j moving towards i. Empty intervals mean that
        # a tangential slide can pass the neighbour without exerting a push.
        v = self.axes[:, :, 0]*d[0] + self.axes[:, :, 1]*d[1]
        orient = np.where(v<0., -self.u, self.u)
        rate = 1./np.maximum(abs(v), 1.e-14)
        enter = ((orient-self.width)*rate).max(1)
        reverse = ((-orient-self.width)*rate).max(1)
        block = (enter+reverse < 0.)
        block[edge] = False
        fwd = block & (enter >= 0.) & (enter < length)
        rev = block & (reverse >= 0.) & (reverse < length)
        row = np.r_[i[fwd], j[rev]]
        col = np.r_[j[fwd], i[rev]]
        values = np.r_[enter[fwd], reverse[rev]]
        graph = csr_matrix((values, (row,col)), shape=(self.n, self.n))
        back = graph.T.tocsr()
        cost, cost_rev = graph.data.copy(), back.data.copy()

        # A positive slide t of hi forces site z forward by at least
        # t-dist(hi,z). A negative slide t-length of lo analogously pushes
        # predecessors of lo backwards. The two cones must not intersect.
        def limits(slack):
            graph.data[:] = cost + slack
            back.data[:] = cost_rev + slack
            a = dijkstra(graph, indices=hi, limit=length)
            if a[lo] < length:
                return None
            b = dijkstra(back, indices=lo, limit=length)
            tmin = max(0., length-(b+minus).min())
            tmax = min(length, (a+plus).min())
            if tmin > tmax:
                return None
            return a,b,tmin,tmax

        slack = 0.
        bounds = limits(0.)
        if bounds is None:
            left, slack = 0., min(length, .16)
            bounds = limits(slack)
            if bounds is None:
                return None
            for _ in range(8):
                mid = .5*(left+slack)
                attempt = limits(mid)
                if attempt is None:
                    left = mid
                else:
                    bounds, slack = attempt, mid
        a,b,tmin,tmax = bounds
        # Split the requested movement between the two cones to minimize
        # squared site travel. The derivative is monotone and piecewise linear.
        def shifts(t):
            return np.maximum(t-a,0.) - np.maximum(length-t-b,0.)
        for _ in range(10):
            t = .5*(tmin+tmax)
            if shifts(t).sum()>0.:
                tmax = t
            else:
                tmin = t
        shift = shifts(.5*(tmin+tmax))
        changed = np.flatnonzero(abs(shift)>1.e-12)
        u = self.u + (shift[j]-shift[i])[:, None]*v
        gap = abs(u).max(1)-self.h
        added = np.maximum(0.,np.minimum(0.,self.gap)-gap)
        cost = float(np.linalg.norm(added))
        peak = float(added.max())
        score = priority**.65 / (.005 + cost + peak)
        info = dict(pair=[int(lo),int(hi)], normal=int(face),
                    turn_deg=float(np.degrees(np.arcsin(min(1.,turn)))),
                    slide=length, moved=int(len(changed)), slack=float(slack),
                    peak=peak, l2=cost, load=float(self.load[lo]+self.load[hi]),
                    direction=d.tolist())
        return score, changed, shift[changed,None]*d, info


@lru_cache(maxsize=6)
def _rank(raw, L, load_bytes, deep):
    p = np.frombuffer(raw, np.float64).reshape(-1,3)
    graph = _Slides(p, L, np.frombuffer(load_bytes, np.float64))
    choices = []
    for prop in graph.proposals(deep)[:50]:
        move = graph.slide(*prop)
        if move is not None:
            choices.append(move)
    return sorted(choices, key=lambda x:-x[0])


def build(p, L, stress, variant):
    """Return a full-count support switch and JSON diagnostics.

    Pass x,y centres and radians with lower box corner (0,0). Stress can
    be any nonnegative vector of site loads or None. Variants 0..15 select
    short switches, 16..31 deeper switches and 32..47 two disjoint moves.
    With fewer applicable seam contacts, the rank wraps modulo availability.
    An upright-only layout is returned unchanged with an empty moves list.
    """
    q = np.array(p, dtype=np.float64, copy=True, order='C')
    if q.ndim!=2 or q.shape[1]!=3 or not np.isfinite(q).all():
        raise ValueError('Expected finite (n,3) poses')
    L, variant = float(L), int(variant)
    load = np.zeros(len(q))
    if stress is not None:
        weights = np.asarray(stress,float)
        if weights.shape!=load.shape or not np.isfinite(weights).all():
            raise ValueError('Expected a finite length-n load vector')
        floor = max(float(np.max(weights,initial=0.))*.01, 1.e-12)
        load = np.sqrt(np.maximum(weights,0.)/(floor*100))
    deep, double = (variant//16)%2, (variant//32)%2
    choices = _rank(q.tobytes(), L, load.tobytes(), deep)
    info = dict(variant=variant, mode='double' if double else 'single',
                depth='deep' if deep else 'short', available=len(choices), moves=[])
    if not choices:
        return q,info
    rank = (variant%16) % len(choices)
    runs = [choices[rank]]
    if double:
        # Keep the second cone outside the first cone's swept neighbourhood.
        active = runs[0][1]
        nearest = cKDTree(q[active,:2]).query(q[:,:2])[0]
        for candidate in choices:
            if nearest[candidate[1]].min() > 2**.5 + 2*_REACH:
                runs.append(candidate)
                break
    for _, ids, offset, details in runs:
        q[ids,:2] += offset
        info['moves'].append(dict(details))
    return q,info
