"""Smooth exact rotating-square inequalities. Positive residuals are violations.

u=(cos(phi),sin(phi)), line u.p = u.(pi+pj)/2 + offset.
Every near pair uses 8 inequalities. Far pairs and walls are screened at
graph refresh and the returned poses are always checked on a fresh graph.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix

PI2 = np.pi/2
SIGNS = np.array([1.,1.,-1.,-1.]) * .5
OTHER = np.array([1.,-1.,-1.,1.]) * .5

def side(p):
    h = (np.abs(np.cos(p[:,2]))+np.abs(np.sin(p[:,2])))[:,None]/2
    low = np.min(p[:,:2]-h,axis=0)
    high = np.max(p[:,:2]+h,axis=0)
    return float((high-low).max()),low

def neighbors(p, margin=.1):
    i,j = cKDTree(p[:,:2]).query_pairs(2**.5 + 2*margin,output_type='ndarray').T
    x,y = (p[j,:2]-p[i,:2]).T
    a,b = p[i,2],p[j,2]
    ca,sa,cb,sb = np.cos(a),np.sin(a),np.cos(b),np.sin(b)
    axes = np.stack([x*ca+y*sa,y*ca-x*sa,x*cb+y*sb,y*cb-x*sb],axis=1)
    k = np.abs(axes).argmax(axis=1)
    v = axes[np.arange(len(i)),k]
    phi = np.where(k<2,a,b) + (k%2)*PI2 + (v<0)*np.pi
    gap = abs(v)-.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))
    keep = gap < margin
    return i[keep],j[keep],phi[keep],gap[keep]

def penetration(p):
    g=neighbors(p,1e-8)[-1]
    return float(-g.min(initial=0.))

def half(t):
    return .5*(abs(np.cos(t))+abs(np.sin(t)))

def axes(t):
    co,si = np.cos(t),np.sin(t)
    return co[:,None]*SIGNS + si[:,None]*OTHER, -si[:,None]*SIGNS + co[:,None]*OTHER

class Lines:
    def __init__(self,p,L,margin=.12):
        self.n = n = len(p)
        self.i,self.j,phi,_ = neighbors(p,margin)
        self.m = m = len(phi)
        off = .5*(half(p[self.i,2]-phi)-half(p[self.j,2]-phi))
        self.start = np.r_[p.ravel(),phi,off,L]
        # Wall normals point outwards. Include all corners for each near wall.
        self.w,self.d = np.nonzero(np.column_stack((p[:,:2],L-p[:,:2])) < .708+margin)
        self.wa = self.d%2
        self.ws = np.where(self.d>=2,1.,-1.)
        self.hi = (self.d>=2).astype(float)
        self.idx = np.arange(m)+3*n

    def poses(self,z):
        return z[:3*self.n].reshape(-1,3)

    def evaluate(self,z):
        p = self.poses(z)
        i,j,m = self.i,self.j,self.m
        phi = z[3*self.n:3*self.n+m]
        off = z[3*self.n+m:-1]
        u,v = np.cos(phi)*.5,np.sin(phi)*.5
        dx = p[i,0]-p[j,0]
        dy = p[i,1]-p[j,1]
        center = u*dx+v*dy
        D = u*dy-v*dx
        ri,ti = axes(p[i,2]-phi)
        rj,tj = axes(p[j,2]-phi)
        # sign of the j corner is reversed, signs enumerate the same set
        fi = (center-off)[:,None]+ri
        fj = (center+off)[:,None]+rj
        w = self.w
        rw,tw = axes(p[w,2]-self.wa*PI2)
        fw = (self.ws*p[w,self.wa]-z[-1]*self.hi)[:,None]+rw
        return np.concatenate((fi.ravel(),fj.ravel(),fw.ravel())), (u,v,D,ti,tj,tw)

    def vjp(self,diff,weights):
        u,v,D,ti,tj,tw = diff
        m = self.m
        a,b,w = np.split(weights.reshape(-1,4),[m,m*2])
        wa,wb,ww = a.sum(1),b.sum(1),w.sum(1)
        ix = np.einsum('ij,ij->i',a,ti)
        jx = np.einsum('ij,ij->i',b,tj)
        wx = np.einsum('ij,ij->i',w,tw)
        q = wa+wb
        g = np.zeros_like(self.start)
        for k,r in enumerate((u*q,v*q)):
            g[k:3*self.n:3] = (np.bincount(self.i,r,minlength=self.n)
                              -np.bincount(self.j,r,minlength=self.n))
        np.add.at(g,3*self.w+self.wa,self.ws*ww)
        g[2:3*self.n:3] = (np.bincount(self.i,ix,minlength=self.n)
                         +np.bincount(self.j,jx,minlength=self.n)
                         +np.bincount(self.w,wx,minlength=self.n))
        g[3*self.n:3*self.n+m] = D*q-ix-jx
        g[3*self.n+m:-1] = wb-wa
        g[-1] = -ww@self.hi
        return g

    def jac(self,diff):
        u,v,D,ti,tj,tw = diff
        m,ix = self.m,self.idx
        rr,cc,vv = [],[],[]
        def part(start,index,*terms):
            rows = np.arange(start,start+4*len(index))
            for col,data in terms:
                rr.append(rows)
                cc.append(np.broadcast_to(col,index.shape).repeat(4))
                val = np.asarray(data)
                vv.append(val.ravel() if val.ndim==2 else np.broadcast_to(val,index.shape).repeat(4))
        xy = [(3*self.i,u),(3*self.i+1,v),(3*self.j,-u),(3*self.j+1,-v)]
        for s,t,k,sign in [(0,ti,self.i,-1.),(4*m,tj,self.j,1.)]:
            part(s,k,*xy,(3*k+2,t),(ix,D[:,None]-t),(ix+m,sign))
        part(8*m,self.w,(3*self.w+self.wa,self.ws),(3*self.w+2,tw),(len(self.start)-1,-self.hi))
        return coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),
                          shape=(8*m+4*len(self.w),len(self.start))).tocsr()

    def stress(self,lam):
        m = self.m
        both = lam[:8*m].reshape(2,m,4).sum(axis=(0,2))
        return (np.bincount(self.i,both,minlength=self.n) + np.bincount(self.j,both,minlength=self.n)
                + np.bincount(self.w,lam[8*m:].reshape(-1,4).sum(1),minlength=self.n))

    def penalty(self,z,dual=0.,cost=0.):
        f,d = self.evaluate(z)
        pos = np.maximum(0., f+dual)
        g = self.vjp(d,pos)
        g[-1] += cost
        return .5*(pos@pos)+cost*z[-1],g

def fixed(p,L,steps=100,margin=.12):
    graph=Lines(p,L,margin)
    def fg(x):
        val,g = graph.penalty(np.append(x,L))
        return val,g[:-1]
    r=minimize(fg,graph.start[:-1],jac=True,method="L-BFGS-B",
               options=dict(maxiter=steps,ftol=1e-22,gtol=1e-12,maxcor=16))
    return graph.poses(r.x).copy(),dict(L=float(L),penalty=float(r.fun),steps=r.nit)

def small_nlp(p,L,margin=.12):
    graph = Lines(p,L,margin)
    c = np.zeros_like(graph.start)
    c[-1] = 1.
    cons = dict(type="ineq",fun=lambda z:-graph.evaluate(z)[0],
                jac=lambda z:-graph.jac(graph.evaluate(z)[1]).toarray())
    r=minimize(lambda z:z[-1],graph.start,jac=lambda z:c,method="SLSQP",
               constraints=[cons],options=dict(maxiter=150,ftol=2e-13))
    f,d=graph.evaluate(r.x)
    lam = r.multipliers
    return graph.poses(r.x).copy(),r.x[-1],graph.stress(lam),dict(
        status=r.message,steps=r.nit,violation=float(f.max()),stationarity=float(np.max(abs(c+graph.vjp(d,lam)))),
        complementarity=float(np.max(abs(f*lam))))

def check_jac():
    rng=np.random.default_rng(42)
    p=rng.uniform(0.,3.,(15,3))
    graph=Lines(p,3.)
    z=graph.start+rng.normal(0,.1,len(graph.start))
    f,d=graph.evaluate(z)
    weights=rng.normal(size=len(f))
    J=graph.jac(d)
    vjp_err=float(np.max(abs(J.T@weights-graph.vjp(d,weights))))
    err=0.
    for h in np.eye(len(z))*1e-6:
        diff=(graph.evaluate(z+h)[0]-graph.evaluate(z-h)[0])/2
        err=max(err,float(np.max(abs(diff-J@h)))/1e-6)
    assert err<2e-8 and vjp_err<2e-12,(err,vjp_err)
    return dict(shape=J.shape,finite_difference_error=err,adjoint_error=vjp_err)
