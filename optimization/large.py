"""Sparse augmented Lagrangian for the same separator NLP as small_nlp.

The inner objective is divided by rho to keep the penalty Hessian O(1).
dual = lambda/rho, cost = 1/rho. A damped semismooth Newton iteration
uses the active Jacobian to correct the long wavelength compression modes.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve
from contact import Lines,penetration,side,fixed

def correct(model,z,dual,cost,iterations,reg):
    """Gauss-Newton steps with a line search on the actual nonlinear merit."""
    unit=np.zeros_like(z)
    unit[-1]=cost
    used=0
    for _ in range(iterations):
        f,d=model.evaluate(z)
        g=f+dual
        pos=np.maximum(0.,g)
        grad=model.vjp(d,pos)+unit
        if abs(grad).max() < max(cost*1e-5,3e-14):
            break
        J=model.jac(d)
        # Re-evaluate the active mask along the tentative direction. A near
        # flush stack can change many binding inequalities in a single step.
        active=g>0
        delta=np.zeros_like(z)
        for k in range(3):
            A=J[active]
            H=(A.T@A).tocsc()+eye(len(z),format="csc")*reg
            trial=spsolve(H,-(A.T@g[active]+unit),permc_spec="MMD_AT_PLUS_A")
            used+=1
            if not np.all(np.isfinite(trial)):
                break
            if grad@trial < 0:
                delta=trial
            anew=(g+J@trial)>0
            if np.array_equal(anew,active):
                break
            active=anew
        slope=grad@delta
        if slope>=0:
            reg*=10
            continue
        alpha=min(1.,.04/abs(delta).max())
        old=.5*(pos@pos)
        for _ in range(20):
            z1=z+alpha*delta
            y=np.maximum(0.,model.evaluate(z1)[0]+dual)
            if .5*(y@y)+cost*alpha*delta[-1] <= old + 1e-4*alpha*slope:
                z=z1
                break
            alpha*=.5
        reg=max(1e-11,reg*.4) if alpha>.75 else min(.1,reg*3.)
    return z,reg,used

def settle(p,L,*,stages=3,iters=160):
    history=[]
    # Compress at the actual target first. If it is not feasible, allow some
    # expansion before shrinking again. Initial bad contacts may switch axes.
    p,stats=fixed(p,L,iters)
    history.append(stats)
    delta=min(.12, max(.0004,penetration(p)*np.sqrt(len(p))*.85))
    for k in range(1,stages):
        trial=L+delta*(1.-(k-1)/max(1,stages-1))
        p,stats=fixed(p,trial,iters)
        history.append(stats)
    return p,history[-1]['L'],history

def solve_large(p,L,*,budget=220,refine=2,callback=None,initial_cost=.002,
                levels=9,margin=.09):
    """Minimize L subject to all near lines and all near wall inequalities."""
    history=[]
    model=Lines(p,L,margin)
    z=model.start.copy()
    lam=np.zeros(len(model.evaluate(z)[0]))
    reg=.001
    for k in range(levels):
        cost=initial_cost * .125**min(k,10)
        dual=lam*cost
        def inner(y):
            val,g=model.penalty(y,dual,cost)
            return val-cost*base,g
        base=float(z[-1])
        res=minimize(inner,z,jac=True,method='L-BFGS-B',
            options=dict(maxiter=budget,ftol=1e-27,gtol=max(cost*.0001,1e-14),maxcor=12))
        z=res.x
        z,reg,steps=correct(model,z,dual,cost,refine,min(reg,cost**.65))
        p=model.poses(z).copy()
        L=float(z[-1])
        f,d=model.evaluate(z)
        lam=np.maximum(0.,lam+f/cost)
        grad=model.vjp(d,lam)
        grad[-1]+=1.
        stress=model.stress(lam)
        pen=penetration(p)
        actual,_=side(p)
        stat=dict(L=L,side=actual,penetration=pen,level=k,cost=cost,lbfgs=res.nit,
            linear_solves=steps,violation=float(f.max()),stationarity=float(abs(grad).max()),
            complementarity=float(abs(lam*f).max()),worst=int(stress.argmax()))
        history.append(stat)
        if callback: callback(p,L,stress,stat)
        if pen<5e-14 and stat['violation']<5e-14 and stat['stationarity']<2e-5:
            break
        # Rebuild periodically, and immediately in case of any missed overlap.
        # Transfer dual variables for unchanged line orientations only.
        if (k in (0,2,5) or pen>max(1e-11,2*f.max()+1e-12) or actual>L+max(1e-10,2*f.max()+1e-12)):
            prev=model
            model=Lines(p,L,margin)
            new=model.start.copy()
            old_id=prev.i*len(p)+prev.j
            new_id=model.i*len(p)+model.j
            _,src,dst=np.intersect1d(old_id,new_id,assume_unique=True,return_indices=True)
            same = np.cos(new[model.idx[dst]]-z[prev.idx[src]])>.9
            src,dst=src[same],dst[same]
            for a,b in [(0,0),(model.m,prev.m)]:
                new[model.idx[dst]+a]=z[prev.idx[src]+b]
            new_lam=np.zeros((2*model.m+len(model.w),4))
            ml=lam.reshape(-1,4)
            new_lam[dst]=ml[src]
            new_lam[dst+model.m]=ml[src+prev.m]
            _,src,dst=np.intersect1d(4*prev.w+prev.d,4*model.w+model.d,assume_unique=True,return_indices=True)
            new_lam[dst+2*model.m]=ml[src+2*prev.m]
            lam=new_lam.ravel()
            z=new
    return p,L,stress,history
