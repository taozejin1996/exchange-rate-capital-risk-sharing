"""Cross-border pricing experiments. Independent of the manuscript build files.

Retailer and supplier optimize expected profits in their own currencies.
The optional joint benchmark uses production-cost financing, with no capital
pooling and supplier-funded green investment. It is NOT an ownership-merger model.
"""
from dataclasses import dataclass, replace, asdict
import math
import numpy as np
from scipy.special import ndtr, gammaincc, gammaln
from scipy.optimize import brentq, minimize, differential_evolution, NonlinearConstraint


@dataclass(frozen=True)
class Params:
    a: float = 1500.
    b: float = 50.
    k: float = 15.
    I: float = 40.
    c: float = 6.
    mu: float = 1.5
    r: float = .05   # per study period; not interpreted as an annual rate
    s: float = .19   # log standard deviation; NOT standard deviation of X
    dist: str = 'lognormal'

    @property
    def cv(self):
        return math.sqrt(math.expm1(self.s*self.s))

    def validate(self):
        assert min(self.a,self.b,self.I,self.c,self.mu)>0
        assert self.k>=0 and self.r>=0 and self.s>=0
        assert self.k**2 < 8*self.I*self.b*self.mu
        assert self.dist in ('lognormal','gamma')


def tail(t, n, P):
    """E[X**n 1{X>t}]. Lognormal and matched-mean/CV Gamma."""
    if t == math.inf:
        return 0.
    if P.s == 0:
        return P.mu**n if P.mu>t else 0.
    if P.dist == 'lognormal':
        m=math.log(P.mu)-P.s**2/2
        pref=math.exp(n*m+n*n*P.s**2/2)
        return pref if t<=0 else pref*ndtr((m+n*P.s**2-math.log(t))/P.s)
    shape=1/math.expm1(P.s*P.s); scale=P.mu/shape
    # Negative complete moments need not exist. For B=0 the reimbursement
    # identities are evaluated directly and never request them.
    if shape+n<=0:
        raise ValueError('Gamma negative tail moment not supported for this shape')
    pref=math.exp(n*math.log(scale)+gammaln(shape+n)-gammaln(shape))
    return pref if t<=0 else pref*gammaincc(shape+n,t/scale)


def density(t,P):
    if t<=0 or not math.isfinite(t) or P.s==0:
        return 0.
    if P.dist=='lognormal':
        z=(math.log(t/P.mu)+P.s**2/2)/P.s
        return math.exp(-z*z/2)/(math.sqrt(2*math.pi)*P.s*t)
    shape=1/math.expm1(P.s*P.s);scale=P.mu/shape
    return math.exp((shape-1)*math.log(t)-t/scale-gammaln(shape)-shape*math.log(scale))


def financing(y,B,P):
    if y<=0:
        return dict(t=math.inf,M0=0.,M1=0.,HR=0.,HS=0.,K=0.)
    t=B/y
    M0=tail(t,0,P);M1=tail(t,1,P)
    HR=max(0.,y*M1-B*M0)
    HS=y if B==0 else max(0.,y*M0-B*tail(t,-1,P))
    return dict(t=t,M0=M0,M1=M1,HR=HR,HS=HS,K=t*t*density(t,P))


def retailer(w,theta,phi,B,P):
    A=P.a+P.k*theta
    if P.s==0:
        q0=max(0.,(A-P.b*w*P.mu)/2)
        q1=max(0.,(A-P.b*w*P.mu*(1+phi*P.r))/2)
        q=min(q0,max(q1,B/(w*P.mu)))
    elif B==0:
        q=max(0.,(A-P.b*w*P.mu*(1+phi*P.r))/2)
    else:
        def f(q):
            M1=tail(B/(w*q),1,P) if q>0 else 0.
            return (A-2*q)/P.b-w*(P.mu+phi*P.r*M1)
        q=brentq(f,0,A/2,xtol=2e-11,rtol=1e-14) if f(0)>0 else 0.
    p=(A-q)/P.b
    z=financing(w*q,B,P)
    R=(p-w*P.mu)*q-phi*P.r*z['HR']
    S=(w-P.c)*q-P.I*theta**2-(1-phi)*P.r*z['HS']
    h=P.mu+phi*P.r*z['M1']
    if q>0:
        D=2/P.b+phi*P.r*w*z['K']/q
        J=h+phi*P.r*z['K']
        dq=np.array([-J/D,P.k/(P.b*D),-w*P.r*z['M1']/D])
        margin=w-P.c-(1-phi)*P.r*w*z['M0']
        sg=margin*dq+np.array([q-(1-phi)*P.r*q*z['M0'],-2*P.I*theta,P.r*z['HS']])
        rg=np.array([-q*h,P.k*q/P.b,-P.r*z['HR']])
        foc=(A-2*q)/P.b-w*h
    else:
        dq=np.zeros(3);sg=np.array([0.,-2*P.I*theta,0.]);rg=np.zeros(3);foc=0.
    return dict(w=w,theta=theta,phi=phi,B=B,q=q,p=p,R=R,S=S,
                dq=dq,sg=sg,rg=rg,foc=foc,**z)


def metrics(z,P):
    """Add risks and total profit AFTER state-by-state currency conversion."""
    q=z['q'];y=z['w']*q;B=z['B'];t=z['t'];phi=z['phi'];r=P.r
    C=P.c*q+P.I*z['theta']**2
    vx=P.mu**2*math.expm1(P.s**2)
    if y==0:
        vl=vy=cxl=0.
    elif B==0:
        vl=y*y*vx;vy=0.;cxl=y*vx
    else:
        M2=tail(t,2,P);M1=z['M1'];M0=z['M0']
        el2=y*y*M2-2*y*B*M1+B*B*M0
        ey2=y*y*M0-2*y*B*tail(t,-1,P)+B*B*tail(t,-2,P)
        vl=max(0.,el2-z['HR']**2);vy=max(0.,ey2-z['HS']**2)
        cxl=y*M2-B*M1-P.mu*z['HR']
    VR=y*y*vx+(phi*r)**2*vl+2*y*phi*r*cxl
    VS=((1-phi)*r)**2*vy
    T=z['p']*q-P.mu*C-r*z['HR']
    VT=C*C*vx+r*r*vl+2*C*r*cxl
    naive=z['R']+P.mu*z['S']
    out={key:float(value) for key,value in z.items() if key not in ('dq','sg','rg')}
    out.update(T=T,sdR=math.sqrt(max(0.,VR)),sdS=math.sqrt(max(0.,VS)),
               sdT=math.sqrt(max(0.,VT)),R_terminal=B+z['R'],
               naive_T=naive,currency_aggregation_bias=naive-T,
               covariance_X_supplier=-(1-phi)*r*(z['HR']-P.mu*z['HS']))
    # A limited-liability stress indicator only:
    # P(final cash B+realized operating profit<0). Original model assumes recourse.
    if y>0:
        cash_threshold=(z['p']*q+(1+phi*r)*B)/((1+phi*r)*y)
        out['negative_terminal_cash_probability']=tail(cash_threshold,0,P)
    else:
        out['negative_terminal_cash_probability']=0.
    return out


def unconstrained(P):
    d=P.a-P.b*P.c*P.mu;delta=8*P.I*P.b*P.mu-P.k**2
    w=P.c+4*P.I*d/delta;theta=P.k*d/delta
    out=metrics(retailer(w,theta,1.,0.,replace(P,r=0.)),replace(P,r=0.))
    out.update(model='U0',B=None,t=math.inf,M0=0.,M1=0.,HR=0.,HS=0.,
               R_terminal=None,negative_terminal_cash_probability=None)
    return out


def bounds(P):
    tm=P.a/(math.sqrt(8*P.I*P.b*P.mu)-P.k)
    wm=(P.a+P.k*tm)/(P.b*P.mu)
    return [(P.c,wm),(0.,tm),(0.,1.)]


def optimize(B,P,rs=False,ws=None,global_check=False,seed=20260913,fixed_phi=None):
    P.validate();u=unconstrained(P)
    scales=np.array([max(u['w'],1.),max(u['theta'],.5),1.])
    scaleS=max(1.,u['S']);scaleR=max(1.,u['R'])
    dim=3 if rs and fixed_phi is None else 2
    phi_default=1. if fixed_phi is None else fixed_phi
    bd=bounds(P);bs=[(lo/scales[j],hi/scales[j]) for j,(lo,hi) in enumerate(bd[:dim])]
    if rs and ws is None:
        ws=optimize(B,P)
    Rmin=ws['R'] if rs else None
    def ev(x):
        y=np.asarray(x)*scales[:dim]
        return retailer(y[0],y[1],y[2] if dim==3 else phi_default,B,P)
    def fun(x):
        z=ev(x);return -z['S']/scaleS,-z['sg'][:dim]*scales[:dim]/scaleS
    def cf(x):
        return (ev(x)['R']-Rmin)/scaleR
    def cj(x):
        return ev(x)['rg'][:dim]*scales[:dim]/scaleR
    anchor=ws if rs else u
    starts=[]
    phis=[0.,.5,1.] if dim==3 else [phi_default]
    for ph in phis:
        for mult,thmult in [(1.,1.),(.88,1.),(1.12,.65)]:
            v=np.array([max(P.c,anchor['w']*mult),anchor['theta']*thmult,ph])[:dim]/scales[:dim]
            starts.append(np.clip(v,[x[0] for x in bs],[x[1] for x in bs]))
    if not rs:
        for wfrac in [.1,.8]:
            starts.append(np.array([P.c+wfrac*(bd[0][1]-P.c),.05*bd[1][1]])/scales[:2])
    fits=[];feasible=[]
    for x in starts:
        opt=minimize(fun,x,jac=True,bounds=bs,method='SLSQP' if rs else 'L-BFGS-B',
                     constraints=[dict(type='ineq',fun=cf,jac=cj)] if rs else (),
                     options=dict(ftol=1e-12,maxiter=500) if rs else dict(ftol=1e-14,gtol=1e-9,maxiter=500))
        z=ev(opt.x);fits.append(opt)
        if (not rs or z['R']>=Rmin-1e-7) and np.isfinite(z['S']):
            feasible.append(z)
    if rs and (dim==3 or phi_default==1.):
        feasible.append(retailer(ws['w'],ws['theta'],1.,B,P))
    if not rs:
        feasible.append(retailer(P.c,0.,phi_default,B,P))
    if not feasible:
        return None
    best=max(feasible,key=lambda z:z['S'])
    # If tied within numerical tolerance, choose phi=1 as the reporting convention.
    if rs and dim==3 and best['S']-ws['S']<1e-7:
        best=retailer(ws['w'],ws['theta'],1.,B,P)
    local=best['S'];deval=None
    if global_check:
        constraint=NonlinearConstraint(cf,0,np.inf) if rs else ()
        de=differential_evolution(lambda x:fun(x)[0],bs,constraints=constraint,
                                  seed=seed,popsize=16,maxiter=450,tol=1e-9,polish=False)
        polish=minimize(fun,de.x,jac=True,bounds=bs,method='SLSQP' if rs else 'L-BFGS-B',
                        constraints=[dict(type='ineq',fun=cf,jac=cj)] if rs else (),
                        options=dict(ftol=1e-13,maxiter=800))
        gz=ev(polish.x)
        if not rs or gz['R']>=Rmin-1e-7:
            deval=gz['S']
            if gz['S']>best['S']+1e-7:best=gz
    out=metrics(best,P)
    out.update(PC_slack=best['R']-Rmin if rs else 0.,
               starts=len(fits),successful_starts=sum(bool(f.success) for f in fits),
               global_difference=None if deval is None else deval-local,
               model='RS' if rs else 'W')
    if rs:
        out.update(deltaR=out['R']-ws['R'],deltaS=out['S']-ws['S'],
                   deltaT=out['T']-ws['T'],deltaTheta=out['theta']-ws['theta'],
                   deltaQ=out['q']-ws['q'],deltaSdR=out['sdR']-ws['sdR'])
    return out


def centralized(B,P):
    """Joint-price/green benchmark: invoice at c; supplier funds green investment.
    No capital pooling; no meaningful w or phi choice. Common numeraire R.
    For w>=c it bounds common-currency decentralized profit from above.
    """
    assert P.k**2<4*P.b*P.mu*P.I
    tm=P.a/(math.sqrt(4*P.b*P.mu*P.I)-P.k)
    qm=(P.a+P.k*tm)/2
    u=unconstrained(P);sc=np.array([u['q']*2,max(u['theta']*2,.5)])
    norm=max(1.,u['T'])
    def f(x):
        q,th=x*sc;z=financing(P.c*q,B,P)
        p=(P.a+P.k*th-q)/P.b
        T=(p-P.c*P.mu)*q-P.mu*P.I*th*th-P.r*z['HR']
        grad=np.array([(P.a+P.k*th-2*q)/P.b-P.c*(P.mu+P.r*z['M1']),
                       P.k*q/P.b-2*P.mu*P.I*th])
        return -T/norm,-grad*sc/norm
    sol=minimize(f,[1.,1.],jac=True,bounds=[(0,qm/sc[0]),(0,tm/sc[1])],
                 method='L-BFGS-B',options=dict(ftol=1e-14,gtol=1e-10))
    q,theta=sol.x*sc;p=(P.a+P.k*theta-q)/P.b;z=financing(P.c*q,B,P)
    return dict(model='C_cost',B=B,p=p,theta=theta,q=q,T=-sol.fun*norm,
                w=None,phi=None,R=None,S=None,M0=z['M0'],HR=z['HR'])


def triple(B,P,check=False):
    w=optimize(B,P,global_check=check)
    rs=optimize(B,P,rs=True,ws=w,global_check=check)
    return w,rs,centralized(B,P)


def ws_stationary_roots(B,P,grid_size=12001):
    """Independent threshold parameterization of all sign-changing W roots.
    A numerical scan can miss tangencies; not a general global certificate.
    """
    if B==0:
        mu=P.mu*(1+P.r);d=P.a-P.b*P.c*mu;delta=8*P.I*P.b*mu-P.k**2
        w=P.c+4*P.I*d/delta;th=P.k*d/delta
        return [metrics(retailer(w,th,1.,B,P),P)]
    def curve(t):
        h=P.mu+P.r*tail(t,1,P);J=h+P.r*t*t*density(t,P)
        d=P.a-P.b*P.c*J;delta=8*P.I*P.b*J-P.k**2
        if d<=0 or delta<=0:return None
        q=2*P.I*P.b*J*d/delta;th=P.k*d/delta
        w=J/h*(P.c+4*P.I*d/delta)
        return t*w*q-B,w,th
    grid=P.mu*np.exp(np.linspace(-12,8,grid_size))
    vals=[curve(t) for t in grid];ans=[]
    for i in range(len(grid)-1):
        if vals[i] is not None and vals[i+1] is not None and vals[i][0]*vals[i+1][0]<=0:
            t=brentq(lambda x:curve(x)[0],grid[i],grid[i+1],xtol=1e-13)
            _,w,th=curve(t)
            ans.append(metrics(retailer(w,th,1.,B,P),P))
    return ans
