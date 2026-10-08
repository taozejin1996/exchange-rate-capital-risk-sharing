"""Independent numerical identities and boundary checks. No manuscript changes."""
import json
import math
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from model import *


def validate():
    checks=[]
    def near(label,x,y,rtol=2e-6,atol=2e-6):
        x=np.asarray(x);y=np.asarray(y)
        error=float(np.max(np.abs(x-y)))
        assert np.allclose(x,y,rtol=rtol,atol=atol),(label,x,y)
        checks.append(dict(test=label,max_absolute_error=error))
    P=Params()
    for dist in ['lognormal','gamma']:
        pp=replace(P,dist=dist)
        for t in [.5,1.5,2.5]:
            for n in [-2,-1,0,1,2]:
                actual=quad(lambda x:x**n*density(x,pp),t,np.inf,epsabs=1e-10)[0]
                near(f'{dist} tail n={n} t={t}',tail(t,n,pp),actual,rtol=1e-8,atol=1e-9)
        for B in [0.,3500.,6500.]:
            v=np.array([12.7,.6,.45]);z=retailer(*v,B,pp)
            for j in range(3):
                dv=np.zeros(3);dv[j]=1e-5
                zp=retailer(*(v+dv),B,pp);zm=retailer(*(v-dv),B,pp)
                for key,grad in [('S','sg'),('R','rg'),('q','dq')]:
                    near(f'{dist} gradient {key} {j} B={B}',z[grad][j],(zp[key]-zm[key])/2e-5)
            A=pp.a+pp.k*v[1]
            def profit(price):
                q=A-pp.b*price;h=financing(v[0]*q,B,pp)
                return (price-v[0]*pp.mu)*q-v[2]*pp.r*h['HR']
            opt=minimize_scalar(lambda p:-profit(p),bounds=(0,A/pp.b),method='bounded',options={'xatol':1e-10})
            near(f'{dist} direct p optimizer B={B}',opt.x,z['p'])
            # Independent integration, split at financing kink, centered for variance.
            zz=metrics(z,pp);y=v[0]*z['q'];C=pp.c*z['q']+pp.I*v[1]**2
            def integ(f):
                t=B/y
                return quad(lambda x:f(x)*density(x,pp),0,t,epsabs=1e-7)[0]+quad(lambda x:f(x)*density(x,pp),t,np.inf,epsabs=1e-7)[0]
            def R(x):return z['p']*z['q']-y*x-v[2]*pp.r*max(y*x-B,0.)
            def S(x):return (v[0]-pp.c)*z['q']-pp.I*v[1]**2-(1-v[2])*pp.r*max(y-B/x,0.)
            for name,fun,mean,sd in [('R',R,z['R'],zz['sdR']),('S',S,z['S'],zz['sdS'])]:
                near(f'{dist} integral mean {name} B={B}',integ(fun),mean)
                near(f'{dist} integral variance {name} B={B}',integ(lambda x:(fun(x)-mean)**2),sd**2,atol=2e-5)
            near(f'{dist} currency cancellation B={B}',integ(lambda x:R(x)+x*S(x)),zz['T'])
            near(f'{dist} covariance identity B={B}',zz['T'],zz['naive_T']+zz['covariance_X_supplier'])
    u=unconstrained(P)
    for B in [0.,4000.,9000.]:
        z=optimize(B,replace(P,r=0.))
        near(f'zero interest B={B}',[z[x] for x in ['w','theta','p','q']],[u[x] for x in ['w','theta','p','q']])
        ws=optimize(B,P);rs1=optimize(B,P,rs=True,ws=ws,fixed_phi=1.)
        near(f'phi=1 nests W B={B}',rs1['S'],ws['S'])
    zero=optimize(0.,P);roots=ws_stationary_roots(0.,P)
    near('zero capital exact W',zero['S'],roots[0]['S'])
    rs=optimize(0.,P,rs=True,ws=zero)
    near('zero capital optimal phi',rs['phi'],1.)
    large=optimize(100000.,P)
    near('large capital recovers U0',large['S'],u['S'])
    for B,s in [(3000,.19),(4000,.19),(5000,.19),(4500,.01)]:
        pp=replace(P,s=s);roots=ws_stationary_roots(B,pp)
        z=optimize(B,pp,global_check=True)
        near(f'independent W stationary scan B={B} s={s}',max(x['S'] for x in roots),z['S'],atol=1e-5)
    for B in [1000,3500,5000]:
        z=retailer(13.,.6,1.,B,P);eps=.1
        plus=retailer(13.,.6,1.,B+eps,P);minus=retailer(13.,.6,1.,B-eps,P)
        D=2/P.b+P.r*z['w']*z['K']/z['q']
        qB=P.r*z['t']*density(z['t'],P)/(z['q']*D)
        near(f'fixed offer q_B B={B}',(plus['q']-minus['q'])/(2*eps),qB)
        near(f'fixed offer R_B B={B}',(plus['R']-minus['R'])/(2*eps),P.r*z['M0'])
    # Deterministic exchange-rate limit uses the explicit kink response.
    pp=replace(P,s=0.)
    for B in [0.,4700.,10000.]:
        z=retailer(13.,.6,.5,B,pp);q=z['q'];A=P.a+P.k*.6
        def f(q):return (A-q)/P.b*q-13*P.mu*q-.5*P.r*max(13*P.mu*q-B,0)
        opt=minimize_scalar(lambda q:-f(q),bounds=(0,A/2),method='bounded')
        near(f'deterministic kink B={B}',f(q),-opt.fun,atol=1e-4)
    return checks


if __name__=='__main__':
    checks=validate()
    out=Path(__file__).parent/'results';out.mkdir(exist_ok=True)
    (out/'validation.json').write_text(json.dumps(dict(passed=len(checks),checks=checks),indent=2))
    print(f'PASSED {len(checks)} checks',flush=True)
