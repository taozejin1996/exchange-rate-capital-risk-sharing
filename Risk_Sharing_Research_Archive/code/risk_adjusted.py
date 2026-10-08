"""Supplier mean--risk extension of the financing-cost-sharing contract.

The retailer keeps the original expected-profit pricing response. The supplier,
which acquires reimbursement risk only under RS, maximizes either a
mean--standard-deviation or a normalized mean--variance objective.
An optional retailer risk-adjusted participation constraint is provided only as
a screening extension; it does not make the retailer's pricing risk averse.
"""
import math
import numpy as np
from scipy.optimize import minimize, differential_evolution, NonlinearConstraint
from model import Params, bounds, optimize, retailer, metrics, unconstrained


def optimize_supplier_risk(B, P=Params(), lambda_s=0., lambda_r_pc=0.,
                           ws=None, global_check=False, seed=20260913,
                           risk_mode='sd', fixed_phi=None):
    """Risk-adjusted RS equilibrium under the original retailer response.

    Scores use expected profit minus lambda times own-currency profit SD.  The
    lambda coefficients are dimensionless because profit and SD share units.
    """
    assert lambda_s>=0 and lambda_r_pc>=0 and risk_mode in ('sd','variance')
    P.validate()
    if ws is None:
        ws=optimize(B,P)
    u=unconstrained(P)
    scale=np.array([max(u['w'],1.),max(u['theta'],.5),1.])
    dim=3 if fixed_phi is None else 2
    bd=bounds(P);scaled_bounds=[(lo/scale[j],hi/scale[j])
                                for j,(lo,hi) in enumerate(bd[:dim])]
    refS=max(1.,u['S']);refR=max(1.,u['R'])
    def score(mean,sd,lam,ref):
        return mean-lam*sd if risk_mode=='sd' else mean-lam*sd*sd/(2*ref)
    outside=score(ws['R'],ws['sdR'],lambda_r_pc,refR)
    norm=refS

    def ev(x):
        y=np.asarray(x)*scale[:dim]
        phi=y[2] if dim==3 else float(fixed_phi)
        return metrics(retailer(y[0],y[1],phi,B,P),P)
    def objective(x):
        z=ev(x)
        return -score(z['S'],z['sdS'],lambda_s,refS)/norm
    def participation(x):
        z=ev(x)
        return (score(z['R'],z['sdR'],lambda_r_pc,refR)-outside)/max(1.,abs(outside))

    expected_rs=optimize(B,P,rs=True,ws=ws,fixed_phi=fixed_phi)
    starts=[]
    if dim==3:
        for anchor in [expected_rs,ws]:
            for ph in [0.,.25,.5,.75,1.]:
                starts.append(np.array([anchor['w'],anchor['theta'],ph])/scale)
    else:
        for anchor in [expected_rs,ws]:
            for wm,tm in [(1.,1.),(.92,.75),(1.08,1.15)]:
                starts.append(np.array([anchor['w']*wm,anchor['theta']*tm])/scale[:2])
    feasible=[];successful=0
    cons=dict(type='ineq',fun=participation)
    for start in starts:
        sol=minimize(objective,start,bounds=scaled_bounds,constraints=[cons],
                     method='SLSQP',options=dict(ftol=2e-12,maxiter=800))
        successful+=int(sol.success)
        z=ev(sol.x)
        if participation(sol.x)>=-2e-7 and np.isfinite(objective(sol.x)):
            feasible.append(z)
    # The expected-profit conditional solution is feasible for every fixed phi.
    feasible.append(metrics(retailer(expected_rs['w'],expected_rs['theta'],
                                     expected_rs['phi'],B,P),P))
    # W is additionally feasible when phi is endogenous or fixed at one.
    if fixed_phi is None or abs(float(fixed_phi)-1.)<1e-12:
        feasible.append(metrics(retailer(ws['w'],ws['theta'],1.,B,P),P))
    best=max(feasible,key=lambda z:score(z['S'],z['sdS'],lambda_s,refS))
    local_score=score(best['S'],best['sdS'],lambda_s,refS);de_score=None
    if global_check:
        constraint=NonlinearConstraint(participation,0,np.inf)
        de=differential_evolution(objective,scaled_bounds,constraints=constraint,
                                  seed=seed,popsize=18,maxiter=500,tol=1e-9,polish=False)
        sol=minimize(objective,de.x,bounds=scaled_bounds,constraints=[cons],method='SLSQP',
                     options=dict(ftol=1e-13,maxiter=1000))
        z=ev(sol.x)
        if participation(sol.x)>=-2e-7:
            de_score=score(z['S'],z['sdS'],lambda_s,refS)
            if de_score>local_score+1e-7:
                best=z;local_score=de_score
    best=dict(best)
    best.update(model='RS_risk',lambda_s=float(lambda_s),lambda_r_pc=float(lambda_r_pc),risk_mode=risk_mode,
                fixed_phi=None if fixed_phi is None else float(fixed_phi),
                US=score(best['S'],best['sdS'],lambda_s,refS),
                UR=score(best['R'],best['sdR'],lambda_r_pc,refR),
                outside_UR=outside,
                adjusted_PC_slack=score(best['R'],best['sdR'],lambda_r_pc,refR)-outside,
                deltaS=best['S']-ws['S'],deltaR=best['R']-ws['R'],
                deltaSdS=best['sdS']-ws['sdS'],deltaSdR=best['sdR']-ws['sdR'],
                deltaUS=score(best['S'],best['sdS'],lambda_s,refS)-ws['S'],
                successful_starts=successful,global_score_difference=None if de_score is None else de_score-local_score)
    return best
