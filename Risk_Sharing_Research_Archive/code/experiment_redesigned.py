"""Redesigned numerical experiment for capital-dependent risk sharing.

Main outputs:
1) conditional equilibrium decisions over phi at representative capital levels;
2) continuous optimal-phi curves over initial capital, with risk-aversion and
   exchange-rate-volatility robustness;
3) a compact representative table for the moderate risk-aversion case.

Loan probability is intentionally excluded from all paper-facing outputs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import Params, optimize, unconstrained
from risk_adjusted import optimize_supplier_risk


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_redesigned"
OUT.mkdir(exist_ok=True)

P0 = Params(r=.05, s=.19)
REPRESENTATIVE_B = (.25, .75, 1.25, 2.0)
# The near-zero-capital limit is excluded from the paper-facing curve because
# phi is weakly identified there.  A ratio of .20 already represents a severe
# shortage while avoiding that limiting degeneracy.
B_GRID = np.round(np.arange(.20, 2.0001, .05), 10)
PHI_GRID = np.linspace(0., 1., 101)
ALPHAS = (.05, .10, .20)
SIGMAS = (.10, .19, .30)
INTEREST_RATES = (.03, .05, .08)


def write_csv(name, rows):
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with (OUT/name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def calibration():
    u = unconstrained(P0)
    bref = P0.mu*u["w"]*u["q"]
    B = .75*bref
    ws = optimize(B, P0)
    rn = optimize(B, P0, rs=True, ws=ws)
    base = rn["S"]/(rn["sdS"]**2)
    lambdas = {alpha:alpha*base for alpha in ALPHAS}
    gammas = {alpha:2*u["S"]*lambdas[alpha] for alpha in ALPHAS}
    return u, bref, lambdas, gammas


def conditional_decisions(u, bref):
    rows = []
    for ratio in REPRESENTATIVE_B:
        B = ratio*bref
        ws = optimize(B, P0)
        for phi in PHI_GRID:
            z = optimize(B, P0, rs=True, ws=ws, fixed_phi=float(phi))
            rows.append({
                "capital_ratio":ratio, "phi":float(phi),
                "w":z["w"], "theta":z["theta"], "p":z["p"], "q":z["q"],
                "supplier_expected_profit":z["S"], "system_profit":z["T"],
            })
    write_csv("conditional_decisions.csv", rows)

    colors = {.25:"#4c78a8", .75:"#f58518", 1.25:"#54a24b", 2.:"#b279a2"}
    fig, axes = plt.subplots(1,3,figsize=(10.8,3.55),layout="constrained")
    for ax,key in zip(axes,("theta","p","q")):
        ax.axhline(u[key], color="#6b7280", ls="--", lw=1.2, label=r"$U_0$")
    for ratio in REPRESENTATIVE_B:
        sub = [x for x in rows if x["capital_ratio"]==ratio]
        for ax,key,label in zip(axes,("theta","p","q"),
                                ("Greenness","Retail price","Quantity")):
            ax.plot([x["phi"] for x in sub], [x[key] for x in sub], lw=2,
                    color=colors[ratio], label=f"B/Bref={ratio:g}")
            ax.set(xlabel=r"Retailer interest share $\phi$", ylabel=label, xlim=(0,1))
            ax.grid(alpha=.18)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUT/"figure_1_conditional_decisions.png",dpi=240)
    fig.savefig(OUT/"figure_1_conditional_decisions.pdf")
    plt.close(fig)
    return rows


def robustness(u, bref, lambdas, gammas):
    rows = []
    # Risk-aversion curves at the baseline exchange-rate volatility.
    for alpha in ALPHAS:
        for ratio in B_GRID:
            B = float(ratio*bref)
            ws = optimize(B, P0)
            z = optimize_supplier_risk(B, P0, gammas[alpha], ws=ws,
                                       risk_mode="variance")
            rows.append({
                "experiment":"risk_aversion", "capital_ratio":float(ratio),
                "alpha":alpha, "log_sigma":P0.s, "optimal_phi":z["phi"],
                "w":z["w"], "theta":z["theta"], "p":z["p"], "q":z["q"],
                "supplier_expected_profit":z["S"],
                "supplier_profit_sd":z["sdS"],
                "supplier_utility":z["S"]-lambdas[alpha]*z["sdS"]**2,
            })

    # Volatility curves at the moderate (10%) risk-aversion calibration.  The
    # same lambda is retained so that changing sigma does not recalibrate away
    # the economic effect of exchange-rate volatility.
    alpha = .10
    for sigma in SIGMAS:
        P = Params(r=P0.r, s=sigma)
        for ratio in B_GRID:
            B = float(ratio*bref)
            ws = optimize(B, P)
            z = optimize_supplier_risk(B, P, gammas[alpha], ws=ws,
                                       risk_mode="variance")
            rows.append({
                "experiment":"volatility", "capital_ratio":float(ratio),
                "alpha":alpha, "log_sigma":sigma, "optimal_phi":z["phi"],
                "w":z["w"], "theta":z["theta"], "p":z["p"], "q":z["q"],
                "supplier_expected_profit":z["S"],
                "supplier_profit_sd":z["sdS"],
                "supplier_utility":z["S"]-lambdas[alpha]*z["sdS"]**2,
            })

    # Financing-interest robustness at the baseline exchange-rate volatility
    # and the moderate (10%) risk-aversion calibration.  The same risk penalty
    # is retained so that the economic effect of r is not recalibrated away.
    for interest_rate in INTEREST_RATES:
        P = Params(r=interest_rate, s=P0.s)
        for ratio in B_GRID:
            B = float(ratio*bref)
            ws = optimize(B, P)
            z = optimize_supplier_risk(B, P, gammas[alpha], ws=ws,
                                       risk_mode="variance")
            rows.append({
                "experiment":"interest_rate", "capital_ratio":float(ratio),
                "alpha":alpha, "log_sigma":P0.s,
                "interest_rate":interest_rate, "optimal_phi":z["phi"],
                "w":z["w"], "theta":z["theta"], "p":z["p"], "q":z["q"],
                "supplier_expected_profit":z["S"],
                "supplier_profit_sd":z["sdS"],
                "supplier_utility":z["S"]-lambdas[alpha]*z["sdS"]**2,
            })
    write_csv("phi_robustness.csv", rows)

    fig, axes = plt.subplots(1,3,figsize=(12.4,4.6),layout="constrained",sharey=True)
    colors = ["#4c78a8","#f58518","#54a24b"]
    for alpha,color in zip(ALPHAS,colors):
        sub = [x for x in rows if x["experiment"]=="risk_aversion" and x["alpha"]==alpha]
        axes[0].plot([x["capital_ratio"] for x in sub],
                     [x["optimal_phi"] for x in sub], lw=2, color=color,
                     label=f"Risk penalty {100*alpha:.0f}%")
    for sigma,color in zip(SIGMAS,colors):
        sub = [x for x in rows if x["experiment"]=="volatility" and x["log_sigma"]==sigma]
        axes[1].plot([x["capital_ratio"] for x in sub],
                     [x["optimal_phi"] for x in sub], lw=2, color=color,
                     label=f"Log volatility {sigma:.2f}")
    for interest_rate,color in zip(INTEREST_RATES,colors):
        sub = [x for x in rows if x["experiment"]=="interest_rate"
               and x["interest_rate"]==interest_rate]
        axes[2].plot([x["capital_ratio"] for x in sub],
                     [x["optimal_phi"] for x in sub], lw=2, color=color,
                     label=f"Interest rate {100*interest_rate:.0f}%")
    axes[0].set_title("Risk-aversion robustness")
    axes[1].set_title("Exchange-rate-volatility robustness")
    axes[2].set_title("Financing-interest robustness")
    for ax in axes:
        ax.set(xlabel=r"Normalized initial capital $B/B_{\mathrm{ref}}$",
               ylabel=r"Optimal retailer interest share $\phi^*$",
               xlim=(B_GRID[0],B_GRID[-1]),ylim=(-.02,1.02))
        ax.grid(alpha=.18); ax.legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"figure_2_phi_robustness.png",dpi=240)
    fig.savefig(OUT/"figure_2_phi_robustness.pdf")
    plt.close(fig)
    return rows


def representative_table(u, bref, lambdas, gammas):
    rows = []
    for ratio in REPRESENTATIVE_B:
        B = ratio*bref
        ws = optimize(B, P0)
        z = optimize_supplier_risk(B, P0, gammas[.10], ws=ws,
                                   risk_mode="variance", global_check=True)
        rows.append({
            "capital_ratio":ratio, "optimal_phi":z["phi"], "w":z["w"],
            "theta":z["theta"], "p":z["p"], "q":z["q"],
            "supplier_expected_profit":z["S"], "supplier_profit_sd":z["sdS"],
            "supplier_utility":z["S"]-lambdas[.10]*z["sdS"]**2,
            "global_score_difference":z["global_score_difference"],
        })
    rows.append({
        "capital_ratio":"U0", "optimal_phi":"inactive", "w":u["w"],
        "theta":u["theta"], "p":u["p"], "q":u["q"],
        "supplier_expected_profit":u["S"], "supplier_profit_sd":0.,
        "supplier_utility":u["S"], "global_score_difference":0.,
    })
    write_csv("representative_table.csv", rows)
    return rows


def summarize(robustness_rows):
    groups = []
    keys = [
        ("risk_aversion", "alpha", x) for x in ALPHAS
    ] + [
        ("volatility", "log_sigma", x) for x in SIGMAS
    ] + [
        ("interest_rate", "interest_rate", x) for x in INTEREST_RATES
    ]
    for experiment,key,value in keys:
        sub = [x for x in robustness_rows
               if x["experiment"]==experiment and abs(x[key]-value)<1e-12]
        peak = max(sub,key=lambda x:x["optimal_phi"])
        phis = np.array([x["optimal_phi"] for x in sub])
        peak_i = int(np.argmax(phis))
        groups.append({
            "experiment":experiment, "parameter":key, "value":value,
            "peak_capital_ratio":peak["capital_ratio"],
            "peak_phi":peak["optimal_phi"],
            "phi_at_lowest_capital":float(phis[0]),
            "phi_at_highest_capital":float(phis[-1]),
            "nondecreasing_before_peak":bool(
                np.min(np.diff(phis[:peak_i+1]),initial=0.)>=-1e-3),
            "nonincreasing_after_peak":bool(
                np.max(np.diff(phis[peak_i:]),initial=0.)<=1e-3),
            "interior_peak":bool(0<peak_i<len(phis)-1),
        })
    (OUT/"summary.json").write_text(json.dumps(groups,indent=2),encoding="utf-8")
    return groups


def validate_peaks(groups, bref, gammas):
    """Independent global checks at every reported robustness-curve peak."""
    rows = []
    for item in groups:
        ratio = item["peak_capital_ratio"]
        if item["experiment"]=="risk_aversion":
            P = P0
            alpha = item["value"]
        elif item["experiment"]=="volatility":
            P = Params(r=P0.r, s=item["value"])
            alpha = .10
        else:
            P = Params(r=item["value"], s=P0.s)
            alpha = .10
        B = ratio*bref
        ws = optimize(B, P)
        z = optimize_supplier_risk(B, P, gammas[alpha], ws=ws,
                                   risk_mode="variance", global_check=True)
        gap = z["global_score_difference"] or 0.
        rows.append({
            "experiment":item["experiment"], "parameter_value":item["value"],
            "peak_capital_ratio":ratio, "optimal_phi":z["phi"],
            "global_score_difference":gap,
            "passed":abs(gap)<2e-6,
        })
    write_csv("global_peak_checks.csv", rows)
    if not all(x["passed"] for x in rows):
        raise AssertionError("At least one robustness peak failed its global check")
    return rows


def main():
    plt.rcParams.update({"font.size":9,"font.family":"serif",
                         "font.serif":["Times New Roman","DejaVu Serif"],
                         "axes.spines.top":False,
                         "axes.spines.right":False,"figure.dpi":150})
    u,bref,lambdas,gammas = calibration()
    conditional_decisions(u,bref)
    robust = robustness(u,bref,lambdas,gammas)
    table = representative_table(u,bref,lambdas,gammas)
    summary = summarize(robust)
    checks = validate_peaks(summary,bref,gammas)
    metadata = {
        "parameters":P0.__dict__, "B_ref":bref,
        "risk_penalty_calibration":lambdas,
        "representative_table":table, "robustness_summary":summary,
        "global_peak_checks":checks,
    }
    (OUT/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    main()
