"""Reproduce the direct W-versus-RS comparison reported in Table 3."""
from __future__ import annotations

import csv
from pathlib import Path

from experiment_redesigned import P0, REPRESENTATIVE_B, calibration
from model import optimize
from risk_adjusted import optimize_supplier_risk


OUT = Path(__file__).resolve().parent / "results_redesigned"


def main():
    OUT.mkdir(exist_ok=True)
    _, bref, lambdas, gammas = calibration()
    rows = []
    for ratio in REPRESENTATIVE_B:
        B = ratio * bref
        wholesale = optimize(B, P0)
        sharing = optimize_supplier_risk(
            B,
            P0,
            gammas[0.10],
            ws=wholesale,
            risk_mode="variance",
            global_check=True,
        )
        sharing_utility = (
            sharing["S"] - lambdas[0.10] * sharing["sdS"] ** 2
        )
        rows.append(
            {
                "capital_ratio": ratio,
                "delta_supplier_expected_profit": sharing["S"] - wholesale["S"],
                "delta_supplier_utility": sharing_utility - wholesale["S"],
                "delta_retailer_expected_profit": sharing["R"] - wholesale["R"],
                "delta_common_currency_system_profit": sharing["T"] - wholesale["T"],
                "delta_greenness": sharing["theta"] - wholesale["theta"],
                "delta_quantity": sharing["q"] - wholesale["q"],
            }
        )

    path = OUT / "contract_comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(row)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
