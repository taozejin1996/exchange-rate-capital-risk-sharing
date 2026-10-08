"""Draw manuscript Figure 4 from the archived nine-case peak summary."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "data" / "figure4_peak_sensitivity.csv"
OUTPUT = ROOT / "results" / "figures" / "Figure4_relative_sensitivity_reproduced.png"


def main():
    with DATA.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    baseline = next(float(r["peak_phi"]) for r in rows
                    if r["parameter"] == "b" and r["relative_change_percent"] == "0")
    series = {}
    for param in ("b", "k", "I"):
        values = sorted((r for r in rows if r["parameter"] == param),
                        key=lambda r: float(r["relative_change_percent"]))
        assert len(values) == 3
        series[param] = ([float(r["relative_change_percent"]) for r in values],
                         [100 * (float(r["peak_phi"]) / baseline - 1) for r in values])

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8.3, "figure.dpi": 180})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.15),
                             gridspec_kw={"width_ratios": [1, 1.08], "wspace": .26})
    colors = {"b": "#2878B5", "k": "#D55E00", "I": "#009E73"}
    for ax, keys, title, ylim in [
        (axes[0], ("b",), "(a) Price sensitivity, $b$", (-13, 12)),
        (axes[1], ("k", "I"), "(b) Green-demand sensitivity, $k$, and investment cost, $I$", (-.35, .35)),
    ]:
        for key in keys:
            x, y = series[key]
            ax.plot(x, y, marker={"b": "o", "k": "o", "I": "s"}[key],
                    color=colors[key], lw=1.7, label=f"${key}$")
        ax.axhline(0, color="#777777", linestyle="--", lw=.7)
        ax.set_xlim(-28, 28)
        ax.set_ylim(*ylim)
        ax.set_xticks([-20, 0, 20], ["−20%", "Baseline", "+20%"])
        ax.set_xlabel("Parameter change from baseline")
        ax.set_ylabel(r"$\Delta\phi^*$ from baseline (%)")
        ax.set_title(title)
        ax.grid(axis="y", color="#e2e2e2", lw=.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if len(keys) > 1:
            ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.subplots_adjust(left=.09, right=.99, bottom=.19, top=.84)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
