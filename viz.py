"""Calibration & convergence plot for qpu_priors."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec


def apply_qec_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "DejaVu Sans", "Arial"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "svg.fonttype": "path",
    })


def plot_from_npz(npz_path: str = "data/priors_d3_r1.npz", out_dir: str = "docs/img") -> None:
    apply_qec_style()
    data = np.load(npz_path, allow_pickle=False)

    edges = [str(e) for e in data["edges"]]
    p_stim = data["p_stim"]
    p_cal = data["p_cal"]
    n_shots = int(data["cal_shots"])
    ler_stim = float(data["ler_stim"])
    ler_cal = float(data["ler_cal"])

    sweep_shots = data["sweep_shots"]
    sweep_max_err = data["sweep_max_err"]
    sweep_mae = data["sweep_mae"]

    abs_err = np.abs(p_cal - p_stim)
    signed_err = (p_cal - p_stim) * 1e4  # units of 10^-4
    sigma_binomial = np.sqrt(p_stim * (1.0 - p_stim) / n_shots)

    fig = plt.figure(figsize=(11.8, 8.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 0.95], width_ratios=[1.15, 1.0], hspace=0.36, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    # ---------------------------------------------------------
    # Panel A: Parity Scatter Plot
    # ---------------------------------------------------------
    max_val = max(p_stim.max(), p_cal.max()) * 1.15
    grid_p = np.linspace(0, max_val, 200)
    grid_sig = np.sqrt(grid_p * (1.0 - grid_p) / n_shots)

    ax1.fill_between(
        grid_p,
        np.maximum(0, grid_p - 2 * grid_sig),
        grid_p + 2 * grid_sig,
        color="#3b82f6",
        alpha=0.12,
        label=rf"$\pm 2\sigma$ shot-noise band ($N={n_shots // 1000}\text{{k}}$)",
    )
    ax1.plot(
        [0, max_val], [0, max_val],
        linestyle="--", color="#475569", linewidth=1.3,
        label="Exact analytical DEM ($y = x$)", zorder=2,
    )
    ax1.errorbar(
        p_stim, p_cal, yerr=sigma_binomial,
        fmt="o", color="#2563eb", ecolor="#93c5fd",
        elinewidth=1.4, capsize=3, markersize=6.5,
        markeredgecolor="white", markeredgewidth=0.8,
        label="Empirical spin-correlation prior", zorder=4,
    )

    offsets = {
        "(0, 3)":  (7, -9),
        "(0, 1)":  (7, -12),
        "(0, -1)": (-46, 7),
        "(1, -1)": (9, 3),
        "(3, -1)": (-48, -11),
        "(2, 3)":  (7, -11),
        "(2, -1)": (-48, 6),
        "(1, 3)":  (7, -10),
        "(0, 2)":  (-46, 6),
    }
    for edge, x, y in zip(edges, p_stim, p_cal):
        dx, dy = offsets.get(edge, (5, 5))
        ax1.annotate(
            edge, (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=8, color="#1e293b", family="monospace",
        )

    ax1.set_xlim(0, max_val)
    ax1.set_ylim(0, max_val)
    ax1.set_xlabel(r"Stim Analytical DEM Prior ($p_{\mathrm{stim}}$)")
    ax1.set_ylabel(r"Calibrated Empirical Prior ($p_{\mathrm{cal}}$)")
    ax1.set_title(f"A. Tanner-Graph Prior Parity (d={int(data['distance'])}, r={int(data['rounds'])}, p={float(data['p'])})")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    summary_text = (
        f"Max $|\\Delta p|$: {abs_err.max():.6f}\n"
        f"LER (Stim): {ler_stim:.6f}\n"
        f"LER (Cal):  {ler_cal:.6f}"
    )
    ax1.text(
        0.96, 0.06, summary_text, transform=ax1.transAxes,
        fontsize=8.5, family="monospace", va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    # ---------------------------------------------------------
    # Panel B: Signed Calibration Residuals per Edge
    # ---------------------------------------------------------
    y_pos = np.arange(len(edges))
    colors = ["#ef4444" if abs(e) == np.max(np.abs(signed_err)) else "#0ea5e9" for e in signed_err]

    ax2.axvline(0, color="#475569", linewidth=1.2, zorder=2)
    bars = ax2.barh(y_pos, signed_err, height=0.58, color=colors, alpha=0.88, zorder=3)

    for bar, val in zip(bars, signed_err):
        pad = 0.25 if val >= 0 else -0.25
        ha = "left" if val >= 0 else "right"
        ax2.text(
            val + pad, bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}", va="center", ha=ha,
            fontsize=8, family="monospace", color="#1e293b",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(edges, family="monospace", fontsize=8.5)
    ax2.invert_yaxis()
    lim = max(10.0, np.ceil(np.max(np.abs(signed_err)) * 1.25))
    ax2.set_xlim(-lim, lim * 0.55)
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(2.5))
    ax2.set_xlabel(r"Signed Residual $(p_{\mathrm{cal}} - p_{\mathrm{stim}}) \times 10^{-4}$")
    ax2.set_title("B. Per-Edge Calibration Residual")

    # ---------------------------------------------------------
    # Panel C: Shot-Count Convergence (Pure statistical scaling)
    # ---------------------------------------------------------
    ax3.loglog(
        sweep_shots, sweep_max_err, "o-",
        color="#2563eb", linewidth=1.8, markersize=5.5,
        label=r"Max prior error $\max |\Delta p|$",
    )
    ax3.loglog(
        sweep_shots, sweep_mae, "s-",
        color="#0d9488", linewidth=1.8, markersize=5.0,
        label=r"Mean absolute error $\mathrm{MAE}(|\Delta p|)$",
    )

    mid = len(sweep_shots) // 2
    ref_curve = sweep_max_err[mid] * np.sqrt(sweep_shots[mid] / sweep_shots)
    ax3.loglog(
        sweep_shots, ref_curve, "--",
        color="#64748b", linewidth=1.2,
        label=r"Ideal statistical scaling $\propto 1/\sqrt{N_{\mathrm{shots}}}$",
    )

    ax3.set_xlabel("Calibration Shot Budget ($N_{\\mathrm{shots}}$)")
    ax3.set_ylabel("Prior Estimation Error $|\\Delta p|$")
    ax3.set_title(
        f"C. Sample Complexity Convergence ({n_shots // 1000}k cal shots → LER {ler_cal:.6f} vs. Stim {ler_stim:.6f})"
    )
    ax3.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    svg_file = out_path / "priors.svg"
    png_file = out_path / "priors.png"

    fig.savefig(svg_file, format="svg", bbox_inches="tight")
    fig.savefig(png_file, format="png", dpi=300, bbox_inches="tight")
    print(f"Saved -> {svg_file} & {png_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot qpu_priors calibration & convergence results.")
    parser.add_argument("artifact", nargs="?", default="data/priors_d3_r1.npz", help="Path to .npz output")
    parser.add_argument("-o", "--out-dir", default="docs/img", help="Output directory for SVG/PNG")
    args = parser.parse_args()

    plot_from_npz(npz_path=args.artifact, out_dir=args.out_dir)
