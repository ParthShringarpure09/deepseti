"""Build the summary figures used in the README and docs.

Reads only committed result files, so it runs without the raw data:

    uv run python scripts/make_readme_figures.py

Outputs go to docs/assets/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

# Categorical slots in fixed order: one colour per model, everywhere.
COLORS = {"PCA": "#257de0", "ConvAE": "#f47230", "ViT-MAE": "#00b894"}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

if any("Inter" in f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "Inter"
plt.rcParams.update(
    {
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titleweight": "semibold",
        "axes.titlesize": 13,
        "axes.titlelocation": "left",
        "axes.titlepad": 14,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "savefig.dpi": 200,
        "savefig.facecolor": "white",
    }
)


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def style_axis(ax, ylabel: str) -> None:
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def model_comparison(v1: dict) -> None:
    models = list(COLORS)
    auroc = [v1["models"][m]["auroc"] for m in models]
    auprc = [v1["models"][m]["auprc"] for m in models]

    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(models))
    w = 0.34
    for i, m in enumerate(models):
        for off, val, alpha, metric in [(-w / 2, auroc[i], 1.0, "AUROC"),
                                        (w / 2, auprc[i], 0.45, "AUPRC")]:
            ax.bar(x[i] + off, val - 0.5, bottom=0.5, width=w - 0.03,
                   color=COLORS[m], alpha=alpha, edgecolor="white", linewidth=2)
            ax.text(x[i] + off, val + 0.006, f"{val:.3f}", ha="center",
                    va="bottom", fontsize=9.5, color=INK)
            ax.text(x[i] + off, 0.508, metric, ha="center", va="bottom",
                    fontsize=8, color="white" if alpha == 1 else INK)
    ax.set_xticks(x, models, fontsize=11, color=INK)
    ax.set_ylim(0.5, 0.75)
    style_axis(ax, "Score (axis starts at chance, 0.5)")
    ax.set_title("Model comparison on the held-out V1 injection benchmark (700 pairs)")
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png")
    plt.close(fig)


def auroc_vs_snr(v1: dict) -> None:
    snrs = v1["benchmark"]["snr_levels"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for m, c in COLORS.items():
        ys = [v1["models"][m]["auroc_by_snr"][str(s)] for s in snrs]
        ax.plot(snrs, ys, color=c, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{m}  {ys[-1]:.2f}", (snrs[-1], ys[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=10,
                    color=INK)
    ax.axhline(0.5, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(snrs, [f"{s:g}" for s in snrs])
    ax.set_xlim(0.42, 22)
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Injected signal-to-noise ratio (robust SNR, log scale)")
    style_axis(ax, "AUROC")
    ax.set_title("Detection improves sharply above SNR ≈ 2")
    fig.tight_layout()
    fig.savefig(OUT / "auroc_vs_snr.png")
    plt.close(fig)


def morphology_heatmap(v1: dict) -> None:
    morphs = v1["benchmark"]["morphologies"]
    models = list(COLORS)
    data = np.array([[v1["models"][m]["auroc_by_morphology"][k] for k in morphs]
                     for m in models])
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(data, cmap="Blues", vmin=0.5, vmax=0.75, aspect="auto")
    for i in range(len(models)):
        for j in range(len(morphs)):
            v = data[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10.5,
                    color="white" if v > 0.66 else INK)
    ax.set_xticks(range(len(morphs)),
                  [k.replace("_", "\n") for k in morphs], fontsize=9.5)
    ax.set_yticks(range(len(models)), models, fontsize=10.5, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(morphs)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(models)), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("AUROC", color=INK_2)
    ax.set_title("AUROC by signal morphology")
    fig.tight_layout()
    fig.savefig(OUT / "auroc_by_morphology.png")
    plt.close(fig)


def fine_v2_pca(fine: dict) -> None:
    snr_keys = ["0.5", "1.0", "2.0", "5.0", "10.0"]
    snrs = [float(k) for k in snr_keys]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    series = [("top_fraction", "Top 0.2% error score", COLORS["PCA"], "-"),
              ("mean", "Whole-frame mean score", INK_2, (0, (4, 3)))]
    for key, label, c, ls in series:
        ys = [fine["by_requested_snr"][key][k]["auroc"] for k in snr_keys]
        ax.plot(snrs, ys, color=c, linewidth=2, linestyle=ls, marker="o",
                markersize=7, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{label}  {ys[-1]:.3f}", (snrs[-1], ys[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=9.5,
                    color=INK)
    ax.axhline(0.5, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(snrs, [f"{s:g}" for s in snrs])
    ax.set_xlim(0.42, 60)
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("Requested SNR (log scale)")
    style_axis(ax, "AUROC")
    s = fine["summary"]["top_fraction_score"]
    lo, hi = s["auroc_grouped_bootstrap_ci95"]
    ax.set_title(
        f"Fine V2 PCA baseline: AUROC {s['auroc']:.3f} "
        f"(95% CI {lo:.3f}–{hi:.3f}), 1,200 pairs"
    )
    fig.tight_layout()
    fig.savefig(OUT / "fine_v2_pca_auroc_vs_snr.png")
    plt.close(fig)


def hero() -> None:
    """Banner built from a real ConvAE result (notebook 06, SNR 5 linear drift)."""
    src = plt.imread(ROOT / "results" / "figures" / "convae_linear_drift_localisation_snr5.png")
    # Plot-area crops (pixel boxes measured on the 3570x2966 source figure),
    # covering frequency channels ~0-330 where the injected track sits.
    injected = src[668:1094, 176:2343]
    error = src[2371:2800, 176:1908]

    fig = plt.figure(figsize=(12, 4.2), facecolor="#0b1020")
    fig.text(0.035, 0.80, "DeepSeti", fontsize=34, fontweight="bold", color="white")
    fig.text(0.035, 0.60, "Self-supervised anomaly detection\nfor radio technosignatures",
             fontsize=14, color="#c9d1e6", linespacing=1.4)
    fig.text(0.035, 0.26,
             "Trained only on ordinary Breakthrough Listen\n"
             "Green Bank Telescope data. Never shown a\n"
             "technosignature, it flags one by what it\n"
             "cannot reconstruct.",
             fontsize=11, color="#9aa6c2", linespacing=1.5)
    fig.text(0.035, 0.08, "PyTorch  ·  PCA / ConvAE / ViT-MAE  ·  "
             "observation-level splits", fontsize=9.5, color="#6f7b99")

    for y, img, label in [(0.53, injected, "Input: real GBT frame + injected drifting carrier (SNR 5)"),
                          (0.08, error, "Model output: reconstruction error isolates the signal")]:
        ax = fig.add_axes([0.47, y, 0.5, 0.33])
        ax.imshow(img, aspect="auto")
        ax.set_axis_off()
        fig.text(0.47, y + 0.345, label, fontsize=9.5, color="#c9d1e6")
    fig.savefig(OUT / "hero.png", facecolor=fig.get_facecolor(), dpi=160)
    plt.close(fig)


def main() -> None:
    v1 = load("results/metrics/v1_benchmark_summary.json")
    fine = load("results/benchmarks/fine_v2_pca_baseline_results.json")
    hero()
    model_comparison(v1)
    auroc_vs_snr(v1)
    morphology_heatmap(v1)
    fine_v2_pca(fine)
    for p in sorted(OUT.glob("*.png")):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
