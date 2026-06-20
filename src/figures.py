"""
Figure Generator
----------------
Run after experiment.py: python src/figures.py
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path("results")
FIGURES_DIR  = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)

# --- Design tokens ---
DARK_BG  = "#0d1117"
PANEL_BG = "#161b22"
BORDER   = "#21262d"
TEXT     = "#c9d1d9"
MUTED    = "#6e7681"

C_IF   = "#58a6ff"   # blue  — Isolation Forest
C_SVM  = "#3fb950"   # green — One-Class SVM
C_AE   = "#f78166"   # red   — Autoencoder

DET_COLORS = {
    "Isolation Forest": C_IF,
    "One-Class SVM":    C_SVM,
    "Autoencoder":      C_AE,
}

def style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER)
    ax.grid(True, color=BORDER, linewidth=0.5, linestyle="--", alpha=0.6)
    if title:  ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    if xlabel: ax.set_xlabel(xlabel, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, fontsize=9)


# ---------------------------------------------------------------------------
# Fig 1: Baseline comparison — grouped bar (6 metrics × 3 detectors)
# ---------------------------------------------------------------------------
def plot_baseline():
    data = json.load(open(RESULTS_DIR / "baseline.json"))
    metrics_def = [
        ("auc_roc",           "AUC-ROC"),
        ("avg_precision",     "Avg Precision"),
        ("f1_anomaly",        "F1 (Anomaly)"),
        ("recall_anomaly",    "Recall"),
        ("precision_anomaly", "Precision"),
        ("accuracy",          "Accuracy"),
    ]

    n_metrics = len(metrics_def)
    x = np.arange(n_metrics)
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor(DARK_BG)

    for i, row in enumerate(data):
        vals   = [row[k] for k, _ in metrics_def]
        color  = DET_COLORS[row["detector"]]
        offset = (i - 1) * width
        bars   = ax.bar(x + offset, vals, width, label=row["detector"],
                        color=color, alpha=0.85, edgecolor=DARK_BG, linewidth=0.4)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7, color=TEXT)

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics_def], fontsize=9)
    ax.set_ylim(0, 1.12)
    style(ax, "Baseline Benchmark: Three Detectors on Clean Test Data", "", "Score")
    ax.legend(fontsize=9, facecolor=PANEL_BG, edgecolor=BORDER, labelcolor=TEXT)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "baseline_comparison.png", dpi=150,
                bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("[Figure] baseline_comparison.png")


# ---------------------------------------------------------------------------
# Fig 2: Evasion curves — 4 perturbation types, AUC-ROC vs level
# ---------------------------------------------------------------------------
def plot_evasion_curves():
    data = json.load(open(RESULTS_DIR / "evasion_curves.json"))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.patch.set_facecolor(DARK_BG)
    axes = axes.flatten()

    ptype_labels = {
        "gaussian_noise":  "Gaussian Noise (ε)",
        "feature_masking": "Feature Masking (fraction)",
        "mimicry":         "Mimicry Attack (α shift toward normal)",
        "low_and_slow":    "Low-and-Slow (intensity)",
    }

    for ax, (ptype, label) in zip(axes, ptype_labels.items()):
        pdata  = data[ptype]
        levels = pdata["levels"]

        for det, color in DET_COLORS.items():
            aucs = [pt["auc_roc"] for pt in pdata["curves"][det]]
            ax.plot(levels, aucs, marker="o", linewidth=2.2, markersize=5,
                    label=det, color=color)
            ax.fill_between(levels, aucs, alpha=0.06, color=color)

        ax.set_ylim(0.45, 1.03)
        ax.axhline(0.5, color=MUTED, linewidth=0.7, linestyle=":",
                   label="Random baseline")
        style(ax, label, pdata["label"], "AUC-ROC")
        ax.legend(fontsize=8, facecolor=PANEL_BG, edgecolor=BORDER,
                  labelcolor=TEXT, loc="lower left")

    plt.suptitle("Security Decay: AUC-ROC vs. Adversarial Perturbation Strength",
                 fontsize=13, fontweight="bold", color=TEXT, y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "evasion_curves.png", dpi=150,
                bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("[Figure] evasion_curves.png")


# ---------------------------------------------------------------------------
# Fig 3: Attack-class breakdown heatmap
# ---------------------------------------------------------------------------
def plot_attack_breakdown():
    data    = json.load(open(RESULTS_DIR / "attack_breakdown.json"))
    detectors = ["Isolation Forest", "One-Class SVM", "Autoencoder"]
    attacks   = ["port_scan", "dos", "exfiltration", "brute_force"]

    # Build F1 matrix
    matrix = np.zeros((len(detectors), len(attacks)))
    for row in data:
        r = detectors.index(row["detector"])
        c = attacks.index(row["attack_class"])
        matrix[r, c] = row["f1"]

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor(DARK_BG)

    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(attacks)))
    ax.set_xticklabels([a.replace("_", " ").title() for a in attacks],
                       fontsize=10, color=TEXT)
    ax.set_yticks(range(len(detectors)))
    ax.set_yticklabels(detectors, fontsize=10, color=TEXT)

    for i in range(len(detectors)):
        for j in range(len(attacks)):
            val = matrix[i, j]
            tc  = "black" if 0.3 < val < 0.75 else "white"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=11, color=tc, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("F1 Score", color=TEXT, fontsize=9)
    cbar.ax.yaxis.set_tick_params(color=TEXT, labelsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT)

    ax.set_facecolor(PANEL_BG)
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER)
    ax.set_title("F1 Score by Detector × Attack Class",
                 fontsize=11, fontweight="bold", pad=10, color=TEXT)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "attack_breakdown.png", dpi=150,
                bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("[Figure] attack_breakdown.png")


# ---------------------------------------------------------------------------
# Fig 4: Training size sensitivity
# ---------------------------------------------------------------------------
def plot_training_size():
    data = json.load(open(RESULTS_DIR / "training_size.json"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(DARK_BG)

    for metric, ylabel, ax in [
        ("auc_roc",    "AUC-ROC",       axes[0]),
        ("f1_anomaly", "F1 (Anomaly)", axes[1]),
    ]:
        for det, color in DET_COLORS.items():
            rows = [r for r in data if r["detector"] == det]
            ns   = [r["n_train"] for r in rows]
            vals = [r[metric]    for r in rows]
            ax.plot(ns, vals, marker="o", linewidth=2.2, markersize=6,
                    label=det, color=color)
            ax.fill_between(ns, vals, alpha=0.06, color=color)

        ax.set_ylim(0.3, 1.05)
        style(ax, f"{ylabel} vs. Training Set Size", "N training samples", ylabel)
        ax.legend(fontsize=9, facecolor=PANEL_BG, edgecolor=BORDER, labelcolor=TEXT)

    plt.suptitle("Training Data Efficiency: How Performance Scales with Sample Size",
                 fontsize=12, fontweight="bold", color=TEXT, y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "training_size.png", dpi=150,
                bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("[Figure] training_size.png")


# ---------------------------------------------------------------------------
# Fig 5: Radar / spider chart — overall profile comparison
# ---------------------------------------------------------------------------
def plot_radar():
    data = json.load(open(RESULTS_DIR / "baseline.json"))

    metrics = ["auc_roc", "avg_precision", "f1_anomaly",
               "recall_anomaly", "precision_anomaly", "accuracy"]
    labels  = ["AUC-ROC", "Avg Prec", "F1", "Recall", "Precision", "Accuracy"]
    N = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(PANEL_BG)
    ax.spines["polar"].set_edgecolor(BORDER)

    for row in data:
        vals = [row[m] for m in metrics]
        vals += vals[:1]
        color = DET_COLORS[row["detector"]]
        ax.plot(angles, vals, linewidth=2.2, color=color, label=row["detector"])
        ax.fill(angles, vals, alpha=0.08, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10, color=TEXT)
    ax.set_ylim(0, 1)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.yaxis.set_tick_params(colors=MUTED)
    ax.grid(color=BORDER, linewidth=0.6)
    ax.set_title("Detector Profile Comparison (Baseline)",
                 fontsize=11, fontweight="bold", color=TEXT, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
              fontsize=9, facecolor=PANEL_BG, edgecolor=BORDER, labelcolor=TEXT)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "radar_comparison.png", dpi=150,
                bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("[Figure] radar_comparison.png")


if __name__ == "__main__":
    plot_baseline()
    plot_evasion_curves()
    plot_attack_breakdown()
    plot_training_size()
    plot_radar()
    print("\n[Done] All figures saved to /figures")
