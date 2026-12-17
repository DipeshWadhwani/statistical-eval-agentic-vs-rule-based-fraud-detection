import os
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 0. Setup: Create a 'charts' folder to store all images
# ---------------------------------------------------------
os.makedirs("charts", exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

# =========================================================
# FIGURE 1: Head-to-Head Metrics (Traditional vs. v3 ≥ 0.29)
# =========================================================
metrics = ["Precision", "Recall", "F1-Score (×100)", "FPR\n(Lower is Better)"]
sys_a   = [86.67, 87.75, 87.20, 9.00]
sys_b   = [90.11, 63.75, 74.67, 4.67]

x = np.arange(len(metrics))
width = 0.34

fig, ax = plt.subplots(figsize=(7.5, 4.5))
bars_a = ax.bar(x - width/2, sys_a, width, label="System A: Traditional Rules", color="#7f7f7f", edgecolor="black", linewidth=0.7)
bars_b = ax.bar(x + width/2, sys_b, width, label="System B: Agentic v3 (τ ≥ 0.29)", color="#2ca02c", edgecolor="black", linewidth=0.7)

# Put exact percentage values on top of every bar
for bar in bars_a:
    val = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, val + 1.5, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
for bar in bars_b:
    val = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, val + 1.5, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax.set_title("Fig. 1: Performance Comparison — Traditional Rules vs. Agentic v3 (τ ≥ 0.29)")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylabel("Percentage (%)")
ax.set_ylim(0, 108)
ax.legend(loc="upper right", frameon=True)

plt.tight_layout()
plt.savefig("charts/fig1_head_to_head_metrics.png", dpi=300)
plt.close()

# =========================================================
# FIGURE 2: Mean Decision Latency (Traditional vs. v3)
# =========================================================
systems   = ["System A:\nTraditional Rules", "System B:\nAgentic v3 (τ ≥ 0.29)"]
latencies = [11.640, 3.892]
colors    = ["#7f7f7f", "#2ca02c"]

fig, ax = plt.subplots(figsize=(5.5, 4.2))
bars = ax.bar(systems, latencies, color=colors, width=0.45, edgecolor="black", linewidth=0.7)

for bar, val in zip(bars, latencies):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.35, f"{val:.3f}s", ha="center", va="bottom", fontsize=10, fontweight="bold")

# Annotate 3x speedup
ax.annotate("66.6% faster\n(3.0× speedup)", xy=(1, 3.892), xytext=(0.5, 8.2),
            ha="center", fontsize=9.5, fontweight="bold", color="#1b5e20",
            arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.5))

ax.set_title("Fig. 2: Mean Decision Latency per Transaction (N = 1,000)")
ax.set_ylabel("Mean Latency (seconds)")
ax.set_ylim(0, 14)

plt.tight_layout()
plt.savefig("charts/fig2_latency_comparison.png", dpi=300)
plt.close()

# =========================================================
# FIGURE 3: Side-by-Side Confusion Matrices (N = 1,000)
# =========================================================
# Format: [[TN, FP], [FN, TP]]
cm_a = np.array([[546, 54],
                 [ 49, 351]])
cm_b = np.array([[572, 28],
                 [145, 255]])

fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
titles = ["System A: Traditional Rules\n(FP = 54 | FN = 49)",
          "System B: Agentic v3 (τ ≥ 0.29)\n(FP = 28 | FN = 145)"]
matrices = [cm_a, cm_b]
cmaps = ["Greys", "Greens"]

for ax, cm, title, cmap in zip(axes, matrices, titles, cmaps):
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=600)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Legit", "Pred: Fraud"])
    ax.set_yticklabels(["Actual: Legit", "Actual: Fraud"])
    ax.grid(False)

    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            text_color = "white" if val > 320 else "black"
            ax.text(j, i, f"{labels[i][j]}\n{val}", ha="center", va="center",
                    color=text_color, fontsize=11, fontweight="bold")

plt.suptitle("Fig. 3: Confusion Matrix Comparison (N = 1,000 Stratified Sample)", fontsize=11.5, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("charts/fig3_confusion_matrix_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

print("Done! All 3 head-to-head IEEE charts saved inside the 'charts/' folder.")