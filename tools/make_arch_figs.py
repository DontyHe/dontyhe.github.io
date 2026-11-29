#!/usr/bin/env python3
"""Generate top-conference-style architecture figures for the personal site.
English labels inside figures (paper convention); page text is Chinese.
Run: python3 tools/make_arch_figs.py  (from repo root; needs matplotlib)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import os

OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "img")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"

C = {
    "vision": ("#DBEAFE", "#1E40AF"),
    "lang":   ("#DCFCE7", "#15803D"),
    "action": ("#FFEDD5", "#C2410C"),
    "wm":     ("#EDE9FE", "#6D28D9"),
    "data":   ("#F1F5F9", "#475569"),
    "good":  "#16A34A",
    "bad":   "#DC2626",
    "ink":   "#334155",
}

def box(ax, x, y, w, h, text, kind="data", fs=10.5, bold=False, ec=None, lw=1.6):
    fc, edge = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=1.1", fc=fc, ec=ec or edge, lw=lw))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#111827", linespacing=1.35)

def arrow(ax, x1, y1, x2, y2, color=None, lw=2.0, ls="-", label=None, lfs=9,
          lx=None, ly=None, rad=0.0, lcolor=None, lbold=False):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15,
        color=color or C["ink"], lw=lw, linestyle=ls, shrinkA=1, shrinkB=1,
        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)
    if label:
        ax.text(lx if lx is not None else (x1+x2)/2, ly if ly is not None else (y1+y2)/2,
                label, ha="center", va="center", fontsize=lfs,
                color=lcolor or color or C["ink"],
                fontweight="bold" if lbold else "normal")

def bar(ax, x, y, w, h, color, label=None, lfs=8.5, tick=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.35",
                                fc=color, ec="none", alpha=0.85))
    if label:
        ax.text(x + w + 1.0, y + h/2, label, ha="left", va="center", fontsize=lfs, color=C["ink"])
    if tick:
        ax.text(x + w, y - 1.0, tick, ha="center", va="top", fontsize=9, color=C["ink"])

def circ(ax, x, y, r, label, fs=9.5, kind="wm"):
    fc, ec = C[kind]
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=1.5))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs)

def newfig(h=40):
    fig, ax = plt.subplots(figsize=(10, h/10), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white", pad_inches=0.08)
    plt.close(fig)

# ---------------------------------------------------------------- Fig 1: timeout
fig, ax = newfig()
ax.text(15.5, 38.2, "stop-on-success protocol", ha="center", fontsize=11.5, fontweight="bold", color="#111827")
bar(ax, 2, 31.5, 11, 2.2, "#BBF7D0", "success")
bar(ax, 2, 27.5, 17, 2.2, "#BBF7D0", "success")
bar(ax, 2, 23.5, 27, 2.2, "#FECACA", "failure")
ax.text(29.2, 22.4, "H", ha="center", fontsize=9.5, color=C["ink"])
ax.text(15.5, 21.6, "all failures end exactly at H", ha="center", fontsize=8.8, color=C["bad"])
box(ax, 2, 6, 27, 13, "duration alone\n⇒ success label\nclock AUROC = 1.0", kind="data", ec=C["bad"], fs=10.5)
arrow(ax, 30.5, 12.5, 35.5, 12.5)

ax.text(50, 38.2, "evaluator validation breaks", ha="center", fontsize=11.5, fontweight="bold", color="#111827")
box(ax, 35.5, 22, 29, 10, "frame-blind witness\n(judge scores + duration\nonly — no frames)", kind="wm", fs=10)
box(ax, 35.5, 6, 29, 13, "reproduces AUROC ·\ncalibration · Brier ·\n138 ROC points — bit-for-bit", kind="data", ec=C["bad"], fs=10.5)
arrow(ax, 50, 21.5, 50, 19.5, lw=1.6)
arrow(ax, 65.5, 12.5, 70.5, 12.5)

ax.text(84.5, 38.2, "fixed-horizon recording (fix)", ha="center", fontsize=11.5, fontweight="bold", color="#111827")
bar(ax, 71, 31.5, 26, 2.2, "#BBF7D0", "success")
bar(ax, 71, 27.5, 26, 2.2, "#FECACA", "failure")
bar(ax, 71, 23.5, 26, 2.2, "#BBF7D0", "success")
box(ax, 71, 6, 27, 13, "duration carries\nno label info\nevidence restored (0.88–1.00)\n+39.6% sim steps", kind="data", ec=C["good"], fs=9.8)
save(fig, "arch_timeout.png")

# ---------------------------------------------------------------- Fig 2: lccbwm
fig, ax = newfig()
box(ax, 1, 15, 12, 9, "observation\n$o_t$", kind="data", fs=10.5)
box(ax, 17, 15, 19, 9, "V-JEPA 2 encoder\n(frozen)", kind="vision", fs=10.5)
arrow(ax, 13.3, 19.5, 16.7, 19.5)
circ(ax, 42.5, 19.5, 2.6, "$z_t$", fs=11)
arrow(ax, 36.3, 19.5, 39.7, 19.5)
ax.text(42.5, 14.6, "latent belief", ha="center", fontsize=8.5, color=C["ink"])

box(ax, 47.5, 15, 23.5, 9, "contractive transition $T_\\phi$\nLipschitz < 1", kind="wm", fs=10)
arrow(ax, 45.3, 19.5, 47.2, 19.5)
box(ax, 49, 2.5, 12, 7, "action $a_t$", kind="action", fs=10)
arrow(ax, 55, 9.8, 55, 14.7)

for i, (x, lab) in enumerate([(74, "$z_{t+1}$"), (80, "$z_{t+2}$"), (86, "…"), (92.5, "$z_{t+H}$")]):
    if lab == "…":
        ax.text(x, 19.5, "…", ha="center", va="center", fontsize=13, color=C["ink"])
    else:
        circ(ax, x, 19.5, 2.6, lab, fs=8.5)
    if i > 0:
        arrow(ax, [74, 80, 86][i-1] + 2.8, 19.5, x - 2.8, 19.5, lw=1.6)
arrow(ax, 70.3, 19.5, 71.2, 19.5, lw=1.6)

box(ax, 63, 27, 36, 10, "fidelity readout ✓\nrollout error log-slope −36.8%\nh17–32 error: 0.801 → 0.275", kind="vision", ec=C["good"], fs=9.5)
box(ax, 63, 3, 36, 10, "control readout ✗\nvalue ordering reversed\nOOD degradation: null", kind="data", ec=C["bad"], fs=9.5)
arrow(ax, 92.5, 22.3, 88, 26.7, color=C["good"], lw=1.6)
arrow(ax, 92.5, 16.7, 88, 13.3, color=C["bad"], lw=1.6)
save(fig, "arch_lccbwm.png")

# ---------------------------------------------------------------- Fig 3: pwp3d
fig, ax = newfig()
box(ax, 1, 27, 11, 8, "depth\nsensor", kind="data", fs=10)
box(ax, 15, 27, 16, 8, "dense\ndepth map", kind="vision", fs=10.5)
box(ax, 35, 27, 17, 8, "point-cloud\nconstruction", kind="vision", fs=10.5)
box(ax, 56, 27, 15, 8, "PTv3 serialized\ntokens", kind="vision", fs=10)
box(ax, 75, 31.5, 24, 6.5, "expert-site injection\n(policy side encoder)", kind="action", fs=9.5)
box(ax, 75, 22.5, 24, 6.5, "backbone-site injection ✓\n+13.7 pt (p = 4.2e-6)", kind="action", fs=9.5, bold=True, ec=C["good"], lw=2.0)
arrow(ax, 12.3, 31, 14.7, 31)
arrow(ax, 31.3, 31, 34.7, 31)
arrow(ax, 52.3, 31, 55.7, 31)
arrow(ax, 71.3, 32.5, 74.7, 34.5, lw=1.6)
arrow(ax, 71.3, 30, 74.7, 26.5, lw=1.6)

# reliability subplot
box(ax, 15, 8, 26, 7.5, "reliability signal ✓ readable\nin dense depth map (KT1b)", kind="wm", ec=C["good"], fs=9.5)
arrow(ax, 23, 26.7, 23, 15.9, ls="--", color=C["good"], lw=1.6)
ax.text(35.5, 24.2, "✗ discarded by the\ndepth→point-cloud projection", ha="center", fontsize=9, color=C["bad"], fontweight="bold")
box(ax, 48, 8, 20, 7.5, "explicit injection\ninto DP3 policy", kind="data", ec=C["bad"], fs=9.5)
arrow(ax, 41.3, 11.7, 47.7, 11.7, ls="--", color=C["bad"], lw=1.6)
ax.text(58, 4.8, "✗ −10.5 pt (all injection arms ≤ 0)", ha="center", fontsize=9.5, color=C["bad"], fontweight="bold")
save(fig, "arch_pwp3d.png")

# ---------------------------------------------------------------- Fig 4: vlajepa
fig, ax = newfig()
box(ax, 1, 26, 12, 8, "RGB\nobservation", kind="data", fs=10)
box(ax, 16, 26, 20, 8, "V-JEPA 2.1 ViT\nmulti-layer features", kind="vision", fs=10)
box(ax, 1, 10, 12, 8, "instruction", kind="data", fs=10)
box(ax, 16, 10, 20, 8, "T5 encoder", kind="lang", fs=10)
arrow(ax, 13.3, 30, 15.7, 30)
arrow(ax, 13.3, 14, 15.7, 14)

box(ax, 42, 10, 27, 24, "", kind="action", fs=10)
ax.text(55.5, 29.5, "DiT denoiser", ha="center", fontsize=11, fontweight="bold", color="#111827")
ax.text(55.5, 27.4, "conditional flow matching", ha="center", fontsize=9.5, color="#374151")
box(ax, 45.5, 14.5, 20, 9, "imagination module\npredict future V-JEPA features", kind="wm", fs=9)
ax.annotate("", xy=(64.5, 24.2), xytext=(46.5, 24.2),
            arrowprops=dict(arrowstyle="-|>", color="#6D28D9", lw=1.4,
                            connectionstyle="arc3,rad=0.12", linestyle="--"))
ax.text(55.5, 11.8, "(i) in-DiT imagination loop", ha="center", fontsize=8.8, color="#6D28D9")
arrow(ax, 36.3, 30, 41.7, 27, lw=1.8)
arrow(ax, 36.3, 14, 41.7, 17, lw=1.8)
ax.text(38.9, 21.3, "(ii) hierarchical\nfeature injection", ha="center", fontsize=8.8, color="#1E40AF")

box(ax, 75, 17, 23, 9, "6-DOF action chunks\n(16 × 14) · Euler ODE", kind="action", fs=10)
arrow(ax, 69.3, 22, 74.7, 21.5, lw=1.8)
ax.text(50, 3.2, "(iii) world-model consistency loss ties imagined futures to encoder targets        Small / Base / Large · 60M–350M params",
        ha="center", fontsize=8.8, color="#374151")
save(fig, "arch_vlajepa.png")

# ---------------------------------------------------------------- Fig 5: lejepa
fig, ax = newfig()
box(ax, 1, 32.5, 44, 6, "DROID 80k-step pretraining → LIBERO / CALVIN finetuning → closed-loop evaluation", kind="data", fs=9.5)
box(ax, 3, 18, 23, 10, "V-JEPA 2 ViT-L (frozen)\nfeatures from\nlayers 5/11/17/23", kind="vision", fs=9.5)
box(ax, 3, 5, 23, 9, "T5 language encoder", kind="lang", fs=10)
box(ax, 31, 13, 24, 18, "four-stream MMDiT\nrectified-flow action expert\nAdaLN conditioning", kind="action", fs=10)
arrow(ax, 26.3, 23, 30.7, 22)
arrow(ax, 26.3, 10, 30.7, 15)
box(ax, 60, 18, 19, 9, "imagination module\n+ SIGReg stabilization", kind="wm", fs=9.5)
arrow(ax, 55.3, 21, 59.7, 21.5, color="#6D28D9", lw=1.6)
arrow(ax, 59.7, 20, 55.3, 19.5, color="#6D28D9", lw=1.6)

box(ax, 82, 31, 17.5, 7.5, "pretraining healthy ✓\nFM loss 0.119→0.084\nfuture cosine 0.997", kind="vision", ec=C["good"], fs=8.8)
box(ax, 82, 20.5, 17.5, 8, "action-flip probe ✗\nΔ predicted future < 0.4%\n→ action-blind imagination", kind="data", ec=C["bad"], fs=8.8)
box(ax, 82, 9, 17.5, 9, "paired control (n = 600)\nfour-stream 24.3%\nvs concat 24.5%\n→ architecture ruled out", kind="data", fs=8.8)
arrow(ax, 45, 31, 50, 34.8, color=C["good"], lw=1.5, rad=-0.25)
arrow(ax, 79.3, 22.5, 81.7, 24.5, color=C["bad"], lw=1.5)
arrow(ax, 55.3, 16, 81.7, 14, lw=1.5)
ax.text(45, 1.5, "LIBERO-Spatial ≈ 24% vs OpenVLA-OFT 92.8% (same stack) · L-CALVIN avg chain 0.019",
        ha="center", fontsize=9, color="#374151")
save(fig, "arch_lejepa.png")

print("done:", sorted(f for f in os.listdir(OUT) if f.startswith("arch_")))
