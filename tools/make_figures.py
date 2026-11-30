#!/usr/bin/env python3
"""Generate the project-page figures for the personal site.

Design rules (dataviz): categorical hues in fixed slot order (blue, orange, aqua),
colour follows the entity across charts, thin marks, recessive grid, direct labels,
legend for >= 2 series, text in ink tokens. All numbers are the audited values from
cv_project_audit_20261129/01_证据台账; sources are noted next to each data block.
"""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets", "figures")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURF = "#fcfcfb"
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
       "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12,
    "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.facecolor": SURF,
    "figure.facecolor": SURF, "savefig.facecolor": SURF, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})

def finish(fig, name, pad=0.3):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print("wrote", name)

def wilson(p, n, z=1.96):
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half

def grouped_bars(ax, labels, series, n=None, ylim=(0, 105), fmt="{:.1f}"):
    """series: list of (name, values, colour). Optional n for Wilson CIs."""
    x = np.arange(len(labels)); w = 0.8 / len(series)
    for i, (name, vals, col) in enumerate(series):
        pos = x - 0.4 + w * (i + 0.5)
        if n:
            lo = [v - wilson(v / 100, n)[0] * 100 for v in vals]
            hi = [wilson(v / 100, n)[1] * 100 - v for v in vals]
            ax.bar(pos, vals, w - 0.04, color=col, label=name, yerr=[lo, hi],
                   error_kw=dict(ecolor=MUTED, lw=1, capsize=2))
        else:
            ax.bar(pos, vals, w - 0.04, color=col, label=name)
        for p_, v in zip(pos, vals):
            ax.text(p_, v + (2.5 if not n else 4.5), fmt.format(v), ha="center", va="bottom",
                    fontsize=9, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(*ylim); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=len(series), fontsize=9)

# ---------------------------------------------------------------- IF-WAM
# E22 first-touch accuracy (%), 480 paired episodes per layer per arm.
# source: instruct_perception/if_wam/reports/e22_results_review_20261117.md §2
layers = ["L-I\ntrained\ncombos", "L-II\nheld-out\ncombos", "L-III\nnovel\nlayouts", "L-IV\nheld-out\nnouns"]
base = [24.4, 16.7, 16.5, 14.4]; ao = [93.96, 86.88, 89.79, 20.83]; full = [97.3, 95.6, 92.5, 27.71]
fig, ax = plt.subplots(figsize=(8.2, 4.2))
grouped_bars(ax, layers, [("Base (unfine-tuned)", base, BLUE),
                          ("Action supervision (AO)", ao, ORANGE),
                          ("Future supervision (full)", full, AQUA)], n=480, ylim=(0, 128))
ax.set_ylabel("First-touch accuracy (%)")
ax.set_title("Counterfactual instruction first-touch accuracy by generalisation layer (480 paired episodes / layer / arm)", loc="left", fontsize=10.5)
ax.annotate("≈ +70 pp on trained nouns", xy=(1.0, 58), ha="center", fontsize=9.5, color=INK2)
ax.annotate("grounding is learned per noun", xy=(3.0, 48), ha="center", fontsize=9.5, color=INK2)
finish(fig, "ifwam_ladder.png")

# Dose–margin table. source: 20261124_IFWAM_正式项目解读报告.md §6.1
conds = ["100%\nseed 1", "100%\nseed 2", "25%\nseed 1", "10%\nseed 1"]
ao_d = [90.21, 92.15, 89.58, 83.68]; full_d = [95.14, 94.93, 94.44, 89.72]
fig, ax = plt.subplots(figsize=(7.2, 3.9))
grouped_bars(ax, conds, [("Action supervision (AO)", ao_d, ORANGE), ("Future supervision (full)", full_d, AQUA)], ylim=(75, 106))
for i, d in enumerate(np.array(full_d) - np.array(ao_d)):
    ax.text(i, max(full_d[i], ao_d[i]) + 3.5, f"+{d:.2f} pp", ha="center", fontsize=9.5, color=INK)
ax.set_ylabel("First-touch accuracy (%)")
ax.set_title("Marginal gain of language-conditioned future video supervision (paired McNemar p ≤ 9.3e-5 in every column)", loc="left", fontsize=10.5)
finish(fig, "ifwam_dose.png")

# Language axis on original LIBERO layouts, 100 episodes / cell.
# source: 20261124_IFWAM_正式项目解读报告.md §6.2; D = renamed object placed in basket (scene_noun)
conds6 = ["normal", "empty", "absent\nnoun", "scene noun\n(swap)", "para-\nphrase", "shuffled"]
rows = {"Base": [100, 90, 54, 54, 97, 97], "AO": [94, 38, 34, 10, 81, 79], "full": [96, 35, 31, 10, 87, 84]}
D = {"Base": 10, "AO": 73, "full": 77}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [2.1, 1]})
mat = np.array([rows[k] for k in ["Base", "AO", "full"]])
a1.set_facecolor(SURF); a1.grid(False)
for i in range(3):
    for j in range(6):
        v = mat[i, j]; col = SEQ[min(12, int(round(v / 100 * 12)))]
        a1.add_patch(Rectangle((j, i), 1, 1, facecolor=col, edgecolor=SURF, linewidth=2))
        a1.text(j + 0.5, i + 0.5, f"{v}", ha="center", va="center", fontsize=10,
                color="white" if v >= 60 else INK)
a1.set_xlim(0, 6); a1.set_ylim(3, 0); a1.set_xticks(np.arange(6) + 0.5); a1.set_xticklabels(conds6, fontsize=9)
a1.set_yticks(np.arange(3) + 0.5); a1.set_yticklabels(["Base", "AO", "full"]); a1.tick_params(length=0)
for s in a1.spines.values(): s.set_visible(False)
a1.set_title("Task success (%) under six instruction conditions", loc="left", fontsize=10.5)
a2.grid(axis="x", visible=False)
vals = [D["Base"], D["AO"], D["full"]]
a2.bar(range(3), vals, 0.55, color=[BLUE, ORANGE, AQUA])
for i, v in enumerate(vals): a2.text(i, v + 2, f"{v}%", ha="center", fontsize=10, color=INK2)
a2.set_xticks(range(3)); a2.set_xticklabels(["Base", "AO", "full"]); a2.set_ylim(0, 100)
a2.set_title("Compliance D under noun swap (%)", loc="left", fontsize=10.5)
a2.text(0.5, -0.22, "renamed object placed in basket", transform=a2.transAxes, ha="center", fontsize=8.5, color=MUTED)
finish(fig, "ifwam_langaxis.png")

# ---------------------------------------------------------------- PWP-3D
# Injection site, three seeds (dev tasks). source: review1015/PROJECT_CLEANUP_LEDGER.md:134 (exploratory)
fig, ax = plt.subplots(figsize=(7.2, 3.9))
seeds = ["seed 0", "seed 1", "seed 2", "pooled"]
vals = [13, 18, 10, 13.7]
ax.bar(range(4), vals, 0.55, color=[BLUE] * 3 + [INK2])
ax.errorbar([3], [13.7], yerr=[[13.7 - 8.0], [19.3 - 13.7]], fmt="none", ecolor=INK, capsize=4, lw=1.2)
for i, v in enumerate(vals): ax.text(i, v + 1.2, f"+{v}", ha="center", fontsize=10, color=INK2)
ax.set_xticks(range(4)); ax.set_xticklabels(seeds); ax.set_ylabel("Success-rate difference (pp)")
ax.set_title("Backbone − expert injection site (paired, 95% CI on pooled; p = 4.2e-6; exploratory, dev tasks)", loc="left", fontsize=10.5)
ax.set_ylim(0, 24); ax.grid(axis="x", visible=False)
finish(fig, "pwp3d_injection.png")

# RGB vs point cloud under geometric corruption. source: project_pointcloud_wm_survey (11-27), internship report §3.3
fig, ax = plt.subplots(figsize=(6.4, 3.8))
grouped_bars(ax, ["clean", "hard (table height + clutter)"],
             [("RGB", [61.0, 41.3], ORANGE), ("best point-cloud arm", [95.6, 25.3], BLUE)], ylim=(0, 115))
ax.set_ylabel("Task success (%)"); ax.set_title("RGB catches point clouds under geometric corruption (RoboTwin 2.0)", loc="left", fontsize=10.5)
finish(fig, "pwp3d_rgb_vs_pc.png")

# KT1. source: serialact/pwp-3d/KT1_REPORT.md
labels_k = ["τ = 10 mm", "τ = 20 mm\n(main)", "τ = 30 mm", "glass @ 20 mm"]
vals_k = [(0.9904, 0.9903), (0.9966, 0.9950), (0.9982, 0.9965), (0.9843, 0.9708)]   # (T0, T1)
ci_t0 = [None, (0.9957, 0.9977), None, None]; ci_t1 = [None, (0.9936, 0.9962), None, None]
delta_k = [-0.0002, -0.0016, -0.0017, -0.0135]
fig, (ka, kb) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
y = np.arange(len(labels_k))
ka.scatter([v[0] for v in vals_k], y - 0.13, s=80, color=BLUE, zorder=3, label="T0  geometry only (5 channels)")
ka.scatter([v[1] for v in vals_k], y + 0.13, s=80, color=ORANGE, zorder=3, label="T1  T0 + frozen DINOv2")
for i, c in enumerate(ci_t0):
    if c: ka.plot(list(c), [y[i] - 0.13] * 2, color=BLUE, lw=2)
for i, c in enumerate(ci_t1):
    if c: ka.plot(list(c), [y[i] + 0.13] * 2, color=ORANGE, lw=2)
for i, v in enumerate(vals_k):
    ka.text(v[0], y[i] - 0.13 - 0.24, f"{v[0]:.4f}", ha="center", fontsize=9, color=INK2)
    ka.text(v[1], y[i] + 0.13 + 0.09, f"{v[1]:.4f}", ha="center", fontsize=9, color=INK2)
ka.set_yticks(y); ka.set_yticklabels(labels_k); ka.set_ylim(-0.65, 3.75); ka.set_xlim(0.965, 1.003)
ka.set_xlabel("AUROC"); ka.grid(axis="y", visible=False); ka.legend(loc="lower left", fontsize=9)
ka.set_title("A  Depth-failure prediction on TransCG (30 scenes, 23 / 7 split)", loc="left", fontsize=10.5)
kb.axhline(0, color=BASE, lw=1.2)
kb.bar(y, delta_k, 0.5, color=[BLUE if d >= 0 else ORANGE for d in delta_k])
for i, d in enumerate(delta_k): kb.text(y[i], d - 0.0008, f"{d:+.4f}", ha="center", va="top", fontsize=9, color=INK2)
kb.set_xticks(y); kb.set_xticklabels(["10 mm", "20 mm", "30 mm", "glass"], fontsize=9.5); kb.set_ylim(-0.0165, 0.004)
kb.set_ylabel("ΔAUROC (T1 − T0)"); kb.grid(axis="x", visible=False)
kb.text(0.03, 0.90, "registered criterion: ΔAUROC ≥ +0.10 (off scale)", transform=kb.transAxes, fontsize=8.5, color=MUTED, va="top")
kb.set_title("B  Appearance features add nothing", loc="left", fontsize=10.5)
finish(fig, "pwp3d_kt1.png")

# KT2′ D-phase. source: serialact/pwp-3d/runs/kt2p_stage2a/D_PHASE_FINAL_REPORT_20261120.md
arms = ["ray-only\n(A2N − A0)", "deployable\nbinary (A5 − A0)", "continuous\nT0 (A4 − A0)",
        "oracle binary\n(A2 − A0)", "STOP replication\n(A2r − A0r)"]
mean = [-4.5, -6.5, -2.5, -6.5, -10.5]
per_seed = {2: [0.0, -5.0], 4: [-7.0, -14.0]}   # registered per-seed means; others report mean only
fig, ax = plt.subplots(figsize=(8.0, 4.2))
y = np.arange(len(arms))
ax.axvline(0, color=BASE, lw=1.2)
ax.scatter(mean, y, s=80, color=BLUE, zorder=3)
for k, vals in per_seed.items():
    ax.scatter(vals, [y[k]] * len(vals), s=28, color=BLUE, alpha=0.45, zorder=2)
for i, m in enumerate(mean):
    lab = f"{m:+.1f} pp" + (f"   (seeds {per_seed[i][0]:+.0f} / {per_seed[i][1]:+.0f})" if i in per_seed else "")
    ax.text(m - 0.5, y[i], lab, ha="right", va="center", fontsize=9, color=INK2)
ax.set_yticks(y); ax.set_yticklabels(arms, fontsize=9.5)
ax.set_xlabel("Paired success-rate difference vs no-evidence arm (pp), target-object corruption")
ax.set_title("Explicit reliability-evidence injection: every arm ≤ 0\n(two training seeds; light dots = registered per-seed means; ~165 GPU·h)", loc="left", fontsize=10)
ax.set_xlim(-17, 3); ax.set_ylim(-0.6, 4.7); ax.grid(axis="y", visible=False)
finish(fig, "pwp3d_kt2p_forest.png")

# ---------------------------------------------------------------- LCCBWM
data = json.load(open("/tmp/codex_dump/lccbwm_plot_data.json"))
l0 = [data["l0"][k] for k in sorted(data["l0"])]; l1 = [data["l1"][k] for k in sorted(data["l1"])]
fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.5, 3.9))
x = np.arange(3)
a.bar(x - 0.19, l0, 0.34, color=BLUE, label="L0 (no contraction)")
a.bar(x + 0.19, l1, 0.34, color=ORANGE, label="L1 (global contraction)")
for i in range(3):
    a.text(x[i] - 0.19, l0[i] + 0.004, f"{l0[i]:.3f}", ha="center", fontsize=8.5, color=INK2)
    a.text(x[i] + 0.19, l1[i] + 0.004, f"{l1[i]:.3f}", ha="center", fontsize=8.5, color=INK2)
    a.text(x[i], -0.035, f"−{(1 - l1[i] / l0[i]) * 100:.1f}%", ha="center", fontsize=8.5, color=MUTED)
a.set_xticks(x); a.set_xticklabels(["seed 42", "seed 43", "seed 44"]); a.set_ylim(0, 0.34)
a.set_ylabel("Horizon-error log-slope"); a.legend(fontsize=8.5, loc="upper right"); a.grid(axis="x", visible=False)
a.set_title("A  Contraction lowers error growth\n(mean −36.8% over 3 seeds)", loc="left", fontsize=10)
e14 = data["e14"]; arms3 = ["A1b", "A2", "A3"]; labels3 = {"A1b": "A1b no contraction", "A2": "A2 global", "A3": "A3 decision-subspace"}
w = 0.26
for i, (arm, col) in enumerate(zip(arms3, [BLUE, ORANGE, AQUA])):
    rh = [e14[f"{arm}_s{s}"]["rho"] for s in (42, 43, 44)]
    pos = x - 0.39 + w * (i + 0.5) + 0.0
    b.bar(pos, rh, w - 0.03, color=col, label=labels3[arm])
    for k, s in enumerate((42, 43, 44)):
        sp = e14[f"{arm}_s{s}"]["spread_pct"]
        b.text(pos[k], rh[k] + (0.05 if rh[k] >= 0 else -0.05), f"{rh[k]:+.2f}\nsp {sp:.1f}%",
               ha="center", va="bottom" if rh[k] >= 0 else "top", fontsize=7.5, color=INK2)
b.axhline(0, color=BASE, lw=1); b.set_xticks(x); b.set_xticklabels(["seed 42", "seed 43", "seed 44"])
b.set_ylim(-1.4, 1.45); b.set_ylabel("Spearman ρ (terminal-value term)"); b.grid(axis="x", visible=False)
b.legend(fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12))
b.set_title("B  Decision-subspace contraction inverts\nvalue ranking (A3: 3/3 seeds)", loc="left", fontsize=10)
e7 = json.load(open("/home/Binhe/project/LCCBWM/killtest/results/E7b_sweetspot_seed42_44.json"))["per_point"]
alphas = ["L0", "0.99", "0.95", "0.90", "0.85"]
for i, (s, col) in enumerate(zip(("42", "43", "44"), [BLUE, ORANGE, AQUA])):
    ys = [e7[s][al]["log_slope"] for al in alphas]
    c.plot(range(len(alphas)), ys, "-o", color=col, lw=2, ms=6, label=f"seed {s}")
c.set_xticks(range(len(alphas))); c.set_xticklabels(["L0", "α=.99", "α=.95", "α=.90", "α=.85"])
c.set_ylabel("Horizon-error log-slope"); c.grid(axis="x", visible=False); c.legend(fontsize=8.5)
c.set_title("C  Dose–response is monotone in α\n(3/3 seeds)", loc="left", fontsize=10)
finish(fig, "lccbwm_overview.png")

# ---------------------------------------------------------------- LeWM-VLA
# source: jepa-wm-vla/project_plan/notes/LIBERO_headb_benchmark_branch.md:564-565
fig, ax = plt.subplots(figsize=(6.6, 3.8))
grouped_bars(ax, ["seed 0", "seed 1", "seed 2", "mean"], [("MMDiT4 (four-stream)", [25.0, 24.5, 23.5, 24.3], BLUE),
                                                           ("concat baseline", [22.5, 27.0, 24.0, 24.5], ORANGE)],
             ylim=(0, 34), fmt="{:.1f}%")
ax.set_ylabel("LIBERO success (%)"); ax.set_title("Preregistered paired control (600 episodes): no discernible architecture effect", loc="left", fontsize=10.5)
finish(fig, "lewm_paired.png")

# ---------------------------------------------------------------- placeholders
from PIL import Image, ImageDraw, ImageFont
def placeholder(name, w, h, text):
    im = Image.new("RGB", (w, h), "#ecebe6")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w - 1, h - 1], outline="#c3c2b7")
    try: f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28)
    except Exception: f = ImageFont.load_default()
    tw = d.textlength(text, font=f); d.text(((w - tw) / 2, h / 2 - 18), text, fill="#898781", font=f)
    im.save(os.path.join(OUT, name)); print("placeholder", name)
placeholder("placeholder_cgo_pipeline.png", 1600, 600, "CGO pipeline figure — to be added")
placeholder("placeholder_mgi_chain.png", 1600, 700, "Coordinate-chain diagram — to be added")
placeholder("placeholder_ifwam_teaser.png", 1600, 700, "IF-WAM teaser — to be composed")
placeholder("placeholder_lccbwm_arch.png", 1600, 700, "LCCBWM architecture — to be added")
