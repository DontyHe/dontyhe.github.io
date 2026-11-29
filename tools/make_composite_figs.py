#!/usr/bin/env python3
"""Composite conference-style figures built from REAL project assets:
real episode frames + real curves/numbers + compact schematic blocks.
Generates assets/img/arch_*.png (overwrites schematic versions).
Run from repo root: python3 tools/make_composite_figs.py
"""
import os, subprocess, tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
IMG = os.path.join(ROOT, "assets", "img")
VID = os.path.join(ROOT, "assets", "videos")
TMP = tempfile.mkdtemp(prefix="frames_")
plt.rcParams["font.family"] = "DejaVu Sans"

INK="#0f172a"; MUT="#64748b"; ACC="#1d4ed8"; GRN="#059669"; RED="#dc2626"; VIO="#6d28d9"
PANEL="#f8fafc"; EDGE="#cbd5e1"

def grab(path, n=6, size=(200,150)):
    """Extract n evenly spaced frames from a video; return list of np arrays."""
    dur = float(subprocess.check_output(
        ["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",path]).decode().strip())
    out=[]
    for i in range(n):
        t = dur*(i+0.5)/n
        f = os.path.join(TMP, f"{os.path.basename(path)}_{i}.jpg")
        subprocess.run(["ffmpeg","-y","-loglevel","error","-ss",str(t),"-i",path,"-frames:v","1",f],check=True)
        im = Image.open(f).resize(size)
        out.append(np.asarray(im))
    return out, dur

def panel(ax, title):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values(): s.set_edgecolor(EDGE)
    ax.set_xticks([]); ax.set_yticks([])
    if title: ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK, pad=8, loc="left")

def strip(ax, frames, lw=0.8):
    for i, f in enumerate(frames):
        ax.imshow(f, extent=[i, i+1, 0, 1], aspect="auto")
    ax.set_xlim(0, len(frames)); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)

def mini_box(ax, x, y, w, h, text, fc, ec, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x,y), w, h, boxstyle="round,pad=0.012,rounding_size=0.10",
                 fc=fc, ec=ec, lw=1.4, transform=ax.transAxes, clip_on=False))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs, transform=ax.transAxes,
            fontweight="bold" if bold else "normal", color=INK, linespacing=1.3)

def arrow(ax, x1,y1,x2,y2, color=INK, lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle="-|>", mutation_scale=13,
                 color=color, lw=lw, linestyle=ls, transform=ax.transAxes, clip_on=False))

def save(fig, name):
    fig.savefig(os.path.join(IMG, name), bbox_inches="tight", facecolor="white", pad_inches=0.10, dpi=200)
    plt.close(fig); print("saved", name)

SUCC="/alldata/Binhe_data/workspace/every_timeout2/study3_dev_media/study2_octo-smal/03e29d27a602f8fc/video.mp4"
FAIL="/alldata/Binhe_data/workspace/every_timeout2/study3_dev_media/study2_octo-smal/79d476fb096267a2/video.mp4"

# ================================================================ 1. TIMEOUT
sf, sdur = grab(SUCC, 6)
ff, fdur = grab(FAIL, 6)
fig = plt.figure(figsize=(12.6, 4.9))
gs = fig.add_gridspec(2, 3, width_ratios=[2.6, 2.6, 1.35], height_ratios=[1,1], hspace=0.42, wspace=0.10,
                      left=0.015, right=0.985, top=0.88, bottom=0.10)

ax = fig.add_subplot(gs[0,0]); panel(ax, "SUCCESS episode — ends early  (real SimplerEnv rollout)")
strip(ax, sf); ax.set_xlabel(f"t = 0 … {sdur:.1f}s  (stops on success)", fontsize=8.5, color=GRN)
ax = fig.add_subplot(gs[1,0]); panel(ax, "FAILURE episode — always ends at horizon H")
strip(ax, ff); ax.set_xlabel(f"t = 0 … {fdur:.1f}s  (= H, timeout)", fontsize=8.5, color=RED)

ax = fig.add_subplot(gs[:,1]); panel(ax, "duration alone ⇒ label")
ax.set_xlim(0,1); ax.set_ylim(0,1)
for i,(c,lab) in enumerate([(GRN,"success"),(GRN,"success"),(RED,"failure")]):
    y = 0.78-i*0.18
    w = [0.45,0.68,1.0][i]
    ax.add_patch(FancyBboxPatch((0.03,y), w, 0.075, boxstyle="round,pad=0.002,rounding_size=0.02",
                 fc="#BBF7D0" if c==GRN else "#FECACA", ec="none"))
    ax.text(0.03+w+0.02, y+0.037, lab, fontsize=8.5, va="center", color=INK)
ax.plot([1.0,1.0],[0.18,0.92], ls="--", lw=1.2, color=INK)
ax.text(1.0, 0.94, "H", fontsize=9, ha="center", color=INK)
ax.text(0.5, 0.30, "frame-blind witness:\njudge scores + duration column only", fontsize=8.5,
        ha="center", color=VIO, fontweight="bold")
ax.text(0.5, 0.13, "reproduces AUROC · calibration · Brier · 138 ROC pts\n— bit-for-bit",
        fontsize=8.5, ha="center", color=RED)

ax = fig.add_subplot(gs[:,2]); panel(ax, "fix: fixed-horizon")
ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
stats = [("2 / 47", "grids certifiable", RED),
         ("1.000", "clock AUROC after masking", RED),
         ("+39.6%", "sim steps for equal-length H", INK),
         ("20 / 20", "predictions confirmed OOS", GRN)]
for i,(num,lab,c) in enumerate(stats):
    y = 0.86-i*0.235
    ax.text(0.5, y, num, fontsize=15, fontweight="bold", ha="center", color=c)
    ax.text(0.5, y-0.085, lab, fontsize=7.8, ha="center", color=MUT)
fig.suptitle("Every Failure Is a Timeout — evidence from real policy evaluations", fontsize=13,
             fontweight="bold", color=INK, x=0.015, ha="left", y=0.985)
save(fig, "arch_timeout.png")

# ================================================================ 2. LEJEPA
pf, _ = grab(os.path.join(VID,"lejepa_pickplace_demo.mp4"), 5)
loss = np.asarray(Image.open(os.path.join(IMG,"lejepa_loss.png")).convert("RGB"))
fig = plt.figure(figsize=(12.6, 4.7))
gs = fig.add_gridspec(2, 3, width_ratios=[2.4,1.5,1.5], hspace=0.46, wspace=0.16,
                      left=0.015, right=0.985, top=0.86, bottom=0.10)
ax = fig.add_subplot(gs[0,0]); panel(ax, "input: DROID / robosuite demonstrations (real frames)")
strip(ax, pf)
ax = fig.add_subplot(gs[1,0]); panel(ax, "closed-loop evaluation (LIBERO)")
mini_box(ax, 0.02, 0.16, 0.27, 0.62, "V-JEPA 2 ViT-L\n(frozen, L5/11/17/23)", "#DBEAFE", "#1E40AF")
mini_box(ax, 0.35, 0.16, 0.27, 0.62, "four-stream MMDiT\nrectified flow", "#FFEDD5", "#C2410C")
mini_box(ax, 0.68, 0.16, 0.29, 0.62, "imagination module\n+ SIGReg", "#EDE9FE", "#6D28D9")
arrow(ax, 0.295, 0.47, 0.345, 0.47); arrow(ax, 0.625, 0.47, 0.675, 0.47)
ax.axis("off")

ax = fig.add_subplot(gs[:,1]); panel(ax, "DROID pretraining (real curve)")
ax.imshow(loss); ax.axis("off")
ax.text(0.5, -0.04, "FM loss 0.119 → 0.084 · future cosine 0.997", transform=ax.transAxes,
        fontsize=8.3, ha="center", color=GRN)

ax = fig.add_subplot(gs[:,2]); panel(ax, "LIBERO-Spatial success")
names = ["ours\n(4-stream)", "concat\nbaseline", "OpenVLA-OFT\n(same stack)"]
vals = [24.3, 24.5, 92.8]
cols = [ACC, "#93c5fd", GRN]
bars = ax.bar(names, vals, color=cols, width=0.62)
for b,v in zip(bars, vals):
    ax.text(b.get_x()+b.get_width()/2, v+2, f"{v}%", ha="center", fontsize=9.5, fontweight="bold", color=INK)
ax.set_ylim(0, 108); ax.set_ylabel("success rate (%)", fontsize=8.5)
ax.tick_params(axis="x", labelsize=7.6); ax.tick_params(axis="y", labelsize=7.5)
ax.text(0.5, -0.30, "architecture ruled out (24.3 vs 24.5, n=600 paired)\nprobe: action flip ⇒ Δ predicted future < 0.4%",
        transform=ax.transAxes, fontsize=8, ha="center", color=RED)
fig.suptitle("LeWM × JEPA-DiT VLA — healthy pretraining, action-blind imagination",
             fontsize=13, fontweight="bold", color=INK, x=0.015, ha="left", y=0.985)
save(fig, "arch_lejepa.png")

# ================================================================ 3. LCCBWM
lf, _ = grab(os.path.join(VID,"lccbwm_rollout_1.mp4"), 5)
fig = plt.figure(figsize=(12.6, 4.7))
gs = fig.add_gridspec(2, 3, width_ratios=[2.4,1.15,1.55], hspace=0.46, wspace=0.18,
                      left=0.015, right=0.985, top=0.86, bottom=0.12)
ax = fig.add_subplot(gs[0,0]); panel(ax, "observation stream (real LIBERO rollout)")
strip(ax, lf)
ax = fig.add_subplot(gs[1,0]); panel(ax, "latent belief rollout")
mini_box(ax, 0.015, 0.2, 0.20, 0.58, "V-JEPA 2\nencoder\n(frozen)", "#DBEAFE", "#1E40AF", fs=8)
mini_box(ax, 0.26, 0.2, 0.24, 0.58, "contractive\ntransition\nLipschitz < 1", "#EDE9FE", "#6D28D9", fs=8)
for i,lab in enumerate(["$z_{t+1}$","$z_{t+2}$","…","$z_{t+H}$"]):
    x = 0.545 + i*0.115
    if lab=="…":
        ax.text(x+0.03, 0.49, "…", fontsize=11, ha="center", va="center", transform=ax.transAxes)
    else:
        mini_box(ax, x, 0.36, 0.085, 0.27, lab, "#EDE9FE", "#6D28D9", fs=7.5)
    if i>0: arrow(ax, x-0.03, 0.49, x+0.004, 0.49, lw=1.2)
arrow(ax, 0.22, 0.49, 0.255, 0.49)
arrow(ax, 0.505, 0.49, 0.542, 0.49)
ax.axis("off")

ax = fig.add_subplot(gs[:,1]); panel(ax, "rollout error, h=17–32 (real)")
names=["L0\n(no contr.)","L3\n(strongest)"]; vals=[0.801, 0.275]
bars = ax.bar(names, vals, color=["#93c5fd", ACC], width=0.55)
for b,v in zip(bars, vals):
    ax.text(b.get_x()+b.get_width()/2, v+0.02, f"{v}", ha="center", fontsize=10, fontweight="bold", color=INK)
ax.set_ylim(0, 0.95); ax.tick_params(labelsize=7.8)
ax.text(0.97, 0.30, "log-slope −36.8%\n(9 seeds, power ≥0.98)", transform=ax.transAxes,
        fontsize=8, ha="right", color=GRN)

ax = fig.add_subplot(gs[:,2]); panel(ax, "does fidelity transfer to control?")
ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
rows = [("candidate re-ranking", "73.9%", "vs 77.6% random", RED),
        ("value ordering", "reversed", "in decision subspace", RED),
        ("OOD degradation", "null", "across regimes", RED)]
for i,(k,v,s,c) in enumerate(rows):
    y = 0.80-i*0.27
    ax.text(0.04, y, k, fontsize=9.5, color=INK, fontweight="bold")
    ax.text(0.96, y, v, fontsize=11, color=c, ha="right", fontweight="bold")
    ax.text(0.04, y-0.093, s, fontsize=8.2, color=MUT)
fig.suptitle("LCCBWM — contraction buys fidelity, not decision utility",
             fontsize=13, fontweight="bold", color=INK, x=0.015, ha="left", y=0.985)
save(fig, "arch_lccbwm.png")

# ================================================================ 4. PWP3D
cf,_ = grab(os.path.join(VID,"pwp3d_clean.mp4"), 1, size=(300,225))
hf,_ = grab(os.path.join(VID,"pwp3d_hard.mp4"), 1, size=(300,225))
fig = plt.figure(figsize=(12.6, 4.9))
gs = fig.add_gridspec(2, 3, width_ratios=[1.15,1.15,1.9], hspace=0.5, wspace=0.16,
                      left=0.015, right=0.985, top=0.86, bottom=0.13)
ax = fig.add_subplot(gs[0,0]); panel(ax, "clean (same task & seed)")
ax.imshow(cf[0]); ax.axis("off")
ax = fig.add_subplot(gs[1,0]); panel(ax, "hard: geometry-corrupted")
ax.imshow(hf[0]); ax.axis("off")

ax = fig.add_subplot(gs[:,1]); panel(ax, "injection site effect (real)")
ax.bar(["expert-\nsite","backbone-\nsite"], [0, 13.7], color=["#cbd5e1", GRN], width=0.55)
ax.errorbar([1],[13.7], yerr=[[13.7-8.0],[19.3-13.7]], fmt="none", ecolor=INK, capsize=4, lw=1.4)
ax.text(1, 21.5, "+13.7 pt\nCI [+8.0, +19.3], p=4.2e-6", ha="center", fontsize=8.2, color=GRN, fontweight="bold")
ax.set_ylim(-1.5, 30); ax.set_ylabel("success gain (pt)", fontsize=8.5)
ax.tick_params(labelsize=7.8); ax.axhline(0, color=INK, lw=0.8)

ax = fig.add_subplot(gs[:,2]); panel(ax, "dose–response of depth corruption (real)")
x=[0,1,2]; a0=[18,13.5,2]; a2=[11.5,9.5,2.5]
ax.plot(x, a0, "o-", color=INK, lw=1.8, ms=5, label="base DP3 (A0)")
ax.plot(x, a2, "s--", color=RED, lw=1.8, ms=5, label="evidence-injected (A2)")
for xi,yi in zip(x,a0): ax.text(xi, yi+1.0, f"{yi}", fontsize=8, ha="center", color=INK)
for xi,yi in zip(x,a2): ax.text(xi, yi-2.2, f"{yi}", fontsize=8, ha="center", color=RED)
ax.set_xticks(x); ax.set_xticklabels(["dist","q75","high"], fontsize=8.5)
ax.set_ylabel("success rate (%)", fontsize=8.5); ax.tick_params(labelsize=7.8)
ax.set_ylim(-1, 23); ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.text(0.5, -0.24, "evidence arm never wins at any severity · STOP −10.5 pt · RGB 41.3% vs best PC 25.3% (hard)",
        transform=ax.transAxes, fontsize=8, ha="center", color=RED)
fig.suptitle("PWP-3D — point clouds as inference, not observation",
             fontsize=13, fontweight="bold", color=INK, x=0.015, ha="left", y=0.985)
save(fig, "arch_pwp3d.png")

# ================================================================ 5. VLAJEPA
vf, _ = grab(os.path.join(VID,"lejepa_lift_demo.mp4"), 4)
flow = np.asarray(Image.open(os.path.join(IMG,"vla_jepa_arch.png")).convert("RGB"))
fig = plt.figure(figsize=(12.6, 4.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.35,2.0,1.15], wspace=0.14,
                      left=0.015, right=0.985, top=0.82, bottom=0.16)
ax = fig.add_subplot(gs[0]); panel(ax, "robot observations (real frames)")
strip(ax, vf)
ax = fig.add_subplot(gs[1]); panel(ax, "module layout (repo figure)")
ax.imshow(flow); ax.axis("off")
ax = fig.add_subplot(gs[2]); panel(ax, "model family")
ax.barh(["Large","Base","Small"], [350,150,60], color=[ACC,"#60a5fa","#93c5fd"], height=0.55)
for i,v in enumerate([350,150,60]):
    ax.text(v+8, i, f"{v}M", va="center", fontsize=9, fontweight="bold", color=INK)
ax.set_xlim(0, 470); ax.tick_params(labelsize=8.5); ax.set_xlabel("parameters (M)", fontsize=8.5)
ax.text(0.5, -0.22, "flow-matching DiT · 16×14 action chunks · in-DiT imagination loop",
        transform=ax.transAxes, fontsize=8, ha="center", color=MUT)
fig.suptitle("VLA-JEPA — imagination-augmented denoising VLA (first-generation stack)",
             fontsize=13, fontweight="bold", color=INK, x=0.015, ha="left", y=0.97)
save(fig, "arch_vlajepa.png")

print("all composites done")
