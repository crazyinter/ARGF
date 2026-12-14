# -*- coding: utf-8 -*-
"""Generate publication-quality figures from the real experiment summaries.

Every number is read from the outputs/* JSON files; nothing is hard-coded.
Figures are saved as both 300-DPI PNG and vector PDF in figures/.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Arc, Polygon)
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from argf.paths import PATHS, PROJECT_ROOT

FIG = PROJECT_ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---- global scientific style ----
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#2c5f8a"
BLUE = "#5b8db8"
LIGHT = "#9bb8d4"
BRICK = "#c0504d"
AMBER = "#d98c26"
GREY = "#7f7f7f"


def load(rel):
    return json.loads((PATHS.outputs / rel).read_text(encoding="utf-8"))


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("saved", name)


def short(name):
    return name.split("_", 1)[0] + " " + name.split("_", 1)[1].replace("_", " ")


# ---- Fig 2: E1 internal comparison ----
def fig_e1():
    e1 = load("e1/e1_summary.json")["summary"]
    keys = list(e1.keys())
    labels = [short(k) for k in keys]
    vals = [e1[k]["macro_AUPR"] for k in keys]
    colors = [BRICK if k.startswith("B6") else NAVY for k in keys]

    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    x = np.arange(len(keys))
    bars = ax.bar(x, vals, color=colors, width=0.68, edgecolor="white", linewidth=0.6)
    ax.set_ylim(0.80, 0.95)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Macro AUPR")
    ax.set_title("Internal test performance across fusion strategies")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0012, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.5)
    ax.grid(axis="y", linewidth=0.5, alpha=0.35)
    save(fig, "Fig2_e1_internal")


# ---- Fig 3: E4a sensor subsetting ----
def fig_sensor():
    e4 = load("e4/e4_summary.json")["E4a_sensor_subset_drift"]
    keeps = [30, 20, 10, 5, 0]
    suffix = {30: "keep_30", 20: "keep_20", 10: "keep_10", 5: "keep_5", 0: "keep_0"}
    b6 = [e4["B6_argf"][suffix[k]] for k in keeps]
    b3 = [e4["B3_static_residual"][suffix[k]] for k in keeps]
    b2 = [e4["B2_late"][suffix[k]] for k in keeps]
    gate = [e4["B6_argf_rbp_gate_mean"][suffix[k]] for k in keeps]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(keeps, b6, "-o", color=BRICK, lw=1.6, ms=5, label="ARGF Macro AUPR")
    ax.plot(keeps, b3, "-s", color=NAVY, lw=1.3, ms=4.5, label="Static residual AUPR")
    ax.plot(keeps, b2, "-^", color=GREY, lw=1.2, ms=4.5, label="Late fusion AUPR")
    ax.set_xlabel("Number of available RBP sensors")
    ax.set_ylabel("Macro AUPR")
    ax.set_ylim(0.84, 0.94)
    ax.invert_xaxis()
    ax.grid(linewidth=0.5, alpha=0.35)

    ax2 = ax.twinx()
    ax2.plot(keeps, gate, "--D", color=AMBER, lw=1.3, ms=4.5,
             label="Mean RBP gate")
    ax2.set_ylabel("Mean RBP gate", color=AMBER)
    ax2.tick_params(axis="y", colors=AMBER)
    ax2.set_ylim(0, 0.8)
    ax2.spines["right"].set_visible(True)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", ncol=2)
    ax.set_title("Performance and gate value under RBP sensor subsetting")
    save(fig, "Fig3_sensor_subset")


# ---- Fig 4: E3 internal vs external ----
def fig_internal_external():
    e1 = load("e1/e1_summary.json")["summary"]
    e3 = load("e3/e3_summary.json")["external_results"]
    keys = list(e3.keys())
    labels = [short(k) for k in keys]
    internal = [e1[k]["macro_AUPR"] for k in keys]
    external = [e3[k]["macro_AUPR"] for k in keys]

    x = np.arange(len(keys))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.bar(x - w / 2, internal, w, label="Internal (RMBase)", color=NAVY, edgecolor="white")
    ax.bar(x + w / 2, external, w, label="External (NaRMBench)", color=AMBER, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Macro AUPR")
    ax.set_ylim(0.65, 0.96)
    ax.grid(axis="y", linewidth=0.5, alpha=0.35)
    ax.legend(loc="upper right")
    ax.set_title("Internal vs frozen external performance by strategy")
    save(fig, "Fig4_internal_external")


# ---- Fig 5: held-out genomic regions ----
def fig_regions():
    reg = load("e4_region/e4_region_summary.json")["per_region_heldout"]
    names = list(reg.keys())
    aupr = [reg[n]["macro_AUPR"] for n in names]
    gate = [reg[n]["rbp_gate_mean"] for n in names]

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    x = np.arange(len(names))
    bars = ax.bar(x, aupr, color=BLUE, width=0.62, edgecolor="white", label="Macro AUPR")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Macro AUPR")
    ax.set_ylim(0, 0.95)
    ax.grid(axis="y", linewidth=0.5, alpha=0.35)

    ax2 = ax.twinx()
    ax2.plot(x, gate, "-o", color=BRICK, lw=1.6, ms=5, label="Mean RBP gate")
    ax2.set_ylabel("Mean RBP gate", color=BRICK)
    ax2.tick_params(axis="y", colors=BRICK)
    ax2.set_ylim(0, 0.9)
    ax2.spines["right"].set_visible(True)

    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax.set_title("CDS-trained model on held-out genomic regions")
    save(fig, "Fig5_regions")


# ---- Fig 6: E6 per-class profile ----
def fig_perclass():
    e6 = load("e6/e6_summary.json")["argf_per_class_ovr"]
    names = [n for n in e6 if e6[n]["MCC"] is not None]
    aupr = [e6[n]["AUPR"] for n in names]
    auc = [e6[n]["AUC"] for n in names]
    mcc = [e6[n]["MCC"] for n in names]

    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.bar(x - w, auc, w, label="AUC", color=LIGHT, edgecolor="white")
    ax.bar(x, aupr, w, label="AUPR", color=NAVY, edgecolor="white")
    ax.bar(x + w, mcc, w, label="MCC", color=BRICK, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0.4, 1.05)
    ax.grid(axis="y", linewidth=0.5, alpha=0.35)
    ax.legend(loc="lower right", ncol=3)
    ax.set_title("Per-class one-vs-rest performance (m6Am omitted: no test positives)")
    save(fig, "Fig6_perclass")


# ---- Fig 7: E2c scale sensitivity ----
def fig_scale():
    e2c = load("e2c/e2c_summary.json")
    grid = [0.1, 0.25, 0.5, 1.0]
    s_struct = [e2c["structure_scale_sensitivity"][f"struct_scale_{g}"] for g in grid]
    s_rbp = [e2c["rbp_scale_sensitivity"][f"rbp_scale_{g}"] for g in grid]

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(grid, s_struct, "-o", color=NAVY, lw=1.6, ms=5,
            label="Structure scale (inference)")
    ax.plot(grid, s_rbp, "-s", color=BRICK, lw=1.6, ms=5,
            label="RBP scale (inference)")
    ax.set_xlabel("Fixed residual scale")
    ax.set_ylabel("Macro AUPR")
    ax.set_ylim(0.65, 0.95)
    ax.grid(linewidth=0.5, alpha=0.35)
    ax.legend(loc="lower left")
    ax.set_title("Sensitivity to fixed residual scales (weights unchanged)")
    save(fig, "Fig7_scale_sensitivity")


# ---- Fig 1: framework schematic ----
def fig_framework():
    from matplotlib.colors import LinearSegmentedColormap
    S = np.load(FIG / "fig1_real_sample.npz", allow_pickle=True)
    seq41, seq101, seq201 = (str(S[k]) for k in ("seq41", "seq101", "seq201"))
    dot_bracket, pair_list = str(S["dot_bracket"]), str(S["pair_list"])
    rbp_max, probs = S["rbp_max_signal"], S["softmax_probs"]

    # branch palette (muted)
    SEQ_D, SEQ_L = "#2e7d5b", "#b7ddc9"
    GRU = "#7c6aae"
    STR_D, STR_L = "#3a6ea5", "#bcd0ea"
    RBP_D, RBP_L = "#7b5ea7", "#d3c6ec"
    INK, GREY, EDGE = "#28303a", "#7e8896", "#c2cbd4"
    purp = LinearSegmentedColormap.from_list(
        "p", ["#ffffff", "#e2d7f2", "#a98fd6", "#7b5ea7"])

    fig, ax = plt.subplots(figsize=(13.2, 7.3))
    ax.set_xlim(0, 17.2)
    ax.set_ylim(0, 12.2)
    ax.axis("off")

    # ------------------------------------------------------------ helpers
    def rbox(x, y, w, h, fc, ec, lw=0.95, ls="solid", rad=0.09, z=2, alpha=1):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=%s" % rad,
            fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, alpha=alpha))

    def txt(x, y, s, fs=7.5, color=INK, bold=False, ha="left", va="center",
            italic=False, family=None, z=6):
        ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, zorder=z,
                fontweight="bold" if bold else "normal",
                fontstyle="italic" if italic else "normal",
                family=family if family else "Arial")

    def arr(x1, y1, x2, y2, color=GREY, lw=0.95, z=5, ms=10):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms,
            lw=lw, color=color, zorder=z, shrinkA=0, shrinkB=0))

    def lighten(hexcolor, t):
        h = hexcolor.lstrip("#")
        r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
        return "#%02x%02x%02x" % tuple(int(c + (255-c)*(1-t)) for c in (r, g, b))

    def stack(x, y, w, h, base, dark, n=4, d=0.06):
        for i in range(n):
            rbox(x+i*d, y+i*d, w, h, lighten(base, 0.5+0.45*i/(n-1)), dark,
                 lw=0.8, rad=0.06, z=3)

    def vbars(x, y, n, h, fill, ec):
        ch = h/n
        for i in range(n):
            rbox(x, y+i*ch, 0.3, ch*0.8, fill, ec, lw=0.6, rad=0.025, z=3)

    def sigmoid(x, y, w, h, color):
        xs = np.linspace(-4, 4, 70)
        ys = 1/(1+np.exp(-xs))
        X = x+(xs+4)/8*w
        Y = y+0.12*h+ys*0.76*h
        ax.plot([x, x+w], [y+0.12*h]*2, color=color, lw=0.5, alpha=0.4, zorder=3)
        ax.plot(X, Y, color=color, lw=1.3, zorder=4)

    def group(y0, y1, tag):
        rbox(0.35, y0, 11.75, y1-y0, "none", EDGE, lw=0.9,
             ls=(0,(3,2.5)), rad=0.12, z=1)
        rbox(0.5, y1-0.38, 0.55, 0.32, "#f2f5f8", INK, lw=0.9, rad=0.06, z=4)
        txt(0.775, y1-0.22, tag, fs=8, bold=True, ha="center")

    # row centers and common geometry
    yA, yB, yC = 9.7, 6.2, 2.7
    group(yA-1.32, yA+1.32, "A")
    group(yB-1.32, yB+1.32, "B")
    group(yC-1.32, yC+1.32, "C")
    rbox(12.35, 1.38, 4.55, 9.65, "none", EDGE, lw=0.9,
         ls=(0,(3,2.5)), rad=0.12, z=1)
    rbox(14.32, 10.62, 0.55, 0.32, "#f2f5f8", INK, lw=0.9, rad=0.06)
    txt(14.595, 10.78, "D", fs=8, bold=True, ha="center")

    # ==================================================== A: sequence
    sx = 0.95
    for i,(w,s) in enumerate(((41,seq41),(101,seq101),(201,seq201))):
        yy = yA+0.62-i*0.62
        if len(s)>41: s=s[:38]+"..."
        txt(sx-0.08,yy,"%dnt"%w,fs=6,color=GREY,ha="right")
        txt(sx,yy,s,fs=6,family="monospace",color=INK)
    txt(1.3,yA+1.08,"RNA sequence windows",fs=7.8,color=SEQ_D,bold=True)

    # one-hot from real first 8 bases
    bo="ACGU"; oh=np.zeros((4,8))
    for j,ch in enumerate(seq41[:8]): oh[bo.index(ch.replace("T","U")),j]=1
    ox,oy,ow,ohh=5.0,yA-0.6,1.15,1.2
    for r in range(4):
        for c in range(8):
            ax.add_patch(Rectangle((ox+c*ow/8,oy+(3-r)*ohh/4),ow/8,ohh/4,
                fc=SEQ_D if oh[r,c] else "#f3f6f4",ec="white",lw=0.35,zorder=3))
    for r in range(4):
        txt(ox-0.1,oy+(3-r)*ohh/4+ohh/8,bo[r],fs=5.8,ha="right",color=SEQ_D)
    txt(ox+ow/2,oy-0.24,"one-hot",fs=6.6,color=SEQ_D,bold=True,ha="center")

    # CNN stack, BiGRU
    stack(6.55,yA-0.55,0.9,1.1,"#4fa37c",SEQ_D)
    txt(7.04,yA-0.82,"CNN k=7,9,35",fs=6.4,color=SEQ_D,bold=True,ha="center")
    rbox(7.95,yA-0.55,1.05,1.1,lighten(GRU,0.32),GRU,lw=0.95,rad=0.08)
    arr(8.12,yA-0.55,8.12,yA-0.74,color=GRU,lw=0.9)
    arr(8.83,yA+0.55,8.83,yA+0.74,color=GRU,lw=0.9)
    txt(8.475,yA-0.82,"BiGRU",fs=6.6,color=GRU,bold=True,ha="center")

    # z0 anchor vector (no gate)
    vbars(11.55,yA-0.6,10,1.2,SEQ_L,SEQ_D)
    txt(11.7,yA-0.82,"z0",fs=7,color=SEQ_D,bold=True,ha="center")
    arr(9.0,yA,11.55,yA,color=GREY,lw=0.9)
    txt(10.27,yA+0.3,"anchor base, no gate",fs=6.3,color=SEQ_D,italic=True,ha="center")

    # ==================================================== B: structure
    pairs=[tuple(map(int,p.split("-"))) for p in pair_list.split(";")]
    L=len(dot_bracket); bx,bw=0.95,3.4; bl=yB-0.55
    ax.plot([bx,bx+bw],[bl,bl],color=GREY,lw=1,zorder=3)
    for a,b in pairs:
        ca=bx+a/(L-1)*bw; cb=bx+b/(L-1)*bw; r=(cb-ca)/2
        th=np.linspace(0,np.pi,36)
        ax.plot(ca+r*(1-np.cos(th)),bl+r*np.sin(th),color=STR_D,lw=0.95,zorder=3)
    txt(1.3,yB+1.08,"RNAfold pairing (arc view)",fs=7.8,color=STR_D,bold=True)

    # GAT block
    rbox(5.0,yB-0.6,3.25,1.2,lighten(STR_D,0.76),STR_D,lw=0.95,rad=0.08)
    nodes=[(5.4,yB-0.22),(5.4,yB+0.25),(6.1,yB-0.3),(6.1,yB+0.28),
           (6.8,yB-0.2),(6.8,yB+0.22),(7.7,yB),(7.45,yB+0.38)]
    for i in range(len(nodes)):
        for j in range(i+1,len(nodes)):
            ax.plot([nodes[i][0],nodes[j][0]],[nodes[i][1],nodes[j][1]],
                    color=STR_D,lw=0.45,alpha=0.5,zorder=3)
    for nx,ny in nodes:
        ax.add_patch(Circle((nx,ny),0.085,fc="white",ec=STR_D,lw=0.85,zorder=4))
    txt(6.625,yB-0.82,"GAT layers",fs=6.6,color=STR_D,bold=True,ha="center")

    # g1 gate
    rbox(8.75,yB-0.6,2.45,1.2,"#eef3f9",STR_D,lw=0.9,rad=0.08)
    sigmoid(8.95,yB-0.42,1.9,0.84,STR_D)
    txt(9.975,yB-0.82,"gate g1",fs=6.8,color=STR_D,bold=True,ha="center")

    # r1
    vbars(11.55,yB-0.6,10,1.2,STR_L,STR_D)
    txt(11.7,yB-0.82,"r1",fs=7,color=STR_D,bold=True,ha="center")
    arr(4.35,yB,5.0,yB); arr(8.25,yB,8.75,yB); arr(11.2,yB,11.55,yB)

    # ==================================================== C: RBP
    ax.imshow(rbp_max,extent=(0.95,4.35,yC-0.78,yC+0.78),origin="upper",
              aspect="auto",cmap=purp,vmin=0,vmax=rbp_max.max(),zorder=3)
    rbox(0.95,yC-0.78,3.4,1.56,"none",EDGE,lw=0.75,rad=0.05,z=4)
    txt(1.3,yC+1.08,"eCLIP RBP signal (30 proteins x 6 bins)",fs=7.8,color=RBP_D,bold=True)
    txt(0.85,yC-0.78,"RBP",fs=6,color=GREY,ha="right")

    # feature projection
    rbox(5.0,yC-0.6,3.25,1.2,lighten(RBP_D,0.8),RBP_D,lw=0.95,rad=0.08)
    colx=[5.4,6.35,7.35]
    coly=[[yC-0.3,yC,yC+0.3],[yC-0.35,yC,yC+0.35],[yC-0.25,yC+0.25]]
    for ci in range(2):
        for ya in coly[ci]:
            for yb in coly[ci+1]:
                ax.plot([colx[ci],colx[ci+1]],[ya,yb],color=RBP_D,lw=0.45,alpha=0.5,zorder=3)
    for cx,ys in zip(colx,coly):
        for yy in ys:
            ax.add_patch(Circle((cx,yy),0.07,fc="white",ec=RBP_D,lw=0.85,zorder=4))
    txt(6.625,yC-0.82,"feature projection",fs=6.6,color=RBP_D,bold=True,ha="center")

    # g2, x, a2
    rbox(8.75,yC-0.6,1.05,1.2,"#f2eef8",RBP_D,lw=0.9,rad=0.08)
    sigmoid(8.9,yC-0.42,0.75,0.84,RBP_D)
    txt(9.275,yC-0.82,"gate g2",fs=6.4,color=RBP_D,bold=True,ha="center")
    txt(10.05,yC,"x",fs=11,bold=True,color=GREY,ha="center")
    rbox(10.3,yC-0.6,0.95,1.2,"#f7f2ec","#9c7a4f",lw=0.9,ls=(0,(4,2.5)),rad=0.08)
    gx=10.42
    for r in range(2):
        for c in range(3):
            on=(r,c) in {(0,0),(0,2),(1,1)}
            ax.add_patch(Rectangle((gx+c*0.24,yC-0.28+r*0.3),0.2,0.24,
                fc="#cdb89a" if on else "white",ec="#9c7a4f",lw=0.65,zorder=4))
    txt(10.775,yC-0.82,"a2 availability",fs=6.2,color="#9c7a4f",bold=True,ha="center")

    # r2
    vbars(11.55,yC-0.6,10,1.2,RBP_L,RBP_D)
    txt(11.7,yC-0.82,"r2",fs=7,color=RBP_D,bold=True,ha="center")
    arr(4.35,yC,5.0,yC); arr(8.25,yC,8.75,yC); arr(11.25,yC,11.55,yC)

    # ==================================================== D: fusion
    arr(11.85,yA,12.75,7.6,color=SEQ_D,lw=1.05)
    arr(11.85,yB,12.75,6.3,color=STR_D,lw=1.05)
    arr(11.85,yC,12.75,5.0,color=RBP_D,lw=1.05)

    rbox(12.75,4.2,1.7,4.2,"#f4f7fb",INK,lw=0.95,rad=0.1)
    txt(13.6,7.95,"Adaptive",fs=7.4,bold=True,ha="center")
    txt(13.6,7.55,"residual fusion",fs=7.4,bold=True,ha="center")
    ax.add_patch(Circle((13.6,6.5),0.4,fc="white",ec=INK,lw=1,zorder=4))
    ax.plot([13.4,13.8],[6.5,6.5],color=INK,lw=1.2,zorder=5)
    ax.plot([13.6,13.6],[6.3,6.7],color=INK,lw=1.2,zorder=5)
    txt(13.6,5.45,"z = z0 + s1 g1 r1\n+ s2 g2 a2 r2",fs=6.3,ha="center")
    txt(13.6,4.75,"s1=0.5, s2=0.1",fs=6.1,ha="center",color=GREY)

    arr(14.45,6.5,14.85,6.5,color=INK,lw=0.95)
    txt(14.65,6.9,"softmax",fs=6.6,bold=True,ha="center",color=INK)

    classes=["Am","Cm","Gm","Um","m1A","m5C","m5U","m6A","m6Am","m7G","Y","AtoI"]
    ccols=["#e8b04b","#7fb069","#5b8db8","#c98bb9","#e07a5f","#6fbfb8",
           "#b08968","#d95d5d","#9b8cc9","#8aa3c7","#7fc8a9","#c77dbb"]
    top,rh=6.3,0.44
    for i,name in enumerate(classes):
        yy=top-i*rh
        ax.add_patch(Rectangle((14.85,yy-0.12),0.25,0.25,fc=ccols[i],ec="white",lw=0.4,zorder=4))
        txt(15.2,yy,name,fs=6.3)
        bw=max(probs[i],1e-3)*0.62
        ax.add_patch(Rectangle((15.65,yy-0.085),bw,0.17,fc=ccols[i],ec="none",alpha=0.85,zorder=4))

    txt(8.6,11.75,"ARGF: anchor base with availability-gated reliability fusion",
        fs=12.5,bold=True,ha="center",color=INK)

    save(fig, "Fig1_framework")


if __name__ == "__main__":
    fig_framework()
    fig_e1()
    fig_sensor()
    fig_internal_external()
    fig_regions()
    fig_perclass()
    fig_scale()
    print("ALL FIGURES DONE")
