#!/usr/bin/env python3
"""Figures for paper/main.tex, in APS (Phys. Rev.) style, from the numbers in PLAN.md section 4 and DECISIONS.md.

  fig1_method    Methodology: ParT_kin, the three read-out points and the three probes with their nulls.
  fig2_irc       IRC response (WP3d, runs/irc/quantities.csv): (a) collinear splits, (b) soft emission.

The paper reports the SAE, concept-erasure and group-ablation results as tables. fig2()-fig4() and the
irc_match panel are kept because the group-meeting slides draw their panels from them (panel_png).
Conventions (APS): drawn at final size (3.4 in single column, 7.0 in double column); text typeset by LaTeX in
Computer Modern at 6-8 pt; no titles inside figures (captions describe them); panel labels (a), (b), (c);
ticks inside on all four sides; colour-blind-safe colours, with marker shapes that also work in grey scale.
Needs a TeX installation with cm-super (and dvipng for the PNG previews and slide panels).
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.transforms  # noqa: F401  (mpl.transforms)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SINGLE, DOUBLE = 3.4, 7.0

mpl.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.size": 8,
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 0.9, "lines.markersize": 4,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "legend.frameon": False, "legend.handlelength": 1.4, "legend.borderaxespad": 0.3,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

# Okabe-Ito colours, one meaning each across all figures
TRAINED, SHUF, RAND = "#0072B2", "#E69F00", "#6E6E6E"
SAFE, SUDAKOV, UNSAFE, ALL, CTRL = "#0072B2", "#56B4E9", "#D55E00", "#000000", "#CC79A7"
SAE_C, GRP_C, LEACE_C = "#0072B2", "#D55E00", "#009E73"


TALK = False  # set by panel_png(..., talk=True): plain-language labels for the group-meeting slides


def T(paper, talk):
    """Label for the paper, or its plain-language version for talk panels."""
    return talk if TALK else paper


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)


def label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=8)


# =====================================================================================
# Fig. 1: methodology
# =====================================================================================
def p_method(fig, ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.35); ax.axis("off")

    def box(x, y, w, h, fc="white", ec="black", lw=0.6, r=0.06):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))

    def arrow(x0, y0, x1, y1, color="black", ls="-", lw=0.7):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=color, lw=lw, ls=ls,
                                     shrinkA=0, shrinkB=0))

    # input jet
    box(0.05, 3.05, 1.35, 1.0)
    rng = np.random.default_rng(3)
    for _ in range(24):
        a, r = rng.normal(0, 0.22), rng.uniform(0.15, 0.75)
        ax.plot([0.3, 0.3 + r * np.cos(a)], [3.63, 3.63 + r * np.sin(a) * 0.4], color="#999999", lw=0.3)
        ax.plot(0.3 + r * np.cos(a), 3.63 + r * np.sin(a) * 0.4, "o", ms=1.3, color=RAND)
    ax.text(0.72, 3.93, r"JetClass jet", ha="center", va="center", fontsize=7.5)
    ax.text(0.72, 3.36, r"constituents", ha="center", va="center", fontsize=6)
    ax.text(0.72, 3.18, r"$(p_T,\eta,\phi,E)$", ha="center", va="center", fontsize=6)
    arrow(1.42, 3.55, 1.72, 3.55)

    # ParT_kin
    box(1.75, 2.86, 6.55, 1.29, fc="#F4F4F4", ec="#999999")
    ax.text(5.02, 4.03, T(r"\texttt{ParT\_kin} (pretrained, frozen)", r"Particle Transformer (pretrained, frozen)"), ha="center", va="center", fontsize=7.5)
    box(1.95, 3.2, 0.42, 0.6); ax.text(2.16, 3.5, T(r"emb.", r"input"), ha="center", va="center", fontsize=6)
    xs = []
    for b in range(8):
        xb = 2.55 + b * 0.43
        box(xb, 3.2, 0.33, 0.6, fc="#DCE9F5")
        ax.text(xb + 0.165, 3.5, str(b), ha="center", va="center", fontsize=6)
        xs.append(xb + 0.165)
    ax.text(2.55 + 3.5 * 0.43 + 0.165, 3.12, T(r"particle attention $\times 8$ (pairwise $\Delta, k_T, z, m^2_{ij}$)", r"8 particle-attention layers"),
            ha="center", va="top", fontsize=6)
    xc = []
    for c in range(2):
        xb = 6.1 + c * 0.43
        box(xb, 3.2, 0.33, 0.6, fc="#E3F2E8")
        xc.append(xb + 0.165)
    ax.text(6.47, 3.12, T(r"class attn.\ $\times 2$", r"class attn.\ $\times 2$"), ha="center", va="top", fontsize=6)
    box(7.02, 3.2, 0.66, 0.6); ax.text(7.35, 3.5, T(r"LN+lin.", r"output"), ha="center", va="center", fontsize=5.8)
    arrow(8.3, 3.55, 8.6, 3.55)
    box(8.62, 3.05, 1.33, 1.0)
    for i, h in enumerate([0.05, 0.04, 0.08, 0.06, 0.55, 0.07, 0.04, 0.05, 0.03, 0.08]):
        ax.add_patch(Rectangle((8.78 + i * 0.105, 3.25), 0.07, h * 0.9, color=TRAINED if i == 4 else "#BBBBBB", lw=0))
    ax.text(9.28, 3.93, r"10 class scores", ha="center", va="center", fontsize=7.5)

    # read-out points
    hooks = [xs[3] + 0.215, xs[7] + 0.215, xc[1] + 0.215]
    for xh in hooks:
        ax.plot([xh, xh], [3.2, 3.8], color="black", lw=0.8, ls=(0, (2, 1.2)))
        ax.plot(xh, 3.84, "v", color="black", ms=3.5)
    for xh, name, sub in zip(hooks, T((r"\texttt{blocks.3}", r"\texttt{blocks.7}", r"\texttt{cls\_blocks.1}"),
                                      (r"\textbf{layer 3}", r"\textbf{layer 7}", r"\textbf{jet vector}")),
                             (r"per particle", r"per particle", r"per jet")):
        ax.text(xh, 2.76, name, ha="center", va="top", fontsize=6.3)
        ax.text(xh, 2.60, sub, ha="center", va="top", fontsize=5.5, color="#555555")
    ax.text(hooks[2] + 0.42, 2.60, T(r"(all 128-dim)", r"(128 numbers each)"), ha="left", va="top", fontsize=5.5, color="#555555")

    # which method reads which hook: coloured chips under each read-out point instead of crossing arrows
    def chip(xc, yc, col, hollow=False):
        w = 0.15
        ax.add_patch(FancyBboxPatch((xc - w / 2, yc - w / 2), w, w, boxstyle="round,pad=0,rounding_size=0.025",
                                    fc="white" if hollow else col, ec=col, lw=0.8, ls=(0, (1.5, 1)) if hollow else "-"))
    yc = 2.33
    chip(hooks[0], yc, SAE_C)
    for dx, col, hol in ((-0.2, SAE_C, False), (0.0, GRP_C, False), (0.2, LEACE_C, True)):
        chip(hooks[1] + dx, yc, col, hol)
    chip(hooks[2], yc, LEACE_C)
    ax.text(hooks[0] - 0.22, yc, T(r"read out by:", r"used by:"), ha="right", va="center", fontsize=5.8, color="#555555")

    # methods
    probes = T([
        (0.05, SAE_C, r"\textbf{Top-$k$ SAE dictionaries}",
         r"at \texttt{blocks.3}, \texttt{blocks.7}",
         [r"$L\in\{1024,4096\}$, $k\in\{8,16,32\}$, 3 seeds",
          r"per latent: (a) causal ablation,",
          r"(b) physics alignment, (c) seed replication",
          r"nulls: untrained \texttt{ParT}; shuffled activations",
          r"Benjamini--Hochberg FDR control"]),
        (3.4, GRP_C, r"\textbf{SAE group ablation}",
         r"at \texttt{blocks.7}",
         [r"latents grouped by best observable",
          r"remove group, resume forward pass",
          r"null: 999 energy-matched random groups",
          r"controls: jet $\eta$, $\phi$ groups;",
          r"energy ratio 0.8--1.25; 3 SAE seeds"]),
        (6.75, LEACE_C, r"\textbf{LEACE concept erasure}",
         r"at \texttt{cls\_blocks.1} (\texttt{blocks.7}: failed check)",
         [r"EFPs, $m_J$, $m_{\rm SD}$, $w$, $\tau_{21}$, $\tau_{32}$, $n_{\rm const}$, $p_TD$",
          r"erase concept, resume forward pass",
          r"null: 999 rank-matched random erasers",
          r"controls: jet $\eta$, $\phi$; true class",
          r"completeness probe, BH over concepts"]),
    ], [
        (0.05, SAE_C, r"\textbf{Sparse autoencoders}",
         r"at layers 3 and 7",
         [r"split each particle's 128 numbers into features",
          r"test each feature: does it change the output,",
          r"track physics, reappear with a new seed?",
          r"compare with fake features (untrained, shuffled)",
          r"correct for testing $\sim$12,000 features at once"]),
        (3.4, GRP_C, r"\textbf{Removing feature groups}",
         r"at layer 7",
         [r"group features by the observable they track",
          r"remove a group, let the tagger finish",
          r"measure the accuracy loss",
          r"compare with 999 random groups of equal size",
          r"sanity check: groups tracking jet $\eta$, $\phi$"]),
        (6.75, LEACE_C, r"\textbf{Concept erasure}",
         r"at the jet vector (layer 7: failed check)",
         [r"EFPs, $m_J$, $m_{\rm SD}$, $w$, $\tau_{21}$, $\tau_{32}$, $n_{\rm const}$, $p_TD$",
          r"erase one observable, let the tagger finish",
          r"measure the accuracy loss",
          r"compare with 999 random erasures of equal size",
          r"sanity checks: jet $\eta$, $\phi$; true class"]),
    ])
    for x0, col, title, where, lines in probes:
        box(x0, 0.05, 3.2, 2.05, ec=col, lw=1.0)
        chip(x0 + 0.2, 1.9, col)
        ax.text(x0 + 0.36, 1.9, title, ha="left", va="center", fontsize=7.2, color=col)
        ax.text(x0 + 0.12, 1.64, where, ha="left", va="center", fontsize=5.8, color=col)
        for i, l in enumerate(lines):
            ax.text(x0 + 0.12, 1.36 - i * 0.28, l, ha="left", va="center", fontsize=6.2)


def fig1():
    fig = plt.figure(figsize=(DOUBLE, 3.15))
    ax = fig.add_axes([0, 0, 1, 1])
    p_method(fig, ax)
    # print size: every label at least 7 pt (APS legibility), the hierarchy of sizes kept
    for t in fig.findobj(mpl.text.Text):
        if t.get_text():
            t.set_fontsize(max(t.get_fontsize() * 1.15, 7.0))
    save(fig, "fig1_method")


# =====================================================================================
# Fig. 2: SAE results
# =====================================================================================
POP = [  # pass fractions (%) of eligible seed-0 latents, nominal p <= 0.05 (PLAN.md section 4, population)
    ("causal (a)", r"\texttt{blocks.7}", 7.5, 0.37, 0.27),
    ("causal (a)", r"\texttt{blocks.3}", 8.3, 1.1, 0.08),
    ("alignment (b)", r"\texttt{blocks.7}", 14.8, 4.1, 0.05),
    ("alignment (b)", r"\texttt{blocks.3}", 4.8, 2.4, 0.0),
    ("replication (c)", r"\texttt{blocks.7}", 4.5, 3.8, 3.0),
    ("replication (c)", r"\texttt{blocks.3}", 6.0, 21.9, 3.6),
]


def p_pass(fig, ax):
    y = np.array([5.75, 5.05, 3.55, 2.85, 1.35, 0.65])
    xmin = 0.03
    for yi, (test, hook, k, s, r) in zip(y, POP):
        ax.plot([min(k, s, max(r, xmin)), max(k, s, r)], [yi, yi], color="#CCCCCC", lw=0.6, zorder=0)
        d = 0.17  # vertical dodge: trained on the row, shuffled above, untrained below
        ax.plot(k, yi, "o", color=TRAINED, ms=4.5, zorder=3)
        ax.plot(s, yi + d, "^", mfc="white", mec=SHUF, mew=0.9, ms=4.2, zorder=3)
        if r > 0:
            ax.plot(r, yi - d, "s", mfc="white", mec=RAND, mew=0.9, ms=3.8, zorder=3)
        else:
            ax.annotate("", xy=(xmin * 1.02, yi - d), xytext=(xmin * 2.2, yi - d),
                        arrowprops=dict(arrowstyle="-|>", color=RAND, lw=0.7, mutation_scale=6))
            ax.text(xmin * 2.4, yi - d + 0.02, r"0", fontsize=6, color=RAND, va="center")
    ax.set_xscale("log"); ax.set_xlim(xmin, 40)
    ax.set_yticks(y); ax.set_yticklabels([T(h, h.replace(r"\texttt{blocks.", "layer ").rstrip("}")) for _, h, *_ in POP], fontsize=6.5)
    for yc, t in zip((6.28, 4.08, 1.88), T(("causal", "physics alignment", "seed replication"),
                                          ("changes the output", "tracks physics", "reappears with a new seed"))):
        ax.text(0.035, yc, t, ha="left", va="center", fontsize=6.8, style="italic")
    ax.set_ylim(0.2, 6.65)
    ax.axhline(2.25, color="#999999", lw=0.4); ax.axhline(4.45, color="#999999", lw=0.4)
    ax.tick_params(axis="y", which="both", length=0, right=False)
    ax.set_xlabel(T(r"latents passing, nominal $p\le 0.05$ (\%)", r"features passing (\%)"))
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=TRAINED, ms=4.5, label=T("trained", "trained ParT")),
                       Line2D([], [], marker="^", ls="", mfc="white", mec=SHUF, ms=4.5, label="shuffled"),
                       Line2D([], [], marker="s", ls="", mfc="white", mec=RAND, ms=4, label=T("untrained", "untrained ParT"))],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, columnspacing=1.0, handletextpad=0.35, fontsize=6.3,
              borderaxespad=0.15)


def p_cutflow(fig, ax):
    # blocks.7, 4,999 draws (DECISIONS.md 2026-10-30): 12,211 eligible; 917 pass (a); 259 pass (a) and (b);
    # 37 also have a seed partner at |cos|>0.9 (222 of 259 removed by (c)); 16 with the configuration gate;
    # 0 after Benjamini-Hochberg. Shuffled-control rate for (a): 0.37% of 12,211 = 45.
    stages = T(["eligible", "(a)", r"(a)$\wedge$(b)", r"(a)$\wedge$(b)$\wedge$(c)", r"+\,gate", "FDR"],
               ["all features", "change output", "+ track physics", "+ reappear", "+ size check", "after correction"])
    n = [12211, 917, 259, 37, 16, 0]
    x = np.arange(len(stages))
    ax.step(x[:-1], n[:-1], where="mid", color=TRAINED, lw=0.9)
    ax.plot(x[:-1], n[:-1], "o", color=TRAINED, ms=4)
    for xi, ni in zip(x[:-1], n[:-1]):
        ax.text(xi + 0.12, ni * 1.35, f"{ni:,}", ha="left", va="bottom", fontsize=6.3)
    ax.annotate("", xy=(x[-1], 0.7), xytext=(x[-1], 2.6),
                arrowprops=dict(arrowstyle="-|>", color="#B91C1C", lw=0.9, mutation_scale=7))
    ax.text(x[-1], 3.0, r"\textbf{0}", ha="center", va="bottom", color="#B91C1C", fontsize=7.5)
    ax.plot(1, 45, "^", mfc="white", mec=SHUF, mew=0.9, ms=4.5)
    ax.text(1, 30, T("shuffled\nrate", "fake\nrate"), fontsize=5.6, color=SHUF, ha="center", va="top", linespacing=0.9)
    ax.set_yscale("log"); ax.set_ylim(0.6, 1e5)
    ax.set_xticks(x); ax.set_xticklabels(stages, rotation=35, ha="right", fontsize=6.3)
    ax.tick_params(axis="x", which="both", top=False)
    ax.set_xlim(-0.5, len(stages) - 0.5)
    ax.set_ylabel(T(r"latents remaining (\texttt{blocks.7})", r"features remaining (layer 7)"))


def p_replication(fig, ax):
    cfg = [(1024, 8), (1024, 16), (1024, 32), (4096, 8), (4096, 16), (4096, 32)]
    r200 = [8.7, 6.3, 5.6, 2.9, 1.5, 1.1]   # config-level replication, 2x10^5 training jets (PLAN.md 1M follow-up)
    r1m = [9.9, 7.7, 5.2, 3.1, 1.6, 1.6]    # same at 10^6 jets, matched optimiser steps
    gate = [True, False, False, False, True, True]
    xs = np.log10([2e5, 1e6])
    for (L, k), a, b, g in zip(cfg, r200, r1m, gate):
        dx = {(4096, 16): -0.05, (4096, 32): 0.05}.get((L, k), 0)
        ax.plot(xs + dx, [a, b], "-" if g else "--", color=TRAINED if g else RAND, lw=0.9 if g else 0.7,
                marker="o" if L == 1024 else "s", ms=3.3, mfc=TRAINED if g else "white", mec=TRAINED if g else RAND)
        dy = {(4096, 16): 0.35, (4096, 32): -0.35}.get((L, k), 0)
        ax.text(xs[1] + 0.11, b + dy, f"{L}/{k}", va="center", fontsize=5.8, color=TRAINED if g else RAND)
    ax.set_xticks(xs); ax.set_xticklabels([r"$2\times10^5$", r"$10^6$"])
    ax.set_xlim(xs[0] - 0.15, xs[1] + 0.7); ax.set_ylim(0, 11)
    ax.set_xlabel("training jets"); ax.set_ylabel(T(r"seed replication (\%)", r"features reappearing with a new seed (\%)"))
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)


def fig2():
    fig = plt.figure(figsize=(DOUBLE, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.72], wspace=0.42, left=0.11, right=0.99, bottom=0.27, top=0.86)
    for (fn, sl, lab) in ((p_pass, gs[0], "(a)"), (p_cutflow, gs[1], "(b)"), (p_replication, gs[2], "(c)")):
        ax = fig.add_subplot(sl); fn(fig, ax); label(ax, lab, x=-0.06 if lab == "(a)" else -0.2, y=1.03)
    save(fig, "fig2_sae")


# =====================================================================================
# Fig. 3: concept erasure at cls_blocks.1 (WP3b, PLAN.md section 4)
# =====================================================================================
CONCEPTS = [  # label, class, loss, null mean, claimed (None = control)
    ("all known", "all", 0.333, 0.047, True),
    (r"EFPs ($d\le5$)", "safe", 0.252, 0.028, True),
    (r"$m_J$", "safe", 0.268, 0.053, False),
    (r"$m_{\rm SD}$", "safe", 0.243, 0.053, False),
    (r"$w$", "safe", 0.213, 0.053, False),
    (r"$\tau_{21}$", "sudakov", 0.170, 0.054, True),
    (r"$\tau_{32}$", "sudakov", 0.123, 0.054, True),
    (r"$n_{\rm const}$", "unsafe", 0.144, 0.053, True),
    (r"$p_TD$", "unsafe", 0.123, 0.054, False),
    (r"jet $\phi$", "ctrl", 0.063, 0.053, None),
    (r"jet $\eta$", "ctrl", 0.041, 0.053, None),
]
CCOL = {"all": ALL, "safe": SAFE, "sudakov": SUDAKOV, "unsafe": UNSAFE, "ctrl": CTRL}


def p_concepts(fig, ax):
    y = np.arange(len(CONCEPTS))[::-1].astype(float)
    y[-2:] -= 0.5
    for yi, (lab, cls, loss, nul, claimed) in zip(y, CONCEPTS):
        col = CCOL[cls]
        ax.plot([nul, loss], [yi, yi], color=col, lw=0.8, alpha=0.6)
        ax.plot(nul, yi, "|", color="#555555", ms=5, mew=0.9)
        ax.plot(loss, yi, "D" if cls == "ctrl" else "o", ms=3.8, mew=0.9, mec=col,
                mfc=col if (claimed or claimed is None) else "white", zorder=3)
    ax.axhline(y[-3] - 0.75, color="#999999", lw=0.4)
    ax.set_yticks(y); ax.set_yticklabels([T(c[0], c[0].replace(r" ($d\le5$)", "")) for c in CONCEPTS], fontsize=6.8)
    ax.tick_params(axis="y", which="both", length=0, right=False)
    ax.set_xlim(0, 0.5); ax.set_ylim(y[-1] - 0.7, y[0] + 0.7)
    ax.set_xlabel(T(r"accuracy loss $\Delta\mathrm{Acc}$", r"accuracy loss when erased"))
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="black", ms=3.8, label=T("claimed", "relied on")),
                       Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=3.8, label=T("incomplete erasure", "erasure incomplete")),
                       Line2D([], [], marker="|", ls="", color="#555555", ms=5, label=T("null mean (999)", "random erasure (mean)")),
                       Patch(color=SAFE, label="IRC safe"), Patch(color=SUDAKOV, label="Sudakov safe"),
                       Patch(color=UNSAFE, label="IRC unsafe")],
              loc="upper right", bbox_to_anchor=(1.0, 0.57), fontsize=5.8, handlelength=1.0, labelspacing=0.25,
              borderpad=0.2, borderaxespad=0.5)


def p_accuracy(fig, ax):
    # held-out accuracy after erasure at cls_blocks.1: none 0.7461; matched random subspace (rank 17) 0.6993 on
    # average; all known observables (rank 17) 0.4128; true class (rank 9) 0.0937; chance 0.1.
    labels = T(["none", "random", "all\nknown", "true\nclass"], ["nothing\nerased", "random\nerasure", "all known\nobservables", "class label\n(check)"])
    vals = [0.746, 0.699, 0.413, 0.094]
    cols = ["#BBBBBB", "#DDDDDD", ALL, "#888888"]
    x = np.arange(4)
    ax.bar(x, vals, color=cols, width=0.62, edgecolor="black", lw=0.5)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.2)
    ax.axhline(0.1, color="black", lw=0.6, ls=(0, (3, 2)))
    ax.text(1.02, 0.1, "chance", fontsize=5.8, ha="left", va="center",
            transform=mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData))
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.2)
    ax.tick_params(axis="x", which="both", length=0, top=False)
    ax.set_ylim(0, 0.85); ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel(T("held-out accuracy after erasure", "accuracy after erasure"))


def p_classes(fig, ax):
    # per-class recall loss when erasing all known observables at cls_blocks.1 (exploratory, uncorrected)
    cls = [(r"$t\to bqq'$", 0.831, True), (r"$H\to\ell\nu qq'$", 0.579, True), (r"$H\to 4q$", 0.563, True),
           (r"$t\to b\ell\nu$", 0.503, True), ("QCD", 0.458, True), (r"$H\to gg$", 0.365, True),
           (r"$W\to qq'$", 0.068, False), (r"$H\to b\bar b$", 0.033, False), (r"$Z\to q\bar q$", 0.011, False),
           (r"$H\to c\bar c$", -0.078, False)]
    y = np.arange(len(cls))[::-1]
    for yi, (lab, v, sig) in zip(y, cls):
        ax.barh(yi, v, height=0.62, color=ALL if sig else "white", edgecolor="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_yticks(y); ax.set_yticklabels([c[0] for c in cls], fontsize=6.3)
    ax.tick_params(axis="y", which="both", length=0, right=False)
    ax.set_xlim(-0.15, 0.9)
    ax.set_xticks([0, 0.4, 0.8])
    ax.set_xlabel(r"recall loss (all known erased)")
    ax.legend(handles=[Patch(fc=ALL, ec="black", lw=0.5, label=r"$p=0.001$"),
                       Patch(fc="white", ec="black", lw=0.5, label=r"$p\ge0.19$")],
              loc="lower right", fontsize=5.8, handlelength=1.0)


def fig3():
    fig = plt.figure(figsize=(DOUBLE, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.85, 0.95], wspace=0.62, left=0.09, right=0.99, bottom=0.2, top=0.95)
    for (fn, sl, lab) in ((p_concepts, gs[0], "(a)"), (p_accuracy, gs[1], "(b)"), (p_classes, gs[2], "(c)")):
        ax = fig.add_subplot(sl); fn(fig, ax); label(ax, lab, x=-0.02, y=1.0)
    save(fig, "fig3_erasure")


# =====================================================================================
# Fig. 4: group ablation at blocks.7 (WP3c tables, Appendix B)
# =====================================================================================
GROUPS = {  # observable: [(loss, null mean, energy ratio, status)] for L1024 k8, L4096 k16, L4096 k32
    # status: C claimed, M rejected by BH but energy-mismatched, N not rejected
    r"$m_J$":            [(0.0808, 0.0131, 1.02, "C"), (0.0466, 0.0081, 0.97, "C"), (0.0644, 0.0135, 0.83, "C")],
    r"$m_{\rm SD}$":     [(0.0078, 0.0013, 1.00, "C"), (0.0004, 0.0004, 1.00, "N"), (0.0011, 0.0009, 1.09, "N")],
    r"$w$":              [(0.0262, 0.0024, 0.92, "C"), (0.0000, 0.0014, 0.93, "N"), (-0.0002, 0.0000, 1.00, "N")],
    r"$\tau_1$":         [(0.0006, 0.0013, 1.00, "N"), (0.0362, 0.0030, 2.01, "M"), (0.0109, 0.0036, 0.86, "N")],
    r"$\tau_2$":         [(0.0079, 0.0034, 1.01, "C"), (0.0036, 0.0004, 1.00, "C"), (0.0096, 0.0010, 0.98, "C")],
    r"$\tau_3$":         [(0.0088, 0.0016, 1.03, "C"), (0.0036, 0.0015, 1.09, "N"), (0.0030, 0.0021, 1.08, "N")],
    r"$\tau_4$":         [(0.0034, 0.0081, 1.84, "N"), (0.0021, 0.0092, 1.09, "N"), (0.0077, 0.0147, 1.13, "N")],
    r"$\tau_{21}$":      [(0.0036, 0.0011, 1.03, "C"), (0.0011, 0.0005, 1.02, "N"), (0.0017, 0.0022, 0.96, "N")],
    r"$p_TD$":           [(0.0090, 0.0033, 1.01, "N"), (0.0261, 0.0023, 0.96, "C"), (0.0595, 0.0039, 1.01, "C")],
    r"$n_{\rm const}$":  [(0.0062, 0.0201, 2.62, "N"), (0.0028, 0.0300, 1.17, "N"), (0.0139, 0.0881, 2.06, "N")],
    r"muon ID":          [None, (0.0011, 0.0005, 0.91, "N"), (0.0008, 0.0008, 1.00, "N")],
    r"jet $\phi$":       [(0.0003, 0.0002, 1.00, "N"), (0.0001, -0.0001, 1.00, "N"), (0.0000, -0.0001, 1.00, "N")],
    r"jet $\eta$":       [(0.0001, 0.0006, 1.01, "N"), (-0.0003, 0.0001, 1.11, "N"), (-0.0004, 0.0010, 0.91, "N")],
}
GCLASS = {r"$m_J$": SAFE, r"$m_{\rm SD}$": SAFE, r"$w$": SAFE, r"$\tau_1$": SAFE, r"$\tau_2$": SAFE, r"$\tau_3$": SAFE,
          r"$\tau_4$": SAFE, r"$\tau_{21}$": SUDAKOV, r"$p_TD$": UNSAFE, r"$n_{\rm const}$": UNSAFE, r"muon ID": CTRL,
          r"jet $\phi$": RAND, r"jet $\eta$": RAND}
CFG = [r"$1024/8$", r"$4096/16$", r"$4096/32$"]
MARK = ["o", "s", "D"]


def p_heatmap(fig, ax):
    names = list(GROUPS)
    M = np.full((len(names), 3), np.nan)
    for i, n in enumerate(names):
        for j, v in enumerate(GROUPS[n]):
            if v is not None:
                M[i, j] = 100 * (v[0] - v[1])
    im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-8, vcenter=0, vmax=8), aspect="auto")
    for i, n in enumerate(names):
        for j, v in enumerate(GROUPS[n]):
            if v is None:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, color="#EEEEEE", lw=0))
                ax.text(j, i, r"--", ha="center", va="center", fontsize=6, color="#777777")
                continue
            ex, st = 100 * (v[0] - v[1]), v[3]
            txt = f"${ex:+.1f}$" + (r"$\,^\dagger$" if not 0.8 <= v[2] <= 1.25 else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.2, color="white" if abs(ex) > 3.5 else "black")
            if st == "C":
                ax.add_patch(Rectangle((j - 0.46, i - 0.43), 0.92, 0.86, fill=False, ec="black", lw=0.9))
    ax.set_xticks(range(3)); ax.set_xticklabels(CFG, fontsize=6.5)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.set_xlabel(T(r"SAE $L/k$", r"SAE features / active (seed 0)"), fontsize=7, labelpad=3)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=6.8)
    ax.tick_params(which="both", length=0)
    ax.axhline(len(names) - 2.5, color="black", lw=0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03)
    cb.set_label(T(r"$\Delta\mathrm{Acc} - \langle\Delta\mathrm{Acc}\rangle_{\rm null}$ ($10^{-2}$)",
                   r"extra accuracy loss vs random groups (\% points)"), fontsize=6.8)
    cb.ax.tick_params(labelsize=6, length=2, width=0.4); cb.outline.set_linewidth(0.4)


def p_energy(fig, ax):
    ax.axvspan(0.8, 1.25, color="#E8F1FA", lw=0, zorder=0)
    ax.axhline(0, color="black", lw=0.5)
    for n, vals in GROUPS.items():
        for j, v in enumerate(vals):
            if v is None:
                continue
            col = GCLASS[n]
            ax.plot(v[2], 100 * (v[0] - v[1]), MARK[j], ms=3.6, mew=0.8, mec=col, mfc=col if v[3] == "C" else "white", zorder=3)
    for (n, j), (dx, dy, ha) in {(r"$m_J$", 0): (5, 1, "left"), (r"$p_TD$", 2): (5, 1, "left"), (r"$w$", 0): (-5, 4, "right"),
                                  (r"$\tau_1$", 1): (5, 0, "left"), (r"$n_{\rm const}$", 2): (5, 0, "left"),
                                  (r"$n_{\rm const}$", 0): (0, 6, "center"), (r"$\tau_4$", 0): (5, 0, "left")}.items():
        v = GROUPS[n][j]
        ax.annotate(n, (v[2], 100 * (v[0] - v[1])), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=6.3, color=GCLASS[n])
    ax.text(1.025, 8.0, r"rule 3", ha="center", fontsize=6, color="#3A6EA5")
    ax.set_xlim(0.7, 2.8); ax.set_ylim(-8.5, 9.0)
    ax.set_xlabel(r"decoded energy, group / null mean")
    ax.set_ylabel(r"$\Delta\mathrm{Acc} - \langle\Delta\mathrm{Acc}\rangle_{\rm null}$ ($10^{-2}$)")
    h = [Line2D([], [], marker=m, ls="", mfc="white", mec="black", ms=3.6, label=c) for m, c in zip(MARK, CFG)]
    h += [Line2D([], [], marker="o", ls="", color="black", ms=3.6, label="claimed"),
          Patch(color=SAFE, label="IRC safe"), Patch(color=SUDAKOV, label="Sudakov safe"), Patch(color=UNSAFE, label="IRC unsafe")]
    ax.legend(handles=h, loc="upper right", ncol=2, fontsize=5.8, handlelength=1.0, columnspacing=0.8, labelspacing=0.25)


def fig4():
    fig = plt.figure(figsize=(DOUBLE, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.8, 1.0], wspace=0.32, left=0.07, right=0.99, bottom=0.15, top=0.86)
    ax = fig.add_subplot(gs[0]); p_heatmap(fig, ax); label(ax, "(a)", x=-0.12, y=1.06)
    ax = fig.add_subplot(gs[1]); p_energy(fig, ax); label(ax, "(b)", x=-0.02, y=1.0)
    save(fig, "fig4_groups")


# =====================================================================================
# Fig. 5: IRC response (WP3d, runs/irc/quantities.csv from job 9657)
# =====================================================================================
IRC_CSV = Path(__file__).resolve().parent.parent / "runs" / "irc" / "quantities.csv"
COL_SETS = ["R_col_keep_a0", "R_col_keep_a0.001", "R_col_keep_a0.01", "R_col_keep_a0.1"]
SOFT_SETS = ["R_soft_m0_f1e-05", "R_soft_m0_f0.0001", "R_soft_m0_f0.001", "R_soft_m0_f0.01"]
R_REF, THR, FLOOR = 0.0657, 0.00657, 0.000657   # R of n_const at the test point; unsafe threshold 0.1 R_ref; floor


def irc_table():
    import csv
    out = {}
    for r in csv.DictReader(open(IRC_CSV)):
        fam = {"collinear_keep": "col", "soft_massless": "soft"}.get(r["family"])
        if fam:
            out[(fam, r["quantity"])] = {k: float(v) for k, v in r.items() if k.startswith("R_") and v}
    return out


# (label, readout quantity, observable quantity, colour, marker): one colour per quantity in Fig. 2
IRC_CURVES = [(r"$m_J$", "probe_mass", "ref_mass", "#0072B2", "o"),
              (r"EFPs (mean)", "probe_efp_mean", "ref_efp_mean", "#009E73", "s"),
              (r"$n_{\rm const}$", "probe_n_constituents", "ref_n_constituents", "#D55E00", "^")]


def _irc_bands(ax, vertical=False):
    span = ax.axvspan if vertical else ax.axhspan
    line = ax.axvline if vertical else ax.axhline
    span(1e-9, FLOOR, color="#EEEEEE", lw=0, zorder=0)
    line(THR, color="#B91C1C", lw=0.9, ls=(0, (3, 2)), zorder=1)


def p_irc_col(fig, ax, soft=False, ylabel=True, regions=True):
    T_ = irc_table()
    sets, fam = (SOFT_SETS, "soft") if soft else (COL_SETS, "col")
    x = np.array([1e-5, 1e-4, 1e-3, 1e-2]) if soft else np.array([1e-4, 1e-3, 1e-2, 1e-1])
    _irc_bands(ax)
    for lab, rq, oq, col, m in IRC_CURVES:
        ax.plot(x, [max(T_[(fam, oq)][k], 2e-7) for k in sets], "--", color=col, marker=m, ms=3.3, lw=0.7,
                mfc="white", mew=0.8, zorder=3)
        ax.plot(x, [T_[(fam, rq)][k] for k in sets], "-", color=col, marker=m, ms=3.3, lw=0.8, zorder=4)
    ax.plot(x, [T_[(fam, "logits")][k] for k in sets], "-", color="black", marker="D", ms=2.8, lw=0.8, zorder=5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-6, 1.5)
    tr = mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    if regions:
        ax.text(0.03, THR * 1.35, r"unsafe-like", transform=tr, fontsize=7, color="#B91C1C", va="bottom")
        ax.text(0.03, FLOOR * 0.6, r"safe-like", transform=tr, fontsize=7, color="#666666", va="top")
    if soft:
        ax.set_xlim(5e-6, 2e-2)
        ax.set_xlabel(r"soft-particle energy fraction, $f$")
    else:
        ax.set_xlim(5e-5, 2e-1)
        ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1]); ax.set_xticklabels([r"exact", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_xlabel(r"opening angle of the split, $\delta$")
        # axis break between the exact split and the near-collinear points
        for yb in (0.0, 1.0):
            ax.plot([0.245, 0.265], [yb - 0.018, yb + 0.018], transform=ax.transAxes, color="black", lw=0.6,
                    clip_on=False, zorder=6)
            ax.plot([0.265, 0.285], [yb - 0.018, yb + 0.018], transform=ax.transAxes, color="black", lw=0.6,
                    clip_on=False, zorder=6)
    if ylabel:
        ax.set_ylabel(r"response $R=\langle|\Delta y|\rangle/\sigma_y$")


def p_irc_soft(fig, ax):
    p_irc_col(fig, ax, soft=True)


def p_irc_match(fig, ax, soft=False):
    T_ = irc_table()
    fam, key = ("soft", "R_soft_m0_f1e-05") if soft else ("col", "R_col_keep_a0")
    rows = [(r"$m_J$", "mass", SAFE), (r"$m_{\rm SD}$", "sdmass", SAFE), (r"$w$", "width", SAFE),
            (r"EFPs", None, SAFE), (r"$\tau_{21}$", "tau21", SUDAKOV), (r"$\tau_{32}$", "tau32", SUDAKOV),
            (r"$p_TD$", "ptd", UNSAFE), (r"$n_{\rm const}$", "n_constituents", UNSAFE)]
    _irc_bands(ax, vertical=True)
    y = np.arange(len(rows))[::-1]
    for yi, (lab, q, col) in zip(y, rows):
        rq, oq = ("probe_efp_mean", "ref_efp_median") if q is None else (f"probe_{q}", f"ref_{q}")
        r_read, r_obs = T_[(fam, rq)][key], max(T_[(fam, oq)][key], 2e-7)
        ax.plot([r_obs, r_read], [yi, yi], color=col, lw=0.8, alpha=0.6)
        ax.plot(r_obs, yi, "o", ms=3.6, mfc="white", mec=col, mew=0.9, zorder=3)
        ax.plot(r_read, yi, "o", ms=3.6, color=col, zorder=3)
    ax.set_xscale("log"); ax.set_xlim(1e-6, 1.5)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
    ax.tick_params(axis="y", which="both", length=0, right=False)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel(T(r"response at the test point, $R$", r"change in units of the jet-to-jet spread"))
    if TALK:
        ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#444444", ms=3.6, label=r"ParT's internal readout"),
                           Line2D([], [], marker="o", ls="", mfc="white", mec="#444444", ms=3.6, label=r"the observable itself"),
                           Line2D([], [], color="#B91C1C", ls=(0, (3, 2)), lw=0.6, label=r"unsafe threshold"),
                           Patch(color="#EEEEEE", label=r"safe-like")],
                  loc="lower left", fontsize=5.6, handlelength=1.2, labelspacing=0.3, frameon=True, framealpha=1,
                  facecolor="white", edgecolor="none")


def fig_irc():
    fig = plt.figure(figsize=(DOUBLE, 2.45))
    gs = fig.add_gridspec(1, 2, wspace=0.06, left=0.075, right=0.995, bottom=0.17, top=0.95)
    ax1 = fig.add_subplot(gs[0, 0]); p_irc_col(fig, ax1); label(ax1, "(a)", x=-0.01, y=1.01)
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1); p_irc_col(fig, ax2, soft=True, ylabel=False, regions=False)
    label(ax2, "(b)", x=-0.01, y=1.01)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax1.legend(handles=[Line2D([], [], color=c, marker=m, ls="-", ms=3.3, lw=0.8, label=l) for l, _, _, c, m in IRC_CURVES]
               + [Line2D([], [], color="black", marker="D", ms=2.8, lw=0.8, label=r"logits")],
               loc="lower right", fontsize=7, handlelength=1.8, labelspacing=0.3, borderaxespad=0.6)
    ax2.legend(handles=[Line2D([], [], color="#444444", marker="o", ms=3.3, lw=0.8, label=r"\texttt{ParT\_kin} linear readout"),
                        Line2D([], [], color="#444444", marker="o", ms=3.3, lw=0.7, ls="--", mfc="white", mew=0.8,
                               label=r"the observable itself")],
               loc="lower right", fontsize=7, handlelength=1.8, labelspacing=0.3, borderaxespad=0.6)
    save(fig, "fig2_irc")


PANELS = {"method": p_method, "pass": p_pass, "cutflow": p_cutflow, "replication": p_replication,
          "concepts": p_concepts, "accuracy": p_accuracy, "classes": p_classes, "heatmap": p_heatmap, "energy": p_energy,
          "irc_col": p_irc_col, "irc_soft": p_irc_soft, "irc_match": p_irc_match}


def panel_png(key, size, path, dpi=250, font_scale=1.0, title=True, talk=False, svg_path=None, line_scale=1.0):
    """One panel on its own for a slide: drawn at the slide box size with constrained layout, every text scaled by
    `font_scale` (APS sizes are 6-8 pt; slides need about 12-14 pt) and every line, marker edge and box outline by
    `line_scale` (thin APS lines wash out on a projector). Writes a PNG and, with `svg_path`, a vector SVG."""
    global TALK
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    TALK = talk
    try:
        PANELS[key](fig, ax)
    finally:
        TALK = False
    for t in fig.findobj(mpl.text.Text):
        t.set_fontsize(t.get_fontsize() * font_scale)
    for ln in fig.findobj(Line2D):
        ln.set_markersize(ln.get_markersize() * min(font_scale, 1.6))
        ln.set_linewidth(ln.get_linewidth() * line_scale)
        ln.set_markeredgewidth(ln.get_markeredgewidth() * line_scale)
    for pa in fig.findobj(mpl.patches.Patch):
        if pa.get_linewidth():
            pa.set_linewidth(pa.get_linewidth() * line_scale)
    with mpl.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(path, dpi=dpi)
        if svg_path is not None:
            fig.savefig(svg_path, format="svg")
    plt.close(fig)


if __name__ == "__main__":
    fig1(); fig_irc()  # fig2()-fig4() and the irc_match panel now serve the talk only; the paper uses tables
    print("wrote", sorted(p.name for p in OUT.glob("fig*.pdf")))
