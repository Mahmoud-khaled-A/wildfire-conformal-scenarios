"""Technical-style figures for the LION paper (serif fonts, boxed axes, inward ticks,
Okabe-Ito colours validated for colour-vision deficiency, line styles and markers so
every series also reads in greyscale). Sizes match the LNCS text width (122 mm)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TW = 4.80  # LNCS text width in inches
BLK, GRY, LGR = "#000000", "#6e6e6e", "#bdbdbd"
BLU, VER, GRN = "#0072B2", "#D55E00", "#009E73"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "axes.edgecolor": BLK, "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.visible": True, "ytick.minor.visible": True,
    "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.4, "grid.linestyle": ":",
    "lines.linewidth": 1.1, "lines.markersize": 4, "legend.frameon": True, "legend.framealpha": 1.0,
    "legend.edgecolor": BLK, "legend.fancybox": False, "legend.borderpad": 0.4, "patch.linewidth": 0.6,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

ML = "../results"
T = json.load(open(f"{ML}/agg2.json"))
m = T["main"]


def rec(c, p):
    rob = T[c]["robust"]["burn"] if "robust" in T[c] else m["robust"]["burn"]
    ora = T[c]["oracle"]["burn"] if "oracle" in T[c] else m["oracle"]["burn"]
    return 100 * (rob - T[c][p]["burn"]) / (rob - ora)


# ---------------- Fig. 1: policies on the reference instance ----------------
def fig_policies():
    from harris import small
    from wf import solve_shared, check, arrival_times
    from family2 import region
    g = small("10", 0, 0); R = region(g, "vertical")
    cs = [g.base * np.where(R, 0.8, 1.2), g.base * np.where(R, 1.2, 0.8)]
    pols = {"A": solve_shared(g, cs, [0.01, 0.99], g.T, g.A, g.Delta, g.H, tie=0),
            "B": solve_shared(g, cs, [0.5, 0.5], g.T, g.A, g.Delta, g.H, tie=0)}
    xs_ = [q[0] for q in g.nodes]; ys_ = [q[1] for q in g.nodes]
    fig, axs = plt.subplots(2, 2, figsize=(0.74 * TW, 0.74 * TW * 0.98))
    for r, (name, x) in enumerate(pols.items()):
        z = np.zeros(g.N)
        for n, _ in x: z[n] = 1
        B = check(g, cs, x, g.Delta, g.H)[0]
        for s in range(2):
            ax = axs[r, s]; A = arrival_times(g, cs[s], z, g.Delta)
            ax.grid(False)
            for n, (px, py) in enumerate(g.nodes):
                burned = A[n] < g.H - 1e-7
                ax.add_patch(plt.Rectangle((px - 0.45, py - 0.45), 0.9, 0.9, facecolor=GRY if burned else "white",
                                           edgecolor=BLK, lw=0.35, hatch=None))
            for n, t in x:
                px, py = g.nodes[n]
                ax.plot(px, py, marker="^" if t == 10 else "s", ms=4.2, color=BLU if t == 10 else VER, mec="white", mew=0.5, zorder=5)
            for i in g.ign:
                px, py = g.nodes[i]; ax.plot(px, py, marker="x", ms=5, color=BLK, mew=1.2, zorder=6)
            ax.axvline(5.5, color=BLK, ls="--", lw=0.7)
            ax.set_xlim(min(xs_) - 0.6, max(xs_) + 0.6); ax.set_ylim(max(ys_) + 0.6, min(ys_) - 0.6)
            ax.set_aspect("equal"); ax.minorticks_off()
            ax.set_xticks(range(min(xs_), max(xs_) + 1, 2)); ax.set_yticks(range(min(ys_), max(ys_) + 1, 2))
            ax.tick_params(labelsize=6, length=2)
            ax.set_title(f"Policy {name}, scenario {s}: $B_{s}={B[s]}$", pad=3)
            if r == 1: ax.set_xlabel("$x$", labelpad=1)
            if s == 0: ax.set_ylabel("$y$", labelpad=1)
    h = [Patch(facecolor=GRY, edgecolor=BLK, lw=0.35, label="burned by $H$"),
         Patch(facecolor="white", edgecolor=BLK, lw=0.35, label="not burned"),
         Line2D([], [], ls="--", color=BLK, lw=0.7, label="region boundary"),
         Line2D([], [], marker="^", ls="", color=BLU, ms=4.2, label="resource, $t=10$"),
         Line2D([], [], marker="s", ls="", color=VER, ms=4.2, label="resource, $t=15$"),
         Line2D([], [], marker="x", ls="", color=BLK, ms=5, mew=1.2, label="ignition")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=0.6, w_pad=0.4)
    fig.savefig("../figures/fig_policies.pdf")


# ---------------- Fig. 2: sharing cost and split ----------------
def fig_split():
    R = json.load(open(f"{ML}/fam_a.json")) + json.load(open(f"{ML}/fam_b.json"))
    pick = lambda net, rep, pat, d: [r for r in R if r["net"] == net and r["rep"] == rep and r["pattern"] == pat and r["delta"] == d][0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TW, 0.42 * TW), gridspec_kw=dict(width_ratios=[1, 1.05]))
    p = np.linspace(0, 1, 801)
    for (net, rep, pat, d), col, ls, mk, lab in [((0, 0, "vertical", 0.2), BLK, "-", "o", "reference (S0, vertical)"),
                                                ((4, 9, "diagonal", 0.2), BLU, "--", "s", "S4 rep.~9, diagonal"),
                                                ((4, 9, "vertical", 0.2), VER, "-.", "^", "S4 rep.~9, vertical")]:
        r = pick(net, rep, pat, d)
        m0, m1 = min(f[0] for f in r["frontier"]), min(f[1] for f in r["frontier"])
        C = np.min([p * (b0 - m0) + (1 - p) * (b1 - m1) for b0, b1 in r["frontier"]], axis=0)
        a1.plot(p, C, ls=ls, color=col, label=lab.replace("~", " "))
        a1.plot([r["pmax"]], [r["Cmax"]], marker=mk, color=col, ms=4, mfc="white", mew=0.9, ls="")
    a1.set_xlabel("probability of scenario 0, $p$"); a1.set_ylabel("sharing cost $C(p)$ (nodes)")
    a1.set_xlim(0, 1); a1.set_ylim(0, 3.6); a1.legend(loc="upper right", handlelength=2.4, fontsize=6.5)
    a1.set_title("(a) exact sharing cost", loc="left")
    pats = ["vertical", "horizontal", "diagonal", "checkerboard"]; x = np.arange(4); w = 0.36
    for j, d in enumerate([0.1, 0.2]):
        C = [np.mean([r["C"] for r in R if r["pattern"] == pt and r["delta"] == d]) for pt in pats]
        F = [np.mean([r["F"] for r in R if r["pattern"] == pt and r["delta"] == d]) for pt in pats]
        xx = x + (j - 0.5) * (w + 0.03)
        a2.bar(xx, F, w, color=LGR if d == 0.1 else GRY, edgecolor=BLK, lw=0.5)
        a2.bar(xx, C, w, bottom=F, color="white", edgecolor=BLK, lw=0.5, hatch="////")
    a2.set_xticks(x); a2.set_xticklabels(["Vert.", "Horiz.", "Diag.", "Check."]); a2.tick_params(axis="x", which="minor", bottom=False, top=False)
    a2.set_ylabel("mean gap (nodes)"); a2.set_ylim(0, 3.6); a2.grid(axis="x", visible=False)
    h = [Patch(facecolor=LGR, edgecolor=BLK, lw=0.5, label=r"$F$, $\delta=0.1$"), Patch(facecolor=GRY, edgecolor=BLK, lw=0.5, label=r"$F$, $\delta=0.2$"),
         Patch(facecolor="white", edgecolor=BLK, lw=0.5, hatch="////", label="$C$ (stacked)")]
    a2.legend(handles=h, loc="upper center", ncol=3, columnspacing=0.7, handlelength=1.4, fontsize=6.5)
    a2.set_title(r"(b) split of $\mathit{RP}-\mathit{WS}$, 640 instances", loc="left")
    fig.tight_layout(w_pad=1.2); fig.savefig("../figures/fig_split.pdf")


# ---------------- Fig. 3: trade-off ----------------
def fig_tradeoff():
    fig, ax = plt.subplots(figsize=(0.78 * TW, 0.56 * TW))
    for y, lab, ls in [(m["robust"]["burn"], r"all scenarios protected ($\mathit{RP}$)", "--"),
                       (34.925, r"soft-rule shared plan (70\% unsafe)".replace("\\%", "%"), "-."),
                       (m["oracle"]["burn"], r"scenario known ($\mathit{WS}$)", ":")]:
        ax.axhline(y, color=BLK, ls=ls, lw=0.8); ax.text(0.315, y + 0.13, lab, ha="right", va="bottom", fontsize=6.5)
    al = ["0.02", "0.05", "0.1", "0.2"]
    xs = [m["conf_" + a]["viol"] for a in al]; ys = [m["conf_" + a]["burn"] for a in al]
    ax.plot(xs, ys, "-o", color=BLU, mfc="white", mew=1.0, label="conformal set")
    for a, x_, y_ in zip(al, xs, ys): ax.annotate(rf"$\alpha={a}$", (x_, y_), (3, 5), textcoords="offset points", fontsize=6.5)
    xs = [m["naive_" + a]["viol"] for a in ["0.05", "0.1"]]; ys = [m["naive_" + a]["burn"] for a in ["0.05", "0.1"]]
    ax.plot(xs, ys, "--^", color=GRN, mfc="white", mew=1.0, label="cumulative set (uncalibrated)")
    ax.plot(m["prob_only"]["viol"], m["prob_only"]["burn"], "D", color=VER, mfc="white", mew=1.0, label="learned probabilities only")
    ax.plot(m["point"]["viol"], m["point"]["burn"], "s", color=VER, mew=1.0, label="most likely scenario only")
    ax.set_xlabel("share of fires with an unsafe placement"); ax.set_ylabel("mean burned nodes (of 49)")
    ax.set_xlim(-0.01, 0.32); ax.set_ylim(29, 37.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=2.2, fontsize=6.5)
    fig.tight_layout(); fig.savefig("../figures/fig_tradeoff.pdf")


# ---------------- Fig. 4: calibration ----------------
def fig_calibration():
    fig, ax = plt.subplots(figsize=(0.70 * TW, 0.45 * TW))
    ax.plot([0.04, 0.13], [0.04, 0.13], color=BLK, ls=":", lw=0.8); ax.text(0.118, 0.123, "target", fontsize=6.5, rotation=0)
    mk = {"main": "o", "boosting": "s", "mlp": "D"}
    for c in ["main", "boosting", "mlp"]:
        t = T[c]
        ax.plot([0.05, 0.1], [t["conf_0.05"]["viol"], t["conf_0.1"]["viol"]], "-" + mk[c], color=BLU, mfc="white", mew=1.0)
        ax.plot([0.05, 0.1], [t["naive_0.05"]["viol"], t["naive_0.1"]["viol"]], "--" + mk[c], color=VER, mfc="white", mew=1.0)
    h = [Line2D([], [], color=BLU, ls="-", label="conformal (calibrated)"), Line2D([], [], color=VER, ls="--", label="cumulative (uncalibrated)"),
         Line2D([], [], color=BLK, marker="o", ls="", mfc="white", label="logistic regression"),
         Line2D([], [], color=BLK, marker="s", ls="", mfc="white", label="gradient boosting"),
         Line2D([], [], color=BLK, marker="D", ls="", mfc="white", label="neural network")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 0.83), ncol=2, columnspacing=0.8, handlelength=2.0)
    ax.set_xlabel(r"target risk level $\alpha$"); ax.set_ylabel("observed unsafe share")
    ax.set_xticks([0.05, 0.1]); ax.set_xlim(0.04, 0.13); ax.set_ylim(0, 0.32)
    ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(0.01))
    fig.tight_layout(); fig.savefig("../figures/fig_calibration.pdf")


# ---------------- Fig. 5: forecast quality and data ----------------
def fig_value():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TW, 0.40 * TW), sharey=True)
    sig, cf = [0.3, 0.6, 0.9], ["sigma0.3", "main", "sigma0.9"]
    styles = [("conf_0.05", r"conformal, $\alpha=0.05$", BLU, "o", "-"), ("conf_0.1", r"conformal, $\alpha=0.10$", BLU, "s", "--"),
              ("point", "most likely scenario", VER, "^", "-"), ("prob_only", "learned probabilities", GRN, "D", "-.")]
    for p, lab, col, mk, ls in styles:
        a1.plot(sig, [rec(c, p) for c in cf], ls=ls, marker=mk, color=col, mfc="white", mew=1.0, label=lab)
    for c, x_ in zip(cf, sig):
        a1.annotate("%.0f%%" % (100 * T[c]["point"]["viol"]), (x_, rec(c, "point")), (0, 6), textcoords="offset points", ha="center", fontsize=6)
    a1.set_xlabel(r"forecast error $\sigma$ (rad)"); a1.set_ylabel("gap recovered (%)"); a1.set_xticks(sig); a1.set_xlim(0.25, 0.95); a1.set_ylim(0, 100)
    a1.text(0.03, 0.04, "(a)", transform=a1.transAxes)
    ns, cn = [50, 200, 500, 2000], ["n50", "n200", "n500", "main"]
    for p, lab, col, mk, ls in styles[:3]:
        a2.plot(ns, [rec(c, p) for c in cn], ls=ls, marker=mk, color=col, mfc="white", mew=1.0)
    for c, x_ in zip(cn, ns):
        a2.annotate("%.1f%%" % (100 * T[c]["conf_0.05"]["viol"]), (x_, rec(c, "conf_0.05")), (4 if x_ == 50 else 0, -12), textcoords="offset points", ha="left" if x_ == 50 else "center", fontsize=6)
    a2.set_xscale("log"); a2.set_xticks(ns); a2.set_xticklabels([str(n) for n in ns]); a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.set_xlabel(r"training fires per grid ($\sigma=0.6$)"); a2.text(0.03, 0.04, "(b)", transform=a2.transAxes)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), columnspacing=1.0, handlelength=2.2)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8); fig.savefig("../figures/fig_value.pdf")


if __name__ == "__main__":
    import sys
    for name in (sys.argv[1:] or ["policies", "split", "tradeoff", "calibration", "value"]):
        globals()["fig_" + name]()
        print("done", name)
