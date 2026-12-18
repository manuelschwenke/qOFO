"""Discussion figures for the maximum deliverable shape (K3-SWP2-T, night 2026-11-16/17).

fig 1: 2-D regions of ref, W6 (pairs, third held): captured taps (run 0017) against free individual taps
       (run 0036, continuous; whole steps as points).
fig 2: body volume against the allowed tap travel (0 = captured taps; +/-1, 2, 4; full +/-13), and the
       common offset, ref / Z0.5 / split_conc_T1, W6.
Palette: default categorical slots 1-3 (validated all-pairs).
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

R = Path("F:/qOFO_k3/results/ch_12_case3_sts_support")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def run(tag):
    hits = sorted(R.glob(f"00*_{tag}"))
    return hits[-1] if hits else None


# ---------------------------------------------------------------- fig 1: regions
fixed = defaultdict(list)
for r in csv.DictReader(open(next(R.glob("0017_*")) / "swp2_region.csv", encoding="utf-8")):
    if r["variant"] == "ref" and r["window"] == "W6" and r["dqa"] != "":
        fixed[(int(r["ta"]), int(r["tb"]))].append((float(r["angle_deg"]), float(r["dqa"]), float(r["dqb"])))
mr = run("k3_swp2_k3_swp2_maxregion")
free, free_int = defaultdict(list), defaultdict(list)
if mr is not None and (mr / "swp2_maxregion.csv").exists():
    for r in csv.DictReader(open(mr / "swp2_maxregion.csv", encoding="utf-8")):
        if r["variant"] != "ref" or r["window"] != "W6":
            continue
        k = (int(r["ta"]), int(r["tb"]))
        if r["dqa"] != "":
            free[k].append((float(r["angle_deg"]), float(r["dqa"]), float(r["dqb"])))
        if r["dqa_int"] != "":
            free_int[k].append((float(r["dqa_int"]), float(r["dqb_int"])))
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.7), constrained_layout=True)
for ax, k in zip(axs, [(1, 2), (1, 3), (2, 3)]):
    for pts, col, lab in ((fixed[k], C1, "captured taps (run 0017)"), (free[k], C3, "taps free, continuous (run 0036)")):
        if len(pts) < 3:
            continue
        P = np.array([[a, b] for _, a, b in sorted(pts)])
        P = np.vstack([P, P[:1]])
        ax.plot(P[:, 0], P[:, 1], color=col, lw=2, label=lab)
    if free_int[k]:
        Q = np.array(free_int[k])
        ax.plot(Q[:, 0], Q[:, 1], ls="none", marker="o", ms=3.5, mfc="white", mec=C3, mew=1.2,
                label="taps free, whole steps")
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel(f"ΔQ T{k[0]} [Mvar]  (import > 0)")
    ax.set_ylabel(f"ΔQ T{k[1]} [Mvar]")
    ax.set_title(f"T{k[0]}–T{k[1]}, third transformer held", color=INK, fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("ref, W6, zero shift: 2-D capability regions with captured taps and with the coupler taps free",
             color=INK, fontsize=10)
fig.savefig(OUT / "2026-11-17_k3_maxshape_regions_ref.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- fig 2: volume vs tap travel
def volumes(path, csvname, col="dq"):
    P = defaultdict(list)
    if path is None or not (path / csvname).exists():
        return {}
    for r in csv.DictReader(open(path / csvname, encoding="utf-8")):
        if r.get("window", "W6") != "W6" or r[f"{col}1"] == "":
            continue
        P[r["variant"]].append([float(r[f"{col}1"]), float(r[f"{col}2"]), float(r[f"{col}3"])])
    return {v: ConvexHull(np.array(X)).volume / 1e6 for v, X in P.items() if len(X) > 4}


v0 = volumes(run("k3_swp2_k3_swp2_maxbody_fixed"), "swp2_body.csv")
spans = [("±1", run("k3_swp2_k3_swp2_maxbody_span1")), ("±2", run("k3_swp2_k3_swp2_maxbody_span2")),
         ("±4", run("k3_swp2_k3_swp2_maxbody_span4")), ("full ±13", run("k3_swp2_k3_swp2_maxbody_individual"))]
vs = [volumes(p, "swp2_maxbody.csv") for _, p in spans]
vc = volumes(run("k3_swp2_k3_swp2_maxbody_common"), "swp2_maxbody.csv")
labels = ["0 (captured)"] + [s for s, _ in spans]
fig, ax = plt.subplots(figsize=(6.2, 3.9), constrained_layout=True)
rows = []
YLO = 0.03
for v, col in (("ref", C1), ("Z0.5", C2), ("split_conc_T1", C3)):
    y = [v0.get(v)] + [d.get(v) for d in vs]
    x = [i for i, yy in enumerate(y) if yy and yy >= YLO]
    yy = [y[i] for i in x]
    ax.plot(x, yy, color=col, lw=2, marker="o", ms=5, label=f"{v}: individual taps")
    if y[0] is not None and y[0] < YLO:               # flat body at the captured taps: marked at the axis floor
        ax.plot([0], [YLO * 1.15], ls="none", marker="v", ms=7, color=col)
        ax.annotate("≈ 0 (flat body)", (0, YLO * 1.15), textcoords="offset points", xytext=(8, -3), color=INK2, fontsize=8)
    if vc.get(v):
        ax.plot([len(labels) - 1], [vc[v]], ls="none", marker="D", ms=6, mfc="white", mec=col, mew=1.5)
    ax.annotate(f"{yy[-1]:.1f}", (x[-1], yy[-1]), textcoords="offset points", xytext=(6, -3), color=INK2, fontsize=8)
    rows.append([v] + [f"{a:.4f}" if a else "" for a in y] + [f"{vc.get(v, 0):.4f}"])
ax.plot([], [], ls="none", marker="D", ms=6, mfc="white", mec=INK2, label="common offset only (full range)")
ax.set_yscale("log")
ax.set_ylim(YLO, 100)
ax.set_xticks(range(len(labels)), labels)
ax.set_xlabel("allowed tap travel per coupler from the captured position [steps]")
ax.set_ylabel("body volume [(100 Mvar)³], log scale")
ax.grid(axis="y", color=GRID, lw=0.6)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("W6, zero shift: volume of the capability body against the tap travel", color=INK, fontsize=10)
fig.savefig(OUT / "2026-11-17_k3_maxshape_volume_vs_span.png", dpi=170)
plt.close(fig)
with open(OUT / "2026-11-17_k3_maxshape_volume_vs_span.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["variant"] + labels + ["common offset (full)"])
    w.writerows(rows)
print("written to", OUT)
