"""
K3-TERT working plot (OFO+ only; author 2026-11-18: drop OFO, show the fronts of the cases that are not clustered,
add fronts of TS reserve gain against STS usage and STS voltages -- the multi-criteria view of TSO and DSO interests).

Rows (one column per situation; points = g_res, labelled):
  1  TSO trade-off:      e_v over all TS areas [mpu]                 vs  lowest reserve of the stressed area [Mvar]
  2  TSO gain vs DSO reserve: change of the STS IBG headroom in the same direction [Mvar]
                                                                     vs  change of that lowest TS reserve [Mvar]
  3  TSO gain vs DSO voltages: STS voltage deviation f_v (eq:setup:metrics:vcost, stress window) of the
                               stressed area's STSs [mpu]            vs  change of that lowest TS reserve [Mvar]
"Reserve" is R+ (over-excited, eq:setup:metrics:reserve) for the K cases and R- (under-excited) for U1.

Usage::

    python -m experiments.ch_11_case2_multisystem.ref.k3_tert_tso_dso_png SWEEP_CSV OUT_PNG [SCEN ...]

Author: Manuel Schwenke / Claude Code (2026-11-18)
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ch_11_case2_multisystem.ref.k3_tert_sweep_eval import STS_OF_AREA

STRESSED = {"E2": 2, "TERT_K1": 2, "TERT_K2": 2, "TERT_K3": 3, "TERT_U1": 2}
UNDER = {"TERT_U1"}
TITLE = {"E2": "K0 = R2 (area 2, STS 1-3)", "TERT_K1": "K1: R2 at W5 (area 2, STS 1-3)",
         "TERT_K2": "K2: R2 at W4 (area 2, STS 1-3)", "TERT_K3": "K3: area 3 (STS 4)",
         "TERT_U1": "U1: capacitive mirror, night (area 2, STS 1-3)"}


def table(d: pd.DataFrame, sc: str) -> pd.DataFrame:
    a, G, under = STRESSED[sc], STS_OF_AREA[STRESSED[sc]], sc in UNDER
    g = d[(d.scenario == sc) & (d.variant == "OFO+")].sort_values("g_res")
    b = g[g.g_res == 0].iloc[0]
    res = "rm_min" if under else "rp_min"
    head = "sts_dn" if under else "sts_up"
    out = pd.DataFrame(dict(
        g=g.g_res.astype(int), e_v=g.e_v, res=g[f"{res}_a{a}"], d_res=g[f"{res}_a{a}"] - b[f"{res}_a{a}"],
        d_sts=-(sum(g[f"{head}_{m}"] for m in G) - sum(b[f"{head}_{m}"] for m in G)),   # headroom used
        f_v=np.sqrt(sum(g[f"sts_dev_{m}"] ** 2 for m in G) / len(G))))
    return out


def main(csv: str, out: str, scen) -> None:
    d = pd.read_csv(csv)
    scen = [s for s in scen if s in set(d.scenario)]
    fig, ax = plt.subplots(3, len(scen), figsize=(4.0 * len(scen), 10), squeeze=False)
    for j, sc in enumerate(scen):
        t = table(d, sc)
        dirn = "R-" if sc in UNDER else "R+"
        a = STRESSED[sc]
        for i, (x, y, xl, yl) in enumerate((
                ("e_v", "res", "e_v, all TS areas [mpu]", f"lowest {dirn} of area {a} [Mvar]"),
                ("d_sts", "d_res", f"STS IBG headroom used ({'down' if dirn == 'R-' else 'up'}) [Mvar]",
                 f"gain in lowest {dirn} of area {a} [Mvar]"),
                ("f_v", "d_res", "STS voltage deviation f_v [mpu]", f"gain in lowest {dirn} of area {a} [Mvar]"))):
            if i == 1:   # 1:1 exchange line: one Mvar of TS reserve per Mvar of STS headroom
                lim = max(1.0, float(np.nanmax(np.abs(t[[x, y]].to_numpy()))))
                ax[i, j].plot([0, lim], [0, lim], ":", color="0.5", lw=1)
                ax[i, j].annotate("1:1", (lim * 0.8, lim * 0.8), fontsize=7, color="0.4")
            ax[i, j].plot(t[x], t[y], "-o", color="#2f6db5", ms=5)
            for _, r in t.iterrows():
                ax[i, j].annotate(str(int(r.g)), (r[x], r[y]), fontsize=7, xytext=(3, 3),
                                  textcoords="offset points", color="#2f6db5")
            ax[i, j].set_xlabel(xl, fontsize=8)
            ax[i, j].set_ylabel(yl, fontsize=8)
            ax[i, j].grid(alpha=0.3)
        ax[0, j].set_title(TITLE.get(sc, sc), fontsize=9)
    fig.suptitle("K3-TERT, OFO+: TSO trade-off (row 1) and TSO gain against DSO cost (rows 2, 3); "
                 "labels = g_res", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["TERT_K1", "TERT_K3", "TERT_K2", "TERT_U1"])
