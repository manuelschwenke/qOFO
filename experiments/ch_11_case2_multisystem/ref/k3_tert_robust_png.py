"""
K3-TERT robust working plot, OFO+ only (author 2026-11-19: "make fronts robust, and should we then also show where
'The rest' comes from, by another front maybe?").

Reserve = directional synchronous reserve of the stressed area (R+ for K1/K3, R- for U1), time mean over the stress
window while the area has a machine in service (``robust_reserve``); the lowest value (5th percentile) is drawn
dashed in row 1. Changes are paired: each run against the g_res = 0 run of the same noise seed. Seeds other than
the default appear as open markers (run-to-run spread).

Rows (one column per situation; labels = g_res):
  1  TSO trade-off: e_v over all TS areas [mpu] vs reserve [Mvar] (mean solid, 5th percentile dashed)
  2  TS reserve gain vs STS IBG headroom used in the same direction [Mvar] (1:1 dotted)
  3  TS reserve gain vs STS voltage deviation f_v of the stressed area's STSs [mpu]
  4  where the gain comes from: the area balance per weight (stacked) -- STS, TS banks, TS wind park, ties
     (neighbouring areas), area demand (voltage profile) and the capability band; sums to the reserve gain

Usage::

    python -m experiments.ch_11_case2_multisystem.ref.k3_tert_robust_png EVAL_CSV OUT_PNG [SCEN ...]

Author: Manuel Schwenke / Claude Code (2026-11-19)
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ch_11_case2_multisystem.ref.k3_tert_sweep_eval import STS_OF_AREA

STRESSED = {"TERT_K1": 2, "TERT_K3": 3, "TERT_U1": 2}
UNDER = {"TERT_U1"}
TITLE = {"TERT_K1": "K1: R2 at W5, area 2 (STS 1-3), R+", "TERT_K3": "K3: area 3 (STS 4), R+",
         "TERT_U1": "U1: capacitive mirror, night, area 2 (STS 1-3), R-"}
DEFAULT_SEED = 20261027
BLUE = "#2f6db5"
STACK = [("STS", "#2f9e6d"), ("bank", "#8c6bb1"), ("wind", "#d9a441"), ("ties", "#b5442f"),
         ("demand", "#7f7f7f"), ("cap", "#c7c7c7")]


def paired(d: pd.DataFrame, sc: str) -> pd.DataFrame:
    a, G, under = STRESSED[sc], STS_OF_AREA[STRESSED[sc]], sc in UNDER
    R = "rm" if under else "rp"
    sg = 1.0 if under else -1.0        # relief of the machines: less Q (over-excited) / more Q (under-excited)
    head = "sts_dn" if under else "sts_up"
    rows = []
    x = d[(d.scenario == sc) & (d.variant == "OFO+")]
    for seed, s in x.groupby("noise_seed"):
        base = s[s.g_res == 0]
        if base.empty:
            continue
        b = base.iloc[0]
        for _, r in s.sort_values("g_res").iterrows():
            D = lambda c: r[c] - b[c]
            rows.append(dict(
                seed=int(seed), g=int(r.g_res), e_v=r.e_v, res_mean=r[f"{R}_wmean_a{a}"], res_p5=r[f"{R}_p5_a{a}"],
                d_ev=D("e_v"), d_p5=D(f"{R}_p5_a{a}"),
                d_fv=(np.sqrt(sum(r[f"sts_dev_{m}"] ** 2 for m in G) / len(G))
                      - np.sqrt(sum(b[f"sts_dev_{m}"] ** 2 for m in G) / len(G))),
                gain=D(f"{R}_wmean_a{a}"),
                used=-sum(D(f"{head}_{m}") for m in G),
                f_v=np.sqrt(sum(r[f"sts_dev_{m}"] ** 2 for m in G) / len(G)),
                STS=-sg * D(f"qw_STS_a{a}"), bank=-sg * D(f"qw_MSC/MSR_a{a}"), wind=-sg * D(f"qw_TS-DER_a{a}"),
                ties=-sg * D(f"qw_Ties_a{a}"), demand=sg * D(f"qw_demand_a{a}"),
                cap=(-D(f"sgqmin_wmean_a{a}") if under else D(f"sgqmax_wmean_a{a}"))))
    return pd.DataFrame(rows)


def main(csv: str, out: str, scen) -> None:
    d = pd.read_csv(csv)
    scen = [s for s in scen if s in set(d.scenario)]
    fig, ax = plt.subplots(4, len(scen), figsize=(4.4 * len(scen), 14), squeeze=False)
    for j, sc in enumerate(scen):
        t = paired(d, sc)
        main_ = t[t.seed == DEFAULT_SEED].sort_values("g")
        rep = t[t.seed != DEFAULT_SEED]
        dirn, a = ("R-" if sc in UNDER else "R+"), STRESSED[sc]
        # row 1
        ax[0, j].plot(main_.e_v, main_.res_p5, "-o", color=BLUE, ms=5, label="5th percentile (lowest 5 % of time)")
        ax[0, j].plot(main_.e_v, main_.res_mean, "--", color=BLUE, lw=1, label="time mean")
        ax[0, j].scatter(rep.e_v, rep.res_p5, facecolors="none", edgecolors=BLUE, s=28, label="other noise seeds")
        ax[0, j].set_xlabel("e_v, all TS areas [mpu]", fontsize=8)
        ax[0, j].set_ylabel(f"{dirn} of area {a} [Mvar]", fontsize=8)
        # rows 2, 3
        for i, (xc, xl) in ((1, ("used", f"STS IBG headroom used ({'down' if dirn == 'R-' else 'up'}) [Mvar]")),
                            (2, ("f_v", "STS voltage deviation f_v [mpu]"))):
            ax[i, j].plot(main_[xc], main_.gain, "-o", color=BLUE, ms=5)
            ax[i, j].scatter(rep[xc], rep.gain, facecolors="none", edgecolors=BLUE, s=28)
            ax[i, j].set_xlabel(xl, fontsize=8)
            ax[i, j].set_ylabel(f"gain in mean {dirn} of area {a} [Mvar]", fontsize=8)
        lim = max(1.0, float(np.nanmax(np.abs(main_[["used", "gain"]].to_numpy()))))
        ax[1, j].plot([0, lim], [0, lim], ":", color="0.5", lw=1)
        for i in range(3):
            for _, r in main_.iterrows():
                xx, yy = ((r.e_v, r.res_p5), (r.used, r.gain), (r.f_v, r.gain))[i]
                ax[i, j].annotate(str(int(r.g)), (xx, yy), fontsize=7, xytext=(3, 3), textcoords="offset points",
                                  color=BLUE)
        # row 4: stacked accounting per weight (default seed)
        m4 = main_[main_.g > 0]
        xs = np.arange(len(m4))
        pos, neg = np.zeros(len(m4)), np.zeros(len(m4))
        for name, col in STACK:
            v = m4[name].to_numpy()
            ax[3, j].bar(xs, np.where(v > 0, v, 0), bottom=pos, color=col, label=name)
            ax[3, j].bar(xs, np.where(v < 0, v, 0), bottom=neg, color=col)
            pos += np.where(v > 0, v, 0); neg += np.where(v < 0, v, 0)
        ax[3, j].plot(xs, m4.gain, "k_", ms=18, mew=2, label=f"gain in mean {dirn}")
        ax[3, j].axhline(0, color="k", lw=0.6)
        ax[3, j].set_xticks(xs, [str(g) for g in m4.g], fontsize=7)
        ax[3, j].set_xlabel("g_res", fontsize=8)
        ax[3, j].set_ylabel("contribution to the gain [Mvar]", fontsize=8)
        ax[0, j].set_title(TITLE.get(sc, sc), fontsize=9)
        for i in range(4):
            ax[i, j].grid(alpha=0.3)
    ax[0, 0].legend(fontsize=7, loc="lower right")
    h, l = ax[3, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8, frameon=False)
    fig.subplots_adjust(bottom=0.06)
    fig.suptitle("K3-TERT, OFO+: TSO trade-off (1), TS reserve vs STS headroom (2) and STS voltages (3), "
                 "and where the gain comes from (4); paired against g_res = 0 of the same seed", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(out, dpi=130)
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or list(STRESSED))
