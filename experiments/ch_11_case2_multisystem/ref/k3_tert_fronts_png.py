"""
K3-TERT working plot of the trade-off fronts (not a thesis figure; the thesis figure goes via CSV -> pgfplots).

Row 1: TS voltage-tracking error e_v (all areas) against the symmetric synchronous reserve R_sym (time mean).
Row 2: error of the stressed area against the lowest upward reserve R+ of that area.
One column per situation, one curve per variant, points labelled with g_res.

Usage::

    python -m experiments.ch_11_case2_multisystem.ref.k3_tert_fronts_png SWEEP_CSV OUT_PNG

Author: Manuel Schwenke / Claude Code (2026-11-18)
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

STRESSED = {"E2": 2, "TERT_K1": 2, "TERT_K2": 2, "TERT_K3": 3}
TITLE = {"E2": "K0 = R2 (area 2)", "TERT_K1": "K1: R2 at W5 (area 2)", "TERT_K2": "K2: R2 at W4 (area 2)",
         "TERT_K3": "K3: area-3 analogue"}
STYLE = {"OFO": dict(color="#b5442f", marker="s"), "OFO+": dict(color="#2f6db5", marker="o")}


def main(csv: str, out: str) -> None:
    d = pd.read_csv(csv)
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.2))
    for j, sc in enumerate(STRESSED):
        a = STRESSED[sc]
        for v, st in STYLE.items():
            g = d[(d.scenario == sc) & (d.variant == v)].sort_values("g_res")
            for i, (x, y) in enumerate((("e_v", "rsym_mean"), (f"e_v_a{a}", f"rp_min_a{a}"))):
                ax[i, j].plot(g[x], g[y], "-", color=st["color"], marker=st["marker"], ms=5, label=v)
                for _, r in g.iterrows():
                    lim = r.t_lim_min
                    txt = f"{int(r.g_res)}" + (f"\n{lim:.0f} min" if (i == 0 and lim > 0) else "")
                    ax[i, j].annotate(txt, (r[x], r[y]), fontsize=6.5, xytext=(3, 3), textcoords="offset points",
                                      color=st["color"])
        ax[0, j].set_title(TITLE[sc], fontsize=10)
        ax[0, j].set_xlabel("e_v, all areas [mpu]")
        ax[1, j].set_xlabel(f"e_v, area {a} [mpu]")
        ax[0, j].set_ylabel("R_sym, time mean [Mvar]")
        ax[1, j].set_ylabel(f"min R+ of area {a} [Mvar]")
        for i in range(2):
            ax[i, j].grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("K3-TERT: reserve term g_res in {0, 100, 300, 1000, 3000}; labels: g_res and, under OFO, "
                 "time a machine spends at |r| >= 0.95", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
