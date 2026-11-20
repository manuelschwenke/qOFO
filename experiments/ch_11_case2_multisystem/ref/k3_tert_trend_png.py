"""
K3-TERT trend plot, OFO+ only (author 2026-11-19: "draw in the actual points with different weights and fit a curve to
show the trend through the points").

* Every run is a point, coloured by g_res (log scale; g_res = 0 grey). All changes are paired against the
  g_res = 0 run of the same noise seed, which removes the seed's own offset.
* Trend: each quantity is fitted separately as a function of the weight -- isotonic regression over log10(g + 10)
  (direction from the sign of the rank correlation with g), means per weight first, then a shape-preserving PCHIP
  through the fitted values. The front is the curve traced by the two fitted quantities as g runs from 0 to 3000.
  No y-on-x regression: both axes are noisy.
* Clear trend or not: a fitted quantity whose range over the weights is smaller than twice its seed spread (pooled
  standard deviation of the paired changes over the three seeds at g = 300 and 1000) is flagged; a front that uses
  it is drawn grey and dashed.

Rows (one column per situation):
  1  increase of e_v (all TS areas) [mpu]          vs  gain in the lowest 5 % of the area reserve [Mvar]
  2  STS IBG headroom used, same direction [Mvar]  vs  gain in the mean area reserve [Mvar]   (1:1 dotted)
  3  change of the STS voltage deviation f_v [mpu] vs  gain in the mean area reserve [Mvar]
  4  where the gain comes from (area balance, mean over the seeds at each weight)

Usage::

    python -m experiments.ch_11_case2_multisystem.ref.k3_tert_trend_png EVAL_CSV OUT_PNG [SCEN ...]

Author: Manuel Schwenke / Claude Code (2026-11-19)
"""

import sys
from typing import Callable, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.interpolate import PchipInterpolator
from scipy.optimize import isotonic_regression
from scipy.stats import spearmanr

from experiments.ch_11_case2_multisystem.ref.k3_tert_robust_png import (STACK, STRESSED, TITLE, UNDER, paired)

G0 = 10.0                        # offset of the log axis, so that g = 0 is a finite point
G_GRID = np.unique(np.concatenate([[0.0], np.logspace(np.log10(1.0), np.log10(3000.0), 200)]))
CMAP = plt.get_cmap("viridis")
NORM = LogNorm(vmin=30, vmax=3000)


def _x(g):
    return np.log10(np.asarray(g, float) + G0)


S_MAX = float(np.log10(3000.0 + G0) - np.log10(G0))
#: Interior knots of the cubic monotone regression spline on s = log10(g + 10) - 1 (g = 100 and 600).
KNOTS = (float(np.log10(110.0) - 1.0), float(np.log10(610.0) - 1.0))


def _s(g):
    return np.log10(np.asarray(g, float) + G0) - np.log10(G0)


def _ibasis(s: np.ndarray) -> np.ndarray:
    """I-spline basis (Ramsay 1988): right cumulative sums of the clamped cubic B-spline basis on [0, S_MAX].
    Each column rises monotonically from 0 at s = 0 (g = 0) to 1 at S_MAX, so non-negative coefficients give a
    smooth monotone function that is exactly zero at g = 0 -- as every paired change is."""
    from scipy.interpolate import BSpline
    t = np.r_[[0.0] * 4, KNOTS, [S_MAX] * 4]
    B = BSpline.design_matrix(np.clip(s, 0.0, S_MAX), t, 3).toarray()
    return np.cumsum(B[:, ::-1], axis=1)[:, ::-1][:, 1:]


def trend(t: pd.DataFrame, col: str) -> Tuple[Callable, Dict[str, float]]:
    """Smooth monotone trend of ``col`` over the weight (monotone regression spline in log g, fitted to every
    point by non-negative least squares; direction from the rank correlation with g). Returns f(g) and
    diagnostics."""
    from scipy.optimize import nnls
    y = t[col].to_numpy(float)
    rho = spearmanr(t.g, y).statistic if np.nanstd(y) > 0 else 0.0
    sgn = 1.0 if np.nan_to_num(rho) >= 0 else -1.0
    A = _ibasis(_s(t.g.to_numpy()))
    c, _ = nnls(A, sgn * y)
    f = lambda g: sgn * (_ibasis(_s(g)) @ c)
    rep = t[t.g.isin([300, 1000])]
    spread = float(np.sqrt(rep.groupby("g")[col].var(ddof=1).mean())) if len(rep) > 2 else float("nan")
    rng = float(abs(f(np.array([3000.0]))[0]))
    resid = y - f(t.g.to_numpy())
    return f, dict(range=rng, spread=spread, clear=bool(rng >= 2 * spread),
                   rms_resid=float(np.sqrt(np.mean(resid ** 2))), increasing=bool(sgn > 0))


def panel(ax, t, xc, yc, xl, yl, diag_out, sc, one_to_one=False):
    fx, dx = trend(t, xc)
    fy, dy = trend(t, yc)
    diag_out[(sc, xc)] = dx
    diag_out[(sc, yc)] = dy
    clear = dx["clear"] and dy["clear"]
    ax.plot(fx(G_GRID), fy(G_GRID), "-" if clear else "--", color="#1f3b73" if clear else "0.55", lw=2,
            zorder=1, label="monotone trend" if clear else "no clear trend")
    z = t[t.g == 0]
    ax.scatter(z[xc], z[yc], c="0.6", s=22, zorder=2)
    p = t[t.g > 0]
    sca = ax.scatter(p[xc], p[yc], c=p.g, cmap=CMAP, norm=NORM, s=26, edgecolors="k", linewidths=0.3, zorder=3)
    if one_to_one:
        lim = max(1.0, float(np.nanmax(np.abs(t[[xc, yc]].to_numpy()))))
        ax.plot([0, lim], [0, lim], ":", color="0.5", lw=1)
        ax.annotate("1:1", (lim * 0.75, lim * 0.7), fontsize=7, color="0.4")
    ax.set_xlabel(xl, fontsize=8)
    ax.set_ylabel(yl, fontsize=8)
    ax.grid(alpha=0.3)
    if not clear:
        ax.text(0.02, 0.97, "no clear trend in x" if not dx["clear"] else "no clear trend in y",
                transform=ax.transAxes, fontsize=7, va="top", color="0.4")
    return sca


def main(csv: str, out: str, scen) -> None:
    d = pd.read_csv(csv)
    scen = [s for s in scen if s in set(d.scenario)]
    fig, ax = plt.subplots(4, len(scen), figsize=(4.5 * len(scen), 14.5), squeeze=False)
    diag: Dict[Tuple[str, str], Dict[str, float]] = {}
    sca = None
    for j, sc in enumerate(scen):
        t = paired(d, sc)
        dirn, a = ("R-" if sc in UNDER else "R+"), STRESSED[sc]
        b = t[(t.g == 0)]
        sca = panel(ax[0, j], t, "d_ev", "d_p5", "increase of e_v, all TS areas [mpu]",
                    f"gain in lowest 5 % {dirn} of area {a} [Mvar]", diag, sc)
        panel(ax[1, j], t, "used", "gain", f"STS IBG headroom used ({'down' if dirn == 'R-' else 'up'}) [Mvar]",
              f"gain in mean {dirn} of area {a} [Mvar]", diag, sc, one_to_one=True)
        panel(ax[2, j], t, "d_fv", "gain", "change of STS voltage deviation f_v [mpu]",
              f"gain in mean {dirn} of area {a} [Mvar]", diag, sc)
        ax[0, j].set_title(f"{TITLE.get(sc, sc)}\ng_res = 0: e_v {b.e_v.mean():.1f} mpu, lowest 5 % {dirn} "
                           f"{b.res_p5.min():.0f}-{b.res_p5.max():.0f} Mvar", fontsize=8.5)
        # row 4: accounting, mean over seeds per weight
        m4 = t[t.g > 0].groupby("g")[[n for n, _ in STACK] + ["gain"]].mean().reset_index()
        xs = np.arange(len(m4))
        pos, neg = np.zeros(len(m4)), np.zeros(len(m4))
        for name, col in STACK:
            v = m4[name].to_numpy()
            ax[3, j].bar(xs, np.where(v > 0, v, 0), bottom=pos, color=col, label=name)
            ax[3, j].bar(xs, np.where(v < 0, v, 0), bottom=neg, color=col)
            pos += np.where(v > 0, v, 0)
            neg += np.where(v < 0, v, 0)
        ax[3, j].plot(xs, m4.gain, "k_", ms=16, mew=2, label="gain in mean reserve")
        ax[3, j].axhline(0, color="k", lw=0.6)
        ax[3, j].set_xticks(xs, [str(int(g)) for g in m4.g], fontsize=7)
        ax[3, j].set_xlabel("g_res (bars: mean over the seeds run at that weight)", fontsize=8)
        ax[3, j].set_ylabel("contribution to the gain [Mvar]", fontsize=8)
        ax[3, j].grid(alpha=0.3)
    h, l = ax[3, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8, frameon=False)
    cax = fig.add_axes([0.92, 0.42, 0.012, 0.45])
    cb = fig.colorbar(sca, cax=cax)
    cb.set_label("g_res (grey: 0)", fontsize=8)
    fig.suptitle("K3-TERT, OFO+: every run a point (paired against g_res = 0 of the same seed); line = monotone "
                 "trend of both quantities over g_res", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 0.91, 0.97))
    fig.savefig(out, dpi=130)
    print("->", out)
    rows = [dict(scenario=s, quantity=c, **v) for (s, c), v in diag.items()]
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or list(STRESSED))
