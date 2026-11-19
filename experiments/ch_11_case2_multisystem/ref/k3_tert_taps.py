"""
K3-TERT: do the STS coupler taps absorb the voltage cost of the reserve term until they are exhausted?
(author 2026-11-19: "the straight part going up comes from 'we still have taps to use and therefore it does not affect
voltages' ... Only if taps exhausted, maybe the voltage cost kicks in").

Per run (OFO+, stress window from 30:40) and STS group of the stressed area: tap statistics of the coupling
transformers (range +-13, 1.25 % per step) -- time share with any coupler within 1 step of its limit, largest |tap|,
mean signed tap, tap operations -- next to the paired gain, STS headroom used and change of the STS voltage error.

Usage: python -m experiments.ch_11_case2_multisystem.ref.k3_tert_taps EVAL_CSV

Author: Manuel Schwenke / Claude Code (2026-11-19)
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ch_11_case2_multisystem.ref.k3_tert_robust_png import paired, STRESSED
from experiments.ch_11_case2_multisystem.ref.k3_tert_sweep_eval import STS_OF_AREA

REF = Path(r"F:\qOFO_tert\results\ch_11_case2_multisystem\ref")
TAP_MAX = 13
T0 = 30 * 60 + 40


def tap_stats(run: str, G) -> dict:
    with open(REF / run / "O3" / "log.pkl", "rb") as fh:
        log = pickle.load(fh)
    rec = [r for r in log if float(r.time_s) >= T0]
    keys = sorted(k for k in rec[0].dso_trafo_tap_pos if k.split("|")[0] in G)
    T = np.array([[float(r.dso_trafo_tap_pos[k]) for k in keys] for r in rec])
    near = np.abs(T) >= TAP_MAX - 1
    return dict(t_near_lim=float(near.any(axis=1).mean()), tap_absmax=float(np.abs(T).max()),
                tap_mean=float(T.mean()), tap_ops=int(np.sum(np.abs(np.diff(T, axis=0)) > 0.5)),
                tap_spread=float(np.mean(T.max(axis=1) - T.min(axis=1))))


def main(csv: str) -> None:
    d = pd.read_csv(csv)
    pd.set_option("display.width", 220)
    for sc in STRESSED:
        G = STS_OF_AREA[STRESSED[sc]]
        t = paired(d, sc)
        runs = d[(d.scenario == sc) & (d.variant == "OFO+")][["g_res", "noise_seed", "run"]]
        rows = []
        for _, r in t.iterrows():
            run = runs[(runs.g_res == r.g) & (runs.noise_seed == r.seed)].run.iloc[0]
            rows.append(dict(g=int(r.g), seed=int(r.seed), gain=r.gain, used=r.used, d_fv=r.d_fv, bank=r.bank,
                             **tap_stats(run, G)))
        x = pd.DataFrame(rows).sort_values(["g", "seed"])
        print(sc, G)
        print(x.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
