# -*- coding: utf-8 -*-
"""K3-CAP battery variants (taps held, noise seeds, chi_OLTC); no simulation.

The defaults must reproduce the tasks and file keys of run 0005.
"""
from __future__ import annotations

import re

import pytest

from experiments.ch_12_case3_sts_support import k3_cap as cap


def _op(window: str, dmin=(-30.0, -20.0, -30.0), dmax=(22.0, 32.0, 23.0)) -> dict:
    return dict(window=window, sts_id="DSO_2", path="X:/nowhere/op.pkl", q_iface=[0.0, 0.0, 0.0],
                cair_dmin=list(dmin), cair_dmax=list(dmax))


OPS = {"W1": _op("W1"), "W6": _op("W6", dmin=(-57.0, -145.0, -108.0), dmax=(36.0, 106.0, 85.0))}


def test_defaults_keep_the_0005_design():
    t = cap.build_tasks(OPS)
    assert len(t) == 2 * 85
    assert all(x["taps"] == "enabled" and x["gamma_oltc_q"] is None and x["seed_rep"] == 0
               for x in t)
    keys = [cap._key(x) for x in t]
    assert len(set(keys)) == len(keys)
    assert not any(re.search(r"__s\d+$", k) for k in keys)
    assert cap._key(dict(op="W1", direction="common+", eta=6.908)) == "W1__common+__0006.908"


def test_seed_reps_unique_keys_and_seeds():
    t = cap.build_tasks(OPS, seed_reps=[1, 2])
    assert len(t) == 2 * 2 * 85
    keys = [cap._key(x) for x in t]
    assert len(set(keys)) == len(keys)
    assert all(k.endswith(("__s1", "__s2")) for k in keys)
    base = 20260000
    seeds = {(x["op"], x["seed_rep"]): cap._seed(base, x) for x in t}
    assert seeds[("W1", 1)] == base + 1000 * cap._seed_k("W1") + 100000
    assert len(set(seeds.values())) == len(seeds)
    assert cap._seed(base, dict(seed_k=3)) == base + 3000          # rep 0 = the original


def test_refine_refuses_seed_reps():
    done = [dict(x, metrics=dict(outcome="shortfall_admissible"))
            for x in cap.build_tasks(OPS, seed_reps=[1])]
    with pytest.raises(ValueError):
        cap.refine_tasks(OPS, done)


def test_options_travel_into_refine_tasks():
    done = [dict(x, metrics=dict(outcome="shortfall_admissible"))
            for x in cap.build_tasks(OPS, freeze_taps=True, gamma_oltc_q=1.0)]
    ref = cap.refine_tasks(OPS, done)
    assert ref and all(x["taps"] == "frozen" and x["gamma_oltc_q"] == 1.0 for x in ref)
    assert {cap._key(x) for x in ref}.isdisjoint({cap._key(x) for x in done})
