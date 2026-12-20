# -*- coding: utf-8 -*-
"""
experiments/runners/
====================
Shared simulation entry-point functions for the experiment scripts.

The experiment scripts under :mod:`experiments` (000_M_TSO_M_DSO,
001_S_TSO_S_DSO, 002_M_TSO_M_DSO_COMPARE, 003_M_DSO_CIGRE_2026) all start
with a digit, which prevents them from being imported as Python modules.
The reusable simulation logic therefore lives here so any script can
``from experiments.runners import run_multi_tso_dso`` cleanly.

Runners
-------
* :func:`run_multi_tso_dso` -- multi-TSO / multi-DSO OFO on the IEEE 39-bus
  network with N=3 zones and per-zone HV sub-networks.  Used by 000, 002,
  and 003.
"""

from experiments.runners.multi_tso_dso import run_multi_tso_dso

__all__ = ["run_multi_tso_dso"]
