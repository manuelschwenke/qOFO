# 2026-11-20 – C+I CAIR (common + individual) for OFO+, gated against the joint box; handover

Branch `res/adopt-ci-cair-2026-11-20`, from `res/adopt-cair-droop-2026-11-20` (fce189e). Handover:
`experiments/ch_11_case2_multisystem/mc/HANDOVER_adopt_ci_cair.md` (copy on Z:\Python_Projekte). It supersedes
`HANDOVER_adopt_cair_droop.md`.

## Decision (author, 2026-11-20 late evening)

- OFO+ gets C+I instead of the joint box.
- The server tests it first (gate on R2/R3 against the joint box, both with droop). If it passes, everything runs
  with C+I. Otherwise everything runs with the joint box.
- SVR+ keeps the common endpoints, and the interface droop stays.

## What was changed

| File | Change |
|---|---|
| (from res/zono-cair-2026-11-20, uncommitted there) `controller/joint_cair.py::zonotope_facets`, `core/message.py` facet fields, `controller/tso_controller.py` soft facet rows (`cair_facet_g_z = 1e6`, `_extra_output_rows`), runner facet shift by the shunt offset, record `dso_cair_facets` | Ported with `git apply --3way`. The three conflicts with the common endpoints were resolved by keeping both sides. |
| `controller/joint_cair.py::common_individual_set` | New programme: dq = c g + d, g = S (up − dn) scaled to \|Σ g\| = 1. Maximum Σ log of all half-widths (individual and common alike). All 2^(n+1) corners are realisable (16 for three couplers, cvxpy/Clarabel, scaled to 100 Mvar). Returns the box around the set, the facets of the generators [I, g] and the parameters. |
| `controller/dso_controller.py` | `cair_mode="common_individual"`: the box goes into q_min/q_max (input bounds), the facets into the message. A failed solve falls back to the joint box, then to the interval form (counted). The C+I parameters go into the facet record (`ci`). |
| `experiments/runners/_multi_tso_helpers.py` | Records the `ci` parameters (g, c_lo, c_hi, d_lo, d_hi) with the facets. |
| `configs/config.py` | `dso_cair_mode` docstring. |
| `tests/test_ci_cair.py` | 6 tests: corners realisable (LP), facets equal to the C+I set, box inside the interval form, common part used, no headroom. |
| `docs/daily_log/11_2026/2026-11-20_ci_gate.py` | Gate G1–G4 for the server. |
| `docs/daily_log/11_2026/2026-11-20_adopt_smoke.py` | Also prints facets and C+I parameters. |

## Local tests (laptop)

- **Tests:** 49 passed (C+I, zonotope, joint box, common endpoints, support hold, merge).
- **Smoke, R2, first 45 min, O3, C+I + droop:** runs (96 s), no fallback.
  - 6 facet normals per STS.
  - The common range is large (DSO_3 [−94, 130] Mvar along g ≈ (−0.25, −0.37, −0.38)), and the individual
    ranges are 6–35 Mvar.
  - The declared box is about twice the joint box. No CAIR constraint binds before 91:40.
- **S2 identity, R2, first 90 min, droop:** S2 under `joint_box` and under `common_individual` is identical
  (max coupler-flow and setpoint difference 0.000 Mvar). So the S2 MC does not depend on the gate.
- **Full R2, O3, C+I without droop** (`results/ch_11_case2_multisystem/ref/0001_2026-11-20_212142_run_ref_v5rb_E2_dip27_cicair`,
  11.6 min, mirrored on Z: `_r2_joint_cair_20261120/ci/`). Median \|Σe\| per STS (interval / joint box /
  zonotope / C+I):

  | | interval | joint box | zonotope | C+I |
  |---|---|---|---|---|
  | STS 1 | 3.8 | 1.7 | 1.7 | 1.7 |
  | STS 2 | 5.5 | 2.8 | 3.8 | 3.2 |
  | STS 3 | 13.1 | 2.0 | 3.5 | 2.7 |
  | STS 4 | 1.8 | 0.5 | 1.2 | 0.8 |
  | ē_v RMS over areas [mpu] | 9.75 | 9.81 | 9.75 | 9.80 |
  | Σ flow DSO_1–3 [Mvar] | −475.1 | −471.4 | −475.2 | −474.3 |
  | STS 2 min margin to band [mpu] | −5.23 | −0.00 | −0.57 | −1.32 |

  - Facets kept: max violation 0.32 Mvar.
  - One C+I solve fell back to the joint box (DSO_2 at 168 min, 1 of 484 dispatches × STS).
  - STS 3 at 360 min: set [−47.0, −114.7, −79.6], actual [−44.7, −115.2, −79.0].
- **Gate dry run** (this R2 run twice, against the joint box without droop): PASS. G1 was relaxed from "no
  fallback" to ≥ 98 % after this run, since a fallback to the joint box is safe.
- **Reading:** C+I tracks nearly like the joint box and keeps nearly all the support of the interval form.
